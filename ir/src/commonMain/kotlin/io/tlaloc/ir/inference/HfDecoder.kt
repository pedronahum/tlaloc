package io.tlaloc.ir.inference

import io.tlaloc.core.BF16
import io.tlaloc.core.DType
import io.tlaloc.core.F32
import io.tlaloc.core.io.JsonArray
import io.tlaloc.core.io.JsonBool
import io.tlaloc.core.io.JsonException
import io.tlaloc.core.io.JsonNull
import io.tlaloc.core.io.JsonNumber
import io.tlaloc.core.io.JsonObject
import io.tlaloc.core.io.JsonString
import io.tlaloc.core.io.JsonValue
import io.tlaloc.core.io.parseJson
import io.tlaloc.ir.recognizer.quant.KvQuantConfig

// The layer between a HuggingFace decoder-only checkpoint and the tensor roles
// the decode graph needs. Pure: no file is opened here (that is HfCheckpoint,
// jvmMain).
//
//   1. [HfModelFamily]    - what a family's config.json may say, and how each
//                           of its layers is built. Llama, Qwen3 and Muse
//                           Glimmer (text only) today.
//   2. [HfDecoderConfig]  - config.json, read through :core's strict parseJson,
//                           into the numbers and per-layer specs a graph is
//                           built from. A key the family does not know is
//                           refused by name.
//   3. [HfDecoderNames]   - the HF parameter-name <-> [DecoderWeightRole]
//                           bijection, plus the dims every role must have.
//
// HuggingFace stores every nn.Linear weight as [out_features, in_features],
// because F.linear(x, W) computes x @ W.T. [HfDecoderNames.expectedDims]
// states that layout, and HfCheckpointTest checks it against a real
// checkpoint with rectangular GQA projections and MLP. The embedding table is
// a lookup [vocab, hidden], not a Linear; lm_head is a Linear of the same
// dims, which is why a tied checkpoint can reuse the table for it.

/** Which non-layer tensor, or which part of which layer, a checkpoint entry is. */
sealed interface DecoderWeightRole {
    /** `model.embed_tokens.weight`, `[vocabSize, hiddenSize]`. */
    data object EmbedTokens : DecoderWeightRole

    /** `model.norm.weight`, the final RMSNorm gain, `[hiddenSize]`. */
    data object FinalNorm : DecoderWeightRole

    /**
     * `lm_head.weight`, `[vocabSize, hiddenSize]`. Under tied embeddings this
     * role reads [EmbedTokens]'s tensor; see [HfDecoderConfig.tieWordEmbeddings].
     */
    data object LmHead : DecoderWeightRole

    /**
     * A quantized copy of [LmHead] that only the MTP head's drafts read
     * ([HfDecoderConfig.mtpDraftHeadQuant]): drafts are proposals the target
     * verifies with [LmHead], so their head may round.
     */
    data object DraftHead : DecoderWeightRole

    /** One tensor inside `model.layers.$layer`. */
    data class Layer(val layer: Int, val part: DecoderLayerPart) : DecoderWeightRole {
        init {
            require(layer >= 0) { "DecoderWeightRole.Layer: layer index must be >= 0, got $layer" }
        }
    }

    /** A tensor of the multi-token-prediction head outside its layer (`mtp.fc.weight`, `mtp.norm.weight`, ...). */
    data class Mtp(val part: MtpPart) : DecoderWeightRole

    /** One tensor inside `mtp.layers.0`, the MTP head's decoder layer. */
    data class MtpLayer(val part: DecoderLayerPart) : DecoderWeightRole

    /**
     * A tensor of the final mix of gated residual streams
     * (`hyper_connection_mixer.*`, [GatedResidualConfig]), which takes the
     * final norm's place: its output is the head's input.
     */
    data class Mixer(val part: MixerPart) : DecoderWeightRole

    /**
     * NemoChonk's final wide-residual readout (`wide_residual_readout.read_logit`,
     * [GatedResidualConfig.hasRetention]): `Σ_k sigmoid(logit_k) · stream_k` mixes the
     * streams down to the final norm's input. Takes [Mixer]'s place for the wide residual.
     */
    data object WideResidualReadout : DecoderWeightRole

    /** A tensor of a DFlash2 draft outside its layers ([DFlash2Config]), read from the draft's own checkpoint. */
    data class Draft(val part: DraftPart) : DecoderWeightRole

    /** One tensor inside `layers.$layer` of a DFlash2 draft. */
    data class DraftLayer(val layer: Int, val part: DecoderLayerPart) : DecoderWeightRole

    /**
     * A tensor of the LoopRes router ([LoopResConfig]), in the checkpoint's
     * `loopres_adapter/adapter.safetensors` side-car (`loopres.*`). Staged F32
     * whatever the backbone's weight dtype: the router's softmax mixture is
     * an FP32 computation, as the reference plugin runs it.
     */
    data class LoopRes(val part: LoopResPart) : DecoderWeightRole

    /** One site's low-rank query projection of the LoopRes router (`loopres.A_q.$site`, `loopres.B_q.$site`). */
    data class LoopResQuery(val site: Int, val up: Boolean) : DecoderWeightRole {
        init {
            require(site >= 0) { "DecoderWeightRole.LoopResQuery: site must be >= 0, got $site" }
        }
    }
}

/** The tensors of a DFlash2 draft outside its layers. */
enum class DraftPart(val leaf: String) {
    /** `[hidden, targets * hidden]`: the target's tapped hidden states, concatenated, to the context. */
    FC("fc.weight"),

    /** The RMSNorm gain on the context, `[hidden]`. */
    HIDDEN_NORM("hidden_norm.weight"),

    /** The RMSNorm gain on the draft's last hidden state, `[hidden]`. */
    NORM("norm.weight"),

    /** `[rank, hidden]`: the selector's view of a draft row. */
    SELECTOR_HIDDEN("candidate_selector.hidden_projection.weight"),

    /** `[vocab, rank]`: each token's code as the token before a candidate. */
    SELECTOR_PREDECESSOR("candidate_selector.predecessor_codebook"),

    /** `[vocab, rank]`: each token's code as a candidate. */
    SELECTOR_SUCCESSOR("candidate_selector.successor_codebook"),
}

/** The tensors of a final gated mix of the residual streams ([DecoderWeightRole.Mixer]). */
enum class MixerPart(val leaf: String) {
    /** The grouped RMSNorm gain, `[n * hidden]`. */
    NORM("hc_norm.weight"),

    /** The down projection, `[rank, n * hidden]`. */
    DOWN("input_mix_weight_down.weight"),

    /** The up projection, `[n * hidden, rank]`. */
    UP("input_mix_weight_up.weight"),
}

/** The tensors of the LoopRes router outside its per-site query projections ([DecoderWeightRole.LoopRes]). */
enum class LoopResPart(val leaf: String) {
    /** The Gemma-style (`1 + w`) key-norm gain, `[hidden]`. */
    NORM_KEY("norm_key.weight"),

    /** The Gemma-style (`1 + w`) query-norm gain, `[hidden]`; present with a query rank. */
    NORM_QUERY("norm_query.weight"),

    /** The learned key offset per depth slot, `[1 + maxLoops * superblocks, hidden]`. */
    K_LOOP("k_loop"),

    /** The static pseudo-query per pass slot and site, `[maxLoops - 1, sites, hidden]`. */
    W_PSEUDO("w_pseudo"),

    /** The relative-position bias per site, head and lag slot, `[sites, heads, 1 + maxLoops * superblocks]`. */
    REL_BIAS("rel_bias"),
}

/** The decoder-layer part of a [DecoderWeightRole.Layer], [DecoderWeightRole.MtpLayer] or [DecoderWeightRole.DraftLayer], else null. */
val DecoderWeightRole.layerPart: DecoderLayerPart?
    get() = when (this) {
        is DecoderWeightRole.Layer -> part
        is DecoderWeightRole.MtpLayer -> part
        is DecoderWeightRole.DraftLayer -> part
        else -> null
    }

/** The same layer's role for [part] (a role of [DecoderWeightRole.Layer] or [DecoderWeightRole.MtpLayer]). */
fun DecoderWeightRole.withPart(part: DecoderLayerPart): DecoderWeightRole = when (this) {
    is DecoderWeightRole.Layer -> DecoderWeightRole.Layer(layer, part)
    is DecoderWeightRole.MtpLayer -> DecoderWeightRole.MtpLayer(part)
    is DecoderWeightRole.DraftLayer -> DecoderWeightRole.DraftLayer(layer, part)
    else -> throw IllegalArgumentException("DecoderWeightRole.withPart: $this is not a layer's tensor")
}

/**
 * The tensors of a multi-token-prediction head outside its layer. At position
 * p the head predicts the token at p + 2 from the token at p + 1 and the
 * target's hidden state at p.
 *
 * Qwen3.5 (vLLM's `Qwen3_5MultiTokenPredictor`): the hidden state is the
 * target's after its final norm; `fc([pre_fc_norm_embedding(e) |
 * pre_fc_norm_hidden(h)])` through one full-attention layer and `norm`.
 *
 * Qwen4-Exp (vLLM's `Qwen4ExpMultiTokenPredictor`): the hidden state is the
 * target's residual streams before their last mix, normalized together by
 * `pre_fc_norm_hidden`; stream i of the layer's input is
 * `fc_embedding(pre_fc_norm_embedding(e)) + fc_hidden(stream i)`. One
 * gated-residual attention layer, then its own last mix of the streams
 * (`hyper_connection_mixer`) for the head. The next draft reads the streams
 * before that mix.
 */
enum class MtpPart(val leaf: String) {
    /** `[hidden, 2 * hidden]`: the embedding and the hidden state, concatenated, to the layer's input. */
    FC("fc.weight"),
    PRE_FC_NORM_EMBEDDING("pre_fc_norm_embedding.weight"),
    PRE_FC_NORM_HIDDEN("pre_fc_norm_hidden.weight"),
    NORM("norm.weight"),
    /** `[hidden, hidden]`: the normalized token embedding, added to every stream. */
    FC_EMBEDDING("fc_embedding.weight"),
    /** `[hidden, hidden]`: each normalized stream of the target's. */
    FC_HIDDEN("fc_hidden.weight"),
    MIXER_NORM("hyper_connection_mixer.hc_norm.weight"),
    MIXER_DOWN("hyper_connection_mixer.input_mix_weight_down.weight"),
    MIXER_UP("hyper_connection_mixer.input_mix_weight_up.weight"),
    ;

    companion object {
        /** The parts of the head of a config with gated residual streams ([gated]), or of Qwen3.5's. */
        fun of(gated: Boolean): List<MtpPart> =
            if (gated) listOf(PRE_FC_NORM_EMBEDDING, PRE_FC_NORM_HIDDEN, FC_EMBEDDING, FC_HIDDEN, MIXER_NORM, MIXER_DOWN, MIXER_UP)
            else listOf(FC, PRE_FC_NORM_EMBEDDING, PRE_FC_NORM_HIDDEN, NORM)
    }
}

/**
 * The tensors a decoder layer can carry, named by role. Which of them a layer
 * has is [DecoderLayerSpec.parts]; the HF spelling of each is
 * [HfModelFamily.leaf].
 */
enum class DecoderLayerPart {
    Q_PROJ, K_PROJ, V_PROJ, O_PROJ,
    GATE_PROJ, UP_PROJ, DOWN_PROJ,
    INPUT_LAYERNORM, POST_ATTENTION_LAYERNORM,

    /** Per-head RMSNorm gain on the queries, `[headDim]`, applied before RoPE (Qwen3). */
    Q_NORM,

    /** Per-head RMSNorm gain on the keys, `[headDim]`, applied before RoPE (Qwen3). */
    K_NORM,

    /**
     * The attention output gate, `[numHeads * headDim, hiddenSize]`: the
     * attention output is multiplied by `sigmoid(x @ gate^T)` before o_proj,
     * where `x` is the layer's normalized input (Muse Glimmer).
     */
    ATTN_GATE_PROJ,

    /**
     * RMSNorm gain on the attention output, before its residual add
     * (Gemma-style families; Muse Glimmer spells it `post_attention_layernorm`).
     */
    ATTENTION_OUTPUT_NORM,

    /** RMSNorm gain on the MLP output, before its residual add (`post_feedforward_layernorm`). */
    FEEDFORWARD_OUTPUT_NORM,

    // A Gated DeltaNet layer's tensors (Qwen3.5's `linear_attn.*`).

    /** The q/k/v projection, `[2 Hk Dk + Hv Dv, hidden]`, before the conv. */
    IN_PROJ_QKV,

    /** The output gate's projection, `[Hv Dv, hidden]`. */
    IN_PROJ_Z,

    /** The projection to beta's logits, `[Hv, hidden]`. */
    IN_PROJ_B,

    /** The projection to the decay's input, `[Hv, hidden]`. */
    IN_PROJ_A,

    /** The depthwise causal conv's kernel: `[C, 1, K]` in the file, staged `[K, C]`. */
    CONV1D,

    /** `dt_bias`, `[Hv]`, added before the softplus of the decay. */
    DT_BIAS,

    /** `A_log`, `[Hv]`: the decay rate is `exp(A_log)`. Staged f32. */
    A_LOG,

    /** The gated RMSNorm's gain over each value head, `[Dv]` (multiplies by `w`). Staged f32. */
    LINEAR_NORM,

    /** The output projection, `[hidden, Hv Dv]`. */
    OUT_PROJ,

    // A mixture-of-experts MLP's tensors (Qwen3.5-MoE's `mlp.*`).

    /** The router, `[numExperts, hidden]`. */
    ROUTER,

    /** Every expert's gate and up projections, `[numExperts, 2 * expertIntermediate, hidden]`, kept as stored. */
    EXPERTS_GATE_UP,

    /** Every expert's down projection, `[numExperts, hidden, expertIntermediate]`, kept as stored. */
    EXPERTS_DOWN,

    /** The shared expert's gate projection, `[sharedIntermediate, hidden]`. */
    SHARED_GATE_PROJ,

    /** The shared expert's up projection, `[sharedIntermediate, hidden]`. */
    SHARED_UP_PROJ,

    /** The shared expert's down projection, `[hidden, sharedIntermediate]`. */
    SHARED_DOWN_PROJ,

    /** The shared expert's output gate, `[1, hidden]`: its output is scaled by `sigmoid(x · g)`. */
    SHARED_EXPERT_GATE,

    /** The router's selection bias, `[numExperts]` (`e_score_correction_bias`): added to the scores to choose experts only. */
    ROUTER_BIAS,

    // Multi-head latent attention (DeepSeek-V3's `self_attn.*`, see [MlaConfig]).

    /** The query's down projection, `[qLoraRank, hidden]`. */
    Q_A_PROJ,

    /** RMSNorm gain on the query latent, `[qLoraRank]`. */
    Q_A_NORM,

    /** The query's up projection, `[heads * (nope + rope), qLoraRank]`. */
    Q_B_PROJ,

    /** The key/value latent and the shared rope key, `[kvLoraRank + rope, hidden]`. */
    KV_A_PROJ,

    /** RMSNorm gain on the key/value latent, `[kvLoraRank]`. */
    KV_A_NORM,

    /**
     * The latent's up projection to each head's key (nope) and value,
     * `[heads * (nope + v), kvLoraRank]`. Staged as stored: the graph uses
     * each head's blocks to map queries into the latent and outputs out of it.
     */
    KV_B_PROJ,

    // Hyper-connections ([HyperConnectionConfig]): the mixing before the attention and before the MLP.

    /** The attention's mixing weights, `[(2 + n) n, n * hidden]` for n streams. */
    ATTN_HC_FN,

    /** The attention's mixing biases, `[(2 + n) n]`. Staged f32. */
    ATTN_HC_BASE,

    /** The attention's mixing scales (pre, post, comb), `[3]`. Staged f32. */
    ATTN_HC_SCALE,

    /** The MLP's mixing weights, as [ATTN_HC_FN]. */
    FFN_HC_FN,

    /** The MLP's mixing biases, as [ATTN_HC_BASE]. */
    FFN_HC_BASE,

    /** The MLP's mixing scales, as [ATTN_HC_SCALE]. */
    FFN_HC_SCALE,

    // Gated residual streams ([GatedResidualConfig], Qwen4-Exp's hyper-connections):
    // the mixing before the token mixer and before the MLP.

    /** The grouped RMSNorm gain of the streams before the token mixer, `[n * hidden]` (multiplies by `1 + w`). */
    ATTN_HC_NORM,

    /** The low-rank mixing map's down projection, `[rank, n * hidden]`. */
    ATTN_HC_DOWN,

    /** The low-rank mixing map's up projection, `[n * hidden, rank]`. */
    ATTN_HC_UP,

    /** The weights the token mixer's output is added to each stream with, `[n, n * hidden]`. */
    ATTN_HC_INJECT,

    /** The MLP's grouped RMSNorm gain, as [ATTN_HC_NORM]. */
    MLP_HC_NORM,

    /** The MLP's mixing down projection, as [ATTN_HC_DOWN]. */
    MLP_HC_DOWN,

    /** The MLP's mixing up projection, as [ATTN_HC_UP]. */
    MLP_HC_UP,

    /** The MLP's injection weights, as [ATTN_HC_INJECT]. */
    MLP_HC_INJECT,

    // The n-gram memory before a layer's token mixer ([PleConfig], Qwen4-Exp's PLE).

    /**
     * The hashed n-gram table, `[rows, embedDim / heads]`: each head's rows
     * at its offset. Stored in row shards (`ngram_embedding.shard_N.weight`).
     */
    PLE_TABLE,

    /** The keys' projection of the n-gram embedding, `[n * hidden, embedDim]`. */
    PLE_KEY_PROJ,

    /** The value's projection of the n-gram embedding, `[hidden, embedDim]`. */
    PLE_VALUE_PROJ,

    /** The keys' grouped RMSNorm gain, `[n * hidden]`. */
    PLE_NORM_KEY,

    /** The streams' grouped RMSNorm gain, `[n * hidden]`. */
    PLE_NORM_QUERY,

    /** The gated value's grouped RMSNorm gain before the conv, `[n * hidden]`. */
    PLE_NORM_CONV,

    /** The dilated depthwise conv's kernel: `[n * hidden, 1, K]` in the file, staged `[K, n * hidden]`. */
    PLE_CONV1D,

    // The indexer of query-selective sparse attention ([IndexerConfig]).

    /** The indexer's query heads and its one key head, `[(heads + 1) dim, hidden]`. */
    INDEXER_QK_PROJ,

    /** RMSNorm gain on each indexer query head, `[dim]`. */
    INDEXER_Q_NORM,

    /** RMSNorm gain on each pooled indexer key, `[dim]`. */
    INDEXER_K_NORM,

    /**
     * The blend of a value residual ([DecoderLayerSpec.valueResidual]), `[1]`:
     * `v_proj` reads `x0 + sigmoid(w) (x - x0)`, `x0` the scaled embeddings.
     */
    VALUE_RES_LAMBDA,

    // A DFlash2 draft layer's dynamic convolutions ([DFlash2Config]), around its attention and its MLP.
    /** `[2, taps, hidden]`: the kernel before and after the sublayer, stored as is. */
    ATTN_CONV_BASE,

    /** `[2 taps groups, hidden]`: each row's change to both kernels. */
    ATTN_CONV_PROJ,

    /** As [ATTN_CONV_BASE], around the MLP. */
    MLP_CONV_BASE,

    /** As [ATTN_CONV_PROJ], around the MLP. */
    MLP_CONV_PROJ,

    // NemoChonk (Mistral 5): Gated DeltaProduct mixer, DeepSeek-style sparse attention,
    // latent squared-ReLU MoE, and wide residual streams with retention. Megatron names
    // via [NemoChonkNames]; the layer kinds are heterogeneous (mixer-only / mlp-only / both).

    // GDP mixer (a Gated DeltaNet run numHouseholder times per token): separate q/k/v
    // projections and convs, beta/decay projections, output gate + norm.
    GDP_Q_PROJ, GDP_K_PROJ, GDP_V_PROJ,
    GDP_Q_CONV1D, GDP_K_CONV1D, GDP_V_CONV1D,
    GDP_W_BETA, GDP_W_DECAY, GDP_WO_GATE, GDP_O_NORM,
    GDP_A_LOG, GDP_DT_BIAS, GDP_OUT_PROJ,

    // DSA: the indexer (q_input_norm, wq_b, wk, weights_proj, k_norm) and the sparse MQA
    // attention's q/k/v/o projections. The indexer's norms are LayerNorms (the checkpoint
    // stores their biases), not RMSNorms.
    DSA_Q_INPUT_NORM, DSA_Q_INPUT_NORM_BIAS, DSA_WQ_B, DSA_WK, DSA_WEIGHTS_PROJ,
    DSA_K_NORM, DSA_K_NORM_BIAS,
    DSA_Q_PROJ, DSA_K_PROJ, DSA_V_PROJ, DSA_O_PROJ,

    // Latent MoE: the routed experts' latent down/up projections + latent norm; the
    // shortcut MoE's pre-norm + reader. (Experts reuse EXPERTS_GATE_UP/EXPERTS_DOWN up-only.)
    ROUTED_EXPERT_DOWN_PROJ, ROUTED_EXPERT_UP_PROJ, ROUTED_EXPERT_NORM,
    SHORTCUT_MOE_PRE_NORM, SHORTCUT_MOE_READ,

    // Wide residual streams: per-sublayer reader / writer / retention (forget) logits.
    WIDE_RES_ATTN_READ, WIDE_RES_ATTN_WRITE, WIDE_RES_ATTN_RETENTION,
    WIDE_RES_FFN_READ, WIDE_RES_FFN_WRITE, WIDE_RES_FFN_RETENTION,
    ;

    /** True for the stacked expert weights, which are staged as stored (three-dimensional, not transposed). */
    val isExperts: Boolean get() = this == EXPERTS_GATE_UP || this == EXPERTS_DOWN

    /** True for the RMSNorm gains, which are rank-1 and not transposed. */
    val isNorm: Boolean
        get() = this == INPUT_LAYERNORM || this == POST_ATTENTION_LAYERNORM ||
            this == Q_NORM || this == K_NORM || this == Q_A_NORM || this == KV_A_NORM ||
            this == ATTENTION_OUTPUT_NORM || this == FEEDFORWARD_OUTPUT_NORM || this == LINEAR_NORM ||
            this == ATTN_HC_NORM || this == MLP_HC_NORM || this == PLE_NORM_KEY || this == PLE_NORM_QUERY ||
            this == PLE_NORM_CONV || this == INDEXER_Q_NORM || this == INDEXER_K_NORM ||
            this == GDP_O_NORM || this == DSA_Q_INPUT_NORM || this == DSA_K_NORM ||
            this == ROUTED_EXPERT_NORM || this == SHORTCUT_MOE_PRE_NORM

    /** True for a DFlash2 layer's base kernels, staged as stored. */
    val isDraftConvBase: Boolean get() = this == ATTN_CONV_BASE || this == MLP_CONV_BASE

    /** True for the depthwise conv kernels, stored `[C, 1, K]` and staged `[K, C]`. */
    val isConvKernel: Boolean get() =
        this == CONV1D || this == PLE_CONV1D ||
            this == GDP_Q_CONV1D || this == GDP_K_CONV1D || this == GDP_V_CONV1D

    /** True for the rank-1 tensors: the norm gains, `dt_bias`, `A_log` and the router and mixing biases. Never transposed or quantized. */
    val isVector: Boolean get() =
        isNorm || this == DT_BIAS || this == A_LOG || alwaysF32 ||
            this == DSA_Q_INPUT_NORM_BIAS || this == DSA_K_NORM_BIAS ||
            this == WIDE_RES_ATTN_READ || this == WIDE_RES_ATTN_WRITE || this == WIDE_RES_ATTN_RETENTION ||
            this == WIDE_RES_FFN_READ || this == WIDE_RES_FFN_WRITE || this == WIDE_RES_FFN_RETENTION ||
            this == SHORTCUT_MOE_READ

    /**
     * True for the tensors staged f32 whatever the weight dtype: `A_log`
     * and the gated norm's gain, which the checkpoints store in f32 and which
     * a bf16 copy would round, and `dt_bias`, which is added to them.
     */
    val alwaysF32: Boolean get() = this == A_LOG || this == LINEAR_NORM || this == DT_BIAS ||
        this == VALUE_RES_LAMBDA || this == ROUTER_BIAS || this == ATTN_HC_BASE || this == ATTN_HC_SCALE || this == FFN_HC_BASE || this == FFN_HC_SCALE ||
        this == GDP_A_LOG || this == GDP_DT_BIAS || this == GDP_O_NORM

    /**
     * True for the small projections that read the same input as a quantized
     * group (a Gated DeltaNet layer's b and a, a MoE layer's router and shared
     * expert gate): staged f32 when the projections are quantized, so their
     * matmuls take the f32 input. In bf16 against the same bf16 input, XLA's
     * dot merger joins them to the group and widens its codes into one bf16
     * weight on every call.
     */
    val f32BesideQuantized: Boolean get() =
        this == IN_PROJ_B || this == IN_PROJ_A || this == ROUTER || this == SHARED_EXPERT_GATE
}

/** A layer's MLP. */
enum class MlpKind {
    /** One SwiGLU MLP (gate, up, down). */
    DENSE,

    /** Routed SwiGLU experts plus a gated shared expert ([MoeConfig]). */
    MOE,

    /** No MLP: a mixer-only sublayer (NemoChonk's GDP-only layers). */
    NONE,
}

/** What mixes a layer's tokens. */
enum class TokenMixer {
    /** Paged attention over the KV pool. */
    ATTENTION,

    /** A Gated DeltaNet: a causal conv and a delta-rule recurrence over per-sequence state. */
    GATED_DELTA_NET,

    /** Multi-head latent attention ([MlaConfig]): paged attention over a pool of key/value latents. */
    MLA,

    /**
     * NemoChonk's DeepSeek-V3.2-style sparse attention ([DsaConfig]): an indexer scores every
     * key, the top-[DsaConfig.topk] are selected, and MQA attention runs over just those.
     */
    DSA,

    /** No token mixer: an MLP-only sublayer (NemoChonk's dense-FFN layers). */
    NONE,
}

/** How a layer's attention sees the context. */
enum class AttentionKind {
    /** Every earlier position (causal). */
    FULL,

    /** Only the last [DecoderLayerSpec.slidingWindow] positions. */
    SLIDING,
}

/**
 * What one decoder layer computes, beyond what every layer shares (RMSNorm,
 * q/k/v/o projections, paged attention, a gated SiLU MLP, two residual adds).
 *
 * The fields are the per-layer differences between the families this repo
 * reads. The decode graph implements every one of them.
 */
data class DecoderLayerSpec(
    /** What mixes the tokens. A [TokenMixer.GATED_DELTA_NET] layer has no attention settings. */
    val mixer: TokenMixer = TokenMixer.ATTENTION,
    /** The MLP: one SwiGLU, or a mixture of experts. */
    val mlp: MlpKind = MlpKind.DENSE,
    val attention: AttentionKind = AttentionKind.FULL,
    /**
     * The window of a [AttentionKind.SLIDING] layer, in positions: a query
     * at position `p` sees the positions `p - window + 1 .. p`, as
     * transformers' sliding-window mask does.
     */
    val slidingWindow: Int? = null,
    /** False for a layer that applies no rotary embedding (NoPE). */
    val rope: Boolean = true,
    /** Per-head RMSNorm on q and k before RoPE, as Qwen3 and Muse Glimmer do. */
    val qkNorm: Boolean = false,
    /** An RMSNorm on the attention output before its residual add, as Gemma 2 and 3 do. */
    val postAttentionOutputNorm: Boolean = false,
    /** An RMSNorm on the MLP output before its residual add, as Gemma 2 and 3 do. */
    val postFeedforwardNorm: Boolean = false,
    /**
     * Whether the q/k norms carry a learned gain ([DecoderLayerPart.Q_NORM],
     * [DecoderLayerPart.K_NORM]). Muse Glimmer's have none.
     */
    val qkNormGain: Boolean = true,
    /** The attention output is gated by `sigmoid` of a projection of the layer input (Muse Glimmer). */
    val attentionOutputGate: Boolean = false,
    /**
     * `q_proj` also produces the output gate: per head `[query | gate]`,
     * `[numHeads * 2 * headDim, hidden]`, and the attention output is
     * multiplied by `sigmoid(gate)` before o_proj (Qwen3.5).
     */
    val queryGate: Boolean = false,
    /** The MoE shared expert's output is gated by `sigmoid(x · g)` ([DecoderLayerPart.SHARED_EXPERT_GATE]). */
    val sharedExpertGate: Boolean = true,
    /** The MoE router has a selection bias ([DecoderLayerPart.ROUTER_BIAS]). */
    val routerBias: Boolean = false,
    /** The layer is wrapped in hyper-connections ([HyperConnectionConfig]). */
    val hyperConnections: Boolean = false,
    /**
     * The layer reads and writes gated residual streams ([GatedResidualConfig]):
     * a low-rank gated mix of the normalized streams is the token mixer's and the
     * MLP's input (no input or post-attention norm), and their outputs are added
     * to every stream with weights of their own.
     */
    val gatedResidual: Boolean = false,
    /**
     * NemoChonk's wide residual: direct per-stream reader/writer/retention logits
     * ([GatedResidualConfig.hasRetention]), not Qwen4's low-rank down/up/inject. The layer
     * may be mixer-only ([MlpKind.NONE]) or mlp-only ([TokenMixer.NONE]).
     */
    val wideResidual: Boolean = false,
    /** The n-gram memory ([PleConfig]) is added to the streams before the token mixer. */
    val ple: Boolean = false,
    /** The attention keeps only the chunks its indexer selects ([IndexerConfig]). */
    val indexer: Boolean = false,
    /**
     * `v_proj` reads a blend of the layer's normalized input and the scaled embeddings
     * ([DecoderLayerPart.VALUE_RES_LAMBDA]), while q, k and the gate read the input alone.
     */
    val valueResidual: Boolean = false,
    /** A DFlash2 draft layer: a dynamic convolution around the attention and around the MLP ([DFlash2Config]). */
    val draftConv: Boolean = false,
) {
    init {
        require((attention == AttentionKind.SLIDING) == (slidingWindow != null)) {
            "DecoderLayerSpec: a sliding layer needs a window and a full one has none " +
                "(attention=$attention, slidingWindow=$slidingWindow)"
        }
        require(slidingWindow == null || slidingWindow >= 1) {
            "DecoderLayerSpec: slidingWindow must be >= 1, got $slidingWindow"
        }
        require(!(queryGate && attentionOutputGate)) {
            "DecoderLayerSpec: an attention output gate comes from q_proj or from its own projection, not both"
        }
        require(
            mixer == TokenMixer.ATTENTION || mixer == TokenMixer.DSA || (
                attention == AttentionKind.FULL && !qkNorm && !queryGate && !attentionOutputGate &&
                    !postAttentionOutputNorm && !indexer && !valueResidual
                ),
        ) {
            "DecoderLayerSpec: a $mixer layer has none of the attention settings, got $this"
        }
        require(!ple || gatedResidual) { "DecoderLayerSpec: the n-gram memory is added to gated residual streams" }
        require(!valueResidual || !(gatedResidual || hyperConnections)) { "DecoderLayerSpec: a value residual is implemented with a single residual stream, got $this" }
        require(!(gatedResidual && hyperConnections)) { "DecoderLayerSpec: gated residual streams and hyper-connections are two forms of one thing" }
        require(!gatedResidual || (mixer != TokenMixer.MLA && !postAttentionOutputNorm && !postFeedforwardNorm)) {
            "DecoderLayerSpec: gated residual streams are implemented with attention or Gated DeltaNet and no output norms, got $this"
        }
    }

    /**
     * The layer's weight tensors in the order the decode graph takes them:
     * input norm, q/k/v, the q/k norm gains when [qkNorm] and [qkNormGain],
     * the attention gate when [attentionOutputGate], o, the attention output
     * norm when [postAttentionOutputNorm], the norm before the MLP,
     * gate/up/down, and the MLP output norm when [postFeedforwardNorm].
     * Llama's and Qwen3's orders are unchanged by the optional parts.
     */
    val parts: List<DecoderLayerPart>
        get() = buildList {
            if (wideResidual) {
                addAll(nemoChonkParts)
                return@buildList
            }
            if (gatedResidual) {
                addAll(gatedResidualParts)
                return@buildList
            }
            if (hyperConnections) {
                addAll(
                    listOf(
                        DecoderLayerPart.ATTN_HC_FN, DecoderLayerPart.ATTN_HC_BASE, DecoderLayerPart.ATTN_HC_SCALE,
                        DecoderLayerPart.FFN_HC_FN, DecoderLayerPart.FFN_HC_BASE, DecoderLayerPart.FFN_HC_SCALE,
                    ),
                )
            }
            add(DecoderLayerPart.INPUT_LAYERNORM)
            if (draftConv) {
                addAll(
                    listOf(
                        DecoderLayerPart.ATTN_CONV_BASE, DecoderLayerPart.ATTN_CONV_PROJ,
                        DecoderLayerPart.MLP_CONV_BASE, DecoderLayerPart.MLP_CONV_PROJ,
                    ),
                )
            }
            if (mixer == TokenMixer.MLA) {
                addAll(
                    listOf(
                        DecoderLayerPart.Q_A_PROJ, DecoderLayerPart.Q_A_NORM, DecoderLayerPart.Q_B_PROJ,
                        DecoderLayerPart.KV_A_PROJ, DecoderLayerPart.KV_A_NORM, DecoderLayerPart.KV_B_PROJ,
                        DecoderLayerPart.O_PROJ,
                    ),
                )
                add(DecoderLayerPart.POST_ATTENTION_LAYERNORM)
                addAll(mlpParts)
                return@buildList
            }
            if (mixer == TokenMixer.GATED_DELTA_NET) {
                addAll(
                    listOf(
                        DecoderLayerPart.IN_PROJ_QKV, DecoderLayerPart.IN_PROJ_Z, DecoderLayerPart.IN_PROJ_B,
                        DecoderLayerPart.IN_PROJ_A, DecoderLayerPart.CONV1D, DecoderLayerPart.DT_BIAS,
                        DecoderLayerPart.A_LOG, DecoderLayerPart.LINEAR_NORM, DecoderLayerPart.OUT_PROJ,
                    ),
                )
                add(DecoderLayerPart.POST_ATTENTION_LAYERNORM)
                addAll(mlpParts)
                if (postFeedforwardNorm) add(DecoderLayerPart.FEEDFORWARD_OUTPUT_NORM)
                return@buildList
            }
            add(DecoderLayerPart.Q_PROJ)
            add(DecoderLayerPart.K_PROJ)
            add(DecoderLayerPart.V_PROJ)
            if (qkNorm && qkNormGain) {
                add(DecoderLayerPart.Q_NORM)
                add(DecoderLayerPart.K_NORM)
            }
            if (attentionOutputGate) add(DecoderLayerPart.ATTN_GATE_PROJ)
            if (valueResidual) add(DecoderLayerPart.VALUE_RES_LAMBDA)
            add(DecoderLayerPart.O_PROJ)
            if (postAttentionOutputNorm) add(DecoderLayerPart.ATTENTION_OUTPUT_NORM)
            add(DecoderLayerPart.POST_ATTENTION_LAYERNORM)
            addAll(mlpParts)
            if (postFeedforwardNorm) add(DecoderLayerPart.FEEDFORWARD_OUTPUT_NORM)
        }

    /**
     * A gated-residual layer's tensors: the n-gram memory's, the token mixer's
     * mixing, the token mixer (attention with the indexer's after o_proj), the
     * MLP's mixing, the MLP.
     */
    private val gatedResidualParts: List<DecoderLayerPart>
        get() = buildList {
            if (ple) {
                addAll(
                    listOf(
                        DecoderLayerPart.PLE_TABLE, DecoderLayerPart.PLE_KEY_PROJ, DecoderLayerPart.PLE_VALUE_PROJ,
                        DecoderLayerPart.PLE_NORM_KEY, DecoderLayerPart.PLE_NORM_QUERY, DecoderLayerPart.PLE_NORM_CONV,
                        DecoderLayerPart.PLE_CONV1D,
                    ),
                )
            }
            addAll(
                listOf(DecoderLayerPart.ATTN_HC_NORM, DecoderLayerPart.ATTN_HC_DOWN, DecoderLayerPart.ATTN_HC_UP, DecoderLayerPart.ATTN_HC_INJECT),
            )
            if (mixer == TokenMixer.GATED_DELTA_NET) {
                addAll(
                    listOf(
                        DecoderLayerPart.IN_PROJ_QKV, DecoderLayerPart.IN_PROJ_Z, DecoderLayerPart.IN_PROJ_B,
                        DecoderLayerPart.IN_PROJ_A, DecoderLayerPart.CONV1D, DecoderLayerPart.DT_BIAS,
                        DecoderLayerPart.A_LOG, DecoderLayerPart.LINEAR_NORM, DecoderLayerPart.OUT_PROJ,
                    ),
                )
            } else {
                addAll(listOf(DecoderLayerPart.Q_PROJ, DecoderLayerPart.K_PROJ, DecoderLayerPart.V_PROJ))
                if (qkNorm && qkNormGain) addAll(listOf(DecoderLayerPart.Q_NORM, DecoderLayerPart.K_NORM))
                if (attentionOutputGate) add(DecoderLayerPart.ATTN_GATE_PROJ)
                add(DecoderLayerPart.O_PROJ)
                if (indexer) {
                    addAll(listOf(DecoderLayerPart.INDEXER_QK_PROJ, DecoderLayerPart.INDEXER_Q_NORM, DecoderLayerPart.INDEXER_K_NORM))
                }
            }
            addAll(
                listOf(DecoderLayerPart.MLP_HC_NORM, DecoderLayerPart.MLP_HC_DOWN, DecoderLayerPart.MLP_HC_UP, DecoderLayerPart.MLP_HC_INJECT),
            )
            addAll(mlpParts)
        }

    private val mlpParts: List<DecoderLayerPart>
        get() = when (mlp) {
            MlpKind.DENSE -> listOf(DecoderLayerPart.GATE_PROJ, DecoderLayerPart.UP_PROJ, DecoderLayerPart.DOWN_PROJ)
            MlpKind.MOE -> listOfNotNull(
                DecoderLayerPart.ROUTER, DecoderLayerPart.ROUTER_BIAS.takeIf { routerBias },
                DecoderLayerPart.SHARED_GATE_PROJ, DecoderLayerPart.SHARED_UP_PROJ,
                DecoderLayerPart.SHARED_EXPERT_GATE.takeIf { sharedExpertGate }, DecoderLayerPart.SHARED_DOWN_PROJ,
                DecoderLayerPart.EXPERTS_GATE_UP, DecoderLayerPart.EXPERTS_DOWN,
            )
            MlpKind.NONE -> emptyList()
        }

    /**
     * NemoChonk's heterogeneous wide-residual layer parts: a token-mixer sublayer
     * (GDP or DSA, with its reader/writer/retention) and/or an MLP sublayer (latent
     * squared-ReLU MoE or dense squared-ReLU FFN, with its own). Mixer-only layers
     * ([MlpKind.NONE]) skip the MLP; mlp-only layers ([TokenMixer.NONE]) skip the mixer.
     */
    private val nemoChonkParts: List<DecoderLayerPart>
        get() = buildList {
            if (mixer != TokenMixer.NONE) {
                addAll(
                    listOf(
                        DecoderLayerPart.WIDE_RES_ATTN_READ, DecoderLayerPart.WIDE_RES_ATTN_WRITE,
                        DecoderLayerPart.WIDE_RES_ATTN_RETENTION, DecoderLayerPart.INPUT_LAYERNORM,
                    ),
                )
                when (mixer) {
                    TokenMixer.GATED_DELTA_NET -> addAll(
                        listOf(
                            DecoderLayerPart.GDP_Q_PROJ, DecoderLayerPart.GDP_K_PROJ, DecoderLayerPart.GDP_V_PROJ,
                            DecoderLayerPart.GDP_Q_CONV1D, DecoderLayerPart.GDP_K_CONV1D, DecoderLayerPart.GDP_V_CONV1D,
                            DecoderLayerPart.GDP_W_BETA, DecoderLayerPart.GDP_W_DECAY, DecoderLayerPart.GDP_WO_GATE,
                            DecoderLayerPart.GDP_O_NORM, DecoderLayerPart.GDP_A_LOG, DecoderLayerPart.GDP_DT_BIAS,
                            DecoderLayerPart.GDP_OUT_PROJ,
                        ),
                    )
                    TokenMixer.DSA -> addAll(
                        listOf(
                            DecoderLayerPart.DSA_Q_INPUT_NORM, DecoderLayerPart.DSA_Q_INPUT_NORM_BIAS,
                            DecoderLayerPart.DSA_WQ_B, DecoderLayerPart.DSA_WK,
                            DecoderLayerPart.DSA_WEIGHTS_PROJ, DecoderLayerPart.DSA_K_NORM, DecoderLayerPart.DSA_K_NORM_BIAS,
                            DecoderLayerPart.DSA_Q_PROJ, DecoderLayerPart.DSA_K_PROJ, DecoderLayerPart.DSA_V_PROJ,
                            DecoderLayerPart.DSA_O_PROJ,
                        ),
                    )
                    else -> {}
                }
            }
            if (mlp != MlpKind.NONE) {
                addAll(
                    listOf(
                        DecoderLayerPart.WIDE_RES_FFN_READ, DecoderLayerPart.WIDE_RES_FFN_WRITE,
                        DecoderLayerPart.WIDE_RES_FFN_RETENTION, DecoderLayerPart.POST_ATTENTION_LAYERNORM,
                    ),
                )
                when (mlp) {
                    MlpKind.MOE -> addAll(
                        listOf(
                            DecoderLayerPart.ROUTER, DecoderLayerPart.ROUTER_BIAS,
                            DecoderLayerPart.ROUTED_EXPERT_DOWN_PROJ, DecoderLayerPart.ROUTED_EXPERT_UP_PROJ,
                            DecoderLayerPart.ROUTED_EXPERT_NORM,
                            DecoderLayerPart.EXPERTS_GATE_UP, DecoderLayerPart.EXPERTS_DOWN,
                            DecoderLayerPart.SHARED_UP_PROJ, DecoderLayerPart.SHARED_DOWN_PROJ,
                            DecoderLayerPart.SHORTCUT_MOE_PRE_NORM, DecoderLayerPart.SHORTCUT_MOE_READ,
                        ),
                    )
                    // Squared-ReLU dense FFN: up + down, no gate.
                    MlpKind.DENSE -> addAll(listOf(DecoderLayerPart.UP_PROJ, DecoderLayerPart.DOWN_PROJ))
                    else -> {}
                }
            }
        }

    /**
     * The settings of this layer the decode graph does not implement, by
     * name. Empty: every setting above is implemented. Kept so a setting added
     * here before its graph code is refused rather than dropped.
     */
    fun unsupported(): List<String> = emptyList()
}

/**
 * A family of HuggingFace decoder-only checkpoints: which `architectures`
 * name it, which `config.json` keys it may carry, how each layer is built,
 * and how its tensors are spelled.
 *
 * Adding a family means adding an object here: its architectures, the keys
 * its parser reads beyond the shared ones ([extraKeys]), [layers], which
 * turns its config into one [DecoderLayerSpec] per layer, and [refine] for
 * the model-wide numerics beyond Llama's (norm conventions, scale factors,
 * soft-capping). A multimodal checkpoint whose decoder config sits under a
 * key of its own names that key in [textConfigKey].
 */
sealed class HfModelFamily(
    /** Short name used in messages and in serving model hashes. */
    val id: String,
    /** `architectures[0]` values this family covers. */
    val architectures: Set<String>,
    /** `model_type` values this family covers. */
    val modelTypes: Set<String>,
) {
    /** Keys this family reads in addition to [SHARED_KEYS]. */
    open val extraKeys: Set<String> = emptySet()

    /**
     * The key of the decoder's own config inside `config.json`, for a
     * multimodal checkpoint (`"text_config"`), or null when the file is the
     * decoder config itself.
     */
    open val textConfigKey: String? = null

    /** Keys the OUTER config may carry when [textConfigKey] is set; any other is refused. */
    open val outerKeys: Set<String> = emptySet()

    /** The prefix of the decoder's tensors in the checkpoint: `model.` or `model.language_model.`. */
    open val modelPrefix: String = "model."

    /**
     * The checkpoint spelling of a global (non-layer) role, or null for the HF default
     * ([HfDecoderNames.hfName]). NemoChonk's Megatron globals (tok_embeddings / output).
     */
    open fun globalName(role: DecoderWeightRole): String? = null

    /**
     * The dtype the decode graph stages this family's weights in. F32 for
     * the families small enough to widen; BF16 where the f32 copy would not
     * fit the device.
     */
    open val defaultWeightDType: DType = F32

    /**
     * The config after the family's model-wide settings are read from
     * [root] (the decoder config) and [outer] (the file, which is [root] for
     * a flat config). The default reads nothing.
     */
    open fun refine(root: JsonObject, outer: JsonObject, config: HfDecoderConfig): HfDecoderConfig = config

    /** The layer every layer is when the config states no per-layer differences. */
    abstract val defaultLayer: DecoderLayerSpec

    /** One spec per layer, from the config's own keys. */
    open fun layers(root: JsonObject, numLayers: Int): List<DecoderLayerSpec> =
        List(numLayers) { defaultLayer }

    /** The HF leaf spelling of a layer part, under `model.layers.N.`. */
    open fun leaf(part: DecoderLayerPart): String = when (part) {
        DecoderLayerPart.Q_PROJ -> "self_attn.q_proj.weight"
        DecoderLayerPart.K_PROJ -> "self_attn.k_proj.weight"
        DecoderLayerPart.V_PROJ -> "self_attn.v_proj.weight"
        DecoderLayerPart.O_PROJ -> "self_attn.o_proj.weight"
        DecoderLayerPart.GATE_PROJ -> "mlp.gate_proj.weight"
        DecoderLayerPart.UP_PROJ -> "mlp.up_proj.weight"
        DecoderLayerPart.DOWN_PROJ -> "mlp.down_proj.weight"
        DecoderLayerPart.INPUT_LAYERNORM -> "input_layernorm.weight"
        DecoderLayerPart.POST_ATTENTION_LAYERNORM -> "post_attention_layernorm.weight"
        DecoderLayerPart.Q_NORM -> "self_attn.q_norm.weight"
        DecoderLayerPart.K_NORM -> "self_attn.k_norm.weight"
        DecoderLayerPart.ATTN_GATE_PROJ -> "self_attn.gate_proj.weight"
        DecoderLayerPart.ATTENTION_OUTPUT_NORM -> "post_attention_output_norm.weight"
        DecoderLayerPart.FEEDFORWARD_OUTPUT_NORM -> "post_feedforward_layernorm.weight"
        DecoderLayerPart.IN_PROJ_QKV -> "linear_attn.in_proj_qkv.weight"
        DecoderLayerPart.IN_PROJ_Z -> "linear_attn.in_proj_z.weight"
        DecoderLayerPart.IN_PROJ_B -> "linear_attn.in_proj_b.weight"
        DecoderLayerPart.IN_PROJ_A -> "linear_attn.in_proj_a.weight"
        DecoderLayerPart.CONV1D -> "linear_attn.conv1d.weight"
        DecoderLayerPart.DT_BIAS -> "linear_attn.dt_bias"
        DecoderLayerPart.A_LOG -> "linear_attn.A_log"
        DecoderLayerPart.LINEAR_NORM -> "linear_attn.norm.weight"
        DecoderLayerPart.OUT_PROJ -> "linear_attn.out_proj.weight"
        DecoderLayerPart.ROUTER -> "mlp.gate.weight"
        DecoderLayerPart.EXPERTS_GATE_UP -> "mlp.experts.gate_up_proj"
        DecoderLayerPart.EXPERTS_DOWN -> "mlp.experts.down_proj"
        DecoderLayerPart.SHARED_GATE_PROJ -> "mlp.shared_expert.gate_proj.weight"
        DecoderLayerPart.SHARED_UP_PROJ -> "mlp.shared_expert.up_proj.weight"
        DecoderLayerPart.SHARED_DOWN_PROJ -> "mlp.shared_expert.down_proj.weight"
        DecoderLayerPart.SHARED_EXPERT_GATE -> "mlp.shared_expert_gate.weight"
        DecoderLayerPart.ROUTER_BIAS -> "mlp.gate.e_score_correction_bias"
        DecoderLayerPart.Q_A_PROJ -> "self_attn.q_a_proj.weight"
        DecoderLayerPart.Q_A_NORM -> "self_attn.q_a_layernorm.weight"
        DecoderLayerPart.Q_B_PROJ -> "self_attn.q_b_proj.weight"
        DecoderLayerPart.KV_A_PROJ -> "self_attn.kv_a_proj_with_mqa.weight"
        DecoderLayerPart.KV_A_NORM -> "self_attn.kv_a_layernorm.weight"
        DecoderLayerPart.KV_B_PROJ -> "self_attn.kv_b_proj.weight"
        DecoderLayerPart.ATTN_HC_FN -> "attn_hc.hc_fn"
        DecoderLayerPart.ATTN_HC_BASE -> "attn_hc.hc_base"
        DecoderLayerPart.ATTN_HC_SCALE -> "attn_hc.hc_scale"
        DecoderLayerPart.FFN_HC_FN -> "ffn_hc.hc_fn"
        DecoderLayerPart.FFN_HC_BASE -> "ffn_hc.hc_base"
        DecoderLayerPart.FFN_HC_SCALE -> "ffn_hc.hc_scale"
        DecoderLayerPart.ATTN_HC_NORM -> "attn_hyper_connection.hc_norm.weight"
        DecoderLayerPart.ATTN_HC_DOWN -> "attn_hyper_connection.input_mix_weight_down.weight"
        DecoderLayerPart.ATTN_HC_UP -> "attn_hyper_connection.input_mix_weight_up.weight"
        DecoderLayerPart.ATTN_HC_INJECT -> "attn_hyper_connection.block_inject_weight.weight"
        DecoderLayerPart.MLP_HC_NORM -> "mlp_hyper_connection.hc_norm.weight"
        DecoderLayerPart.MLP_HC_DOWN -> "mlp_hyper_connection.input_mix_weight_down.weight"
        DecoderLayerPart.MLP_HC_UP -> "mlp_hyper_connection.input_mix_weight_up.weight"
        DecoderLayerPart.MLP_HC_INJECT -> "mlp_hyper_connection.block_inject_weight.weight"
        DecoderLayerPart.PLE_TABLE -> "ple.ple_embedding.ngram_embedding.weight"
        DecoderLayerPart.PLE_KEY_PROJ -> "ple.key_proj.weight"
        DecoderLayerPart.PLE_VALUE_PROJ -> "ple.value_proj.weight"
        DecoderLayerPart.PLE_NORM_KEY -> "ple.norm_key.weight"
        DecoderLayerPart.PLE_NORM_QUERY -> "ple.norm_query.weight"
        DecoderLayerPart.PLE_NORM_CONV -> "ple.norm_conv.weight"
        DecoderLayerPart.PLE_CONV1D -> "ple.conv1d.weight"
        DecoderLayerPart.INDEXER_QK_PROJ -> "self_attn.indexer.index_qk_proj.weight"
        DecoderLayerPart.INDEXER_Q_NORM -> "self_attn.indexer.q_layernorm.weight"
        DecoderLayerPart.INDEXER_K_NORM -> "self_attn.indexer.k_layernorm.weight"
        DecoderLayerPart.VALUE_RES_LAMBDA -> "self_attn.value_res_lambda"
        DecoderLayerPart.ATTN_CONV_BASE -> "attention_conv.base_kernel"
        DecoderLayerPart.ATTN_CONV_PROJ -> "attention_conv.kernel_projection.weight"
        DecoderLayerPart.MLP_CONV_BASE -> "mlp_conv.base_kernel"
        DecoderLayerPart.MLP_CONV_PROJ -> "mlp_conv.kernel_projection.weight"
        // NemoChonk's parts have Megatron spellings in its own leaf override, not HF ones.
        else -> throw IllegalArgumentException("leaf: $part has no HF spelling in the $id family")
    }

    /** Every key this family's config may carry: read, or known not to change the forward pass. */
    val knownKeys: Set<String> get() = SHARED_KEYS + INERT_KEYS + extraKeys

    final override fun toString(): String = id

    /** `LlamaForCausalLM`: every layer is full attention with RoPE and no q/k norm. */
    data object Llama : HfModelFamily("llama", setOf("LlamaForCausalLM"), setOf("llama")) {
        override val defaultLayer: DecoderLayerSpec = DecoderLayerSpec()
    }

    /**
     * `GraniteForCausalLM` (IBM's Granite 3 and 4 dense models, and webAI's TwIL-8B): Llama's
     * layer with four scalars, as transformers' `modeling_granite.py` applies them. The
     * embeddings are multiplied by `embedding_multiplier`, the attention softmax's scale is
     * `attention_multiplier` instead of `1 / sqrt(head_dim)`, each layer's attention and MLP
     * outputs are multiplied by `residual_multiplier` before their residual adds, and the logits
     * are divided by `logits_scaling`. Weights stay bf16 on the device.
     */
    data object Granite : HfModelFamily("granite", setOf("GraniteForCausalLM"), setOf("granite")) {
        override val extraKeys: Set<String> =
            setOf("embedding_multiplier", "attention_multiplier", "residual_multiplier", "logits_scaling")
        override val defaultWeightDType: DType = BF16
        override val defaultLayer: DecoderLayerSpec = DecoderLayerSpec()

        override fun refine(root: JsonObject, outer: JsonObject, config: HfDecoderConfig): HfDecoderConfig {
            fun factor(key: String): Double {
                val v = (root[key] as? JsonNumber)?.value ?: 1.0
                if (!(v > 0.0) || v.isInfinite()) throw JsonException("HfDecoderConfig: $key = $v is not a positive number")
                return v
            }
            val embedding = factor("embedding_multiplier")
            val logits = factor("logits_scaling")
            // transformers' GraniteConfig defaults attention_multiplier to 1.0, not 1 / sqrt(head_dim).
            return config.copy(
                embedScale = embedding.takeIf { it != 1.0 },
                attentionScale = factor("attention_multiplier"),
                residualMultiplier = factor("residual_multiplier"),
                logitMultiplier = 1.0 / logits,
            )
        }
    }

    /**
     * `Qwen3ForCausalLM`: Llama's layer plus a per-head RMSNorm on q and k
     * before RoPE. Sliding-window layers are read from `use_sliding_window`,
     * `sliding_window`, `max_window_layers` and `layer_types` the way
     * transformers' `Qwen3Config` reads them, and refused by the graph.
     */
    data object Qwen3 : HfModelFamily("qwen3", setOf("Qwen3ForCausalLM"), setOf("qwen3")) {
        override val extraKeys: Set<String> =
            setOf("use_sliding_window", "sliding_window", "max_window_layers", "layer_types")
        override val defaultLayer: DecoderLayerSpec = DecoderLayerSpec(qkNorm = true)

        override fun layers(root: JsonObject, numLayers: Int): List<DecoderLayerSpec> {
            val useSliding = (root["use_sliding_window"] as? JsonBool)?.value ?: false
            val window = if (useSliding) root.optIntKey("sliding_window") else null
            val maxWindowLayers = root.optIntKey("max_window_layers") ?: numLayers
            val types = layerTypes(root, numLayers) ?: List(numLayers) { l ->
                if (window != null && l >= maxWindowLayers) SLIDING_ATTENTION else FULL_ATTENTION
            }
            return types.mapIndexed { l, t ->
                when (t) {
                    FULL_ATTENTION -> defaultLayer
                    SLIDING_ATTENTION -> defaultLayer.copy(
                        attention = AttentionKind.SLIDING,
                        slidingWindow = window ?: throw JsonException(
                            "HfDecoderConfig: layer_types[$l] is '$SLIDING_ATTENTION' but the " +
                                "config states no sliding_window (or use_sliding_window is false)",
                        ),
                    )
                    else -> throw JsonException(
                        "HfDecoderConfig: layer_types[$l] = '$t' is not one of " +
                            "'$FULL_ATTENTION' or '$SLIDING_ATTENTION'",
                    )
                }
            }
        }
    }

    /**
     * `MuseGlimmerForConditionalGeneration`, text only: the decoder under
     * `text_config`, tensors under `model.language_model.`, and the vision
     * encoder's tensors left unread. Every layer has
     *
     * - (1 + w) RMSNorms: before attention, on the attention output (eps
     *   `post_norm_eps`), before the MLP, and on the MLP output (eps
     *   `post_norm_eps`);
     * - gainless per-head RMSNorms on q and k, q then scaled by
     *   `qk_scale_factor`;
     * - RoPE on the layers whose `layer_rope_theta` is non-zero (with the
     *   global theta, as transformers applies it), none on the others;
     * - sliding-window or full attention from `layer_types`;
     * - the attention output multiplied by `sigmoid(gate_proj(x))`.
     *
     * The embeddings go through a gainless RMSNorm, the final norm is a
     * plain `w` RMSNorm, and the logits are `cap * tanh(z * output_multiplier / cap)`
     * with `cap = final_logit_softcapping`. Weights stay bf16 on the device.
     * The image and video placeholder tokens are refused by name
     * ([HfDecoderConfig.refusedTokenIds]).
     */
    data object MuseGlimmer : HfModelFamily(
        "muse_glimmer", setOf("MuseGlimmerForConditionalGeneration"), setOf("muse_glimmer"),
    ) {
        override val extraKeys: Set<String> = setOf(
            "sliding_window", "layer_types", "layer_rope_theta", "hidden_activation",
            "final_logit_softcapping", "qk_scale_factor", "output_multiplier", "post_norm_eps",
        )
        override val textConfigKey: String = "text_config"
        override val outerKeys: Set<String> = setOf(
            "architectures", "model_type", "dtype", "torch_dtype", "transformers_version",
            "text_config", "vision_config", "image_token_id", "video_token_id",
            "out_hidden_size", "projector_hidden_act", "projector_hidden_size",
        )
        override val modelPrefix: String = "model.language_model."
        override val defaultWeightDType: DType = BF16
        override val defaultLayer: DecoderLayerSpec = DecoderLayerSpec(
            qkNorm = true, qkNormGain = false, attentionOutputGate = true,
            postAttentionOutputNorm = true, postFeedforwardNorm = true,
        )

        override fun leaf(part: DecoderLayerPart): String = when (part) {
            // The norm in front of the MLP; Llama's name for it is Muse's
            // name for the attention output norm.
            DecoderLayerPart.POST_ATTENTION_LAYERNORM -> "pre_feedforward_layernorm.weight"
            DecoderLayerPart.ATTENTION_OUTPUT_NORM -> "post_attention_layernorm.weight"
            else -> super.leaf(part)
        }

        override fun layers(root: JsonObject, numLayers: Int): List<DecoderLayerSpec> {
            // transformers' defaults: every 4th layer counted back from the
            // last is full attention without RoPE, the others sliding with RoPE.
            fun lastOfFour(l: Int) = (numLayers - 1 - l) % 4 == 0
            val types = layerTypes(root, numLayers)
                ?: List(numLayers) { if (lastOfFour(it)) FULL_ATTENTION else SLIDING_ATTENTION }
            val thetas = layerRopeThetas(root, numLayers)
            val window = root.optIntKey("sliding_window") ?: 2048
            return types.mapIndexed { l, t ->
                val rope = thetas?.let { it[l] != 0.0 } ?: !lastOfFour(l)
                when (t) {
                    FULL_ATTENTION -> defaultLayer.copy(rope = rope)
                    SLIDING_ATTENTION -> defaultLayer.copy(
                        attention = AttentionKind.SLIDING, slidingWindow = window, rope = rope,
                    )
                    else -> throw JsonException(
                        "HfDecoderConfig: layer_types[$l] = '$t' is not one of " +
                            "'$FULL_ATTENTION' or '$SLIDING_ATTENTION'",
                    )
                }
            }
        }

        override fun refine(root: JsonObject, outer: JsonObject, config: HfDecoderConfig): HfDecoderConfig {
            // transformers builds one rotary table from the global theta and
            // uses layer_rope_theta only as on/off. A layer theta that is
            // neither 0 nor the global one would mean something else to
            // whoever wrote it, so it is refused rather than guessed at.
            layerRopeThetas(root, config.numLayers)?.forEachIndexed { l, th ->
                if (th != 0.0 && th != config.ropeTheta) {
                    throw JsonException(
                        "HfDecoderConfig: layer_rope_theta[$l] = $th is neither 0 (no RoPE) nor " +
                            "the global rope_theta ${config.ropeTheta}; transformers would apply " +
                            "the global theta to it. Refused by name",
                    )
                }
            }
            val softcap = (root["final_logit_softcapping"] as? JsonNumber)?.value ?: 20.0
            return config.copy(
                finalLogitSoftcap = softcap,
                logitMultiplier = (root["output_multiplier"] as? JsonNumber)?.value ?: 0.19611613513818404,
                queryScale = (root["qk_scale_factor"] as? JsonNumber)?.value ?: 3.87,
                postNormEps = (root["post_norm_eps"] as? JsonNumber)?.value ?: 1e-8,
                embeddingNorm = true,
                layerNormGainPlusOne = true,
                refusedTokenIds = buildMap {
                    outer.optIntKey("image_token_id")?.let { put(it, "image_token_id") }
                    outer.optIntKey("video_token_id")?.let { put(it, "video_token_id") }
                },
            )
        }
    }

    /**
     * `RicursiveForCausalLM` (`ricursive`: Ripple-65B Preview, its own modeling code).
     * `layer_types` alternates sliding layers with RoPE and full layers without it
     * (NoPE), and every layer has
     *
     * - four RMSNorms (input, attention output, before the MLP, MLP output), gains `w`;
     * - per-head q/k RMSNorms with gains, before RoPE;
     * - the attention output multiplied by `sigmoid(g_proj(x))`;
     * - `v_proj` over a blend of `x` and the scaled embeddings (`use_valres`);
     * - gate and up clamped before the SwiGLU (`ffn_clamp_threshold`).
     *
     * The embedding rows are multiplied by `embed_scale`; the head is `lm_head`, unscaled.
     */
    data object Ricursive : HfModelFamily("ricursive", setOf("RicursiveForCausalLM"), setOf("ricursive")) {
        override val extraKeys: Set<String> = setOf(
            "sliding_window", "layer_types", "embed_scale", "ffn_clamp_threshold", "use_gated_attention",
            "gate_full_precision", "use_valres", "quantization_config",
            // Spellings of layer_types, and where the custom code lives: inert.
            "hybrid_layer_pattern", "is_hybrid_swa", "auto_map",
        )
        override val defaultWeightDType: DType = BF16
        override val defaultLayer: DecoderLayerSpec = DecoderLayerSpec(
            qkNorm = true, attentionOutputGate = true, valueResidual = true,
            postAttentionOutputNorm = true, postFeedforwardNorm = true,
        )

        override fun leaf(part: DecoderLayerPart): String = when (part) {
            DecoderLayerPart.POST_ATTENTION_LAYERNORM -> "pre_feedforward_layernorm.weight"
            DecoderLayerPart.ATTENTION_OUTPUT_NORM -> "post_attention_layernorm.weight"
            DecoderLayerPart.ATTN_GATE_PROJ -> "self_attn.g_proj.weight"
            else -> super.leaf(part)
        }

        override fun layers(root: JsonObject, numLayers: Int): List<DecoderLayerSpec> {
            val gated = (root["use_gated_attention"] as? JsonBool)?.value ?: true
            val valres = (root["use_valres"] as? JsonBool)?.value ?: false
            val base = defaultLayer.copy(attentionOutputGate = gated, valueResidual = valres)
            // The modeling code's default: every fifth layer is full attention.
            val types = layerTypes(root, numLayers)
                ?: List(numLayers) { if (it % 5 == 4) FULL_ATTENTION else SLIDING_ATTENTION }
            val window = root.optIntKey("sliding_window") ?: 1024
            return types.mapIndexed { l, t ->
                when (t) {
                    FULL_ATTENTION -> base.copy(rope = false)
                    SLIDING_ATTENTION -> base.copy(attention = AttentionKind.SLIDING, slidingWindow = window)
                    else -> throw JsonException(
                        "HfDecoderConfig: layer_types[$l] = '$t' is not one of '$FULL_ATTENTION' or '$SLIDING_ATTENTION'",
                    )
                }
            }
        }

        override fun refine(root: JsonObject, outer: JsonObject, config: HfDecoderConfig): HfDecoderConfig {
            checkReadableQuantization(outer)
            // The graph computes the gate in f32 either way.
            if ((root["gate_full_precision"] as? JsonBool)?.value == false) {
                throw JsonException("HfDecoderConfig: gate_full_precision = false; the attention gate is read as computed in f32. Refused by name")
            }
            return config.copy(
                embedScale = (root["embed_scale"] as? JsonNumber)?.value,
                ffnClampThreshold = (root["ffn_clamp_threshold"] as? JsonNumber)?.value,
            )
        }
    }

    /**
     * `Qwen3_5ForConditionalGeneration` (`qwen3_5`: Qwen3.5 and Qwen3.6/3.8
     * dense), text only: the decoder under `text_config`, tensors under
     * `model.language_model.`, and the vision encoder and the multi-token
     * prediction head (`mtp.*`) left unread. `layer_types` mixes
     *
     * - `linear_attention`: a Gated DeltaNet ([TokenMixer.GATED_DELTA_NET]);
     * - `full_attention`: attention whose `q_proj` carries the output gate
     *   ([DecoderLayerSpec.queryGate]), with per-head q/k RMSNorms and RoPE on
     *   the first `head_dim * partial_rotary_factor` channels.
     *
     * Every RMSNorm multiplies by `1 + w`, the final one and the q/k ones
     * included; the Gated DeltaNet's gated norm multiplies by `w`. The rotary
     * embedding is mRoPE, whose three position grids are equal for text, so
     * it is plain RoPE here; the image and video placeholder tokens are
     * refused by name. Weights stay bf16 on the device.
     */
    data object Qwen3_5 : HfModelFamily(
        "qwen3_5", setOf("Qwen3_5ForConditionalGeneration"), setOf("qwen3_5"),
    ) {
        override val extraKeys: Set<String> = setOf(
            "layer_types", "full_attention_interval", "attn_output_gate", "linear_conv_kernel_dim",
            "linear_key_head_dim", "linear_num_key_heads", "linear_num_value_heads", "linear_value_head_dim",
            "mamba_ssm_dtype", "mlp_only_layers", "mtp_num_hidden_layers", "mtp_use_dedicated_embeddings",
            "output_gate_type", "partial_rotary_factor",
        )
        override val textConfigKey: String = "text_config"
        override val outerKeys: Set<String> = setOf(
            "architectures", "model_type", "dtype", "torch_dtype", "transformers_version", "text_config",
            "vision_config", "image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id",
            "tie_word_embeddings", "language_model_only", "quantization_config",
            // Repeated from text_config by some fine-tunes (Ornith 1.5); hidden_size must agree.
            "bos_token_id", "eos_token_id", "pad_token_id", "hidden_size",
            // Inert outside text_config too (sabi-noema-1.5 repeats it at the top level).
            "use_cache",
        )
        override val modelPrefix: String = "model.language_model."
        override val defaultWeightDType: DType = BF16
        override val defaultLayer: DecoderLayerSpec = DecoderLayerSpec(qkNorm = true, queryGate = true)

        override fun layers(root: JsonObject, numLayers: Int): List<DecoderLayerSpec> =
            qwen35Layers(root, numLayers, MlpKind.DENSE)

        override fun refine(root: JsonObject, outer: JsonObject, config: HfDecoderConfig): HfDecoderConfig =
            qwen35Refine(root, outer, config)
    }

    /**
     * `Qwen3_5MoeForConditionalGeneration` (`qwen3_5_moe`: Qwen3.5-MoE,
     * Qwen3.6-35B-A3B): [Qwen3_5]'s layers with a mixture of experts for
     * every MLP. Each token goes to its `num_experts_per_tok` experts by
     * router probability, weighted by the renormalized probabilities
     * ([io.tlaloc.ir.OpKind.MOE_EXPERTS]), plus a shared expert scaled by
     * `sigmoid(x · shared_expert_gate)`.
     */
    data object Qwen3_5Moe : HfModelFamily(
        "qwen3_5_moe", setOf("Qwen3_5MoeForConditionalGeneration"), setOf("qwen3_5_moe"),
    ) {
        override val extraKeys: Set<String> = Qwen3_5.extraKeys + setOf(
            "num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size",
            "router_aux_loss_coef", "output_router_logits",
        )
        override val textConfigKey: String = "text_config"
        override val outerKeys: Set<String> get() = Qwen3_5.outerKeys
        override val modelPrefix: String = "model.language_model."
        override val defaultWeightDType: DType = BF16
        override val defaultLayer: DecoderLayerSpec = DecoderLayerSpec(qkNorm = true, queryGate = true, mlp = MlpKind.MOE)

        override fun intermediateSize(root: JsonObject): Int? = root.optIntKey("shared_expert_intermediate_size")

        override fun layers(root: JsonObject, numLayers: Int): List<DecoderLayerSpec> =
            qwen35Layers(root, numLayers, MlpKind.MOE)

        override fun refine(root: JsonObject, outer: JsonObject, config: HfDecoderConfig): HfDecoderConfig {
            fun req(key: String) = root.optIntKey(key) ?: throw JsonException("HfDecoderConfig: the $id family needs '$key'")
            return qwen35Refine(root, outer, config).copy(
                moe = MoeConfig(
                    numExperts = req("num_experts"),
                    topK = req("num_experts_per_tok"),
                    expertIntermediate = req("moe_intermediate_size"),
                    sharedIntermediate = req("shared_expert_intermediate_size"),
                ),
            )
        }
    }

    /**
     * `Xing4_0ForCausalLM` (Xing 4.0, its own modeling code): DeepSeek-V3's
     * multi-head latent attention with YaRN RoPE on interleaved pairs, four
     * residual streams joined by hyper-connections, and DeepSeek's MoE (a
     * sigmoid router with a selection bias, a shared expert) after
     * `first_k_dense_replace` dense layers. The KV pool holds the latent and
     * the rope key ([MlaConfig.poolDim]) as one KV head. Its MTP layer is not read.
     */
    data object Xing4_0 : HfModelFamily("xing4_0", setOf("Xing4_0ForCausalLM"), setOf("xing4_0")) {
        override val extraKeys: Set<String> = setOf(
            "kv_lora_rank", "q_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim",
            "moe_intermediate_size", "n_routed_experts", "n_shared_experts", "num_experts_per_tok",
            "routed_scaling_factor", "scoring_func", "topk_method", "n_group", "topk_group", "norm_topk_prob",
            "first_k_dense_replace", "moe_layer_freq", "num_nextn_predict_layers", "hc_mult", "hc_sinkhorn_iters",
            "hc_eps", "mhc_h_res_clamp_min", "mhc_h_res_clamp_max", "rope_interleave",
            // Expert parallelism and the modeling code's location: inert for one device.
            "ep_size", "auto_map",
        )
        override val defaultWeightDType: DType = BF16
        override val defaultLayer: DecoderLayerSpec = DecoderLayerSpec(
            mixer = TokenMixer.MLA, mlp = MlpKind.MOE, sharedExpertGate = false, routerBias = true, hyperConnections = true,
        )

        override fun leaf(part: DecoderLayerPart): String = when (part) {
            DecoderLayerPart.SHARED_GATE_PROJ -> "mlp.shared_experts.gate_proj.weight"
            DecoderLayerPart.SHARED_UP_PROJ -> "mlp.shared_experts.up_proj.weight"
            DecoderLayerPart.SHARED_DOWN_PROJ -> "mlp.shared_experts.down_proj.weight"
            else -> super.leaf(part)
        }

        override fun layers(root: JsonObject, numLayers: Int): List<DecoderLayerSpec> {
            val dense = root.optIntKey("first_k_dense_replace") ?: 0
            return List(numLayers) { if (it < dense) defaultLayer.copy(mlp = MlpKind.DENSE) else defaultLayer }
        }

        override fun refine(root: JsonObject, outer: JsonObject, config: HfDecoderConfig): HfDecoderConfig {
            fun req(key: String) = root.optIntKey(key) ?: throw JsonException("HfDecoderConfig: the $id family needs '$key'")
            fun str(key: String) = (root[key] as? JsonString)?.value
            fun refuse(what: String): Nothing = throw JsonException("HfDecoderConfig: $what. Refused by name")
            if (str("scoring_func") != "sigmoid") refuse("scoring_func '${str("scoring_func")}'; the $id router is a sigmoid")
            if (str("topk_method") != null && str("topk_method") != "noaux_tc") refuse("topk_method '${str("topk_method")}'")
            if ((root.optIntKey("n_group") ?: 1) != 1 || (root.optIntKey("topk_group") ?: 1) != 1) {
                refuse("n_group/topk_group other than 1 (group-limited routing)")
            }
            if ((root["norm_topk_prob"] as? JsonBool)?.value == false) refuse("norm_topk_prob = false")
            if ((root.optIntKey("moe_layer_freq") ?: 1) != 1) refuse("moe_layer_freq other than 1")
            if ((root["rope_interleave"] as? JsonBool)?.value == false) refuse("rope_interleave = false")
            val nope = req("qk_nope_head_dim")
            val ropeDim = req("qk_rope_head_dim")
            val rope = (root["rope_scaling"] as? JsonObject) ?: (root["rope_parameters"] as? JsonObject)
            val (invFreq, mscale) = mlaRope(root, rope, ropeDim, config.ropeTheta, config.maxPositionEmbeddings)
            val mla = MlaConfig(
                qLoraRank = req("q_lora_rank"),
                kvLoraRank = req("kv_lora_rank"),
                nopeDim = nope,
                ropeDim = ropeDim,
                valueDim = req("v_head_dim"),
                invFreq = invFreq,
                scale = Math.pow((nope + ropeDim).toDouble(), -0.5) * mscale * mscale,
            )
            return config.copy(
                numKvHeads = 1,
                headDim = mla.poolDim,
                ropeScalingType = null,
                mla = mla,
                hyper = HyperConnectionConfig(
                    streams = req("hc_mult"),
                    sinkhornIters = req("hc_sinkhorn_iters"),
                    eps = (root["hc_eps"] as? JsonNumber)?.value ?: 1e-6,
                    clampMin = (root["mhc_h_res_clamp_min"] as? JsonNumber)?.value ?: -30.0,
                    clampMax = (root["mhc_h_res_clamp_max"] as? JsonNumber)?.value ?: 30.0,
                ),
                moe = MoeConfig(
                    numExperts = req("n_routed_experts"),
                    topK = req("num_experts_per_tok"),
                    expertIntermediate = req("moe_intermediate_size"),
                    sharedIntermediate = req("moe_intermediate_size") * (root.optIntKey("n_shared_experts") ?: 1),
                    routing = MoeRouting.SIGMOID_BIAS,
                    routedScale = (root["routed_scaling_factor"] as? JsonNumber)?.value ?: 1.0,
                ),
            )
        }

        /**
         * The rope frequencies over [dim] dims and the attention scale's
         * mscale: plain RoPE, or YaRN as transformers computes it
         * (`_compute_yarn_parameters`), whose cos/sin factor must be 1.
         */
        fun mlaRope(root: JsonObject, rope: JsonObject?, dim: Int, base: Double, maxPositions: Int): Pair<List<Double>, Double> {
            val kind = (rope?.get("rope_type") as? JsonString)?.value ?: (rope?.get("type") as? JsonString)?.value ?: "default"
            if (kind == "default") return List(dim / 2) { Math.pow(base, -2.0 * it / dim) } to 1.0
            if (kind != "yarn") throw JsonException("HfDecoderConfig: rope type '$kind'; the $id family reads YaRN or none. Refused by name")
            fun num(key: String) = (rope!![key] as? JsonNumber)?.value
            val factor = num("factor") ?: throw JsonException("HfDecoderConfig: YaRN needs a factor")
            val mscale = num("mscale")
            val mscaleAll = num("mscale_all_dim")
            fun getMscale(scale: Double, m: Double = 1.0) = if (scale <= 1) 1.0 else 0.1 * m * Math.log(scale) + 1.0
            val attentionFactor = if (mscale != null && mscale != 0.0 && mscaleAll != null && mscaleAll != 0.0) {
                getMscale(factor, mscale) / getMscale(factor, mscaleAll)
            } else {
                getMscale(factor)
            }
            if (kotlin.math.abs(attentionFactor - 1.0) > 1e-12) {
                throw JsonException("HfDecoderConfig: YaRN scales cos/sin by $attentionFactor; the $id graph takes 1. Refused by name")
            }
            val original = num("original_max_position_embeddings")?.toInt() ?: maxPositions
            val betaFast = num("beta_fast") ?: 32.0
            val betaSlow = num("beta_slow") ?: 1.0
            val truncate = (rope?.get("truncate") as? JsonBool)?.value ?: true
            fun correctionDim(rotations: Double) =
                dim * Math.log(original / (rotations * 2 * Math.PI)) / (2 * Math.log(base))
            var low = correctionDim(betaFast)
            var high = correctionDim(betaSlow)
            if (truncate) {
                low = Math.floor(low)
                high = Math.ceil(high)
            }
            low = maxOf(low, 0.0)
            high = minOf(high, dim - 1.0)
            if (low == high) high += 0.001
            // f32, as transformers computes them.
            val invFreq = List(dim / 2) { i ->
                val pos = Math.pow(base, (2.0 * i) / dim).toFloat()
                val extrapolation = 1f / pos
                val interpolation = 1f / (factor.toFloat() * pos)
                val ramp = ((i - low) / (high - low)).coerceIn(0.0, 1.0).toFloat()
                val extrapolationFactor = 1f - ramp
                (interpolation * (1f - extrapolationFactor) + extrapolation * extrapolationFactor).toDouble()
            }
            return invFreq to (if (mscaleAll != null && mscaleAll != 0.0) getMscale(factor, mscaleAll) else 1.0)
        }
    }

    /**
     * `Qwen4ExpForConditionalGeneration` (`qwen4_exp`: Qwen3.8-Flash-Next) and
     * `Qwen4MoeForConditionalGeneration` (`qwen4_moe`: Qwen4-35B-A3B, the same
     * architecture at other sizes, its config omitting `seed` and
     * `norm_topk_prob` at transformers' defaults of 1234 and true),
     * text only: [Qwen3_5Moe]'s Gated DeltaNet and gated attention layers with
     * a mixture of experts, carried in `hc_count` residual streams
     * ([GatedResidualConfig]) instead of one, so no layer has an input or
     * post-attention norm and the final norm is a last mix of the streams;
     * the n-gram memory (PLE, [PleConfig]) on the layers `ple_layer_ids`
     * names; and query-selective sparse attention ([IndexerConfig]) on every
     * attention layer (`full_attention`, as the checkpoint spells it). The
     * Gated DeltaNet's gated norm multiplies by `sigmoid(z)`
     * (`output_gate_type`). The MTP head (`mtp.*`) is not read.
     */
    data object Qwen4Exp : HfModelFamily(
        "qwen4_exp",
        setOf("Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"),
        setOf("qwen4_exp", "qwen4_moe"),
    ) {
        override val extraKeys: Set<String> = Qwen3_5Moe.extraKeys + setOf(
            "hc_count", "hc_lowrank", "ple_layer_ids", "ple_embed_dim", "ple_conv_kernel_size", "ngram_size",
            "heads_per_ngram", "ngram_vocab_size_base", "make_ngram_vocab_size_divisible_by", "seed",
            "indexer_n_heads", "indexer_kv_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio",
            "norm_topk_prob",
            // How the checkpoint shards the n-gram table, and how many conv states the cache keeps: inert.
            "split_ngram_parts", "number_of_conv_states",
            // The MTP head's own config, read with the head. transformers 5.27 also writes the
            // normalized spellings num_mtp_layers and mtp_layer_types beside the originals.
            "mtp", "num_mtp_layers", "mtp_layer_types",
        )
        override val textConfigKey: String = "text_config"
        override val outerKeys: Set<String> get() = Qwen3_5.outerKeys
        override val modelPrefix: String = "model.language_model."
        override val defaultWeightDType: DType = BF16
        override val defaultLayer: DecoderLayerSpec =
            DecoderLayerSpec(qkNorm = true, queryGate = true, mlp = MlpKind.MOE, gatedResidual = true, indexer = true)

        override fun intermediateSize(root: JsonObject): Int? = root.optIntKey("shared_expert_intermediate_size")

        override fun layers(root: JsonObject, numLayers: Int): List<DecoderLayerSpec> {
            val ple = pleLayerIds(root, numLayers)
            val indexed = root.optIntKey("indexer_n_heads") != null
            val types = layerTypes(root, numLayers) ?: run {
                val every = root.optIntKey("full_attention_interval") ?: 4
                List(numLayers) { if ((it + 1) % every == 0) FULL_ATTENTION else LINEAR_ATTENTION }
            }
            return types.mapIndexed { l, t ->
                when (t) {
                    LINEAR_ATTENTION -> DecoderLayerSpec(mixer = TokenMixer.GATED_DELTA_NET, mlp = MlpKind.MOE, gatedResidual = true, ple = l in ple)
                    FULL_ATTENTION, "indexed_attention", "qwen_sparse_attention" -> {
                        if (l in ple) throw JsonException("HfDecoderConfig: ple_layer_ids names attention layer $l; PLE is read on linear_attention layers")
                        defaultLayer.copy(indexer = indexed)
                    }
                    else -> throw JsonException(
                        "HfDecoderConfig: layer_types[$l] = '$t' is not one of '$LINEAR_ATTENTION', '$FULL_ATTENTION', " +
                            "'indexed_attention' or 'qwen_sparse_attention'",
                    )
                }
            }
        }

        override fun refine(root: JsonObject, outer: JsonObject, config: HfDecoderConfig): HfDecoderConfig {
            fun req(key: String) = root.optIntKey(key) ?: throw JsonException("HfDecoderConfig: the $id family needs '$key'")
            if ((root["norm_topk_prob"] as? JsonBool)?.value == false) {
                throw JsonException("HfDecoderConfig: norm_topk_prob = false; the $id experts' weights are renormalized. Refused by name")
            }
            val ple = pleLayerIds(root, config.numLayers)
            val eos = when (val e = root["eos_token_id"] ?: outer["eos_token_id"]) {
                is JsonNumber -> e.asInt("HfDecoderConfig: eos_token_id")
                is JsonArray -> (e.elements.firstOrNull() as? JsonNumber)?.asInt("HfDecoderConfig: eos_token_id")
                else -> null
            }
            val indexer = root.optIntKey("indexer_n_heads")?.let { heads ->
                if (req("indexer_kv_heads") != 1) throw JsonException("HfDecoderConfig: indexer_kv_heads must be 1 for the $id family")
                IndexerConfig(heads = heads, headDim = req("indexer_head_dim"), budget = req("indexer_budget"), chunk = req("indexer_compress_ratio"))
            }
            val refined = qwen35Refine(root, outer, config, sigmoidGate = true).copy(
                moe = MoeConfig(
                    numExperts = req("num_experts"),
                    topK = req("num_experts_per_tok"),
                    expertIntermediate = req("moe_intermediate_size"),
                    sharedIntermediate = req("shared_expert_intermediate_size"),
                ),
                gatedResidual = GatedResidualConfig(streams = req("hc_count"), lowRank = req("hc_lowrank")),
                indexer = indexer,
                ple = if (ple.isEmpty()) {
                    null
                } else {
                    val ngram = root.optIntKey("ngram_size") ?: 3
                    PleConfig(
                        layers = ple.sorted(),
                        embedDim = root.optIntKey("ple_embed_dim") ?: config.hiddenSize,
                        convKernel = root.optIntKey("ple_conv_kernel_size") ?: 4,
                        ngramSize = ngram,
                        headsPerNgram = root.optIntKey("heads_per_ngram") ?: 8,
                        eosTokenId = eos ?: throw JsonException("HfDecoderConfig: the $id family's PLE layers need eos_token_id"),
                        vocabBase = (root["ngram_vocab_size_base"] as? JsonNumber)?.value?.toLong() ?: 20_000_000L,
                        vocabDivisor = root.optIntKey("make_ngram_vocab_size_divisible_by") ?: 128,
                        seed = (root["seed"] as? JsonNumber)?.value?.toLong() ?: 1234L,
                        unigramVocab = config.vocabSize,
                    )
                },
            )
            if (refined.mtpLayers == 1) checkMtp(root)
            val r = refined.indexer
            if (r != null && refined.rotaryDim > r.headDim) {
                throw JsonException("HfDecoderConfig: the rotary dims (${refined.rotaryDim}) do not fit the indexer head (${r.headDim})")
            }
            return refined
        }

        /**
         * The MTP head's own config (`mtp`): one attention layer of the target's kind, fed the
         * target's last hidden state, at the target's RoPE base. Anything else is refused by name.
         */
        private fun checkMtp(root: JsonObject) {
            val mtp = root["mtp"] as? JsonObject
            val types = ((mtp?.get("layer_types")) ?: root["mtp_layer_types"]) as? JsonArray
            val spellings = types?.elements?.map { (it as? JsonString)?.value }
            if (spellings != null && spellings != listOf(FULL_ATTENTION) && spellings != listOf("indexed_attention")) {
                throw JsonException("HfDecoderConfig: mtp layer types = $spellings; the $id MTP head is read as one '$FULL_ATTENTION' layer. Refused by name")
            }
            if (mtp == null) return
            if (mtp["mtp_use_hidden_state_from_layer"].let { it != null && it !is JsonNull }) {
                throw JsonException("HfDecoderConfig: mtp.mtp_use_hidden_state_from_layer is set; the $id MTP head reads the last layer's streams. Refused by name")
            }
            val theta = (mtp["rope_theta"] as? JsonNumber)?.value
            val target = ((root["rope_parameters"] as? JsonObject)?.get("rope_theta") as? JsonNumber)?.value
                ?: (root["rope_theta"] as? JsonNumber)?.value
            if (theta != null && target != null && theta != target) {
                throw JsonException("HfDecoderConfig: mtp.rope_theta = $theta, the target's is $target; the $id MTP head is read at the target's. Refused by name")
            }
        }

        /** `ple_layer_ids`, one-indexed in the config, as zero-indexed layers. */
        private fun pleLayerIds(root: JsonObject, numLayers: Int): Set<Int> {
            val arr = root["ple_layer_ids"] as? JsonArray ?: return emptySet()
            return arr.elements.map { e ->
                val id = (e as? JsonNumber)?.asInt("HfDecoderConfig: ple_layer_ids") ?: throw JsonException("HfDecoderConfig: ple_layer_ids holds a non-number")
                if (id !in 1..numLayers) throw JsonException("HfDecoderConfig: ple_layer_ids holds $id; the ids are one-indexed layers 1..$numLayers")
                id - 1
            }.toSet()
        }
    }

    /**
     * `NemoChonkForCausalLM` (Mistral 5 Nano, `mistralai/NemoChonk-Nano-95B-A7B-Preview`):
     * a hybrid of Gated DeltaProduct (GDP) mixers, DeepSeek-style sparse attention (DSA),
     * latent squared-ReLU MoE and dense squared-ReLU FFN sublayers, over wide residual
     * streams with retention. The checkpoint ships Mistral `params.json` (not HF
     * `config.json`); [io.tlaloc.ir.inference.NemoChonkConfig.toHfDecoderConfig] converts it.
     * Layers are heterogeneous (mixer-only / mlp-only / both), so [defaultLayer] is the
     * common GDP+MoE form and the converter sets each layer's spec from the pattern.
     */
    data object NemoChonk : HfModelFamily("nemochonk", setOf("NemoChonkForCausalLM"), setOf("nemochonk")) {
        override val defaultWeightDType: DType = BF16
        // Megatron layout: no `model.` prefix, and the globals are tok_embeddings / norm / output.
        override val modelPrefix: String = ""
        override fun globalName(role: DecoderWeightRole): String? = when (role) {
            DecoderWeightRole.EmbedTokens -> NemoChonkNames.EMBED_TOKENS
            DecoderWeightRole.FinalNorm -> NemoChonkNames.FINAL_NORM
            DecoderWeightRole.LmHead, DecoderWeightRole.DraftHead -> NemoChonkNames.LM_HEAD
            else -> null
        }
        override val defaultLayer: DecoderLayerSpec =
            DecoderLayerSpec(mixer = TokenMixer.GATED_DELTA_NET, mlp = MlpKind.MOE, gatedResidual = true)
        override val extraKeys: Set<String> = setOf(
            "dim", "n_layers", "head_dim", "hidden_dim", "n_heads", "n_kv_heads", "rope_theta",
            "norm_eps", "vocab_size", "tied_embeddings", "max_position_embeddings", "ffn_type",
            "squared_relu_tanh_clamp_scale", "hybrid_layer_pattern", "layer_naming_convention",
            "gdp", "dsa", "moe", "residual", "mtp", "quantization", "vision_encoder",
            "unemb_logits_in_fp32", "converted",
        )

        /** Megatron spellings under `layers.N.` ([NemoChonkNames] parses the full names). */
        override fun leaf(part: DecoderLayerPart): String = when (part) {
            DecoderLayerPart.INPUT_LAYERNORM -> "attention_norm.weight"
            DecoderLayerPart.POST_ATTENTION_LAYERNORM -> "ffn_norm.weight"
            DecoderLayerPart.GDP_Q_PROJ, DecoderLayerPart.DSA_Q_PROJ -> "attention.wq.weight"
            DecoderLayerPart.GDP_K_PROJ, DecoderLayerPart.DSA_K_PROJ -> "attention.wk.weight"
            DecoderLayerPart.GDP_V_PROJ, DecoderLayerPart.DSA_V_PROJ -> "attention.wv.weight"
            DecoderLayerPart.GDP_OUT_PROJ, DecoderLayerPart.DSA_O_PROJ -> "attention.wo.weight"
            DecoderLayerPart.GDP_Q_CONV1D -> "attention.q_conv1d.weight"
            DecoderLayerPart.GDP_K_CONV1D -> "attention.k_conv1d.weight"
            DecoderLayerPart.GDP_V_CONV1D -> "attention.v_conv1d.weight"
            DecoderLayerPart.GDP_W_BETA -> "attention.w_beta.weight"
            DecoderLayerPart.GDP_W_DECAY -> "attention.w_decay.weight"
            DecoderLayerPart.GDP_WO_GATE -> "attention.wo_gate.weight"
            DecoderLayerPart.GDP_O_NORM -> "attention.o_norm.weight"
            DecoderLayerPart.GDP_A_LOG -> "attention.decay.A_log"
            DecoderLayerPart.GDP_DT_BIAS -> "attention.decay.dt_bias"
            DecoderLayerPart.DSA_Q_INPUT_NORM -> "attention.indexer.q_input_norm.weight"
            DecoderLayerPart.DSA_Q_INPUT_NORM_BIAS -> "attention.indexer.q_input_norm.bias"
            DecoderLayerPart.DSA_WQ_B -> "attention.indexer.wq_b.weight"
            DecoderLayerPart.DSA_WK -> "attention.indexer.wk.weight"
            DecoderLayerPart.DSA_WEIGHTS_PROJ -> "attention.indexer.weights_proj.weight"
            DecoderLayerPart.DSA_K_NORM -> "attention.indexer.k_norm.weight"
            DecoderLayerPart.DSA_K_NORM_BIAS -> "attention.indexer.k_norm.bias"
            DecoderLayerPart.ROUTER -> "gate.weight"
            DecoderLayerPart.ROUTER_BIAS -> "router_biases"
            DecoderLayerPart.ROUTED_EXPERT_DOWN_PROJ -> "routed_expert_down_proj.weight"
            DecoderLayerPart.ROUTED_EXPERT_UP_PROJ -> "routed_expert_up_proj.weight"
            DecoderLayerPart.ROUTED_EXPERT_NORM -> "routed_expert_norm.weight"
            DecoderLayerPart.SHORTCUT_MOE_PRE_NORM -> "shortcut_moe_pre_norm.weight"
            DecoderLayerPart.SHORTCUT_MOE_READ -> "shortcut_moe_reader.read_logit"
            DecoderLayerPart.WIDE_RES_ATTN_READ -> "attention_connection.reader.read_logit"
            DecoderLayerPart.WIDE_RES_ATTN_WRITE -> "attention_connection.writer.write_logit"
            DecoderLayerPart.WIDE_RES_ATTN_RETENTION -> "attention_connection.writer.discount.retention_logit"
            DecoderLayerPart.WIDE_RES_FFN_READ -> "ffn_connection.reader.read_logit"
            DecoderLayerPart.WIDE_RES_FFN_WRITE -> "ffn_connection.writer.write_logit"
            DecoderLayerPart.WIDE_RES_FFN_RETENTION -> "ffn_connection.writer.discount.retention_logit"
            DecoderLayerPart.SHARED_GATE_PROJ -> "shared_experts.gate_proj.weight"
            DecoderLayerPart.SHARED_UP_PROJ -> "shared_experts.w1.weight"
            DecoderLayerPart.SHARED_DOWN_PROJ -> "shared_experts.w2.weight"
            // The routed experts are stored per expert (experts.N.w1/w2); these stacked
            // names are absent from the file, so expertParts resolves the per-expert tensors.
            DecoderLayerPart.EXPERTS_GATE_UP -> "experts.gate_up_proj"
            DecoderLayerPart.EXPERTS_DOWN -> "experts.down_proj"
            // The dense squared-ReLU FFN (no gate): ffn.ffn.w1 (up) / w2 (down).
            DecoderLayerPart.UP_PROJ -> "ffn.ffn.w1.weight"
            DecoderLayerPart.DOWN_PROJ -> "ffn.ffn.w2.weight"
            else -> super.leaf(part)
        }
    }

    /** The intermediate size when the config states no `intermediate_size`, or null to refuse. */
    open fun intermediateSize(root: JsonObject): Int? = null

    companion object {
        private val qwen35Linear = DecoderLayerSpec(mixer = TokenMixer.GATED_DELTA_NET)

        /** The layers of a Qwen3.5 config: `layer_types`, or three linear layers to one full. */
        private fun qwen35Layers(root: JsonObject, numLayers: Int, mlp: MlpKind): List<DecoderLayerSpec> {
            if ((root["attn_output_gate"] as? JsonBool)?.value == false) {
                throw JsonException(
                    "HfDecoderConfig: attn_output_gate = false; the qwen3_5 family reads q_proj as " +
                        "query and gate. Refused by name",
                )
            }
            val types = layerTypes(root, numLayers) ?: run {
                val every = root.optIntKey("full_attention_interval") ?: 4
                List(numLayers) { if ((it + 1) % every == 0) FULL_ATTENTION else LINEAR_ATTENTION }
            }
            return types.mapIndexed { l, t ->
                when (t) {
                    FULL_ATTENTION -> DecoderLayerSpec(qkNorm = true, queryGate = true, mlp = mlp)
                    LINEAR_ATTENTION -> qwen35Linear.copy(mlp = mlp)
                    else -> throw JsonException(
                        "HfDecoderConfig: layer_types[$l] = '$t' is not one of '$FULL_ATTENTION' or " +
                            "'$LINEAR_ATTENTION'",
                    )
                }
            }
        }

        /** `mtp_num_hidden_layers` (or transformers 5.27's `num_mtp_layers`): at most one layer, sharing the target's embeddings. */
        private fun mtpLayers(root: JsonObject): Int {
            val n = root.optIntKey("num_mtp_layers") ?: root.optIntKey("mtp_num_hidden_layers") ?: 0
            if (n > 1) throw JsonException("HfDecoderConfig: mtp_num_hidden_layers = $n; one MTP layer is read. Refused by name")
            if ((root["mtp_use_dedicated_embeddings"] as? JsonBool)?.value == true) {
                throw JsonException(
                    "HfDecoderConfig: mtp_use_dedicated_embeddings = true; the MTP head is read with the target's " +
                        "embeddings. Refused by name",
                )
            }
            return n
        }

        /**
         * A quantized checkpoint: HfCheckpoint dequantizes its tensors by their
         * names (ModelOpt FP8 / NVFP4, block FP8), and only those formats.
         */
        private fun checkReadableQuantization(outer: JsonObject) {
            (outer["quantization_config"] as? JsonObject)?.let { q ->
                val method = (q["quant_method"] as? JsonString)?.value
                if (method != "modelopt" && method != "fp8") {
                    throw JsonException(
                        "HfDecoderConfig: quantization_config.quant_method = '$method'; the readable quantized " +
                            "checkpoints are ModelOpt ('modelopt': FP8 and NVFP4) and block FP8 ('fp8'). Refused by name",
                    )
                }
            }
        }

        /** Qwen3.5's model-wide settings (see [Qwen3_5]); [sigmoidGate] admits `output_gate_type = sigmoid`. */
        private fun qwen35Refine(root: JsonObject, outer: JsonObject, config: HfDecoderConfig, sigmoidGate: Boolean = false): HfDecoderConfig {
            checkReadableQuantization(outer)
            (root["mlp_only_layers"] as? JsonArray)?.let {
                if (it.elements.isNotEmpty()) {
                    throw JsonException("HfDecoderConfig: mlp_only_layers is not empty; refused by name")
                }
            }
            // The gated norm's activation: swish is silu, which the graph applies, or sigmoid.
            val gateAct = (root["output_gate_type"] as? JsonString)?.value
            if (gateAct != null && gateAct != "swish" && gateAct != "silu" && !(sigmoidGate && gateAct == "sigmoid")) {
                throw JsonException(
                    "HfDecoderConfig: output_gate_type = '$gateAct'; the Gated DeltaNet's gated norm " +
                        "is implemented with silu (swish)${if (sigmoidGate) " or sigmoid" else ""}. Refused by name",
                )
            }
            val ssm = (root["mamba_ssm_dtype"] as? JsonString)?.value
            if (ssm != null && ssm != "float32") {
                throw JsonException(
                    "HfDecoderConfig: mamba_ssm_dtype = '$ssm'; the delta rule's state is f32. Refused by name",
                )
            }
            val rope = root["rope_parameters"] as? JsonObject
            val partial = (rope?.get("partial_rotary_factor") as? JsonNumber)?.value
                ?: (root["partial_rotary_factor"] as? JsonNumber)?.value ?: 1.0
            return config.copy(
                linearAttention = LinearAttentionConfig(
                    numKeyHeads = root.optIntKey("linear_num_key_heads") ?: 16,
                    numValueHeads = root.optIntKey("linear_num_value_heads") ?: 32,
                    keyHeadDim = root.optIntKey("linear_key_head_dim") ?: 128,
                    valueHeadDim = root.optIntKey("linear_value_head_dim") ?: 128,
                    convKernel = root.optIntKey("linear_conv_kernel_dim") ?: 4,
                ),
                partialRotaryFactor = partial,
                linearGateSigmoid = gateAct == "sigmoid",
                mtpLayers = mtpLayers(root),
                layerNormGainPlusOne = true,
                qkNormGainPlusOne = true,
                finalNormGainPlusOne = true,
                tieWordEmbeddings = (root["tie_word_embeddings"] as? JsonBool)?.value
                    ?: (outer["tie_word_embeddings"] as? JsonBool)?.value ?: false,
                refusedTokenIds = buildMap {
                    outer.optIntKey("image_token_id")?.let { put(it, "image_token_id") }
                    outer.optIntKey("video_token_id")?.let { put(it, "video_token_id") }
                },
            )
        }

        /** Every family this repo reads. */
        val ALL: List<HfModelFamily> get() = listOf(Llama, Qwen3, Granite, MuseGlimmer, Ricursive, Qwen3_5, Qwen3_5Moe, Xing4_0, Qwen4Exp, NemoChonk)

        /** The family whose [architectures] contain [architecture], or null. */
        fun forArchitecture(architecture: String): HfModelFamily? =
            ALL.firstOrNull { architecture in it.architectures }

        /** The family whose [modelTypes] contain [modelType], or null. */
        fun forModelType(modelType: String): HfModelFamily? =
            ALL.firstOrNull { modelType in it.modelTypes }

        /** Keys every family reads. */
        val SHARED_KEYS: Set<String> = setOf(
            "architectures", "model_type", "hidden_size", "intermediate_size",
            "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
            "vocab_size", "rms_norm_eps", "rope_theta", "rope_scaling", "rope_parameters",
            "max_position_embeddings", "tie_word_embeddings", "attention_bias", "mlp_bias",
            "hidden_act", "torch_dtype", "dtype",
        )

        /**
         * Keys that do not change an inference forward pass: token ids the
         * tokenizer and sampler use, training-only settings, bookkeeping.
         * `pretraining_tp` splits a matmul into slices whose sum is the same
         * product.
         */
        val INERT_KEYS: Set<String> = setOf(
            "bos_token_id", "eos_token_id", "pad_token_id", "initializer_range", "use_cache",
            "transformers_version", "attention_dropout", "pretraining_tp", "_name_or_path",
        )

        private const val FULL_ATTENTION = "full_attention"
        private const val SLIDING_ATTENTION = "sliding_attention"
        private const val LINEAR_ATTENTION = "linear_attention"

        private fun layerTypes(root: JsonObject, numLayers: Int): List<String>? {
            val arr = root["layer_types"] as? JsonArray ?: return null
            if (arr.elements.size != numLayers) {
                throw JsonException(
                    "HfDecoderConfig: layer_types has ${arr.elements.size} entries for " +
                        "$numLayers layers",
                )
            }
            return arr.elements.mapIndexed { i, e ->
                (e as? JsonString)?.value
                    ?: throw JsonException("HfDecoderConfig: layer_types[$i] is not a string")
            }
        }

        private fun layerRopeThetas(root: JsonObject, numLayers: Int): List<Double>? {
            val arr = root["layer_rope_theta"] as? JsonArray ?: return null
            if (arr.elements.size != numLayers) {
                throw JsonException(
                    "HfDecoderConfig: layer_rope_theta has ${arr.elements.size} entries for " +
                        "$numLayers layers",
                )
            }
            return arr.elements.mapIndexed { i, e ->
                (e as? JsonNumber)?.value
                    ?: throw JsonException("HfDecoderConfig: layer_rope_theta[$i] is not a number")
            }
        }

        private fun JsonObject.optIntKey(key: String): Int? =
            (this[key] as? JsonNumber)?.asInt("HfDecoderConfig: $key")
    }
}

/**
 * `config.json`, as far as a decode graph cares.
 *
 * Read through :core's strict [parseJson], which refuses trailing commas, NaN
 * literals and duplicate keys: a checkpoint is untrusted input, and a config
 * that parses leniently into wrong numbers gives a model that runs and is
 * wrong. Every key must be one the [family] knows ([HfModelFamily.knownKeys]);
 * any other key is refused by name at [parse], because a key nobody reads may
 * change the forward pass.
 */
data class HfDecoderConfig(
    /** `architectures[0]`, verbatim, e.g. `"LlamaForCausalLM"`. */
    val architecture: String,
    /** `model_type`, verbatim, e.g. `"llama"`. */
    val modelType: String,
    val hiddenSize: Int,
    val intermediateSize: Int,
    val numLayers: Int,
    val numHeads: Int,
    /**
     * `num_key_value_heads`. Defaults to [numHeads] when absent, which is HF's
     * own rule and means plain MHA.
     */
    val numKvHeads: Int,
    /**
     * `head_dim` when the config states it, otherwise `hiddenSize / numHeads`.
     * Newer configs state it and it is not always the quotient (Qwen3-0.6B:
     * hidden 1024, 16 heads, head_dim 128).
     */
    val headDim: Int,
    val vocabSize: Int,
    val rmsNormEps: Double,
    val ropeTheta: Double,
    val maxPositionEmbeddings: Int,
    /** True when the head reuses the embedding table (`lm_head = embed_tokens`). */
    val tieWordEmbeddings: Boolean,
    /** `attention_bias`: bias vectors on q/k/v/o. Refused by the graph. */
    val attentionBias: Boolean,
    /** `torch_dtype` (or `dtype`) verbatim (`"bfloat16"`, `"float32"`, ...), or null. */
    val torchDtype: String?,
    /**
     * `rope_scaling.rope_type` (or the legacy `type` key, or
     * `rope_parameters.rope_type`) when the config scales RoPE, else null.
     * Kept as a string and refused by name; see [toDecodeModelShape].
     */
    val ropeScalingType: String?,
    /** The family this config was read as. */
    val family: HfModelFamily = HfModelFamily.Llama,
    /** `hidden_act`. The graph implements `"silu"` only. */
    val hiddenAct: String = "silu",
    /** `mlp_bias`: bias vectors on gate/up/down. Refused by the graph. */
    val mlpBias: Boolean = false,
    /**
     * One spec per layer, or null when every layer is [HfModelFamily.defaultLayer].
     * May be longer than [numLayers]: a copy with fewer layers keeps the
     * first [numLayers] entries, which is how a reduced model is made.
     */
    val layers: List<DecoderLayerSpec>? = null,
    /**
     * The checkpoint's `layers.N` index of each physical layer, when it differs from the
     * physical index (NemoChonk: the indices are the hybrid pattern's character positions,
     * the MoE sublayer sharing its mixer's index). Empty = contiguous (the physical index).
     */
    val checkpointLayerIndices: List<Int> = emptyList(),
    /**
     * `final_logit_softcapping`: the logits become `cap * tanh(z / cap)`,
     * where `z` is the head's output times [logitMultiplier].
     */
    val finalLogitSoftcap: Double? = null,
    /** Gemma-style `attn_logit_softcapping`. Refused by the graph. */
    val attnLogitSoftcap: Double? = null,
    /**
     * The dtype the weights are staged in on the device. F32 widens a bf16
     * checkpoint exactly; BF16 keeps it as stored, and every projection then
     * rounds its f32 input to bf16 and accumulates in f32 (see [HfDecoderGraph]).
     */
    val weightDType: DType = family.defaultWeightDType,
    /** The embedding rows go through a gainless RMSNorm (eps [rmsNormEps]) before the first layer. */
    val embeddingNorm: Boolean = false,
    /** The layer RMSNorms multiply by `1 + w` rather than `w` (the final norm keeps `w`). */
    val layerNormGainPlusOne: Boolean = false,
    /** The eps of the attention and MLP output norms, when it is not [rmsNormEps]. */
    val postNormEps: Double? = null,
    /** A factor the normalized queries are multiplied by, before RoPE (`qk_scale_factor`). */
    val queryScale: Double = 1.0,
    /** A factor the head's output is multiplied by before soft-capping (`output_multiplier`). */
    val logitMultiplier: Double = 1.0,
    /**
     * Token ids a text-only graph must not be fed, with the config key that
     * names each: a multimodal checkpoint's image and video placeholders,
     * whose rows transformers replaces with vision features. See
     * [checkTextOnlyTokens].
     */
    val refusedTokenIds: Map<Int, String> = emptyMap(),
    /**
     * Under [tieWordEmbeddings], stage the head as its own slot (the
     * embedding table transposed, a second copy on the device) instead of
     * contracting against the table itself. False by default; the copy is
     * kept as the control the direct head is compared with.
     */
    val tiedHeadCopy: Boolean = false,
    /**
     * Weight-only quantization of the layers' Linear weights, [WeightQuant.NONE]
     * by default. With [WeightQuant.INT8] they are staged as int8 codes plus
     * one f32 scale per output channel (see [WeightQuant] and
     * [HfDecoderGraph.weightSlots]); everything else keeps [weightDType].
     */
    val weightQuant: WeightQuant = WeightQuant.NONE,
    /** The Gated DeltaNet dims, for a family with [TokenMixer.GATED_DELTA_NET] layers; null otherwise. */
    val linearAttention: LinearAttentionConfig? = null,
    /**
     * `partial_rotary_factor`: the fraction of each head's leading channels
     * RoPE rotates ([rotaryDim]); the rest pass through.
     */
    val partialRotaryFactor: Double = 1.0,
    /** The per-head q/k RMSNorms multiply by `1 + w` (Qwen3.5). */
    val qkNormGainPlusOne: Boolean = false,
    /** The final RMSNorm multiplies by `1 + w` (Qwen3.5). */
    val finalNormGainPlusOne: Boolean = false,
    /** The experts of a family with [MlpKind.MOE] layers; null otherwise. */
    val moe: MoeConfig? = null,
    /** The checkpoint's MTP layers (`mtp_num_hidden_layers`): 0, or 1 for the Qwen3.5 family. */
    val mtpLayers: Int = 0,
    /**
     * Tokens the MTP head drafts per speculative step; 0 (the default) leaves
     * the head unread. A serving choice, like [weightQuant]: with it the
     * decode entries verify `1 + mtpDraftTokens` tokens per sequence and the
     * weights include the head's ([HfDecoderNames.mtpRoles]).
     */
    val mtpDraftTokens: Int = 0,
    /**
     * The format of a separate head for the MTP drafts ([DecoderWeightRole.DraftHead]),
     * or NONE (the default) for drafts through [DecoderWeightRole.LmHead]. The
     * target's tokens always use the full head, so outputs do not change; the
     * drafts may, and with them how many are accepted.
     */
    val mtpDraftHeadQuant: WeightQuant = WeightQuant.NONE,
    /**
     * The token ids the drafts are chosen from, `[0, mtpDraftVocab)`, through the
     * first rows of [DecoderWeightRole.DraftHead]; 0 (the default) for the whole
     * vocabulary. A byte-level BPE vocabulary lists its earliest (most frequent)
     * merges first, so a prefix keeps most drafts that get accepted while each
     * draft reads a fraction of the head. The target's tokens still use the full
     * head. Needs [mtpDraftHeadQuant].
     */
    val mtpDraftVocab: Int = 0,
    /**
     * The last token ids the drafts may also choose, after the [mtpDraftVocab] prefix
     * (a vocabulary's special tokens sit at its end: chat and reasoning markers); 0
     * (the default) for none. Needs an NVFP4 draft head.
     */
    val mtpDraftVocabTail: Int = 0,
    /**
     * The format of the LM head ([DecoderWeightRole.LmHead]), NONE (the
     * default, [weightDType]) or a quantized one. It changes the target's
     * logits, so the model's outputs: NVFP4 is how NVIDIA's NVFP4 checkpoints
     * store the head.
     */
    val headQuant: WeightQuant = WeightQuant.NONE,
    /**
     * The format of the MTP layer's projections ([DecoderWeightRole.MtpLayer]):
     * null (the default) as [weightQuant] gives the decoder layers, or NONE or
     * FP8 for all of them. It changes the drafts, not the outputs.
     */
    val mtpLayerQuant: WeightQuant? = null,
    /** Multi-head latent attention's dims, for a family with [TokenMixer.MLA] layers; null otherwise. */
    val mla: MlaConfig? = null,
    /** The residual streams, for a family whose layers have [DecoderLayerSpec.hyperConnections]; null otherwise. */
    val hyper: HyperConnectionConfig? = null,
    /** The Gated DeltaNet's gated norm multiplies by `sigmoid(z)` rather than `silu(z)` (`output_gate_type`). */
    val linearGateSigmoid: Boolean = false,
    /** The gated residual streams, for a family whose layers have [DecoderLayerSpec.gatedResidual]; null otherwise. */
    val gatedResidual: GatedResidualConfig? = null,
    /** The n-gram memory, for a family with [DecoderLayerSpec.ple] layers; null otherwise. */
    val ple: PleConfig? = null,
    /** Query-selective sparse attention, for a family with [DecoderLayerSpec.indexer] layers; null otherwise. */
    val indexer: IndexerConfig? = null,
    /** NemoChonk's DeepSeek-style sparse attention, for [TokenMixer.DSA] layers; null otherwise. */
    val dsa: DsaConfig? = null,
    /**
     * The format of the n-gram tables ([DecoderLayerPart.PLE_TABLE]): NONE (the default,
     * [weightDType]) or NVFP4, codes and an e4m3 scale per 16 values of a row and a tensor
     * scale, looked up by [io.tlaloc.ir.OpKind.NVFP4_EMBEDDING] (Qwen3.8-Flash-Next's
     * 320M x 160 table: 26.8 GiB against 47.7 GiB in the checkpoint's FP8). It changes
     * the outputs.
     */
    val pleTableQuant: WeightQuant = WeightQuant.NONE,
    /** A factor the embedding rows are multiplied by before the first layer (`embed_scale`). */
    val embedScale: Double? = null,
    /** The attention softmax's scale, when it is not `1 / sqrt(headDim)` (Granite's `attention_multiplier`). */
    val attentionScale: Double? = null,
    /** A factor each layer's attention and MLP outputs are multiplied by before their residual adds (`residual_multiplier`). */
    val residualMultiplier: Double = 1.0,
    /** gate clamps from above and up on both sides at this, before the SwiGLU (`ffn_clamp_threshold`). */
    val ffnClampThreshold: Double? = null,
    /**
     * The DFlash2 draft speculative decoding reads, from its own checkpoint, or null. With
     * [mtpDraftTokens] it replaces the MTP head: a serving choice, like the head.
     */
    val dflash: DFlash2Config? = null,
    /**
     * With [WeightQuant.NVFP4], the format of the attention projections, which NVFP4 does not
     * store: null (the default) for FP8, or NONE for [weightDType], as a checkpoint whose
     * attention is bf16 stores them.
     */
    val attentionQuant: WeightQuant? = null,
    /**
     * The LoopRes recurrent core ([LoopResConfig]), from the checkpoint's
     * `loopres_adapter/` side-car, or null for a stock backbone. With it the
     * core layers run [LoopResConfig.numLoops] passes, each pass after the
     * first with its own KV and DeltaNet state pools.
     */
    val loopRes: LoopResConfig? = null,
) {
    /** The rows of the drafts' head: [mtpDraftVocab] and [mtpDraftVocabTail], or the whole vocabulary. */
    val draftVocab: Int get() = if (mtpDraftVocab == 0) vocabSize else mtpDraftVocab + mtpDraftVocabTail

    init {
        require(hiddenSize >= 1 && intermediateSize >= 1) {
            "HfDecoderConfig: hidden_size/intermediate_size must be >= 1, got $hiddenSize/$intermediateSize"
        }
        require(numLayers >= 1) { "HfDecoderConfig: num_hidden_layers must be >= 1, got $numLayers" }
        require(mtpLayers in 0..1) { "HfDecoderConfig: mtp_num_hidden_layers $mtpLayers; one MTP layer is read" }
        require(mtpDraftTokens >= 0 && (mtpDraftTokens == 0 || mtpLayers == 1 || dflash != null)) {
            "HfDecoderConfig: mtpDraftTokens $mtpDraftTokens needs the checkpoint's MTP layer (mtp_num_hidden_layers = $mtpLayers)"
        }
        require(pleTableQuant == WeightQuant.NONE || (pleTableQuant == WeightQuant.NVFP4 && ple != null)) {
            "HfDecoderConfig: pleTableQuant ${pleTableQuant.tag} needs an n-gram memory and NVFP4"
        }
        require(dflash == null || draftVocab >= dflash.selectorTopK) {
            "HfDecoderConfig: draftVocab $draftVocab must be at least selector_top_k ${dflash?.selectorTopK}"
        }
        require(mtpDraftHeadQuant == WeightQuant.NONE || mtpDraftTokens > 0) {
            "HfDecoderConfig: mtpDraftHeadQuant ${mtpDraftHeadQuant.tag} without MTP drafts (mtpDraftTokens = 0)"
        }
        require(mtpDraftVocab == 0 || (mtpDraftHeadQuant != WeightQuant.NONE && mtpDraftVocab % 16 == 0 && mtpDraftVocab in 16..vocabSize)) {
            "HfDecoderConfig: mtpDraftVocab $mtpDraftVocab needs a draft head of its own (mtpDraftHeadQuant) and a " +
                "multiple of 16 up to the vocabulary ($vocabSize)"
        }
        require(
            mtpDraftVocabTail == 0 ||
                (mtpDraftVocab > 0 && mtpDraftHeadQuant == WeightQuant.NVFP4 && mtpDraftVocabTail % 16 == 0 && mtpDraftVocab + mtpDraftVocabTail <= vocabSize),
        ) {
            "HfDecoderConfig: mtpDraftVocabTail $mtpDraftVocabTail needs a prefix (mtpDraftVocab), an NVFP4 draft head and " +
                "a multiple of 16, with the prefix within the vocabulary ($vocabSize)"
        }
        require(headQuant == WeightQuant.NONE || !tieWordEmbeddings || tiedHeadCopy) {
            "HfDecoderConfig: headQuant ${headQuant.tag} needs a head of its own; this one reads the embedding table"
        }
        require(numHeads >= 1) { "HfDecoderConfig: num_attention_heads must be >= 1, got $numHeads" }
        require(headDim >= 1) { "HfDecoderConfig: head_dim must be >= 1, got $headDim" }
        require(vocabSize >= 1) { "HfDecoderConfig: vocab_size must be >= 1, got $vocabSize" }
        require(numKvHeads in 1..numHeads && numHeads % numKvHeads == 0) {
            "HfDecoderConfig: num_key_value_heads $numKvHeads must divide num_attention_heads " +
                "$numHeads (GQA groups every $numKvHeads-th query head onto one KV head)"
        }
        require(layers == null || layers.size >= numLayers) {
            "HfDecoderConfig: ${layers?.size} layer specs for $numLayers layers"
        }
        require(weightDType == F32 || weightDType == BF16) {
            "HfDecoderConfig: weights are staged as F32 or BF16, not $weightDType"
        }
        require(finalLogitSoftcap == null || finalLogitSoftcap > 0.0) {
            "HfDecoderConfig: final_logit_softcapping must be > 0, got $finalLogitSoftcap"
        }
        require(partialRotaryFactor > 0.0 && partialRotaryFactor <= 1.0) {
            "HfDecoderConfig: partial_rotary_factor must be in (0, 1], got $partialRotaryFactor"
        }
        loopRes?.let { lr ->
            require(lr.loopEnd <= numLayers) {
                "HfDecoderConfig: loop_end ${lr.loopEnd} is past this config's $numLayers layers"
            }
        }
    }

    /** How many leading channels of each head RoPE rotates: `head_dim * partial_rotary_factor`. */
    val rotaryDim: Int get() = (headDim * partialRotaryFactor).toInt()

    /** The Gated DeltaNet layers, ascending. */
    val linearLayers: List<Int>
        get() = (0 until numLayers).filter { layer(it).mixer == TokenMixer.GATED_DELTA_NET }

    /**
     * The [LinearStatePool] of this config's Gated DeltaNet layers with
     * [numSlots] sequence slots and the recurrent state in [recurrentDtype],
     * or null when it has none.
     *
     * A Gated DeltaProduct layer ([LinearAttentionConfig.numHouseholder] > 1) keeps
     * THREE causal convs (q, k, v) of different widths; they share the one conv pool
     * as consecutive channel ranges (`q | k | v`), which the graph slices and
     * re-concatenates, so the two-pool-per-layer signature is unchanged.
     */
    fun linearStatePool(numSlots: Int, recurrentDtype: DType = F32): LinearStatePool? {
        val la = linearAttention ?: return null
        val layers = linearLayers
        if (layers.isEmpty()) return null
        val nhh = la.numHouseholder
        return LinearStatePool(
            layers = layers,
            numSlots = numSlots,
            convChannels = if (nhh > 1) la.keyWidth + nhh * la.keyWidth + nhh * la.valueWidth else la.convChannels,
            convKernel = la.convKernel,
            valueHeads = la.numValueHeads,
            keyDim = la.keyHeadDim,
            valueDim = la.valueHeadDim,
            recurrentDtype = recurrentDtype,
            numHouseholder = nhh,
        )
    }

    /**
     * Refuse by name any id in [ids] that [refusedTokenIds] lists: a text-only
     * graph would embed the placeholder's own row where transformers puts
     * vision features, and serve a different model.
     */
    fun checkTextOnlyTokens(ids: IntArray) {
        for ((i, id) in ids.withIndex()) {
            val key = refusedTokenIds[id] ?: continue
            throw JsonException(
                "HfDecoderConfig ($family): token $i is $id, the $key placeholder; this graph " +
                    "is text only (the vision encoder is not read), so it is refused by name",
            )
        }
    }

    /** The eps of the attention and MLP output norms. */
    val outputNormEps: Double get() = postNormEps ?: rmsNormEps

    /** The spec of layer [l]. */
    /**
     * The MTP head's decoder layer: a full-attention layer of the family
     * (gated query, q/k norms) with the model's MLP.
     */
    val mtpLayerSpec: DecoderLayerSpec
        get() {
            require(mtpLayers == 1) { "HfDecoderConfig: this checkpoint has no MTP layer" }
            val spec = DecoderLayerSpec(qkNorm = true, queryGate = true, mlp = if (moe != null) MlpKind.MOE else MlpKind.DENSE)
            // Qwen4-Exp's: the streams' mixes and, with an indexer, the target's indexed attention.
            return if (gatedResidual == null) spec else spec.copy(gatedResidual = true, indexer = indexer != null)
        }

    fun layer(l: Int): DecoderLayerSpec {
        require(l in 0 until numLayers) { "HfDecoderConfig.layer: $l is outside 0..${numLayers - 1}" }
        return layers?.get(l) ?: family.defaultLayer
    }

    /** `numHeads * headDim`: the width q_proj projects up to and o_proj projects down from. */
    val qProjOut: Int get() = numHeads * headDim

    /** `numKvHeads * headDim`: narrower than [qProjOut] under GQA. */
    val kvProjOut: Int get() = numKvHeads * headDim

    /** The GQA fan-out: how many query heads share one KV head. */
    val gqaGroup: Int get() = numHeads / numKvHeads

    /** True when q/k/v all project to the same width, i.e. plain MHA. */
    val isMultiHead: Boolean get() = numKvHeads == numHeads

    /** [torchDtype] mapped to a Tlaloc [DType], or null when unstated/unmapped. */
    val storageDType: DType?
        get() = when (torchDtype) {
            "bfloat16" -> BF16
            "float32", "float" -> F32
            else -> null
        }

    /**
     * Everything this config asks for that the decode graph does not
     * implement, one phrase per item, naming the config key. Empty when the
     * graph can be built.
     */
    fun unsupportedFeatures(): List<String> = buildList {
        if (ropeScalingType != null) {
            add(
                "rope_scaling '$ropeScalingType' (the graph implements plain theta=$ropeTheta " +
                    "RoPE; llama3/linear/dynamic/yarn scaling is a per-family formula and is not " +
                    "supported)",
            )
        }
        if (attentionBias) {
            add(
                "attention_bias=true (q/k/v/o carry bias vectors the name mapping has no roles " +
                    "for; Llama and Qwen3 have none, Qwen2 does)",
            )
        }
        if (mlpBias) add("mlp_bias=true (gate/up/down carry bias vectors)")
        if (hiddenAct != "silu" && !(family == HfModelFamily.NemoChonk && hiddenAct == "squared_relu")) {
            add("hidden_act '$hiddenAct' (the MLP is SwiGLU with SiLU)")
        }
        if (attnLogitSoftcap != null) add("attn_logit_softcapping $attnLogitSoftcap")
        if (moe == null && (0 until numLayers).any { layer(it).mlp == MlpKind.MOE }) {
            add("mixture-of-experts layers without the experts' config")
        }
        if (linearAttention == null && linearLayers.isNotEmpty()) {
            add("Gated DeltaNet layers $linearLayers without the linear-attention dims")
        }
        for (l in 0 until numLayers) {
            for (u in layer(l).unsupported()) add("layer $l: $u")
        }
        val gr = (0 until numLayers).filter { layer(it).gatedResidual }
        if (gr.isNotEmpty() && gatedResidual == null) add("gated residual layers $gr without the streams' config")
        if (gr.isNotEmpty() && gr.size != numLayers) add("gated residual streams on layers $gr of $numLayers; every layer carries them or none")
        val pl = (0 until numLayers).filter { layer(it).ple }
        if (pl.isNotEmpty() && (ple == null || !ple.layers.containsAll(pl))) add("n-gram memory layers $pl without the PLE config")
        val ix = (0 until numLayers).filter { layer(it).indexer }
        if (ix.isNotEmpty() && indexer == null) add("indexed attention layers $ix without the indexer config")
        loopRes?.let { lr ->
            for (l in lr.loopStart until lr.loopEnd) {
                val s = layer(l)
                if (s.gatedResidual || s.hyperConnections || s.ple || s.indexer) {
                    add("LoopRes core layer $l with gated-residual, hyper-connected, n-gram or indexed streams (the loop runs the plain residual path)")
                }
                if (s.attention == AttentionKind.SLIDING) {
                    add("LoopRes core layer $l with sliding-window attention (the second pass's window rings are not implemented)")
                }
            }
            if (mtpDraftTokens > 0 && gatedResidual != null) add("gated residual streams with speculative drafts")
        }
    }

    /**
     * The shape record a decode graph is compiled against. The pool geometry
     * ([numBlocks], [blockSize]) is a serving decision, not a checkpoint fact.
     *
     * Refuses by name everything in [unsupportedFeatures]: each changes the
     * arithmetic of the graph and none is implemented, so dropping it would
     * give a model that serves and disagrees with its own reference.
     */
    fun toDecodeModelShape(
        numBlocks: Int,
        blockSize: Int,
        dtype: DType = F32,
        kvQuant: KvQuantConfig? = null,
        windowedKv: WindowedKvPool? = null,
        stateSlots: Int? = null,
        kvDtype: DType? = null,
        cudaKernels: Boolean = false,
        stateDtype: DType = F32,
        prefillExpertActFp4: Boolean = false,
        prefillDenseActFp4: Boolean = false,
        sampling: Boolean = false,
        draftWindowedKv: List<WindowedKvPool> = emptyList(),
    ): DecodeModelShape {
        val unsupported = unsupportedFeatures()
        if (unsupported.isNotEmpty()) {
            throw JsonException(
                "HfDecoderConfig ($family): refused BY NAME, the decode graph does not " +
                    "implement: " + unsupported.distinct().take(8).joinToString("; ") +
                    if (unsupported.size > 8) "; and ${unsupported.size - 8} more" else "",
            )
        }
        return DecodeModelShape(
            vocabSize = vocabSize,
            hiddenSize = hiddenSize,
            numHeads = numHeads,
            numKvHeads = numKvHeads,
            headDim = headDim,
            draftHeadDim = dflash?.headDim ?: 0,
            draftNumHeads = dflash?.numHeads ?: 0,
            draftNumKvHeads = dflash?.numKvHeads ?: 0,
            numLayers = numLayers,
            numBlocks = numBlocks,
            blockSize = blockSize,
            dtype = dtype,
            kvDtype = if (kvQuant != null) io.tlaloc.core.I32 else kvDtype ?: dtype,
            kvQuant = kvQuant,
            windowedKv = windowedKv,
            linearState = if (linearLayers.isEmpty()) {
                null
            } else {
                linearStatePool(
                    stateSlots ?: throw JsonException(
                        "HfDecoderConfig ($family): the model has Gated DeltaNet layers $linearLayers, so its " +
                            "decode shape needs a number of state slots (stateSlots)",
                    ),
                    stateDtype,
                )
            },
            mtpDraftTokens = mtpDraftTokens,
            draftLayers = if (mtpDraftTokens > 0) dflash?.layers?.size ?: 0 else 0,
            pleState = ple?.let { p ->
                val layers = p.layers.filter { it < numLayers }
                if (layers.isEmpty()) {
                    null
                } else {
                    PleStatePool(layers, stateSlots!!, p.ngramSize, gatedResidual!!.streams * hiddenSize, p.denseConvKernel)
                }
            },
            indexerKeys = run {
                val chunked = indexer?.let { ix -> (0 until numLayers).filter { layer(it).indexer } } ?: emptyList()
                val tokenLevel = if (dsa != null) (0 until numLayers).filter { layer(it).mixer == TokenMixer.DSA } else emptyList()
                val layers = (chunked + tokenLevel).sorted().distinct()
                val dim = indexer?.headDim ?: dsa?.headDim
                if (layers.isEmpty() || dim == null) null else IndexerKeyPool(layers, dim, tokenLevel = tokenLevel)
            },
            // A layer with no mixer and no recurrent state (NemoChonk's dense-FFN-only
            // layers) keeps no pools.
            poollessLayers = (0 until numLayers).filter { layer(it).mixer == TokenMixer.NONE && it !in linearLayers }.toSet(),
            residualStreams = gatedResidual?.streams ?: 1,
            cudaKernels = cudaKernels,
            prefillExpertActFp4 = prefillExpertActFp4,
            prefillDenseActFp4 = prefillDenseActFp4,
            sampling = sampling,
            draftWindowedKv = draftWindowedKv,
            loopRes = loopRes,
        )
    }

    /**
     * Rings for a DFlash2 draft's layers (all of them sliding, [DFlash2Config.TRAINING_CONTEXT]
     * for a full one): one [WindowedKvPool] per distinct window, its layers the draft layers of
     * that window, [WindowedKvPool.trailingRows] the `mtpDraftTokens + 1` query rows. A ring is
     * long enough for a call of [prefillChunk] tokens (or a verify step) past the window, capped
     * at the pages of [maxContext]; a class whose ring would not wrap there is left out (its
     * layers keep full-history pages). [numBlocks] per class as [windowedKvPool] sizes it.
     * Empty without a speculative DFlash2 draft.
     */
    fun draftWindowedKvPools(
        blockSize: Int,
        maxContext: Int,
        fullNumBlocks: Int,
        prefillChunk: Int? = null,
        minSequences: Int = 1,
    ): List<WindowedKvPool> {
        val draft = dflash?.takeIf { mtpDraftTokens > 0 } ?: return emptyList()
        val trailing = mtpDraftTokens + 1
        val perCall = maxOf(prefillChunk ?: 0, trailing)
        val contextPages = (maxContext + blockSize - 1) / blockSize
        val sequences = (fullNumBlocks - 1 + contextPages - 1) / contextPages
        return draft.layers.indices.groupBy { draft.layers[it].slidingWindow!! }.toSortedMap().mapNotNull { (window, layers) ->
            val ring = (window - 1 + perCall + trailing + blockSize - 1) / blockSize
            if (ring >= contextPages) return@mapNotNull null
            WindowedKvPool(
                window = window,
                layers = layers,
                numBlocks = minOf(fullNumBlocks, 1 + maxOf(minSequences, sequences) * ring),
                ringPages = ring,
                trailingRows = trailing,
            )
        }
    }

    /**
     * The [WindowedKvPool] for this config's sliding-window layers, or null
     * when it has none: every sliding layer, the largest of their windows,
     * and a ring of [ringPages] pages (by default
     * [WindowedKvPool.defaultRingPages], capped at the pages of
     * [maxContext], beyond which a ring never wraps).
     *
     * With [prefillChunk] the default ring is long enough for a prefill call
     * of that many tokens past the window: `ceil((window - 1 + prefillChunk) /
     * blockSize)` pages when that is more than the default (still capped at
     * [maxContext]). A shorter ring would split each such call into calls of
     * at most `ringPages * blockSize - (window - 1)` tokens.
     *
     * [numBlocks] is the budget of each windowed pool. By default it holds as
     * many full rings as the full-history pool of [fullNumBlocks] pages holds
     * sequences of [maxContext] positions (rounded up), or [minSequences] rings
     * when that is more, and never more pages than that pool. A sequence never holds more windowed pages than full
     * ones, so a smaller budget can refuse a sequence the full pool would
     * take: the backend refuses it by name, as it does when the full pool
     * runs out.
     */
    fun windowedKvPool(
        blockSize: Int,
        maxContext: Int,
        fullNumBlocks: Int,
        ringPages: Int? = null,
        numBlocks: Int? = null,
        prefillChunk: Int? = null,
        minSequences: Int = 1,
    ): WindowedKvPool? {
        require(prefillChunk == null || prefillChunk >= 1) {
            "HfDecoderConfig.windowedKvPool: prefillChunk must be >= 1, got $prefillChunk"
        }
        val sliding = (0 until numLayers).filter { layer(it).attention == AttentionKind.SLIDING }
        if (sliding.isEmpty()) return null
        val window = sliding.maxOf { layer(it).slidingWindow!! }
        val contextPages = (maxContext + blockSize - 1) / blockSize
        // A verify step writes its drafts, and the next step reads back from before them.
        val perCall = maxOf(prefillChunk ?: 0, if (mtpDraftTokens > 0) mtpDraftTokens + 1 else 0)
        val forChunk = if (perCall == 0) 0 else (window - 1 + perCall + blockSize - 1) / blockSize
        val ring = ringPages
            ?: minOf(maxOf(WindowedKvPool.defaultRingPages(window, blockSize), forChunk), contextPages)
        val sequences = (fullNumBlocks - 1 + contextPages - 1) / contextPages
        return WindowedKvPool(
            window = window,
            layers = sliding,
            numBlocks = numBlocks ?: minOf(fullNumBlocks, 1 + maxOf(minSequences, sequences) * ring),
            ringPages = ring,
        )
    }

    companion object {
        /** Architectures some family claims. */
        val SUPPORTED_ARCHITECTURES: Set<String>
            get() = HfModelFamily.ALL.flatMap { it.architectures }.toSet()

        /**
         * Parse a `config.json`.
         *
         * The family comes from `architectures[0]`. [strictArchitecture] false
         * lets a caller read a config whose `architectures` names no family
         * (tiny-random test models, Llama-shaped derivatives); the family is
         * then taken from `model_type`, or Llama. The default refuses by
         * name, because a config that says `MixtralForCausalLM` has experts
         * no family has roles for. The key check applies either way.
         */
        fun parse(json: String, strictArchitecture: Boolean = true): HfDecoderConfig {
            val outer = parseJson(json) as? JsonObject
                ?: throw JsonException("HfDecoderConfig: config.json is not a JSON object")

            val arch = (outer["architectures"] as? JsonArray)
                ?.elements?.firstOrNull()
                ?.let { (it as? JsonString)?.value }
                ?: "<unstated>"
            val modelType = (outer["model_type"] as? JsonString)?.value ?: "<unstated>"
            val family = HfModelFamily.forArchitecture(arch)
                ?: if (strictArchitecture) {
                    throw JsonException(
                        "HfDecoderConfig: architectures[0] = '$arch' is not one of " +
                            "$SUPPORTED_ARCHITECTURES. Pass strictArchitecture=false only when " +
                            "you have checked that the parameter names and the arithmetic " +
                            "really are one of these families'",
                    )
                } else {
                    HfModelFamily.forModelType(modelType) ?: HfModelFamily.Llama
                }

            // A multimodal file: its own keys are checked against the
            // family's outer set, and the decoder config is the nested object.
            val nestedKey = family.textConfigKey
            val root = if (nestedKey == null) {
                outer
            } else {
                val unknownOuter = outer.fields.keys.filter { it !in family.outerKeys }.sorted()
                if (unknownOuter.isNotEmpty()) {
                    throw JsonException(
                        "HfDecoderConfig: config.json has key(s) " +
                            "${unknownOuter.joinToString { "'$it'" }} that the $family family " +
                            "neither reads nor knows to be inert. Refused by name",
                    )
                }
                (outer[nestedKey] as? JsonObject
                    ?: throw JsonException("HfDecoderConfig: config.json has no '$nestedKey' object")).also { nested ->
                    val outerHidden = (outer["hidden_size"] as? io.tlaloc.core.io.JsonNumber)?.value?.toInt()
                    val innerHidden = (nested["hidden_size"] as? io.tlaloc.core.io.JsonNumber)?.value?.toInt()
                    if (outerHidden != null && outerHidden != innerHidden) {
                        throw JsonException(
                            "HfDecoderConfig: config.json says hidden_size $outerHidden outside '$nestedKey' and " +
                                "$innerHidden inside it",
                        )
                    }
                }
            }
            val unknown = root.fields.keys.filter { it !in family.knownKeys }.sorted()
            if (unknown.isNotEmpty()) {
                throw JsonException(
                    "HfDecoderConfig: config.json has key(s) ${unknown.joinToString { "'$it'" }} " +
                        "that the $family family neither reads nor knows to be inert. Refused " +
                        "by name: an unread key can change the forward pass (a window, a " +
                        "scaling, a cap) and the model would serve and be wrong",
                )
            }

            val hidden = root.reqInt("hidden_size")
            val heads = root.reqInt("num_attention_heads")
            val numLayers = root.reqInt("num_hidden_layers")
            val ropeParams = root["rope_parameters"] as? JsonObject
            return HfDecoderConfig(
                architecture = arch,
                modelType = modelType,
                hiddenSize = hidden,
                intermediateSize = root.optInt("intermediate_size") ?: family.intermediateSize(root) ?: root.reqInt("intermediate_size"),
                numLayers = numLayers,
                numHeads = heads,
                numKvHeads = root.optInt("num_key_value_heads") ?: heads,
                headDim = root.optInt("head_dim") ?: run {
                    if (hidden % heads != 0) {
                        throw JsonException(
                            "HfDecoderConfig: config states no head_dim and hidden_size $hidden " +
                                "is not divisible by num_attention_heads $heads, so there is no " +
                                "quotient to fall back to",
                        )
                    }
                    hidden / heads
                },
                vocabSize = root.reqInt("vocab_size"),
                rmsNormEps = root.optDouble("rms_norm_eps") ?: 1e-6,
                ropeTheta = root.optDouble("rope_theta")
                    ?: (ropeParams?.get("rope_theta") as? JsonNumber)?.value
                    ?: 10000.0,
                maxPositionEmbeddings = root.optInt("max_position_embeddings") ?: 2048,
                tieWordEmbeddings = (root["tie_word_embeddings"] as? JsonBool)?.value ?: false,
                attentionBias = (root["attention_bias"] as? JsonBool)?.value ?: false,
                torchDtype = (root["torch_dtype"] as? JsonString)?.value
                    ?: (root["dtype"] as? JsonString)?.value
                    ?: (outer["torch_dtype"] as? JsonString)?.value
                    ?: (outer["dtype"] as? JsonString)?.value,
                ropeScalingType = ropeScalingTypeOf(root["rope_scaling"])
                    ?: ropeScalingTypeOf(ropeParams),
                family = family,
                hiddenAct = (root["hidden_act"] as? JsonString)?.value
                    ?: (root["hidden_activation"] as? JsonString)?.value
                    ?: "silu",
                mlpBias = (root["mlp_bias"] as? JsonBool)?.value ?: false,
                layers = family.layers(root, numLayers),
            ).let { family.refine(root, outer, it) }
        }

        /**
         * `rope_scaling` is null, absent, or an object. HF spelled the kind
         * `type` before transformers 4.43 and `rope_type` after; both are read
         * so an old checkpoint is refused as loudly as a new one.
         * `{"rope_type": "default"}` means no scaling.
         */
        private fun ropeScalingTypeOf(v: JsonValue?): String? {
            if (v == null || v == JsonNull) return null
            val o = v as? JsonObject ?: return null
            val kind = (o["rope_type"] as? JsonString)?.value
                ?: (o["type"] as? JsonString)?.value
                ?: "<unnamed>"
            return if (kind == "default") null else kind
        }

        private fun JsonObject.reqInt(key: String): Int =
            (this[key] as? JsonNumber)?.asInt("HfDecoderConfig: $key")
                ?: throw JsonException(
                    "HfDecoderConfig: config.json has no numeric '$key'; it is required to know " +
                        "the model's shape and there is no defensible default for it",
                )

        private fun JsonObject.optInt(key: String): Int? =
            (this[key] as? JsonNumber)?.asInt("HfDecoderConfig: $key")

        private fun JsonObject.optDouble(key: String): Double? = (this[key] as? JsonNumber)?.value
    }
}

/**
 * The HF parameter-name <-> [DecoderWeightRole] mapping, and the dims each
 * role must have. Pure string and integer arithmetic; no file, no tensor.
 */
object HfDecoderNames {

    /** The embedding table's name under the `model.` prefix; see [hfName] for other prefixes. */
    const val EMBED_TOKENS: String = "model.embed_tokens.weight"
    /** The final norm's name under the `model.` prefix; see [hfName] for other prefixes. */
    const val FINAL_NORM: String = "model.norm.weight"
    const val LM_HEAD: String = "lm_head.weight"

    /** The HF leaf spelling of each layer part, under `model.layers.N.`. */
    fun leaf(part: DecoderLayerPart, family: HfModelFamily = HfModelFamily.Llama): String =
        family.leaf(part)

    /** The full HF tensor name for a role. */
    fun hfName(role: DecoderWeightRole, family: HfModelFamily = HfModelFamily.Llama): String {
        // A family with its own spelling of the global tensors (NemoChonk's Megatron names).
        family.globalName(role)?.let { return it }
        return when (role) {
            DecoderWeightRole.EmbedTokens -> "${family.modelPrefix}embed_tokens.weight"
            DecoderWeightRole.FinalNorm -> "${family.modelPrefix}norm.weight"
            DecoderWeightRole.LmHead, DecoderWeightRole.DraftHead -> LM_HEAD
            is DecoderWeightRole.Layer -> "${family.modelPrefix}layers.${role.layer}.${family.leaf(role.part)}"
            is DecoderWeightRole.Mtp -> "$MTP_PREFIX${role.part.leaf}"
            is DecoderWeightRole.MtpLayer -> "${MTP_PREFIX}layers.0.${family.leaf(role.part)}"
            is DecoderWeightRole.Mixer -> "${family.modelPrefix}$MIXER_PREFIX${role.part.leaf}"
            // Megatron spelling; NemoChonk is the only family with a wide-residual readout.
            DecoderWeightRole.WideResidualReadout -> NemoChonkNames.READOUT
            is DecoderWeightRole.Draft -> "$DRAFT_PREFIX${role.part.leaf}"
            is DecoderWeightRole.DraftLayer -> "${DRAFT_PREFIX}layers.${role.layer}.${HfModelFamily.Qwen3.leaf(role.part)}"
            is DecoderWeightRole.LoopRes -> "$LOOPRES_PREFIX${role.part.leaf}"
            is DecoderWeightRole.LoopResQuery -> "$LOOPRES_PREFIX${if (role.up) "B_q" else "A_q"}.${role.site}"
        }
    }

    /** How [HfCheckpoint] names a DFlash2 draft's tensors, which sit in a checkpoint of their own. */
    const val DRAFT_PREFIX: String = "draft/"

    /** The final mix of gated residual streams, under the model prefix. */
    const val MIXER_PREFIX: String = "hyper_connection_mixer."

    /** The MTP head's tensors are at the checkpoint's top level, outside the language model. */
    const val MTP_PREFIX: String = "mtp."

    /** The LoopRes router's tensors, in the checkpoint's `loopres_adapter/adapter.safetensors`. */
    const val LOOPRES_PREFIX: String = "loopres."

    /**
     * The inverse of [hfName], or null when the name is not one this mapping
     * covers. Null is a fact, not a failure: a checkpoint may carry
     * `model.rotary_emb.inv_freq` (a derived buffer some vintages persist).
     */
    fun role(name: String, family: HfModelFamily = HfModelFamily.Llama): DecoderWeightRole? {
        when (name) {
            hfName(DecoderWeightRole.EmbedTokens, family) -> return DecoderWeightRole.EmbedTokens
            hfName(DecoderWeightRole.FinalNorm, family) -> return DecoderWeightRole.FinalNorm
            LM_HEAD -> return DecoderWeightRole.LmHead
            NemoChonkNames.READOUT -> return DecoderWeightRole.WideResidualReadout
        }
        if (name.startsWith(MTP_PREFIX)) {
            val rest = name.removePrefix(MTP_PREFIX)
            MtpPart.entries.firstOrNull { it.leaf == rest }?.let { return DecoderWeightRole.Mtp(it) }
            val leaf = rest.removePrefix("layers.0.").takeIf { it != rest } ?: return null
            return DecoderLayerPart.entries.firstOrNull { family.leaf(it) == leaf }?.let { DecoderWeightRole.MtpLayer(it) }
        }
        if (name.startsWith(LOOPRES_PREFIX)) {
            val rest = name.removePrefix(LOOPRES_PREFIX)
            LoopResPart.entries.firstOrNull { it.leaf == rest }?.let { return DecoderWeightRole.LoopRes(it) }
            val m = Regex("(A_q|B_q)\\.(\\d+)").matchEntire(rest) ?: return null
            return DecoderWeightRole.LoopResQuery(m.groupValues[2].toInt(), m.groupValues[1] == "B_q")
        }
        val mixerPrefix = "${family.modelPrefix}$MIXER_PREFIX"
        if (name.startsWith(mixerPrefix)) {
            return MixerPart.entries.firstOrNull { it.leaf == name.removePrefix(mixerPrefix) }?.let { DecoderWeightRole.Mixer(it) }
        }
        val layerPrefix = "${family.modelPrefix}layers."
        if (!name.startsWith(layerPrefix)) return null
        val rest = name.substring(layerPrefix.length)
        val dot = rest.indexOf('.')
        if (dot <= 0) return null
        val idx = rest.substring(0, dot).toIntOrNull() ?: return null
        if (idx < 0) return null
        val leaf = rest.substring(dot + 1)
        val part = DecoderLayerPart.entries.firstOrNull { family.leaf(it) == leaf } ?: return null
        return DecoderWeightRole.Layer(idx, part)
    }

    /**
     * Every role a decode graph of this config needs, in the graph's order:
     * embeddings, each layer's [DecoderLayerSpec.parts], the final norm and
     * the head. [DecoderWeightRole.LmHead] is listed under tied embeddings
     * too: the graph needs the role, and where its bytes come from is
     * HfCheckpoint's question.
     */
    fun roles(config: HfDecoderConfig): List<DecoderWeightRole> = buildList {
        add(DecoderWeightRole.EmbedTokens)
        for (l in 0 until config.numLayers) {
            for (p in config.layer(l).parts) add(DecoderWeightRole.Layer(l, p))
        }
        if (config.gatedResidual?.hasRetention == true) {
            // The wide residual reads its streams out through a learned readout, then norms.
            add(DecoderWeightRole.WideResidualReadout)
            add(DecoderWeightRole.FinalNorm)
        } else if (config.gatedResidual != null) {
            addAll(MixerPart.entries.map { DecoderWeightRole.Mixer(it) })
        } else {
            add(DecoderWeightRole.FinalNorm)
        }
        add(DecoderWeightRole.LmHead)
        config.loopRes?.let { addAll(loopResRoles(it)) }
        if (config.mtpDraftTokens > 0) addAll(if (config.dflash != null) draftRoles(config.dflash) else mtpRoles(config))
        if (config.mtpDraftHeadQuant != WeightQuant.NONE) add(DecoderWeightRole.DraftHead)
    }

    /**
     * The LoopRes router's roles: its five tensors, then each site's low-rank
     * query projections (with a query rank). The adapter stores them BF16;
     * staging widens them to F32, the dtype the router computes in.
     */
    fun loopResRoles(lr: LoopResConfig): List<DecoderWeightRole> = buildList {
        add(DecoderWeightRole.LoopRes(LoopResPart.NORM_KEY))
        if (lr.queryRank > 0) add(DecoderWeightRole.LoopRes(LoopResPart.NORM_QUERY))
        add(DecoderWeightRole.LoopRes(LoopResPart.K_LOOP))
        add(DecoderWeightRole.LoopRes(LoopResPart.W_PSEUDO))
        add(DecoderWeightRole.LoopRes(LoopResPart.REL_BIAS))
        if (lr.queryRank > 0) {
            for (s in 0 until lr.numSites) {
                add(DecoderWeightRole.LoopResQuery(s, up = false))
                add(DecoderWeightRole.LoopResQuery(s, up = true))
            }
        }
    }

    /** A DFlash2 draft's roles: its tensors, then its layers' parts. */
    fun draftRoles(draft: DFlash2Config): List<DecoderWeightRole> =
        DraftPart.entries.map { DecoderWeightRole.Draft(it) } +
            draft.layers.flatMapIndexed { l, spec -> spec.parts.map { DecoderWeightRole.DraftLayer(l, it) } }

    /** The MTP head's roles: its four tensors, then its layer's parts. */
    fun mtpRoles(config: HfDecoderConfig): List<DecoderWeightRole> =
        MtpPart.of(config.gatedResidual != null).map { DecoderWeightRole.Mtp(it) } +
            config.mtpLayerSpec.parts.map { DecoderWeightRole.MtpLayer(it) }

    /**
     * The dims a role's tensor must have in the file, given the config, in
     * HF's `[out_features, in_features]` Linear layout. On a GQA model K/V
     * (`[kvProjOut, hiddenSize]`) and gate/up (`[intermediate, hiddenSize]`)
     * tell that layout from its transpose; on a square model nothing does,
     * which is why the certification runs against real rectangular
     * checkpoints.
     */
    fun expectedDims(role: DecoderWeightRole, config: HfDecoderConfig): IntArray = when (role) {
        DecoderWeightRole.EmbedTokens -> intArrayOf(config.vocabSize, config.hiddenSize)
        DecoderWeightRole.FinalNorm -> intArrayOf(config.hiddenSize)
        DecoderWeightRole.WideResidualReadout -> {
            val g = config.gatedResidual ?: throw JsonException("HfDecoderNames: $role needs the config's gated residual streams")
            intArrayOf(g.streams)
        }
        DecoderWeightRole.LmHead -> intArrayOf(config.vocabSize, config.hiddenSize)
        DecoderWeightRole.DraftHead -> intArrayOf(config.draftVocab, config.hiddenSize)
        is DecoderWeightRole.Mtp -> {
            val d = config.hiddenSize
            val g = config.gatedResidual
            val w = (g?.streams ?: 1) * d
            when (role.part) {
                MtpPart.FC -> intArrayOf(d, 2 * d)
                MtpPart.FC_EMBEDDING, MtpPart.FC_HIDDEN -> intArrayOf(d, d)
                MtpPart.PRE_FC_NORM_HIDDEN, MtpPart.MIXER_NORM -> intArrayOf(w)
                MtpPart.MIXER_DOWN -> intArrayOf(g?.lowRank ?: 0, w)
                MtpPart.MIXER_UP -> intArrayOf(w, g?.lowRank ?: 0)
                else -> intArrayOf(d)
            }
        }
        is DecoderWeightRole.MtpLayer -> layerDims(role.part, config.mtpLayerSpec, config)
        is DecoderWeightRole.Draft -> {
            val dr = config.dflash ?: throw JsonException("HfDecoderNames: $role needs the config's DFlash2 draft")
            when (role.part) {
                DraftPart.FC -> intArrayOf(config.hiddenSize, dr.targetLayers.size * config.hiddenSize)
                DraftPart.HIDDEN_NORM, DraftPart.NORM -> intArrayOf(config.hiddenSize)
                DraftPart.SELECTOR_HIDDEN -> intArrayOf(dr.selectorRank, config.hiddenSize)
                DraftPart.SELECTOR_PREDECESSOR, DraftPart.SELECTOR_SUCCESSOR -> intArrayOf(config.vocabSize, dr.selectorRank)
            }
        }
        is DecoderWeightRole.DraftLayer -> {
            val dr = config.dflash ?: throw JsonException("HfDecoderNames: $role needs the config's DFlash2 draft")
            // The draft's own head dim and MLP intermediate (Qwen4: 128, 6144); a draft
            // config that states neither is read at the target's (the Ripple spelling).
            val dhd = if (dr.headDim > 0) dr.headDim else config.headDim
            val dint = if (dr.intermediateSize > 0) dr.intermediateSize else config.intermediateSize
            when (role.part) {
                DecoderLayerPart.ATTN_CONV_BASE, DecoderLayerPart.MLP_CONV_BASE -> intArrayOf(2, dr.convTaps, config.hiddenSize)
                DecoderLayerPart.ATTN_CONV_PROJ, DecoderLayerPart.MLP_CONV_PROJ ->
                    intArrayOf(2 * dr.convTaps * (config.hiddenSize / dr.convGroupSize), config.hiddenSize)
                DecoderLayerPart.Q_PROJ -> intArrayOf((if (dr.numHeads > 0) dr.numHeads else config.numHeads) * dhd, config.hiddenSize)
                DecoderLayerPart.K_PROJ, DecoderLayerPart.V_PROJ -> intArrayOf((if (dr.numKvHeads > 0) dr.numKvHeads else config.numKvHeads) * dhd, config.hiddenSize)
                DecoderLayerPart.O_PROJ -> intArrayOf(config.hiddenSize, (if (dr.numHeads > 0) dr.numHeads else config.numHeads) * dhd)
                DecoderLayerPart.Q_NORM, DecoderLayerPart.K_NORM -> intArrayOf(dhd)
                DecoderLayerPart.GATE_PROJ, DecoderLayerPart.UP_PROJ -> intArrayOf(dint, config.hiddenSize)
                DecoderLayerPart.DOWN_PROJ -> intArrayOf(config.hiddenSize, dint)
                else -> layerDims(role.part, dr.layers[role.layer], config)
            }
        }
        is DecoderWeightRole.Layer -> if (role.part == DecoderLayerPart.PLE_TABLE) {
            val p = config.ple ?: throw JsonException("HfDecoderNames: $role needs the config's PLE")
            intArrayOf(p.tableRows(p.layers.indexOf(role.layer)), p.headDim)
        } else {
            layerDims(role.part, config.layer(role.layer), config)
        }
        is DecoderWeightRole.Mixer -> {
            val g = config.gatedResidual ?: throw JsonException("HfDecoderNames: $role needs the config's gated residual streams")
            val w = g.streams * config.hiddenSize
            when (role.part) {
                MixerPart.NORM -> intArrayOf(w)
                MixerPart.DOWN -> intArrayOf(g.lowRank, w)
                MixerPart.UP -> intArrayOf(w, g.lowRank)
            }
        }
        is DecoderWeightRole.LoopRes -> {
            val lr = config.loopRes ?: throw JsonException("HfDecoderNames: $role needs the config's LoopRes adapter")
            val d = config.hiddenSize
            when (role.part) {
                LoopResPart.NORM_KEY, LoopResPart.NORM_QUERY -> intArrayOf(d)
                LoopResPart.K_LOOP -> intArrayOf(lr.keyIds, d)
                LoopResPart.W_PSEUDO -> intArrayOf(lr.passSlots, lr.numSites, d)
                LoopResPart.REL_BIAS ->
                    if (lr.numHeads == 1) intArrayOf(lr.numSites, lr.relSlots)
                    else intArrayOf(lr.numSites, lr.numHeads, lr.relSlots)
            }
        }
        is DecoderWeightRole.LoopResQuery -> {
            val lr = config.loopRes ?: throw JsonException("HfDecoderNames: $role needs the config's LoopRes adapter")
            val d = config.hiddenSize
            if (role.up) intArrayOf(d, lr.queryRank) else intArrayOf(lr.queryRank, d)
        }
    }

    private fun layerDims(part: DecoderLayerPart, spec: DecoderLayerSpec, config: HfDecoderConfig): IntArray {
        if (spec.mixer == TokenMixer.MLA || spec.hyperConnections) mlaDims(part, spec, config)?.let { return it }
        if (spec.wideResidual) nemoChonkDims(part, spec, config)?.let { return it }
        if (spec.gatedResidual) gatedResidualDims(part, config)?.let { return it }
        return when (part) {
            DecoderLayerPart.Q_PROJ -> intArrayOf(
                if (spec.queryGate) 2 * config.qProjOut else config.qProjOut,
                config.hiddenSize,
            )
            DecoderLayerPart.K_PROJ -> intArrayOf(config.kvProjOut, config.hiddenSize)
            DecoderLayerPart.V_PROJ -> intArrayOf(config.kvProjOut, config.hiddenSize)
            DecoderLayerPart.O_PROJ -> intArrayOf(config.hiddenSize, config.qProjOut)
            DecoderLayerPart.GATE_PROJ -> intArrayOf(config.intermediateSize, config.hiddenSize)
            DecoderLayerPart.UP_PROJ -> intArrayOf(config.intermediateSize, config.hiddenSize)
            DecoderLayerPart.DOWN_PROJ -> intArrayOf(config.hiddenSize, config.intermediateSize)
            DecoderLayerPart.INPUT_LAYERNORM -> intArrayOf(config.hiddenSize)
            DecoderLayerPart.POST_ATTENTION_LAYERNORM -> intArrayOf(config.hiddenSize)
            DecoderLayerPart.Q_NORM -> intArrayOf(config.headDim)
            DecoderLayerPart.K_NORM -> intArrayOf(config.headDim)
            DecoderLayerPart.ATTN_GATE_PROJ -> intArrayOf(config.qProjOut, config.hiddenSize)
            DecoderLayerPart.ATTENTION_OUTPUT_NORM -> intArrayOf(config.hiddenSize)
            DecoderLayerPart.FEEDFORWARD_OUTPUT_NORM -> intArrayOf(config.hiddenSize)
            DecoderLayerPart.VALUE_RES_LAMBDA -> intArrayOf(1)
            DecoderLayerPart.ROUTER, DecoderLayerPart.EXPERTS_GATE_UP, DecoderLayerPart.EXPERTS_DOWN,
            DecoderLayerPart.SHARED_GATE_PROJ, DecoderLayerPart.SHARED_UP_PROJ, DecoderLayerPart.SHARED_DOWN_PROJ,
            DecoderLayerPart.SHARED_EXPERT_GATE, DecoderLayerPart.ROUTER_BIAS -> moeDims(part, config)
            else -> {
                val la = config.linearAttention ?: throw JsonException(
                    "HfDecoderNames: ${part} needs the config's linear-attention dims",
                )
                when (part) {
                    DecoderLayerPart.IN_PROJ_QKV -> intArrayOf(la.convChannels, config.hiddenSize)
                    DecoderLayerPart.IN_PROJ_Z -> intArrayOf(la.valueWidth, config.hiddenSize)
                    DecoderLayerPart.IN_PROJ_B, DecoderLayerPart.IN_PROJ_A ->
                        intArrayOf(la.numValueHeads, config.hiddenSize)
                    DecoderLayerPart.CONV1D -> intArrayOf(la.convChannels, 1, la.convKernel)
                    DecoderLayerPart.DT_BIAS, DecoderLayerPart.A_LOG -> intArrayOf(la.numValueHeads)
                    DecoderLayerPart.LINEAR_NORM -> intArrayOf(la.valueHeadDim)
                    DecoderLayerPart.OUT_PROJ -> intArrayOf(config.hiddenSize, la.valueWidth)
                    else -> moeDims(part, config)
                }
            }
        }
    }

    /**
     * True when this role's file tensor is a Linear weight and therefore
     * stored as `[out, in]`, so a matmul against it needs `x @ W^T` or a
     * transpose at ingestion. False for the embedding table and the norm gains.
     */
    fun isTransposedLinear(role: DecoderWeightRole): Boolean = when (role) {
        DecoderWeightRole.EmbedTokens, DecoderWeightRole.FinalNorm, DecoderWeightRole.WideResidualReadout -> false
        DecoderWeightRole.LmHead, DecoderWeightRole.DraftHead -> true
        is DecoderWeightRole.Mtp -> role.part in setOf(MtpPart.FC, MtpPart.FC_EMBEDDING, MtpPart.FC_HIDDEN, MtpPart.MIXER_DOWN, MtpPart.MIXER_UP)
        is DecoderWeightRole.Draft -> role.part == DraftPart.FC || role.part == DraftPart.SELECTOR_HIDDEN
        is DecoderWeightRole.Layer, is DecoderWeightRole.MtpLayer, is DecoderWeightRole.DraftLayer -> {
            val part = role.layerPart!!
            !part.isVector && !part.isConvKernel && !part.isExperts && !part.isDraftConvBase && part != DecoderLayerPart.KV_B_PROJ &&
                part != DecoderLayerPart.PLE_TABLE
        }
        is DecoderWeightRole.Mixer -> role.part != MixerPart.NORM
        is DecoderWeightRole.LoopRes -> false
        is DecoderWeightRole.LoopResQuery -> true
    }

    /** The dims of a gated-residual layer's mixing, n-gram memory and indexer parts, else null. */
    private fun gatedResidualDims(part: DecoderLayerPart, config: HfDecoderConfig): IntArray? {
        val h = config.hiddenSize
        val g = config.gatedResidual ?: throw JsonException("HfDecoderNames: $part needs the config's gated residual streams")
        val w = g.streams * h
        return when (part) {
            DecoderLayerPart.ATTN_HC_NORM, DecoderLayerPart.MLP_HC_NORM -> intArrayOf(w)
            DecoderLayerPart.ATTN_HC_DOWN, DecoderLayerPart.MLP_HC_DOWN -> intArrayOf(g.lowRank, w)
            DecoderLayerPart.ATTN_HC_UP, DecoderLayerPart.MLP_HC_UP -> intArrayOf(w, g.lowRank)
            DecoderLayerPart.ATTN_HC_INJECT, DecoderLayerPart.MLP_HC_INJECT -> intArrayOf(g.streams, w)
            DecoderLayerPart.PLE_KEY_PROJ -> intArrayOf(w, config.ple!!.embedDim)
            DecoderLayerPart.PLE_VALUE_PROJ -> intArrayOf(h, config.ple!!.embedDim)
            DecoderLayerPart.PLE_NORM_KEY, DecoderLayerPart.PLE_NORM_QUERY, DecoderLayerPart.PLE_NORM_CONV -> intArrayOf(w)
            DecoderLayerPart.PLE_CONV1D -> intArrayOf(w, 1, config.ple!!.convKernel)
            DecoderLayerPart.INDEXER_QK_PROJ -> config.indexer!!.let { intArrayOf((it.heads + 1) * it.headDim, h) }
            DecoderLayerPart.INDEXER_Q_NORM, DecoderLayerPart.INDEXER_K_NORM -> intArrayOf(config.indexer!!.headDim)
            else -> null
        }
    }

    /**
     * The dims of NemoChonk's wide-residual / GDP / DSA / latent-MoE parts, else null.
     * The GDP projection/conv/norm shapes were verified against the real checkpoint's
     * tensor headers 2026-12-23 (conv kernels [C, K]; the gated-norm gain [Hv*Dv]).
     */
    private fun nemoChonkDims(part: DecoderLayerPart, spec: DecoderLayerSpec, config: HfDecoderConfig): IntArray? {
        val h = config.hiddenSize
        val streams = config.gatedResidual?.streams ?: 1
        val la = config.linearAttention
        val moe = config.moe
        val dsa = config.dsa
        return when (part) {
            DecoderLayerPart.WIDE_RES_ATTN_READ, DecoderLayerPart.WIDE_RES_ATTN_WRITE, DecoderLayerPart.WIDE_RES_ATTN_RETENTION,
            DecoderLayerPart.WIDE_RES_FFN_READ, DecoderLayerPart.WIDE_RES_FFN_WRITE, DecoderLayerPart.WIDE_RES_FFN_RETENTION,
            DecoderLayerPart.SHORTCUT_MOE_READ,
            -> intArrayOf(streams)
            DecoderLayerPart.INPUT_LAYERNORM, DecoderLayerPart.POST_ATTENTION_LAYERNORM,
            DecoderLayerPart.SHORTCUT_MOE_PRE_NORM,
            -> intArrayOf(h)
            // q is read once per token; k/v/beta carry the numHouseholder sub-step factor.
            DecoderLayerPart.GDP_Q_PROJ -> intArrayOf(la!!.numKeyHeads * la!!.keyHeadDim, h)
            DecoderLayerPart.GDP_K_PROJ -> intArrayOf(la!!.numKeyHeads * la!!.numHouseholder * la!!.keyHeadDim, h)
            DecoderLayerPart.GDP_V_PROJ -> intArrayOf(la!!.numValueHeads * la!!.numHouseholder * la!!.valueHeadDim, h)
            // The checkpoint stores the GDP conv kernels [C, K] (verified against the
            // real shards 2026-12-23; the fork's fused front checks (D, 4) too).
            DecoderLayerPart.GDP_Q_CONV1D -> intArrayOf(la!!.numKeyHeads * la!!.keyHeadDim, la!!.convKernel)
            DecoderLayerPart.GDP_K_CONV1D -> intArrayOf(la!!.numKeyHeads * la!!.numHouseholder * la!!.keyHeadDim, la!!.convKernel)
            DecoderLayerPart.GDP_V_CONV1D -> intArrayOf(la!!.numValueHeads * la!!.numHouseholder * la!!.valueHeadDim, la!!.convKernel)
            DecoderLayerPart.GDP_W_BETA -> intArrayOf(la!!.numValueHeads * la!!.numHouseholder, h)
            DecoderLayerPart.GDP_W_DECAY -> intArrayOf(la!!.numValueHeads, h)
            DecoderLayerPart.GDP_WO_GATE -> intArrayOf(la!!.numValueHeads * la!!.valueHeadDim, h)
            // The fork's RMSNormGated gain: one value per head-channel [Hv*Dv], the
            // reduction per head over Dv (checkpoint-verified: o_norm is [1536]).
            DecoderLayerPart.GDP_O_NORM -> intArrayOf(la!!.numValueHeads * la!!.valueHeadDim)
            DecoderLayerPart.GDP_A_LOG, DecoderLayerPart.GDP_DT_BIAS -> intArrayOf(la!!.numValueHeads)
            DecoderLayerPart.GDP_OUT_PROJ -> intArrayOf(h, la!!.numValueHeads * la!!.valueHeadDim)
            DecoderLayerPart.DSA_Q_INPUT_NORM, DecoderLayerPart.DSA_Q_INPUT_NORM_BIAS -> intArrayOf(h)
            DecoderLayerPart.DSA_WQ_B -> intArrayOf(dsa!!.heads * dsa!!.headDim, h)
            DecoderLayerPart.DSA_WK -> intArrayOf(dsa!!.headDim, h)
            DecoderLayerPart.DSA_WEIGHTS_PROJ -> intArrayOf(dsa!!.heads, h)
            DecoderLayerPart.DSA_K_NORM, DecoderLayerPart.DSA_K_NORM_BIAS -> intArrayOf(dsa!!.headDim)
            DecoderLayerPart.DSA_Q_PROJ -> intArrayOf(config.numHeads * config.headDim, h)
            DecoderLayerPart.DSA_K_PROJ, DecoderLayerPart.DSA_V_PROJ -> intArrayOf(config.numKvHeads * config.headDim, h)
            DecoderLayerPart.DSA_O_PROJ -> intArrayOf(h, config.numHeads * config.headDim)
            DecoderLayerPart.ROUTER -> intArrayOf(moe!!.numExperts, h)
            DecoderLayerPart.ROUTER_BIAS -> intArrayOf(moe!!.numExperts)
            DecoderLayerPart.ROUTED_EXPERT_DOWN_PROJ -> intArrayOf(moe!!.expertLatentDim!!, h)
            DecoderLayerPart.ROUTED_EXPERT_UP_PROJ -> intArrayOf(h, moe!!.expertLatentDim!!)
            DecoderLayerPart.ROUTED_EXPERT_NORM -> intArrayOf(moe!!.expertLatentDim!!)
            DecoderLayerPart.EXPERTS_GATE_UP -> intArrayOf(moe!!.numExperts, moe!!.expertIntermediate, moe!!.expertLatentDim!!)
            DecoderLayerPart.EXPERTS_DOWN -> intArrayOf(moe!!.numExperts, moe!!.expertLatentDim!!, moe!!.expertIntermediate)
            DecoderLayerPart.SHARED_UP_PROJ -> intArrayOf(moe!!.sharedIntermediate, h)
            DecoderLayerPart.SHARED_DOWN_PROJ -> intArrayOf(h, moe!!.sharedIntermediate)
            DecoderLayerPart.UP_PROJ -> intArrayOf(config.intermediateSize, h)
            DecoderLayerPart.DOWN_PROJ -> intArrayOf(h, config.intermediateSize)
            else -> null
        }
    }

    /** The dims of the parts of an MLA or hyper-connected layer that differ from the others', else null. */
    private fun mlaDims(part: DecoderLayerPart, spec: DecoderLayerSpec, config: HfDecoderConfig): IntArray? {
        val h = config.hiddenSize
        config.hyper?.let { hc ->
            when (part) {
                DecoderLayerPart.ATTN_HC_FN, DecoderLayerPart.FFN_HC_FN -> return intArrayOf(hc.mixOutputs, hc.streams * h)
                DecoderLayerPart.ATTN_HC_BASE, DecoderLayerPart.FFN_HC_BASE -> return intArrayOf(hc.mixOutputs)
                DecoderLayerPart.ATTN_HC_SCALE, DecoderLayerPart.FFN_HC_SCALE -> return intArrayOf(3)
                else -> {}
            }
        }
        if (spec.mixer != TokenMixer.MLA) return null
        val m = config.mla ?: throw JsonException("HfDecoderNames: $part needs the config's MLA dims")
        val heads = config.numHeads
        return when (part) {
            DecoderLayerPart.Q_A_PROJ -> intArrayOf(m.qLoraRank, h)
            DecoderLayerPart.Q_A_NORM -> intArrayOf(m.qLoraRank)
            DecoderLayerPart.Q_B_PROJ -> intArrayOf(heads * (m.nopeDim + m.ropeDim), m.qLoraRank)
            DecoderLayerPart.KV_A_PROJ -> intArrayOf(m.kvLoraRank + m.ropeDim, h)
            DecoderLayerPart.KV_A_NORM -> intArrayOf(m.kvLoraRank)
            DecoderLayerPart.KV_B_PROJ -> intArrayOf(heads * (m.nopeDim + m.valueDim), m.kvLoraRank)
            DecoderLayerPart.O_PROJ -> intArrayOf(h, heads * m.valueDim)
            else -> null
        }
    }

    private fun moeDims(part: DecoderLayerPart, config: HfDecoderConfig): IntArray {
        val m = config.moe ?: throw JsonException("HfDecoderNames: $part needs the config's experts")
        val h = config.hiddenSize
        return when (part) {
            DecoderLayerPart.ROUTER -> intArrayOf(m.numExperts, h)
            DecoderLayerPart.EXPERTS_GATE_UP -> intArrayOf(m.numExperts, 2 * m.expertIntermediate, h)
            DecoderLayerPart.EXPERTS_DOWN -> intArrayOf(m.numExperts, h, m.expertIntermediate)
            DecoderLayerPart.SHARED_GATE_PROJ, DecoderLayerPart.SHARED_UP_PROJ -> intArrayOf(m.sharedIntermediate, h)
            DecoderLayerPart.SHARED_DOWN_PROJ -> intArrayOf(h, m.sharedIntermediate)
            DecoderLayerPart.SHARED_EXPERT_GATE -> intArrayOf(1, h)
            DecoderLayerPart.ROUTER_BIAS -> intArrayOf(m.numExperts)
            else -> error("unreachable: $part")
        }
    }

    /**
     * True when [role] is staged quantized under [config]'s
     * [HfDecoderConfig.weightQuant]: a layer's Linear weight, and only when
     * quantization is on; and the drafts' head under
     * [HfDecoderConfig.mtpDraftHeadQuant]. The embedding table, the norms and
     * the head are never quantized.
     */
    fun isQuantized(role: DecoderWeightRole, config: HfDecoderConfig): Boolean = quantOf(role, config) != WeightQuant.NONE

    /** The format [role] is staged in: see [isQuantized]. */
    fun quantOf(role: DecoderWeightRole, config: HfDecoderConfig): WeightQuant = when {
        role == DecoderWeightRole.DraftHead -> config.mtpDraftHeadQuant
        role == DecoderWeightRole.LmHead -> config.headQuant
        role.layerPart == DecoderLayerPart.PLE_TABLE -> config.pleTableQuant
        role.layerPart !in QUANTIZED_PARTS -> WeightQuant.NONE
        (role is DecoderWeightRole.MtpLayer || role is DecoderWeightRole.DraftLayer) && config.mtpLayerQuant != null -> when {
            config.mtpLayerQuant != WeightQuant.NVFP4 -> config.mtpLayerQuant
            role.layerPart in NVFP4_PARTS -> WeightQuant.NVFP4
            else -> WeightQuant.FP8
        }
        // A DFlash2 draft is stored and served in the weight dtype, whatever the target's quantization.
        role is DecoderWeightRole.DraftLayer -> WeightQuant.NONE
        config.weightQuant != WeightQuant.NVFP4 -> config.weightQuant
        (role is DecoderWeightRole.Layer || role is DecoderWeightRole.MtpLayer) && role.layerPart in NVFP4_PARTS -> WeightQuant.NVFP4
        config.attentionQuant != null && role.layerPart in ATTENTION_PARTS -> config.attentionQuant
        else -> WeightQuant.FP8
    }

    /**
     * The layer parts [WeightQuant.NVFP4] stores as NVFP4: the MLP projections and the routed experts,
     * the MTP layer's too (rounded from the checkpoint's bf16 when it stores them so).
     */
    val NVFP4_PARTS: Set<DecoderLayerPart> = setOf(
        DecoderLayerPart.GATE_PROJ, DecoderLayerPart.UP_PROJ, DecoderLayerPart.DOWN_PROJ,
        DecoderLayerPart.SHARED_GATE_PROJ, DecoderLayerPart.SHARED_UP_PROJ, DecoderLayerPart.SHARED_DOWN_PROJ,
        DecoderLayerPart.EXPERTS_GATE_UP, DecoderLayerPart.EXPERTS_DOWN,
        DecoderLayerPart.Q_A_PROJ, DecoderLayerPart.Q_B_PROJ, DecoderLayerPart.KV_A_PROJ,
    )

    /** The attention projections, which [HfDecoderConfig.attentionQuant] applies to. */
    val ATTENTION_PARTS: Set<DecoderLayerPart> = setOf(
        DecoderLayerPart.Q_PROJ, DecoderLayerPart.K_PROJ, DecoderLayerPart.V_PROJ, DecoderLayerPart.O_PROJ, DecoderLayerPart.ATTN_GATE_PROJ,
    )

    /** The layer parts [WeightQuant] quantizes: the large projections. */
    val QUANTIZED_PARTS: Set<DecoderLayerPart> = setOf(
        DecoderLayerPart.Q_PROJ, DecoderLayerPart.K_PROJ, DecoderLayerPart.V_PROJ, DecoderLayerPart.O_PROJ,
        DecoderLayerPart.ATTN_GATE_PROJ, DecoderLayerPart.GATE_PROJ, DecoderLayerPart.UP_PROJ, DecoderLayerPart.DOWN_PROJ,
        DecoderLayerPart.IN_PROJ_QKV, DecoderLayerPart.IN_PROJ_Z, DecoderLayerPart.OUT_PROJ,
        DecoderLayerPart.SHARED_GATE_PROJ, DecoderLayerPart.SHARED_UP_PROJ, DecoderLayerPart.SHARED_DOWN_PROJ,
        DecoderLayerPart.EXPERTS_GATE_UP, DecoderLayerPart.EXPERTS_DOWN,
        DecoderLayerPart.ATTN_HC_DOWN, DecoderLayerPart.ATTN_HC_UP,
        DecoderLayerPart.MLP_HC_DOWN, DecoderLayerPart.MLP_HC_UP,
    )
}

/**
 * The LoopRes recurrent core of a qwen3_5 derivative (sabicap/sabi-noema-1.5:
 * Qwen3.8-27B with layers 16..47 run twice), read from the checkpoint's
 * `loopres_adapter/adapter_config.json` side-car.
 *
 * Layers [loopStart, loopEnd) — [numSuperblocks] superblocks of [SUPERBLOCK]
 * layers — run [numLoops] passes with the stock weights. Before every
 * superblock of a pass after the first, and once more at the pass exit
 * ([exitAttn]), a router REPLACES the hidden state with a per-token, per-head
 * softmax mixture over the banked hidden states: the prelude's output
 * ([includePrelude]), every superblock output of the passes within [window],
 * and the current pass's earlier superblock outputs. Each pass keeps its own
 * KV and Gated DeltaNet states (the adapter's `A_FULL` policy), so pass 2
 * never reads pass 1's cache.
 *
 * The router's query is a static pseudo-query plus a SiLU low-rank
 * token-conditioned correction ([queryRank]); its keys are the banked states
 * under a Gemma-style (`1 + w`) RMSNorm plus a learned per-slot offset
 * (`k_loop`); the logits add a per-site, per-head relative bias (`rel_bias`).
 * All of it in FP32, whatever the backbone's dtype. The shipped adapter has
 * `lora_rank = 0`: both passes run the stock layer weights, and the adapter
 * holds only the router's tensors.
 */
data class LoopResConfig(
    val loopStart: Int,
    val loopEnd: Int,
    val numLoops: Int = 2,
    /** The adapter's capacity: the router tensors are sized for this many passes. */
    val maxLoops: Int = 3,
    val numHeads: Int = 8,
    val queryRank: Int = 128,
    /** How many earlier passes' superblock outputs a router call reads; 0 reads all of them. */
    val window: Int = 2,
    val includePrelude: Boolean = true,
    /** The extra router call at site [numSuperblocks] that reads a pass's final hidden state. */
    val exitAttn: Boolean = true,
) {
    val numSuperblocks: Int get() = (loopEnd - loopStart) / SUPERBLOCK

    /** The router's sites: one per superblock, plus the exit's when [exitAttn]. */
    val numSites: Int get() = numSuperblocks + (if (exitAttn) 1 else 0)

    /** The pseudo-query's pass slots: `max(1, maxLoops - 1)`, indexed `min(pass - 2, slots - 1)`. */
    val passSlots: Int get() = maxOf(1, maxLoops - 1)

    /** Depth-slot key ids: the prelude's 0, then `1 + (pass - 1) * superblocks + superblock`. */
    val keyIds: Int get() = 1 + maxLoops * numSuperblocks

    /** Relative-bias slots: the prelude's 0, then `1 + lag * superblocks + superblock`. */
    val relSlots: Int get() = keyIds

    init {
        require(loopStart >= 0 && loopEnd > loopStart) {
            "LoopResConfig: loop range [$loopStart, $loopEnd) is empty or negative"
        }
        require((loopEnd - loopStart) % SUPERBLOCK == 0) {
            "LoopResConfig: the recurrent core [$loopStart, $loopEnd) is not a whole number of $SUPERBLOCK-layer superblocks"
        }
        require(numLoops in 2..maxLoops) {
            "LoopResConfig: num_loops $numLoops outside 2..max_loops $maxLoops (R=1 is the stock qwen3_5 path)"
        }
        require(numHeads >= 1 && queryRank >= 0 && window >= 0) {
            "LoopResConfig: non-positive heads/window or negative query rank in $this"
        }
    }

    /**
     * The source slots of the router call at ([passIdx], [siteIdx]): the bank
     * keys in mixture order, each one's `k_loop` row id and `rel_bias` slot id.
     * A port of the reference plugin's `_compute_static_sources` at
     * `superblock` granularity. Bank keys: `"pre"`, then `"$pass_$superblock"`.
     */
    fun sources(passIdx: Int, siteIdx: Int): Triple<List<String>, IntArray, IntArray> {
        require(passIdx in 2..numLoops && siteIdx in 0 until numSites) {
            "LoopResConfig.sources: pass $passIdx site $siteIdx outside 2..$numLoops / 0..${numSites - 1}"
        }
        val keys = ArrayList<String>()
        val kids = ArrayList<Int>()
        val rids = ArrayList<Int>()
        if (includePrelude) {
            keys += "pre"; kids += 0; rids += 0
        }
        val rStart = if (window == 0) 1 else maxOf(1, passIdx - window)
        for (rPrev in rStart until passIdx) {
            val lag = passIdx - rPrev
            for (sPrev in 0 until numSuperblocks) {
                keys += "${rPrev}_$sPrev"
                kids += minOf(1 + (rPrev - 1) * numSuperblocks + sPrev, keyIds - 1)
                rids += minOf(1 + lag * numSuperblocks + sPrev, relSlots - 1)
            }
        }
        if (siteIdx > 0) {
            val sUpper = if (siteIdx >= numSuperblocks) numSuperblocks else siteIdx
            for (sCur in 0 until sUpper) {
                keys += "${passIdx}_$sCur"
                kids += minOf(1 + (passIdx - 1) * numSuperblocks + sCur, keyIds - 1)
                rids += minOf(1 + sCur, relSlots - 1)
            }
        }
        return Triple(keys, kids.toIntArray(), rids.toIntArray())
    }

    companion object {
        /** Layers per superblock, fixed by the reference implementation. */
        const val SUPERBLOCK: Int = 4

        /** The side-car directory and files inside the checkpoint. */
        const val ADAPTER_DIR: String = "loopres_adapter"
        const val ADAPTER_CONFIG: String = "adapter_config.json"
        const val ADAPTER_WEIGHTS: String = "adapter.safetensors"

        /**
         * Every key the shipped adapter config carries. The training-only and
         * plugin-internal ones are known inert for a serving forward pass: the
         * router loads none of them (its `load_adapter_weights` reads only the
         * 23 tensors), and the LoRA ranks are zero.
         */
        private val KNOWN_KEYS: Set<String> = setOf(
            "loop_start", "loop_end", "num_loops", "max_loops",
            "mixer_type", "loopres_granularity", "loopres_window", "loopres_include_prelude",
            "loopres_query_rank", "loopres_exit_attn", "loopres_num_heads",
            "state_policy", "kv_policy",
            "lora_rank", "gate_lora_rank", "lora_alpha", "lora_dropout", "lora_targets",
            "per_pass_lora", "coda_lora_rank", "coda_lora_alpha", "unfreeze_core", "unfreeze_coda",
            "mixer_bottleneck", "use_parcae_anchor", "anchor_init", "pass_gate_init", "loopres_seq_prior",
            "attn_implementation", "lpt_local_window", "index_cache_k", "index_cache_sink",
            "index_cache_local", "xkv_rank",
        )

        /**
         * An `adapter_config.json`, checked against the backbone [target].
         * Strict like [HfDecoderConfig.parse]: a setting nobody reads may
         * change the forward pass, so anything beyond the implemented schedule
         * is refused by name.
         */
        fun parse(json: String, target: HfDecoderConfig): LoopResConfig {
            val root = parseJson(json) as? JsonObject
                ?: throw JsonException("LoopResConfig: adapter_config.json is not a JSON object")
            fun refuse(what: String): Nothing = throw JsonException("LoopResConfig: $what. Refused by name")
            val unknown = root.fields.keys.filter { it !in KNOWN_KEYS }.sorted()
            if (unknown.isNotEmpty()) {
                refuse("adapter_config.json has key(s) ${unknown.joinToString { "'$it'" }} that this reader neither reads nor knows to be inert")
            }
            fun int(key: String, default: Int): Int =
                (root[key] as? JsonNumber)?.asInt("LoopResConfig: $key") ?: default
            fun bool(key: String, default: Boolean): Boolean =
                (root[key] as? JsonBool)?.value ?: default
            fun str(key: String): String? = (root[key] as? JsonString)?.value
            if (str("mixer_type") != "loopres") refuse("mixer_type = '${str("mixer_type")}' is not 'loopres'")
            if (str("loopres_granularity") != "superblock") {
                refuse("loopres_granularity = '${str("loopres_granularity")}'; the router is implemented at 'superblock' granularity")
            }
            if (str("state_policy") != "A_FULL") refuse("state_policy = '${str("state_policy")}' is not 'A_FULL' (per-pass KV and DeltaNet states)")
            if (str("kv_policy") != "a_full") refuse("kv_policy = '${str("kv_policy")}' is not 'a_full'")
            for (key in listOf("lora_rank", "gate_lora_rank", "coda_lora_rank")) {
                if (int(key, 0) != 0) refuse("$key = ${int(key, 0)}; the LoopRes reader runs the stock weights on every pass (the shipped adapter has no layer LoRA)")
            }
            for (key in listOf("per_pass_lora", "unfreeze_core", "unfreeze_coda")) {
                if (bool(key, false)) refuse("$key = true; the LoopRes reader runs the stock weights on every pass")
            }
            val start = int("loop_start", 16)
            val end = int("loop_end", 48)
            if (end > target.numLayers) refuse("loop_end = $end is past the backbone's ${target.numLayers} layers")
            val heads = int("loopres_num_heads", 8)
            if (target.hiddenSize % heads != 0) {
                refuse("loopres_num_heads = $heads does not divide hidden_size ${target.hiddenSize}")
            }
            return LoopResConfig(
                loopStart = start,
                loopEnd = end,
                numLoops = int("num_loops", 2),
                maxLoops = int("max_loops", 3),
                numHeads = heads,
                queryRank = int("loopres_query_rank", 128),
                window = int("loopres_window", 2),
                includePrelude = bool("loopres_include_prelude", true),
                exitAttn = bool("loopres_exit_attn", true),
            )
        }
    }
}

/**
 * A DFlash2 draft (`DFlash2DraftModel`): a small decoder that proposes a block of tokens at
 * once, from the target's hidden states. See docs/work-log/ripple-plan.md.
 *
 * Context: at each position the target ran, its layers' outputs [targetLayers] (before the
 * final norm) are concatenated, mapped by `fc` and normalized; each draft layer projects that
 * to K and V (per-head norm on K, RoPE unless the layer is NoPE) in its KV pool.
 *
 * Draft: the query rows are the next token and a mask token per draft. They are not causal:
 * each attends to the context and to all the query rows, all of whose K and V are in the pool,
 * up to the block's end. A layer is
 *
 * ```
 *   x' = conv_a(norm(h))      attention(x')     h += conv_a'(attention)
 *   y' = conv_m(norm(h))      mlp(y')           h += conv_m'(mlp)
 * ```
 *
 * A conv is grouped along the channels and causal along the block: `kernel_projection` gives
 * each row and channel group a change to the [convTaps] coefficients of both of a side's kernels.
 *
 * Tokens: the mask rows' hidden states go through the target's LM head; the top
 * [selectorTopK] are scored with their predecessors through the low-rank selector, and a
 * walk from the next token takes the best edge at each step. The token table and head are
 * the target's; the embedding is not multiplied by the target's embed scale.
 */
data class DFlash2Config(
    val targetLayers: List<Int>,
    val convTaps: Int,
    val convGroupSize: Int,
    val maskTokenId: Int,
    val selectorRank: Int,
    val selectorTopK: Int,
    /** One spec per draft layer. */
    val layers: List<DecoderLayerSpec>,
    /**
     * `is_causal`: each query row attends up to its own position (the Qwen4
     * drafter), not to the block's end (Ripple's non-causal block).
     */
    val causal: Boolean = false,
    /** The draft's own head_dim (Qwen4: 128, the target's is 256; Ripple: the target's). */
    val headDim: Int = 0,
    /** The draft's own head counts (the stock Qwen3.8 drafter: 32/8); 0 reads the target's. */
    val numHeads: Int = 0,
    val numKvHeads: Int = 0,
    /** The draft's rotary width: its head_dim times its partial_rotary_factor, or the target's rotaryDim when the draft states none. */
    val rotaryDim: Int = 0,
    /** The draft's own MLP intermediate (Qwen4: 6144; Ripple: the target's). */
    val intermediateSize: Int = 0,
    /** `use_gemma_norm`: whether the draft's RMSNorms use `1 + w` gain (Qwen4 drafter: false). */
    val useGemmaNorm: Boolean = false,
) {
    init {
        require(targetLayers.isNotEmpty() && layers.isNotEmpty() && convTaps >= 1 && convGroupSize >= 1 && selectorRank >= 1 && selectorTopK >= 1) {
            "DFlash2Config: empty or non-positive settings in $this"
        }
    }

    companion object {
        /**
         * The draft was trained on rows of this many tokens, so a full-attention draft
         * layer reads no further back than this. Bounds what it reads at long contexts.
         */
        const val TRAINING_CONTEXT: Int = 16384

        private const val SLIDING_ATTENTION = "sliding_attention"
        private const val FULL_ATTENTION = "full_attention"

        private val DRAFT_SETTINGS = setOf(
            "block_size", "conv_group_size", "conv_kernel_size", "mask_token_id", "selector_rank",
            "selector_top_k", "target_layer_ids",
            // The Qwen4 drafter's extras (SGLang's dflash_utils defaults), inert at these values.
            "attention_mode", "mask_token", "num_target_layers", "output_multiplier",
            "final_logit_softcapping", "projector_type", "attention_sink_bias", "attention_value_scale",
        )

        /**
         * A draft's `config.json`, checked against its [target]. Strict like
         * [HfDecoderConfig.parse]: a `dflash_config` setting nobody reads may change the drafts,
         * and a draft must have the target's shape, whose table and head it reads.
         */
        fun parse(json: String, target: HfDecoderConfig): DFlash2Config {
            val root = parseJson(json) as? JsonObject ?: throw JsonException("DFlash2Config: config.json is not a JSON object")
            fun refuse(what: String): Nothing = throw JsonException("DFlash2Config: $what. Refused by name")
            val arch = ((root["architectures"] as? JsonArray)?.elements?.firstOrNull() as? JsonString)?.value
            if (arch != "DFlash2DraftModel") refuse("architectures[0] = '$arch' is not DFlash2DraftModel")
            fun int(o: JsonObject, key: String): Int =
                (o[key] as? JsonNumber)?.asInt("DFlash2Config: $key") ?: refuse("no numeric '$key'")
            val settings = root["dflash_config"] as? JsonObject ?: refuse("no dflash_config")
            (settings.fields.keys - DRAFT_SETTINGS).sorted().takeIf { it.isNotEmpty() }?.let { refuse("dflash_config has unread settings $it") }
            // The Qwen4 drafter's extras, inert at SGLang's defaults; a non-default is refused.
            val attentionMode = settings["attention_mode"]
            if (attentionMode != null && attentionMode !is JsonNull && (attentionMode as? JsonString)?.value != "gqa") {
                refuse("attention_mode = $attentionMode, only gqa is read")
            }
            val multiplier = (settings["output_multiplier"] as? JsonNumber)?.value ?: 1.0
            if (multiplier != 1.0) refuse("output_multiplier = $multiplier, the drafts are not scaled")
            for (key in listOf("final_logit_softcapping", "projector_type", "attention_value_scale")) {
                if (settings[key].let { it != null && it !is JsonNull }) refuse("$key = ${settings[key]}, not read")
            }
            if ((settings["attention_sink_bias"] as? JsonBool)?.value == true) refuse("attention_sink_bias = true")
            val maskToken = settings["mask_token"]
            if (maskToken != null && maskToken !is JsonNull && (maskToken as? JsonString)?.value.isNullOrEmpty()) {
                refuse("mask_token = $maskToken, not a non-empty string")
            }
            for ((key, want) in listOf(
                "hidden_size" to target.hiddenSize, "vocab_size" to target.vocabSize,
            )) {
                if (int(root, key) != want) refuse("$key = ${int(root, key)}, the target's is $want")
            }
            // The stock Qwen3.8 drafter omits draft_vocab_size: it drafts the target's vocab.
            val draftVocab = (root["draft_vocab_size"] as? JsonNumber)?.asInt("DFlash2Config: draft_vocab_size") ?: target.vocabSize
            if (draftVocab != target.vocabSize) refuse("draft_vocab_size = $draftVocab, the target's is ${target.vocabSize}")
            // The draft's own head dim and MLP intermediate (Ripple happens to share the
            // target's; Qwen4's are 128 and 6144 against 256 and 512). A MoE target's draft
            // head_dim is hidden/heads, SGLang's own derivation.
            val draftHeadDim = int(root, "head_dim")
            if (draftHeadDim < 2 || draftHeadDim % 2 != 0) refuse("head_dim = $draftHeadDim is not a positive even number")
            if (int(root, "intermediate_size") < 1) refuse("intermediate_size = ${int(root, "intermediate_size")}")
            if (target.moe != null && draftHeadDim != target.hiddenSize / target.numHeads) {
                refuse("head_dim = $draftHeadDim, hidden_size / num_attention_heads is ${target.hiddenSize / target.numHeads}")
            }
            // The draft's rotary width: its own partial_rotary_factor when stated (Qwen4: 1.0),
            // else the target's rotaryDim (the spelling the Ripple draft was read with).
            val partial = (root["partial_rotary_factor"] as? JsonNumber)?.value
            if (partial != null && (partial <= 0.0 || partial > 1.0)) refuse("partial_rotary_factor = $partial")
            // A draft that states its own head_dim but no partial_rotary_factor rotates
            // the whole head when that head_dim differs from the target's (the Qwen3
            // drafter spelling: 128 against 256); one whose head_dim matches the target's
            // reads the target's rotary width (the Ripple spelling).
            val draftRotaryDim = if (partial != null) (draftHeadDim * partial).toInt()
                else if (draftHeadDim > 0 && draftHeadDim != target.headDim) draftHeadDim
                else target.rotaryDim
            if (draftRotaryDim < 2 || draftRotaryDim % 2 != 0) refuse("the draft's rotary width $draftRotaryDim is not a positive even number")
            // num_target_layers is optional (SGLang reads it as nullable); when given, the target's.
            for (o in listOf(root, settings)) {
                val ntl = o["num_target_layers"]
                if (ntl != null && ntl !is JsonNull && (ntl as? JsonNumber)?.asInt("DFlash2Config: num_target_layers") != target.numLayers) {
                    refuse("num_target_layers = $ntl, the target has ${target.numLayers}")
                }
            }
            val causal = (root["is_causal"] as? JsonBool)?.value ?: refuse("no is_causal")
            val useGemmaNorm = (root["use_gemma_norm"] as? JsonBool)?.value ?: false
            if ((root["attention_bias"] as? JsonBool)?.value == true) refuse("attention_bias = true")
            // The stock Qwen3.8 drafter spells rope_theta under rope_parameters (HF 5.x).
            val theta = (root["rope_theta"] as? JsonNumber)?.value
                ?: ((root["rope_parameters"] as? JsonObject)?.get("rope_theta") as? JsonNumber)?.value
                ?: target.ropeTheta
            if (theta != target.ropeTheta) refuse("rope_theta = $theta, the target's is ${target.ropeTheta}")
            val hiddenAct = (root["hidden_act"] as? JsonString)?.value
            if (hiddenAct != "silu") refuse("hidden_act = '$hiddenAct'")
            val numLayers = int(root, "num_hidden_layers")
            val types = (root["layer_types"] as? JsonArray)?.elements?.map { (it as? JsonString)?.value } ?: refuse("no layer_types")
            if (types.size != numLayers) refuse("layer_types has ${types.size} entries for $numLayers layers")
            val nope = (root["no_rope_layers"] as? JsonArray)?.elements?.map { (it as JsonNumber).asInt("DFlash2Config: no_rope_layers") }.orEmpty().toSet()
            val window = int(root, "sliding_window")
            val base = DecoderLayerSpec(qkNorm = true, draftConv = true)
            val layers = types.mapIndexed { l, t ->
                val rope = l !in nope
                when (t) {
                    SLIDING_ATTENTION -> base.copy(attention = AttentionKind.SLIDING, slidingWindow = window, rope = rope)
                    FULL_ATTENTION -> base.copy(attention = AttentionKind.SLIDING, slidingWindow = TRAINING_CONTEXT, rope = rope)
                    else -> refuse("layer_types[$l] = '$t'")
                }
            }
            val targets = (settings["target_layer_ids"] as? JsonArray)?.elements?.map { (it as JsonNumber).asInt("DFlash2Config: target_layer_ids") }
                ?: refuse("no target_layer_ids")
            if (targets != targets.sorted().distinct() || targets.any { it !in 0 until target.numLayers }) {
                refuse("target_layer_ids $targets are not ascending layers of the target's ${target.numLayers}")
            }
            if (target.gatedResidual != null && targets.any { it + 1 >= target.numLayers }) {
                refuse("target_layer_ids $targets need layer l + 1 < ${target.numLayers} for gated-residual capture")
            }
            val group = int(settings, "conv_group_size")
            if (target.hiddenSize % group != 0) refuse("conv_group_size $group does not divide hidden_size ${target.hiddenSize}")
            return DFlash2Config(
                targetLayers = targets,
                convTaps = int(settings, "conv_kernel_size"),
                convGroupSize = group,
                maskTokenId = int(settings, "mask_token_id"),
                selectorRank = int(settings, "selector_rank"),
                selectorTopK = int(settings, "selector_top_k"),
                layers = layers,
                causal = causal,
                headDim = draftHeadDim,
                numHeads = int(root, "num_attention_heads"),
                numKvHeads = int(root, "num_key_value_heads"),
                rotaryDim = draftRotaryDim,
                intermediateSize = int(root, "intermediate_size"),
                useGemmaNorm = useGemmaNorm,
            )
        }
    }
}

/** The dims of a Gated DeltaNet layer (`linear_*` keys of a Qwen3.5 config). */
data class LinearAttentionConfig(
    val numKeyHeads: Int,
    val numValueHeads: Int,
    val keyHeadDim: Int,
    val valueHeadDim: Int,
    val convKernel: Int,
    /**
     * NemoChonk's Gated DeltaProduct: the delta rule run this many times per token
     * (`gdp.num_householder`), via [io.tlaloc.ir.inference.gatedDeltaProduct]'s token
     * expansion. 1 = a plain Gated DeltaNet (one update per token).
     */
    val numHouseholder: Int = 1,
) {
    init {
        require(numKeyHeads >= 1 && numValueHeads % numKeyHeads == 0) {
            "LinearAttentionConfig: linear_num_key_heads $numKeyHeads must divide linear_num_value_heads $numValueHeads"
        }
        require(keyHeadDim >= 1 && valueHeadDim >= 1 && convKernel >= 2) {
            "LinearAttentionConfig: head dims >= 1 and conv kernel >= 2, got $keyHeadDim/$valueHeadDim/$convKernel"
        }
        require(numHouseholder >= 1) { "LinearAttentionConfig: numHouseholder >= 1, got $numHouseholder" }
    }

    /** `Hk * Dk`: the width of q and of k. */
    val keyWidth: Int get() = numKeyHeads * keyHeadDim

    /** `Hv * Dv`: the width of v, of the gate and of the output. */
    val valueWidth: Int get() = numValueHeads * valueHeadDim

    /** The conv's channels: q, k and v, `2 Hk Dk + Hv Dv`. */
    val convChannels: Int get() = 2 * keyWidth + valueWidth
}

/** The experts of a mixture-of-experts MLP (`num_experts`, `num_experts_per_tok`, ... of a Qwen3.5-MoE config). */
data class MoeConfig(
    val numExperts: Int,
    val topK: Int,
    val expertIntermediate: Int,
    val sharedIntermediate: Int,
    /** How the router's logits choose and weigh experts. */
    val routing: MoeRouting = MoeRouting.SOFTMAX,
    /** The routed experts' weights are multiplied by this (`routed_scaling_factor`). */
    val routedScale: Double = 1.0,
    /**
     * NemoChonk's latent MoE: the routed experts run in an [expertLatentDim] bottleneck
     * (`routed_expert_down_proj` hidden→latent, experts, `routed_expert_norm` +
     * `routed_expert_up_proj` latent→hidden). null = experts run in the hidden space.
     */
    val expertLatentDim: Int? = null,
    /** The routed experts' activation: SwiGLU (gate+up) or NemoChonk's squared-ReLU (up only). */
    val activation: MoeActivation = MoeActivation.SWIGLU,
    /** The squared-ReLU soft-clamp scale (`squared_relu_tanh_clamp_scale`). */
    val clamp: Double = 16.0,
    /** NemoChonk's shortcut MoE path (`shortcut_moe_pos1`). */
    val shortcutMoe: Boolean = false,
) {
    init {
        require(numExperts >= 1 && topK in 1..numExperts && expertIntermediate >= 1 && sharedIntermediate >= 1) {
            "MoeConfig: $numExperts experts, top $topK, intermediate $expertIntermediate, shared $sharedIntermediate"
        }
        require(expertLatentDim == null || expertLatentDim >= 1) { "MoeConfig: expertLatentDim $expertLatentDim" }
        require(clamp > 0.0) { "MoeConfig: clamp $clamp" }
    }
}

/** The routed experts' activation. */
enum class MoeActivation {
    /** `silu(gate) * up` (gate+up fused), the default. */
    SWIGLU,

    /** NemoChonk: `relu(clamp·tanh(x/clamp))²` over the up projection only (no gate). */
    SQUARED_RELU_CLAMPED,
}

/** How a mixture of experts routes. */
enum class MoeRouting {
    /** `softmax(logits)`, the top k, renormalized (Qwen3.5-MoE). */
    SOFTMAX,

    /**
     * `s = sigmoid(logits)`; the top k of `s + bias` ([DecoderLayerPart.ROUTER_BIAS]); the weights
     * are their `s`, normalized to sum 1 and times [MoeConfig.routedScale] (DeepSeek-V3's noaux_tc).
     */
    SIGMOID_BIAS,

    /**
     * NemoChonk: the top k of `logits + bias` (logit space, [DecoderLayerPart.ROUTER_BIAS]); the
     * weights are the **unbiased** `sigmoid(logits)` at the chosen ids, normalized to sum 1 and
     * times [MoeConfig.routedScale] (`route_logit_space`, NORMALIZED_SIGMOID).
     */
    LOGIT_BIAS,
}

/**
 * Multi-head latent attention (DeepSeek-V3): queries through a low-rank
 * latent, keys and values through a shared [kvLoraRank] latent plus one
 * [ropeDim]-wide rope key. The KV pool holds the latent and the rope key
 * ([poolDim] values per token, one "KV head"); attention runs in the latent
 * (each head's nope query mapped through its key block of
 * [DecoderLayerPart.KV_B_PROJ], its output back through its value block).
 */
data class MlaConfig(
    val qLoraRank: Int,
    val kvLoraRank: Int,
    val nopeDim: Int,
    val ropeDim: Int,
    val valueDim: Int,
    /** The rope frequencies, one per pair of rope dims (YaRN-blended for a YaRN config). */
    val invFreq: List<Double>,
    /** The softmax scale: `(nope + rope)^-1/2`, times YaRN's mscale squared. */
    val scale: Double,
) {
    init {
        require(qLoraRank >= 1 && kvLoraRank >= 1 && nopeDim >= 1 && ropeDim % 2 == 0 && valueDim >= 1) {
            "MlaConfig: q_lora_rank $qLoraRank, kv_lora_rank $kvLoraRank, nope $nopeDim, rope $ropeDim, v $valueDim"
        }
        require(invFreq.size == ropeDim / 2) { "MlaConfig: ${invFreq.size} rope frequencies for $ropeDim rope dims" }
    }

    /** Values per token in the KV pool: the latent, then the rope key. */
    val poolDim: Int get() = kvLoraRank + ropeDim
}

/**
 * Hyper-connections ([streams] residual streams): before each sublayer, a
 * map of the gainless-RMS-normalized streams gives the weights the sublayer
 * reads them with, the weights its output is added to each with, and a
 * [streams] x [streams] mixing of them, made doubly stochastic by
 * [sinkhornIters] Sinkhorn iterations of its exponentiated, clamped logits.
 */
data class HyperConnectionConfig(
    val streams: Int,
    val sinkhornIters: Int,
    val eps: Double,
    val clampMin: Double,
    val clampMax: Double,
) {
    /** Outputs of the mixing map: pre and post weights per stream, and the mixing matrix. */
    val mixOutputs: Int get() = (2 + streams) * streams
}

/**
 * Gated residual streams (Qwen4-Exp's hyper-connections): the hidden state is
 * [streams] copies of the embedding. Before the token mixer and before the
 * MLP, each stream is RMS-normalized on its own (`1 + w` gains over all of
 * them), `m = sigmoid(up(silu(down(normed) / n)))` weighs them, and the
 * sublayer's input is the mean over streams of `m * normed`; its output is
 * added to stream `i` times `2 sigmoid(inject(normed) / n)[i]`. `down` is of
 * rank [lowRank]. A final mix of the same form, without the injection, is
 * the head's input.
 */
data class GatedResidualConfig(
    val streams: Int,
    val lowRank: Int = 0,
    /**
     * NemoChonk's wide-residual retention (forget) gate: each stream's writer carries a
     * `retention_logit` decaying the stream (`residual.wide_residual.retention`). null = no
     * retention (Qwen4-Exp's gated residual). [retentionInit] is the init (0.999),
     * [retentionMaxForget] the max forget (0.1). NemoChonk's reader/writer are direct
     * per-stream logits (no low-rank down/up), so [lowRank] is 0 for it.
     */
    val retentionInit: Double? = null,
    val retentionMaxForget: Double? = null,
) {
    init {
        require(streams >= 2 && (lowRank >= 1 || retentionInit != null)) {
            "GatedResidualConfig: $streams streams of rank $lowRank (lowRank >= 1, or retention for NemoChonk's direct reader/writer)"
        }
        require((retentionInit == null) == (retentionMaxForget == null)) {
            "GatedResidualConfig: retentionInit and retentionMaxForget must be set together"
        }
    }

    /** Whether this is NemoChonk's wide residual with a retention gate. */
    val hasRetention: Boolean get() = retentionInit != null
}

/**
 * The n-gram memory (Qwen4-Exp's PLE, `Qwen4ExpTextPLELayer`) of the layers
 * [layers] (zero-indexed): each token's last 2 to [ngramSize] tokens (an eos
 * ends the history before it) hashed into [heads] rows of a table, which
 * together are an [embedDim]-wide embedding; its key per stream and its value
 * are projected from it, the value gated per stream by `sigmoid` of a signed
 * square root of the key's agreement with the normalized stream, and added to
 * the streams with a dilated depthwise conv of its normalized form (kernel
 * [convKernel], dilation [ngramSize]).
 *
 * The hash: `multipliers(pleIndex)` from splitmix64 of the seed, each head's
 * table a distinct prime of rows at least [vocabBase], the heads' rows
 * consecutive and padded to a multiple of [vocabDivisor], as transformers'
 * `Qwen4ExpTextNGramEmbedding` computes them.
 */
data class PleConfig(
    val layers: List<Int>,
    val embedDim: Int,
    val convKernel: Int,
    val ngramSize: Int,
    val headsPerNgram: Int,
    val eosTokenId: Int,
    val vocabBase: Long,
    val vocabDivisor: Int,
    val seed: Long,
    val unigramVocab: Int,
) {
    init {
        require(layers.isNotEmpty() && ngramSize >= 2 && headsPerNgram >= 1 && convKernel >= 1) { "PleConfig: $this" }
        require(embedDim % heads == 0) { "PleConfig: ple_embed_dim $embedDim is not divisible by its $heads n-gram heads" }
    }

    /** Hashed rows per token: [headsPerNgram] for each order 2..[ngramSize]. */
    val heads: Int get() = (ngramSize - 1) * headsPerNgram

    /** Each head's row width. */
    val headDim: Int get() = embedDim / heads

    /** The conv's dilation. */
    val dilation: Int get() = ngramSize

    /** The conv as an undilated causal conv: its taps `dilation` apart, zeros between. */
    val denseConvKernel: Int get() = (convKernel - 1) * dilation + 1

    /** Each head's n-gram order: [headsPerNgram] heads of order 2, then of 3, ... */
    val orders: List<Int> get() = List(heads) { 2 + it / headsPerNgram }

    /** The hash multipliers of the [pleIndex]-th PLE layer, one per token of the history. */
    fun multipliers(pleIndex: Int): List<Long> {
        val multiplierMax = Long.MAX_VALUE / maxOf(unigramVocab, 1)
        val halfBound = maxOf(1L, multiplierMax / 2).toULong()
        val baseSeed = (seed + PRIME_1 * pleIndex).toULong()
        return List(ngramSize) { i -> (2UL * (splitmix64(baseSeed + SPLITMIX_GAMMA * (i + 1).toULong()) % halfBound) + 1UL).toLong() }
    }

    /** Each head's table size: consecutive primes from [vocabBase] on, the earlier PLE layers' heads taking the first. */
    fun moduli(pleIndex: Int): List<Long> {
        val out = ArrayList<Long>(heads)
        var prime = vocabBase - 1
        // The (g + 1)-th prime at or after vocabBase for head g = pleIndex * heads + h.
        repeat(pleIndex * heads) { prime = nextPrime(prime) }
        repeat(heads) { prime = nextPrime(prime); out += prime }
        return out
    }

    /** Each head's first row in the layer's table. */
    fun offsets(pleIndex: Int): List<Long> = moduli(pleIndex).runningFold(0L) { a, m -> a + m }.dropLast(1)

    /** The rows of the [pleIndex]-th layer's table: its heads' sizes summed, padded to [vocabDivisor]. */
    fun tableRows(pleIndex: Int): Int {
        val total = moduli(pleIndex).sum()
        val padded = (total + vocabDivisor - 1) / vocabDivisor * vocabDivisor
        require(padded <= Int.MAX_VALUE) { "PleConfig: a table of $padded rows" }
        return padded.toInt()
    }

    companion object {
        private const val PRIME_1 = 10007L
        private val SPLITMIX_GAMMA = 0x9E3779B97F4A7C15UL

        private fun splitmix64(v: ULong): ULong {
            var x = v + SPLITMIX_GAMMA
            x = (x xor (x shr 30)) * 0xBF58476D1CE4E5B9UL
            x = (x xor (x shr 27)) * 0x94D049BB133111EBUL
            return x xor (x shr 31)
        }

        private fun isPrime(n: Long): Boolean {
            if (n < 2) return false
            if (n % 2 == 0L) return n == 2L
            var d = 3L
            while (d * d <= n) {
                if (n % d == 0L) return false
                d += 2
            }
            return true
        }

        private fun nextPrime(after: Long): Long {
            var p = after + 1
            while (!isPrime(p)) p++
            return p
        }
    }
}

/**
 * Query-selective sparse attention (Qwen4-Exp's indexer): [heads] query
 * heads and one key head of [headDim] each, from the layer's input. A row
 * attends only to the chunks of [chunk] positions whose pooled keys score
 * highest, [budget] / [chunk] of them, and to the incomplete chunk at its end
 * ([io.tlaloc.ir.OpKind.INDEXER_TOPK]). A context of at most `budget + chunk -
 * 1` positions keeps every chunk.
 */
data class IndexerConfig(val heads: Int, val headDim: Int, val budget: Int, val chunk: Int) {
    init {
        require(heads >= 1 && headDim >= 1 && chunk >= 1 && budget >= chunk && budget % chunk == 0) { "IndexerConfig: $this" }
    }

    /** The complete chunks a row keeps. */
    val topK: Int get() = budget / chunk

    /** The longest context in which every chunk is kept. */
    val denseContext: Int get() = budget + chunk - 1
}

/**
 * NemoChonk's DeepSeek-V3.2-style sparse attention ([TokenMixer.DSA]): an indexer with
 * [heads] query heads of [headDim] (from `wq_b(q_input_norm(x))`) and one MQA key head
 * (`k_norm(wk(x))`, LayerNorm), per-head weights from `weights_proj`, scores
 * `Σ_h w_h·relu(q_h·k)` ([io.tlaloc.ir.inference.dsaIndexScores]), the top-[topk] keys
 * selected, MQA attention over just those. [ropeDim] 0 = no RoPE (NemoChonk `match_nope`).
 */
data class DsaConfig(
    val heads: Int,
    val headDim: Int,
    val topk: Int,
    val ropeDim: Int = 0,
    val normEps: Double = 1e-6,
) {
    init {
        require(heads >= 1 && headDim >= 1 && topk >= 1 && ropeDim >= 0 && ropeDim % 2 == 0) { "DsaConfig: $this" }
    }
}
