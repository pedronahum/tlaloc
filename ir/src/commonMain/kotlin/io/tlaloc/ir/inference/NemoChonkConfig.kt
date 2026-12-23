package io.tlaloc.ir.inference

import io.tlaloc.core.io.JsonException
import io.tlaloc.core.io.JsonNumber
import io.tlaloc.core.io.JsonObject
import io.tlaloc.core.io.JsonString
import io.tlaloc.core.io.parseJson

/**
 * Mistral's `params.json` for the NemoChonk / Mistral-5 family
 * (`mistralai/NemoChonk-Nano-95B-A7B-Preview`), parsed into the architecture parameters
 * the decoder needs. This is the ingestion foundation (Phase 1): the checkpoint ships
 * `params.json` + Megatron tensor names, not HF `config.json`, so [HfCheckpoint] cannot
 * read it directly. Wiring this into a [HfDecoderConfig] family + the graph is Phase 2.
 *
 * The trunk is a hybrid of [LayerKind] sublayers interleaved per [hybridLayerPattern]:
 * `M`=GDP-only, `-`=dense FFN, `ME`=GDP+MoE, `*E`=DSA+MoE (verified against the tensor
 * index: 44 physical layers = 12 GDP-only + 20 GDP+MoE + 8 DSA+MoE + 4 dense).
 */
data class NemoChonkConfig(
    val dim: Int,
    val nLayers: Int,
    val headDim: Int,
    val hiddenDim: Int,
    val nHeads: Int,
    val nKvHeads: Int,
    val ropeTheta: Double,
    val normEps: Double,
    val vocabSize: Int,
    val tiedEmbeddings: Boolean,
    val maxPositionEmbeddings: Int,
    val ffnType: String,
    val squaredReluTanhClampScale: Double,
    val hybridLayerPattern: String,
    val gdp: Gdp,
    val dsa: Dsa,
    val moe: Moe,
    val wideResidual: WideResidual,
    val mtp: Mtp,
    val quant: Quant,
) {
    /** GDP — Gated DeltaProduct: the gated delta rule run [numHouseholder] times per token. */
    data class Gdp(
        val nQkHeads: Int,
        val nVHeads: Int,
        val qkHeadDim: Int,
        val vHeadDim: Int,
        val convKernelSize: Int,
        val outputGate: String,
        val numHouseholder: Int,
        val decayActivation: String,
        val decayLowerBound: Double?,
    )

    /** DSA — DeepSeek-style query-selective sparse attention (top-[topk] indexer, no RoPE). */
    data class Dsa(
        val topk: Int,
        val nHeads: Int,
        val headDim: Int,
        val ropeHeadDim: Int,
        val matchNope: Boolean,
        val normEps: Double,
        val fp8Indexer: Boolean,
        val fp8KvCache: Boolean,
        val sharing: String?,
    )

    /** Latent MoE: experts run in an [expertLatentDim] bottleneck (down/up projections). */
    data class Moe(
        val numExperts: Int,
        val numExpertsPerTok: Int,
        val expertHiddenDim: Int,
        val expertLatentDim: Int,
        val expertLatentRmsNorm: Boolean,
        val numSharedExperts: Int,
        val routedScale: Double,
        val renormStrategy: String,
        val useLoadBalancingBias: Boolean,
        val shortcutMoePos1: Boolean,
        val expertsFakeQuant: String?,
    )

    /** Wide residual hyper-connections with a learned retention (forget) gate. */
    data class WideResidual(
        val numResiduals: Int,
        val writeInitScale: Double,
        val retentionInit: Double,
        val retentionMaxForget: Double,
    )

    /** The MTP drafter: [depth] draft tokens from [nLayers] MoE+DSA layers. */
    data class Mtp(
        val nLayers: Int,
        val depth: Int,
        val isMoe: Boolean,
        val shortcutMoe: Boolean,
        val normStrategy: String,
    )

    /** Checkpoint quantization: MXFP8 trunk (e4m3 + ue8m0 per-[blockSizeIn]), MXFP4 experts. */
    data class Quant(
        val qformatWeight: String,
        val qformatAct: String,
        val useUe8m0ForQscales: Boolean,
        val blockSizeIn: Int,
        val blockSizeOut: Int,
    )

    enum class LayerKind { GDP_ONLY, GDP_MOE, DSA_MOE, DENSE }

    /**
     * The checkpoint's `layers.N` index of each physical layer (in [layers] order): N is
     * the position of the layer's first character in [hybridLayerPattern]. The `E` (MoE)
     * sublayer shares its mixer's index — it has no layer of its own — so the 44 physical
     * layers of the 72-character pattern sit at non-contiguous indices (verified against
     * the real checkpoint 2026-12-23: DSA at the `*` positions 5, 12, 21, ...; experts
     * co-located with their mixer). Weight binding maps physical layer -> this index.
     */
    fun checkpointLayerIndices(): List<Int> {
        val out = ArrayList<Int>()
        var i = 0
        val p = hybridLayerPattern
        while (i < p.length) {
            out.add(i)
            i += when {
                p[i] == 'M' && i + 1 < p.length && p[i + 1] == 'E' -> 2
                p[i] == '*' -> 2
                else -> 1
            }
        }
        return out
    }

    /**
     * Decode [hybridLayerPattern] into the physical layer sequence. Each physical layer is
     * one or two characters: `M` (GDP-only), `-` (dense), `ME` (GDP+MoE), `*E` (DSA+MoE).
     */
    fun layers(): List<LayerKind> {
        val out = ArrayList<LayerKind>()
        var i = 0
        val p = hybridLayerPattern
        while (i < p.length) {
            when (p[i]) {
                'M' -> if (i + 1 < p.length && p[i + 1] == 'E') { out.add(LayerKind.GDP_MOE); i += 2 }
                       else { out.add(LayerKind.GDP_ONLY); i += 1 }
                '*' -> {
                    if (i + 1 >= p.length || p[i + 1] != 'E') throw JsonException("NemoChonk: '*' must be followed by 'E' at $i")
                    out.add(LayerKind.DSA_MOE); i += 2
                }
                '-' -> { out.add(LayerKind.DENSE); i += 1 }
                else -> throw JsonException("NemoChonk: unexpected pattern char '${p[i]}' at $i")
            }
        }
        return out
    }

    /**
     * Convert to an [HfDecoderConfig] for the decode graph: the trunk dims, the GDP / latent
     * MoE / DSA / wide-residual sub-configs, and one [DecoderLayerSpec] per physical layer
     * from [layers] (heterogeneous: mixer-only, mlp-only, or both). The graph emission for
     * these layer kinds and the Megatron weight roles ([NemoChonkNames]) bind separately.
     *
     * The shared expert's intermediate is taken as [hiddenDim] (the dense-FFN width); verify
     * against the checkpoint's `shared_experts` shapes when wiring the emission.
     */
    fun toHfDecoderConfig(): HfDecoderConfig {
        val specs = layers().map { kind ->
            when (kind) {
                LayerKind.GDP_ONLY -> DecoderLayerSpec(mixer = TokenMixer.GATED_DELTA_NET, mlp = MlpKind.NONE, gatedResidual = true, wideResidual = true)
                LayerKind.GDP_MOE -> DecoderLayerSpec(mixer = TokenMixer.GATED_DELTA_NET, mlp = MlpKind.MOE, gatedResidual = true, wideResidual = true)
                LayerKind.DSA_MOE -> DecoderLayerSpec(mixer = TokenMixer.DSA, mlp = MlpKind.MOE, gatedResidual = true, wideResidual = true)
                LayerKind.DENSE -> DecoderLayerSpec(mixer = TokenMixer.NONE, mlp = MlpKind.DENSE, gatedResidual = true, wideResidual = true)
            }
        }
        return HfDecoderConfig(
            architecture = "NemoChonkForCausalLM",
            modelType = "nemochonk",
            hiddenSize = dim,
            intermediateSize = hiddenDim,
            numLayers = specs.size,
            numHeads = nHeads,
            numKvHeads = nKvHeads,
            headDim = headDim,
            vocabSize = vocabSize,
            rmsNormEps = normEps,
            ropeTheta = ropeTheta,
            maxPositionEmbeddings = maxPositionEmbeddings,
            tieWordEmbeddings = tiedEmbeddings,
            attentionBias = false,
            torchDtype = "bfloat16",
            ropeScalingType = null,
            family = HfModelFamily.NemoChonk,
            hiddenAct = ffnType,
            layers = specs,
            checkpointLayerIndices = checkpointLayerIndices(),
            weightDType = io.tlaloc.core.BF16,
            linearAttention = LinearAttentionConfig(
                numKeyHeads = gdp.nQkHeads,
                numValueHeads = gdp.nVHeads,
                keyHeadDim = gdp.qkHeadDim,
                valueHeadDim = gdp.vHeadDim,
                convKernel = gdp.convKernelSize,
                numHouseholder = gdp.numHouseholder,
            ),
            moe = MoeConfig(
                numExperts = moe.numExperts,
                topK = moe.numExpertsPerTok,
                expertIntermediate = moe.expertHiddenDim,
                // The checkpoint's shared experts are [expertHiddenDim, dim] (4096),
                // not the dense FFN's hiddenDim — verified against the real shards.
                sharedIntermediate = moe.expertHiddenDim,
                routing = MoeRouting.LOGIT_BIAS,
                routedScale = moe.routedScale,
                expertLatentDim = moe.expertLatentDim,
                activation = MoeActivation.SQUARED_RELU_CLAMPED,
                clamp = squaredReluTanhClampScale,
                shortcutMoe = moe.shortcutMoePos1,
            ),
            dsa = DsaConfig(
                heads = dsa.nHeads,
                headDim = dsa.headDim,
                topk = dsa.topk,
                ropeDim = dsa.ropeHeadDim,
                normEps = dsa.normEps,
            ),
            gatedResidual = GatedResidualConfig(
                streams = wideResidual.numResiduals,
                lowRank = 0,
                retentionInit = wideResidual.retentionInit,
                retentionMaxForget = wideResidual.retentionMaxForget,
            ),
        )
    }

    companion object {
        fun parse(json: String): NemoChonkConfig =
            parse(parseJson(json) as? JsonObject ?: throw JsonException("NemoChonk: params.json is not an object"))

        fun parse(root: JsonObject): NemoChonkConfig {
            fun int(key: String): Int = (root[key] as? JsonNumber)?.asInt("NemoChonk: $key")
                ?: throw JsonException("NemoChonk: missing int '$key'")
            fun dbl(key: String): Double = (root[key] as? JsonNumber)?.value
                ?: throw JsonException("NemoChonk: missing number '$key'")
            fun str(key: String): String = (root[key] as? JsonString)?.value
                ?: throw JsonException("NemoChonk: missing string '$key'")
            fun bool(key: String): Boolean = when (val v = root[key]) {
                is io.tlaloc.core.io.JsonBool -> v.value
                else -> throw JsonException("NemoChonk: missing bool '$key'")
            }
            fun obj(key: String): JsonObject = root.obj(key)

            val gdp = obj("gdp")
            val decay = gdp.obj("decay")
            val dsa = obj("dsa")
            val moe = obj("moe")
            val wide = obj("residual").obj("wide_residual")
            val retention = wide.obj("retention")
            val mtp = obj("mtp")
            val quant = obj("quantization")

            fun JsonObject.i(key: String): Int = (this[key] as? JsonNumber)?.asInt("NemoChonk: $key")
                ?: throw JsonException("NemoChonk: missing int '$key'")
            fun JsonObject.d(key: String): Double = (this[key] as? JsonNumber)?.value
                ?: throw JsonException("NemoChonk: missing number '$key'")
            fun JsonObject.s(key: String): String = (this[key] as? JsonString)?.value
                ?: throw JsonException("NemoChonk: missing string '$key'")
            fun JsonObject.b(key: String): Boolean = (this[key] as? io.tlaloc.core.io.JsonBool)?.value
                ?: throw JsonException("NemoChonk: missing bool '$key'")

            return NemoChonkConfig(
                dim = int("dim"),
                nLayers = int("n_layers"),
                headDim = int("head_dim"),
                hiddenDim = int("hidden_dim"),
                nHeads = int("n_heads"),
                nKvHeads = int("n_kv_heads"),
                ropeTheta = dbl("rope_theta"),
                normEps = dbl("norm_eps"),
                vocabSize = int("vocab_size"),
                tiedEmbeddings = bool("tied_embeddings"),
                maxPositionEmbeddings = int("max_position_embeddings"),
                ffnType = str("ffn_type"),
                squaredReluTanhClampScale = dbl("squared_relu_tanh_clamp_scale"),
                hybridLayerPattern = str("hybrid_layer_pattern"),
                gdp = Gdp(
                    nQkHeads = gdp.i("n_qk_heads"), nVHeads = gdp.i("n_v_heads"),
                    qkHeadDim = gdp.i("qk_head_dim"), vHeadDim = gdp.i("v_head_dim"),
                    convKernelSize = gdp.i("conv_kernel_size"), outputGate = gdp.s("output_gate"),
                    numHouseholder = gdp.i("num_householder"), decayActivation = decay.s("activation"),
                    decayLowerBound = (decay["lower_bound"] as? JsonNumber)?.value,
                ),
                dsa = Dsa(
                    topk = dsa.i("topk"), nHeads = dsa.i("n_heads"), headDim = dsa.i("head_dim"),
                    ropeHeadDim = dsa.i("rope_head_dim"), matchNope = dsa.b("match_nope"),
                    normEps = dsa.d("norm_eps"), fp8Indexer = dsa.b("fp8_indexer"), fp8KvCache = dsa.b("fp8_kv_cache"),
                    sharing = (dsa["sharing"] as? JsonString)?.value,
                ),
                moe = Moe(
                    numExperts = moe.i("num_experts"), numExpertsPerTok = moe.i("num_experts_per_tok"),
                    expertHiddenDim = moe.i("expert_hidden_dim"), expertLatentDim = moe.i("expert_latent_dim"),
                    expertLatentRmsNorm = moe.b("expert_latent_rms_norm"), numSharedExperts = moe.i("num_shared_experts"),
                    routedScale = moe.d("routed_scale"), renormStrategy = moe.s("renorm_strategy"),
                    useLoadBalancingBias = moe.b("use_load_balancing_bias"), shortcutMoePos1 = moe.b("shortcut_moe_pos1"),
                    expertsFakeQuant = (moe["experts_fake_quant"] as? JsonString)?.value,
                ),
                wideResidual = WideResidual(
                    numResiduals = wide.i("num_residuals"), writeInitScale = wide.d("write_init_scale"),
                    retentionInit = retention.d("init"), retentionMaxForget = retention.d("max_forget"),
                ),
                mtp = Mtp(
                    nLayers = mtp.i("n_layers"), depth = mtp.i("depth"), isMoe = mtp.b("is_moe"),
                    shortcutMoe = mtp.b("shortcut_moe"), normStrategy = mtp.s("norm_strategy"),
                ),
                quant = Quant(
                    qformatWeight = quant.s("qformat_weight"), qformatAct = quant.s("qformat_act"),
                    useUe8m0ForQscales = quant.b("use_ue8m0_for_qscales"),
                    blockSizeIn = quant.i("block_size_in"), blockSizeOut = quant.i("block_size_out"),
                ),
            )
        }
    }
}