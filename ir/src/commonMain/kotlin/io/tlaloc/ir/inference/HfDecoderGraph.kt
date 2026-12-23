package io.tlaloc.ir.inference

import io.tlaloc.core.BF16
import io.tlaloc.core.F32
import io.tlaloc.core.F8E4M3FN
import io.tlaloc.core.I8
import io.tlaloc.ir.DxirBuilder
import io.tlaloc.ir.DxirFunction
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.DxirNode
import io.tlaloc.ir.OpKind
import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

// The decode and prefill graphs of an HF decoder-only model, built from an
// [HfDecoderConfig]. Pure [DxirBuilder] arithmetic in :ir commonMain: the
// bytes are HfCheckpoint's business (jvmMain) and staging them in slot order
// is HfStagedWeights'.
//
// Scope:
//
//   * DECODE AND PREFILL. Decode runs one token per sequence. Prefill runs a
//     chunk of T tokens per sequence in one call by treating every token as
//     its own attention row: the chunk's K/V are written to the pool first,
//     and row i then attends over the sequence's pages with a causal length of
//     positions[i] + 1. That is the arithmetic of the decode loop, row for
//     row, with no new op kind. The chunk is right-aligned (padding rows
//     first, slot -1), so the last real token is always row T - 1 and the
//     graph returns that row's logits.
//   * PER-LAYER SPECS. Each layer is built from its [DecoderLayerSpec]: full
//     or sliding-window causal attention, RoPE or none, per-head q/k RMSNorm
//     with or without a gain, an attention output gate, and norms on the
//     attention and MLP outputs. What a config asks for and the graph does not
//     implement is refused by name in [HfDecoderConfig.toDecodeModelShape].
//   * ACTIVATIONS IN FLOAT32. With F32 weights (Llama, Qwen3) a bf16
//     checkpoint is widened at ingestion (exactly: bf16 -> f32 is a 16-bit
//     shift) and everything is f32. With BF16 weights (Muse Glimmer) the
//     weights stay bf16 on the device; each projection rounds its f32 input
//     to bf16 and multiplies bf16 by bf16 into an f32 result, so the products
//     are exact and the sums are f32. Norms, RoPE, attention, the residual
//     stream and the logits stay f32.
//   * NO SAMPLING. Logits out; the sampler is host-side.

/**
 * Builds the decode graph the serving contract calls.
 *
 * ```
 *   embed → [rms_norm]
 *   ├─ per layer ─ rms_norm → q/k/v → [q/k rms_norm] → [q scale] → [RoPE] → KV_CACHE_WRITE ×2
 *   │              → PAGED_ATTENTION (full or sliding window) → [× sigmoid(gate)]
 *   │              → o_proj → [rms_norm] → +residual
 *   │              → rms_norm → SwiGLU → down_proj → [rms_norm] → +residual
 *   └─ final rms_norm → lm_head → [× multiplier] → [cap · tanh(· / cap)] → logits
 * ```
 *
 * The bracketed steps are the ones a [DecoderLayerSpec] or an
 * [HfDecoderConfig] setting turns on.
 *
 * The signature is [DecodeGraphSpec]'s, with [weightSlots] appended; the
 * built function is checked against it by [DecodeGraphSpec.verifySignature].
 */
object HfDecoderGraph {

    /** Default entry symbol, matching `ServingArtifactWriter.ENTRY_POINT`. */
    const val ENTRY_POINT: String = "main"

    // ---------------------------------------------------------------- slots

    /**
     * The staged-weight signature, in the one canonical order a loader binds
     * by index: the embedding table, each layer's [DecoderLayerSpec.parts],
     * the final norm and the head ([weightSlotSources] gives the source of
     * each). Under [HfDecoderConfig.weightQuant] a quantized weight is int8
     * and is followed by its f32 scales.
     *
     * The dims are math layout `[in, out]`, not the file's `[out, in]`. HF
     * stores every `nn.Linear` weight transposed (`F.linear(x, W)` is
     * `x @ W.T`), and [OpKind.MATMUL] contracts `last(A) × first(B)`, so the
     * Linears are transposed once, host-side, at ingestion (HfStagedWeights),
     * not by a [OpKind.TRANSPOSE] per step in the graph. The norms and the
     * embedding table are not Linears and are staged verbatim
     * ([HfDecoderNames.isTransposedLinear] is the predicate for both).
     */
    fun weightSlots(config: HfDecoderConfig): List<DecodeSlot> =
        weightSlotSources(config).map { src ->
            val role = src.role
            val fileDims = HfDecoderNames.expectedDims(role, config).toList()
            val part = role.layerPart
            if (src.fp4 != null && part == DecoderLayerPart.PLE_TABLE) {
                // A table's rows as stored: codes [V, D / 2], a scale per 16 values [V, D / 16]
                // (per row when D is smaller), the tensor scale [1].
                val (v, d) = fileDims
                return@map when (src.fp4) {
                    Fp4Slot.CODES -> DecodeSlot(slotName(role), DxirType(io.tlaloc.core.U8, listOf(v, d / 2)), DecodeSlotRole.WEIGHT)
                    Fp4Slot.SCALES -> DecodeSlot(slotName(role) + "Fp4Scale", DxirType(io.tlaloc.core.U8, listOf(v, pleTableGroups(d))), DecodeSlotRole.WEIGHT)
                    Fp4Slot.SCALE2 -> DecodeSlot(slotName(role) + "Scale2", DxirType(F32, listOf(1)), DecodeSlotRole.WEIGHT)
                }
            }
            if (src.fp4 != null && part?.isExperts == true) {
                // A stack of experts [E, N, K], each packed as NVFP4_MATMUL packs one weight.
                val (e, n, k) = fileDims
                val t = (n + 15) / 16
                return@map when (src.fp4) {
                    Fp4Slot.CODES -> DecodeSlot(slotName(role), DxirType(io.tlaloc.core.U8, listOf(e, t, k / 64, 512)), DecodeSlotRole.WEIGHT)
                    Fp4Slot.SCALES -> DecodeSlot(slotName(role) + "Fp4Scale", DxirType(io.tlaloc.core.U8, listOf(e, t, k / 64, 64)), DecodeSlotRole.WEIGHT)
                    Fp4Slot.SCALE2 -> DecodeSlot(slotName(role) + "Scale2", DxirType(F32, listOf(e, n)), DecodeSlotRole.WEIGHT)
                }
            }
            if (src.fp4 != null) {
                // Packed for NVFP4_MATMUL: tiles of 16 output rows, each part's own.
                val parts = listOf(role) + src.fused
                val out = parts.sumOf { HfDecoderNames.expectedDims(it, config)[0] }
                val tiles = parts.sumOf { (HfDecoderNames.expectedDims(it, config)[0] + 15) / 16 }
                val k = fileDims[1]
                val name = if (src.fused.isNotEmpty()) fusedSlotName(role) else slotName(role)
                return@map when (src.fp4) {
                    Fp4Slot.CODES -> DecodeSlot(name, DxirType(io.tlaloc.core.U8, listOf(tiles, k / 64, 512)), DecodeSlotRole.WEIGHT)
                    Fp4Slot.SCALES -> DecodeSlot(name + "Fp4Scale", DxirType(io.tlaloc.core.U8, listOf(tiles, k / 64, 64)), DecodeSlotRole.WEIGHT)
                    Fp4Slot.SCALE2 -> DecodeSlot(name + "Scale2", DxirType(F32, listOf(out)), DecodeSlotRole.WEIGHT)
                }
            }
            if (src.fused.isNotEmpty()) {
                // [hidden, sum of the fused roles' outputs], in role order; quantized: codes, then [out] scales.
                val out = (listOf(role) + src.fused).sumOf { HfDecoderNames.expectedDims(it, config)[0] }
                val name = fusedSlotName(role)
                return@map when {
                    src.scale -> DecodeSlot(name + "Scale", DxirType(F32, listOf(out)), DecodeSlotRole.WEIGHT)
                    HfDecoderNames.isQuantized(role, config) ->
                        DecodeSlot(name, DxirType(HfDecoderNames.quantOf(role, config).codeDType, listOf(fileDims[1], out)), DecodeSlotRole.WEIGHT)
                    else -> DecodeSlot(name, DxirType(config.weightDType, listOf(fileDims[1], out)), DecodeSlotRole.WEIGHT)
                }
            }
            val dims = when {
                HfDecoderNames.isTransposedLinear(role) -> fileDims.reversed()
                // The conv kernel is staged [K, C], as CAUSAL_CONV1D reads it:
                // [C, 1, K] (GDN/PLE) or [C, K] (NemoChonk's GDP convs).
                part?.isConvKernel == true -> if (fileDims.size == 3) listOf(fileDims[2], fileDims[0]) else fileDims.reversed()
                else -> fileDims
            }
            when {
                // A Linear's scales are per output channel [out]; stacked experts' per expert and channel [E, out].
                src.scale && part?.isExperts == true ->
                    DecodeSlot(slotName(role) + "Scale", DxirType(F32, listOf(dims[0], dims[1])), DecodeSlotRole.WEIGHT)
                src.scale ->
                    DecodeSlot(slotName(role) + "Scale", DxirType(F32, listOf(dims.last())), DecodeSlotRole.WEIGHT)
                // The LoopRes router computes in FP32 whatever the backbone's weight dtype.
                role is DecoderWeightRole.LoopRes || role is DecoderWeightRole.LoopResQuery ->
                    DecodeSlot(slotName(role), DxirType(F32, dims), DecodeSlotRole.WEIGHT)
                HfDecoderNames.isQuantized(role, config) ->
                    DecodeSlot(slotName(role), DxirType(HfDecoderNames.quantOf(role, config).codeDType, dims), DecodeSlotRole.WEIGHT)
                part?.alwaysF32 == true -> DecodeSlot(slotName(role), DxirType(F32, dims), DecodeSlotRole.WEIGHT)
                part?.f32BesideQuantized == true && config.weightQuant != WeightQuant.NONE ->
                    DecodeSlot(slotName(role), DxirType(F32, dims), DecodeSlotRole.WEIGHT)
                else -> DecodeSlot(slotName(role), DxirType(config.weightDType, dims), DecodeSlotRole.WEIGHT)
            }
        }

    /**
     * What one weight slot holds: the weight of [role], or, when [scale], the
     * per-output-channel scales of that role's quantized weight.
     */
    data class WeightSlotSource(
        val role: DecoderWeightRole,
        val scale: Boolean = false,
        /** Which of an NVFP4 weight's three slots this is, or null. */
        val fp4: Fp4Slot? = null,
        /**
         * Roles staged in the same slot after [role], concatenated along the
         * output axis: a Gated DeltaNet layer's four input projections are
         * one `[hidden, qkv + z + b + a]` weight ([fusesLinearInputs]).
         */
        val fused: List<DecoderWeightRole> = emptyList(),
    )

    /**
     * Group scales per row of an NVFP4 n-gram table of [dim] values: one per 16, or one per row
     * when a row is shorter (a small test model's).
     */
    fun pleTableGroups(dim: Int): Int {
        require(dim % 2 == 0 && (dim % 16 == 0 || dim < 16)) { "HfDecoderGraph: an NVFP4 table needs rows of a multiple of 16 values, or fewer than 16, got $dim" }
        return if (dim % 16 == 0) dim / 16 else 1
    }

    /** The slots of an NVFP4 weight ([io.tlaloc.ir.Nvfp4MatmulAttrs]): packed codes, packed group scales, row scales. */
    enum class Fp4Slot { CODES, SCALES, SCALE2 }

    /**
     * The projections staged as one weight and computed as one matmul, the
     * product then sliced: each group's first part keys the parts staged after
     * it. Staged apart, XLA merges dots on a shared input by concatenating
     * their weights on every call (a copy of the layer's projections per
     * step). Unquantized: a Gated DeltaNet's q/k/v, z, b and a, and an MoE
     * layer's router with the shared expert's gate, up and output gate.
     * Quantized, a group holds only quantized parts: q/k/v with z, and the
     * shared expert's gate with its up; the small parts beside them are f32
     * ([DecoderLayerPart.f32BesideQuantized]).
     */
    fun fusedGroups(config: HfDecoderConfig): Map<DecoderLayerPart, List<DecoderLayerPart>> =
        if (config.weightQuant == WeightQuant.NONE && config.moe?.routing == MoeRouting.SIGMOID_BIAS) {
            // No shared expert gate to stack with the router.
            mapOf(DecoderLayerPart.IN_PROJ_QKV to FUSED_AFTER_QKV)
        } else if (config.weightQuant == WeightQuant.NONE && config.moe?.routing == MoeRouting.LOGIT_BIAS) {
            // NemoChonk: a plain router [E, h] and a separate gate-less squared-ReLU
            // shared expert — nothing to stack into the router's slot.
            mapOf(DecoderLayerPart.IN_PROJ_QKV to FUSED_AFTER_QKV)
        } else if (config.weightQuant == WeightQuant.NONE) {
            mapOf(DecoderLayerPart.IN_PROJ_QKV to FUSED_AFTER_QKV, DecoderLayerPart.ROUTER to FUSED_AFTER_ROUTER)
        } else if (config.moe?.routing == MoeRouting.LOGIT_BIAS) {
            // NemoChonk quantized: a gate-less shared expert and dense FFN — the up
            // projections stand alone (no shared gate / MLP gate to stack them under).
            mapOf(DecoderLayerPart.IN_PROJ_QKV to listOf(DecoderLayerPart.IN_PROJ_Z))
        } else if (config.weightQuant == WeightQuant.NVFP4) {
            // NVFP4: the MLP's gate and up are one kernel call.
            mapOf(
                DecoderLayerPart.IN_PROJ_QKV to listOf(DecoderLayerPart.IN_PROJ_Z),
                DecoderLayerPart.SHARED_GATE_PROJ to listOf(DecoderLayerPart.SHARED_UP_PROJ),
                DecoderLayerPart.GATE_PROJ to listOf(DecoderLayerPart.UP_PROJ),
            )
        } else {
            mapOf(
                DecoderLayerPart.IN_PROJ_QKV to listOf(DecoderLayerPart.IN_PROJ_Z),
                DecoderLayerPart.SHARED_GATE_PROJ to listOf(DecoderLayerPart.SHARED_UP_PROJ),
            )
        }

    private val FUSED_AFTER_QKV = listOf(DecoderLayerPart.IN_PROJ_Z, DecoderLayerPart.IN_PROJ_B, DecoderLayerPart.IN_PROJ_A)

    /** A mixture-of-experts layer's router, the shared expert's gate and up, and its output gate: one `[hidden, E + 2 Is + 1]` weight. */
    private val FUSED_AFTER_ROUTER =
        listOf(DecoderLayerPart.SHARED_GATE_PROJ, DecoderLayerPart.SHARED_UP_PROJ, DecoderLayerPart.SHARED_EXPERT_GATE)

    private fun fusedSlotName(role: DecoderWeightRole): String =
        when (role.layerPart) {
            DecoderLayerPart.ROUTER -> "moeIn"
            DecoderLayerPart.SHARED_GATE_PROJ -> "sharedGateUp"
            DecoderLayerPart.GATE_PROJ -> "gateUp"
            else -> "inProj"
        } + when (role) {
            is DecoderWeightRole.Layer -> role.layer.toString()
            is DecoderWeightRole.DraftLayer -> "Draft${role.layer}"
            else -> "Mtp"
        }

    /**
     * The source of each slot of [weightSlots], same order: one per role of
     * [weightRoles], and under [HfDecoderConfig.weightQuant] a scale slot
     * (`qProj0Scale`, f32 `[out]`) right after each quantized weight
     * ([HfDecoderNames.isQuantized]), whose slot is then int8. Without
     * quantization the slots are exactly the roles.
     */
    fun weightSlotSources(config: HfDecoderConfig): List<WeightSlotSource> =
        weightRoles(config).flatMap { role ->
            val group = role.layerPart?.let { fusedGroups(config)[it] }
            if (HfDecoderNames.quantOf(role, config) == WeightQuant.NVFP4) {
                val fused = group?.map { role.withPart(it) } ?: emptyList()
                return@flatMap Fp4Slot.entries.map { WeightSlotSource(role, fp4 = it, fused = fused) }
            }
            if (group != null) {
                val fused = group.map { role.withPart(it) }
                return@flatMap if (HfDecoderNames.isQuantized(role, config)) {
                    listOf(WeightSlotSource(role, fused = fused), WeightSlotSource(role, scale = true, fused = fused))
                } else {
                    listOf(WeightSlotSource(role, fused = fused))
                }
            }
            if (HfDecoderNames.isQuantized(role, config)) {
                listOf(WeightSlotSource(role), WeightSlotSource(role, scale = true))
            } else {
                listOf(WeightSlotSource(role))
            }
        }

    /**
     * The [DecoderWeightRole]s whose weights are staged, in slot order
     * ([weightSlotSources] adds the scale slots of quantized weights).
     *
     * A tied head ([HfDecoderConfig.tieWordEmbeddings]) has no slot of its
     * own unless [HfDecoderConfig.tiedHeadCopy] asks for one: the head
     * contracts the final hidden state against the embedding table's hidden
     * axis ([tiedHead]), so the table is on the device once.
     */
    fun weightRoles(config: HfDecoderConfig): List<DecoderWeightRole> {
        var all = HfDecoderNames.roles(config)
        if (headReadsEmbedding(config)) all = all - DecoderWeightRole.LmHead
        // Staged inside their group's slot (see WeightSlotSource.fused).
        val tails = fusedGroups(config).values.flatten().toSet()
        all = all.filter { it.layerPart !in tails }
        return all
    }

    /** True when the head reads the embedding table directly (a tied head without a copy). */
    fun headReadsEmbedding(config: HfDecoderConfig): Boolean =
        config.tieWordEmbeddings && !config.tiedHeadCopy

    /** The slot name of a role: `embedTokens`, `qProj3`, `kNorm0`, `lmHead`, ... */
    fun slotName(role: DecoderWeightRole): String = when (role) {
        DecoderWeightRole.EmbedTokens -> "embedTokens"
        DecoderWeightRole.FinalNorm -> "finalNorm"
        DecoderWeightRole.WideResidualReadout -> "wideResReadout"
        DecoderWeightRole.LmHead -> "lmHead"
        DecoderWeightRole.DraftHead -> "draftHead"
        is DecoderWeightRole.Mtp -> when (role.part) {
            MtpPart.FC -> "mtpFc"
            MtpPart.PRE_FC_NORM_EMBEDDING -> "mtpPreFcNormEmbedding"
            MtpPart.PRE_FC_NORM_HIDDEN -> "mtpPreFcNormHidden"
            MtpPart.NORM -> "mtpNorm"
            MtpPart.FC_EMBEDDING -> "mtpFcEmbedding"
            MtpPart.FC_HIDDEN -> "mtpFcHidden"
            MtpPart.MIXER_NORM -> "mtpMixerNorm"
            MtpPart.MIXER_DOWN -> "mtpMixerDown"
            MtpPart.MIXER_UP -> "mtpMixerUp"
        }
        is DecoderWeightRole.MtpLayer -> partSlotName(role.part) + "Mtp"
        is DecoderWeightRole.Draft -> when (role.part) {
            DraftPart.FC -> "draftFc"
            DraftPart.HIDDEN_NORM -> "draftHiddenNorm"
            DraftPart.NORM -> "draftNorm"
            DraftPart.SELECTOR_HIDDEN -> "draftSelectorHidden"
            DraftPart.SELECTOR_PREDECESSOR -> "draftSelectorPredecessor"
            DraftPart.SELECTOR_SUCCESSOR -> "draftSelectorSuccessor"
        }
        is DecoderWeightRole.DraftLayer -> partSlotName(role.part) + "Draft" + role.layer
        is DecoderWeightRole.Layer -> partSlotName(role.part) + role.layer
        is DecoderWeightRole.Mixer -> when (role.part) {
            MixerPart.NORM -> "mixerNorm"
            MixerPart.DOWN -> "mixerDown"
            MixerPart.UP -> "mixerUp"
        }
        is DecoderWeightRole.LoopRes -> when (role.part) {
            LoopResPart.NORM_KEY -> "loopNormKey"
            LoopResPart.NORM_QUERY -> "loopNormQuery"
            LoopResPart.K_LOOP -> "loopKLoop"
            LoopResPart.W_PSEUDO -> "loopWPseudo"
            LoopResPart.REL_BIAS -> "loopRelBias"
        }
        is DecoderWeightRole.LoopResQuery -> (if (role.up) "loopBq" else "loopAq") + role.site
    }

    private fun partSlotName(part: DecoderLayerPart): String = when (part) {
            DecoderLayerPart.INPUT_LAYERNORM -> "inputNorm"
            DecoderLayerPart.Q_PROJ -> "qProj"
            DecoderLayerPart.K_PROJ -> "kProj"
            DecoderLayerPart.V_PROJ -> "vProj"
            DecoderLayerPart.Q_NORM -> "qNorm"
            DecoderLayerPart.K_NORM -> "kNorm"
            DecoderLayerPart.O_PROJ -> "oProj"
            DecoderLayerPart.POST_ATTENTION_LAYERNORM -> "postAttnNorm"
            DecoderLayerPart.GATE_PROJ -> "gateProj"
            DecoderLayerPart.UP_PROJ -> "upProj"
            DecoderLayerPart.DOWN_PROJ -> "downProj"
            DecoderLayerPart.ATTN_GATE_PROJ -> "attnGate"
            DecoderLayerPart.VALUE_RES_LAMBDA -> "valueResLambda"
            DecoderLayerPart.ATTN_CONV_BASE -> "attnConvBase"
            DecoderLayerPart.ATTN_CONV_PROJ -> "attnConvProj"
            DecoderLayerPart.MLP_CONV_BASE -> "mlpConvBase"
            DecoderLayerPart.MLP_CONV_PROJ -> "mlpConvProj"
            DecoderLayerPart.ATTENTION_OUTPUT_NORM -> "attnOutNorm"
            DecoderLayerPart.FEEDFORWARD_OUTPUT_NORM -> "ffnOutNorm"
            DecoderLayerPart.IN_PROJ_QKV -> "inProjQkv"
            DecoderLayerPart.IN_PROJ_Z -> "inProjZ"
            DecoderLayerPart.IN_PROJ_B -> "inProjB"
            DecoderLayerPart.IN_PROJ_A -> "inProjA"
            DecoderLayerPart.CONV1D -> "conv1d"
            DecoderLayerPart.DT_BIAS -> "dtBias"
            DecoderLayerPart.A_LOG -> "aLog"
            DecoderLayerPart.LINEAR_NORM -> "linearNorm"
            DecoderLayerPart.OUT_PROJ -> "outProj"
            DecoderLayerPart.ROUTER -> "router"
            DecoderLayerPart.EXPERTS_GATE_UP -> "expertsGateUp"
            DecoderLayerPart.EXPERTS_DOWN -> "expertsDown"
            DecoderLayerPart.SHARED_GATE_PROJ -> "sharedGateProj"
            DecoderLayerPart.SHARED_UP_PROJ -> "sharedUpProj"
            DecoderLayerPart.SHARED_DOWN_PROJ -> "sharedDownProj"
            DecoderLayerPart.SHARED_EXPERT_GATE -> "sharedExpertGate"
            DecoderLayerPart.ROUTER_BIAS -> "routerBias"
            DecoderLayerPart.Q_A_PROJ -> "qaProj"
            DecoderLayerPart.Q_A_NORM -> "qaNorm"
            DecoderLayerPart.Q_B_PROJ -> "qbProj"
            DecoderLayerPart.KV_A_PROJ -> "kvaProj"
            DecoderLayerPart.KV_A_NORM -> "kvaNorm"
            DecoderLayerPart.KV_B_PROJ -> "kvbProj"
            DecoderLayerPart.ATTN_HC_FN -> "attnHcFn"
            DecoderLayerPart.ATTN_HC_BASE -> "attnHcBase"
            DecoderLayerPart.ATTN_HC_SCALE -> "attnHcScale"
            DecoderLayerPart.FFN_HC_FN -> "ffnHcFn"
            DecoderLayerPart.FFN_HC_BASE -> "ffnHcBase"
            DecoderLayerPart.FFN_HC_SCALE -> "ffnHcScale"
            DecoderLayerPart.ATTN_HC_NORM -> "attnHcNorm"
            DecoderLayerPart.ATTN_HC_DOWN -> "attnHcDown"
            DecoderLayerPart.ATTN_HC_UP -> "attnHcUp"
            DecoderLayerPart.ATTN_HC_INJECT -> "attnHcInject"
            DecoderLayerPart.MLP_HC_NORM -> "mlpHcNorm"
            DecoderLayerPart.MLP_HC_DOWN -> "mlpHcDown"
            DecoderLayerPart.MLP_HC_UP -> "mlpHcUp"
            DecoderLayerPart.MLP_HC_INJECT -> "mlpHcInject"
            DecoderLayerPart.PLE_TABLE -> "pleTable"
            DecoderLayerPart.PLE_KEY_PROJ -> "pleKeyProj"
            DecoderLayerPart.PLE_VALUE_PROJ -> "pleValueProj"
            DecoderLayerPart.PLE_NORM_KEY -> "pleNormKey"
            DecoderLayerPart.PLE_NORM_QUERY -> "pleNormQuery"
            DecoderLayerPart.PLE_NORM_CONV -> "pleNormConv"
            DecoderLayerPart.PLE_CONV1D -> "pleConv1d"
            DecoderLayerPart.INDEXER_QK_PROJ -> "indexerQkProj"
            DecoderLayerPart.INDEXER_Q_NORM -> "indexerQNorm"
            DecoderLayerPart.INDEXER_K_NORM -> "indexerKNorm"
            DecoderLayerPart.GDP_Q_PROJ -> "gdpQProj"
            DecoderLayerPart.GDP_K_PROJ -> "gdpKProj"
            DecoderLayerPart.GDP_V_PROJ -> "gdpVProj"
            DecoderLayerPart.GDP_Q_CONV1D -> "gdpQConv1d"
            DecoderLayerPart.GDP_K_CONV1D -> "gdpKConv1d"
            DecoderLayerPart.GDP_V_CONV1D -> "gdpVConv1d"
            DecoderLayerPart.GDP_W_BETA -> "gdpWBeta"
            DecoderLayerPart.GDP_W_DECAY -> "gdpWDecay"
            DecoderLayerPart.GDP_WO_GATE -> "gdpWoGate"
            DecoderLayerPart.GDP_O_NORM -> "gdpONorm"
            DecoderLayerPart.GDP_A_LOG -> "gdpALog"
            DecoderLayerPart.GDP_DT_BIAS -> "gdpDtBias"
            DecoderLayerPart.GDP_OUT_PROJ -> "gdpOutProj"
            DecoderLayerPart.DSA_Q_INPUT_NORM -> "dsaQInputNorm"
            DecoderLayerPart.DSA_Q_INPUT_NORM_BIAS -> "dsaQInputNormBias"
            DecoderLayerPart.DSA_WQ_B -> "dsaWqB"
            DecoderLayerPart.DSA_WK -> "dsaWk"
            DecoderLayerPart.DSA_WEIGHTS_PROJ -> "dsaWeightsProj"
            DecoderLayerPart.DSA_K_NORM -> "dsaKNorm"
            DecoderLayerPart.DSA_K_NORM_BIAS -> "dsaKNormBias"
            DecoderLayerPart.DSA_Q_PROJ -> "dsaQProj"
            DecoderLayerPart.DSA_K_PROJ -> "dsaKProj"
            DecoderLayerPart.DSA_V_PROJ -> "dsaVProj"
            DecoderLayerPart.DSA_O_PROJ -> "dsaOProj"
            DecoderLayerPart.ROUTED_EXPERT_DOWN_PROJ -> "routedExpertDownProj"
            DecoderLayerPart.ROUTED_EXPERT_UP_PROJ -> "routedExpertUpProj"
            DecoderLayerPart.ROUTED_EXPERT_NORM -> "routedExpertNorm"
            DecoderLayerPart.SHORTCUT_MOE_PRE_NORM -> "shortcutMoePreNorm"
            DecoderLayerPart.SHORTCUT_MOE_READ -> "shortcutMoeRead"
            DecoderLayerPart.WIDE_RES_ATTN_READ -> "wideResAttnRead"
            DecoderLayerPart.WIDE_RES_ATTN_WRITE -> "wideResAttnWrite"
            DecoderLayerPart.WIDE_RES_ATTN_RETENTION -> "wideResAttnRetention"
            DecoderLayerPart.WIDE_RES_FFN_READ -> "wideResFfnRead"
            DecoderLayerPart.WIDE_RES_FFN_WRITE -> "wideResFfnWrite"
            DecoderLayerPart.WIDE_RES_FFN_RETENTION -> "wideResFfnRetention"
        }

    /**
     * The full spec for [config] at a pool geometry and a bucket: a decode
     * step by default, or a prefill chunk of `bucket.maxContext` tokens.
     */
    fun spec(
        config: HfDecoderConfig,
        model: DecodeModelShape,
        bucket: DecodeBucket,
        kind: DecodeGraphKind = DecodeGraphKind.DECODE,
        prefillChunk: Int? = null,
        packedTokens: Int? = null,
        verifyDrafts: Int? = null,
        scoreTopK: Int? = null,
    ): DecodeGraphSpec {
        require(model.numLayers == config.numLayers && model.hiddenSize == config.hiddenSize) {
            "HfDecoderGraph.spec: model shape $model does not describe this config " +
                "(layers=${config.numLayers}, hidden=${config.hiddenSize})"
        }
        return DecodeGraphSpec(
            model = model,
            bucket = bucket,
            kind = kind,
            weightSlots = weightSlots(config),
            prefillChunk = prefillChunk,
            packedTokens = packedTokens,
            verifyDrafts = verifyDrafts,
            scoreTopK = scoreTopK,
        )
    }

    // ----------------------------------------------------------- RoPE table

    /**
     * The RoPE cos/sin tables, `[positions, headDim]` each, in HF's own
     * layout: `inv_freq[i] = theta^(-2i/headDim)` for `i in [0, headDim/2)`,
     * `freqs = pos ⊗ inv_freq`, and then `cat(freqs, freqs)` along the last
     * axis — the DUPLICATED form, which is what makes `rotate_half` the right
     * partner rather than an interleave.
     *
     * These are the only large body constants in the graph, and they are
     * derived entirely from `config.json` (`rope_theta`, `head_dim`) and the
     * entry's context; no checkpoint byte reaches them. [build] asks for the
     * positions its entry can reach (its context, capped by
     * `max_position_embeddings`), so a 64-token entry of Qwen3 carries
     * 64 × 128 floats per table, not 40960 × 128.
     *
     * They are computed in DOUBLE and narrowed, because `theta^(-2i/d)` at
     * `theta = 500000` (Llama-3) loses bits in f32 exactly where the
     * high-frequency lanes live.
     */
    fun ropeTables(config: HfDecoderConfig, positions: Int): Pair<FloatArray, FloatArray> =
        ropeTables(config.ropeTheta, config.rotaryDim, positions)

    /** The tables for an explicit theta and rotary width — a DFlash2 draft's own, when it differs from the target's. */
    fun ropeTables(theta: Double, rotaryDim: Int, positions: Int): Pair<FloatArray, FloatArray> {
        require(positions >= 1) { "HfDecoderGraph.ropeTables: positions must be >= 1" }
        // Over the rotated channels only: a partial rotary embedding computes
        // its frequencies against the rotary width, not head_dim.
        val hd = rotaryDim
        require(hd % 2 == 0) {
            "HfDecoderGraph.ropeTables: head_dim $hd is odd — RoPE rotates PAIRS of " +
                "channels and HF's rotate_half splits the axis in half; an odd head_dim has " +
                "no such split and this builder refuses it BY NAME rather than dropping a lane"
        }
        val half = hd / 2
        val cosT = FloatArray(positions * hd)
        val sinT = FloatArray(positions * hd)
        for (p in 0 until positions) {
            for (i in 0 until half) {
                val invFreq = theta.pow(-2.0 * i / hd)
                val angle = p.toDouble() * invFreq
                val c = cos(angle).toFloat()
                val s = sin(angle).toFloat()
                cosT[p * hd + i] = c
                cosT[p * hd + half + i] = c
                sinT[p * hd + i] = s
                sinT[p * hd + half + i] = s
            }
        }
        return cosT to sinT
    }

    // --------------------------------------------------------------- build

    /**
     * Build the graph for [spec] over [config]: a decode step when
     * `spec.kind` is [DecodeGraphKind.DECODE], a prefill chunk when it is
     * [DecodeGraphKind.PREFILL].
     *
     * ## Prefill
     *
     * A prefill chunk is `T = spec.tokensPerSeq` tokens per sequence. The
     * graph flattens the batch and token axes into `B * T` token rows and runs
     * every per-token op (embedding, norms, projections, RoPE, SwiGLU) on the
     * rows exactly as a decode step runs them on its sequences. Attention is
     * the decode step's own [OpKind.PAGED_ATTENTION], with one query row per
     * token:
     *
     * - both [OpKind.KV_CACHE_WRITE]s of a layer run before its attention, so
     *   every token of the chunk is in the pool when any row reads it;
     * - row `i` reads its sequence's block table (the T rows of a sequence
     *   share its `blockTables` row, see [io.tlaloc.ir.PagedAttentionAttrs])
     *   with a context length of `positions[i] + 1`, which is the causal
     *   mask: a token sees itself and everything before it, and nothing
     *   written after it.
     *
     * So each row computes what the decode loop computes at that position.
     * The prefill graph does not read `seqLens`; the operand stays in the
     * signature so that decode and prefill entries share one signature.
     *
     * The chunk is RIGHT-ALIGNED: padding rows come first
     * ([DecodePadding.PADDING_SLOT] -1, so their K/V writes are dropped;
     * position 0; any in-vocab token), then the real tokens, so the last real
     * token is always row `T - 1`. The graph applies the final norm and the
     * head to that row only and returns `[B, 1, vocab]` logits: what a caller
     * samples the next token from, without moving `T` rows of logits to the
     * host. A chunk may start at any position (`positions` need not start at
     * 0), which is how a prompt longer than one chunk is prefilled in pieces.
     *
     * A REDUCED slice — the first N layers of a real checkpoint — is not a
     * mode of this function: it is this same function over
     * `config.copy(numLayers = N)`, and the weights are the real file's
     * layers `0 until N`. That is what the parity lane certifies, because a
     * 22-layer 1.1-billion-parameter forward through a JVM reference
     * interpreter is minutes per decode step, and a parity claim nobody can
     * afford to re-run is a parity claim that rots. The oracle is reduced the
     * same way and by the same arithmetic — see `hf_llama_reference.py`.
     */
    fun build(
        spec: DecodeGraphSpec,
        config: HfDecoderConfig,
        entryName: String = ENTRY_POINT,
    ): DxirFunction {
        require(spec.weightSlots == weightSlots(config)) {
            "HfDecoderGraph.build: the spec's weight signature is not this config's — " +
                "build the spec with HfDecoderGraph.spec(), which derives it"
        }
        val m = spec.model
        require(m.numLayers == config.numLayers) {
            "HfDecoderGraph.build: spec has ${m.numLayers} layers, config has " +
                "${config.numLayers}"
        }
        m.windowedKv?.let { w ->
            for (l in w.layers) {
                val ls = config.layer(l)
                require(ls.attention == AttentionKind.SLIDING && ls.slidingWindow!! <= w.window) {
                    "HfDecoderGraph.build: layer $l keeps its KV in the windowed pool (window " +
                        "${w.window}), but it is ${ls.attention} attention" +
                        (ls.slidingWindow?.let { " with window $it" } ?: "") +
                        "; a recycled page would drop positions it still reads"
                }
            }
        }
        val b = spec.bucket.batch
        val t = spec.tokensPerSeq
        // Token rows: every per-token op runs on B * T rows.
        val r = b * t
        val maxBlocks = spec.maxBlocksPerSeq
        val d = config.hiddenSize
        val hd = config.headDim
        val rd = config.rotaryDim
        val half = rd / 2
        val qOut = config.qProjOut
        val kvOut = config.kvProjOut
        val scale = config.attentionScale?.toFloat() ?: (1.0f / sqrt(hd.toFloat()))
        val wdt = config.weightDType
        // The table covers the positions this entry can reach: its context,
        // capped by the model's own limit. Qwen3's 40960 positions at
        // head_dim 128 would be 42 MB of constants in every body.
        val ropePositions = minOf(config.maxPositionEmbeddings, maxBlocks * m.blockSize)
        val (cosTable, sinTable) = ropeTables(config, ropePositions)
        val idx = spec.positionsType.dtype

        val tH = DxirType(F32, listOf(r, d))
        val tFf = DxirType(F32, listOf(r, config.intermediateSize))

        val fn = DxirBuilder.function(entryName) {
            val tokenIds = param("tokenIds", spec.tokenIdsType)
            val positions = param("positions", spec.positionsType)
            val blockTables = param("blockTables", spec.blockTablesType)
            val seqLens = param("seqLens", spec.seqLensType)
            val slotMapping = param("slotMapping", spec.slotMappingType)
            val windowTables = if (m.windowedKv == null) null else param("windowBlockTables", spec.blockTablesType)
            val windowSlots = if (m.windowedKv == null) null else param("windowSlotMapping", spec.slotMappingType)
            val draftWindows = m.draftWindowedKv.indices.map { c ->
                param("draftWindowBlockTables$c", spec.blockTablesType) to param("draftWindowSlotMapping$c", spec.slotMappingType)
            }
            val stateSlots = if (m.linearState == null) null else param("stateSlots", spec.stateSlotsType)
            val stateCommit = if (spec.commitsState) param("stateCommit", spec.stateCommitType) else null
            val samplingIn = if (m.sampling) param("sampling", spec.samplingType) else null
            val packIndex = spec.packedTokens?.let { param("packIndex", spec.packIndexType) }
            val unpackIndex = spec.packedTokens?.let { param("unpackIndex", spec.unpackIndexType) }
            // A pool-less layer (a dense-FFN-only layer) has no entry; every layer that
            // reads pools has one.
            val pools: List<Pair<DxirNode, DxirNode>?> = (0 until m.numLayers).map { l ->
                if (!spec.hasPools(l)) {
                    null
                } else {
                    val (a, bn) = spec.poolNames(l)
                    val (ta, tb) = spec.poolTypesOf(l)
                    param(a, ta) to param(bn, tb)
                }
            }
            val extraIn: Map<String, DxirNode> = spec.extraPools.associate { (name, ty, _) -> name to param(name, ty) }
            val extraOut = HashMap<String, DxirNode>()
            // A speculative entry commits each state once per call: a verify step keeps records, a prefill its last state.
            val commitMode = if (spec.kind == DecodeGraphKind.DECODE) io.tlaloc.ir.GatedDeltaRuleAttrs.Commit.RECORDS else io.tlaloc.ir.GatedDeltaRuleAttrs.Commit.FINAL
            fun commitOf(records: String): StateCommit? = stateCommit?.let { StateCommit(it, extraIn.getValue(records), commitMode) }
            val mtpPools = spec.mtpPools.map { (name, ty) -> param(name, ty) }
            val w = spec.weightSlots.map { param(it.name, it.type) }
            val sources = weightSlotSources(config)
            val byRole: Map<DecoderWeightRole, DxirNode> = sources.withIndex()
                .filter { !it.value.scale && (it.value.fp4 == null || it.value.fp4 == Fp4Slot.CODES) }
                .associate { (i, src) -> src.role to w[i] }
            // The per-output-channel scales of a quantized weight, keyed by the weight's node.
            val scaleOf: Map<DxirNode, DxirNode> =
                sources.withIndex().filter { it.value.scale }.associate { (i, src) -> byRole.getValue(src.role) to w[i] }
            // An NVFP4 weight's group and row scales, keyed by its codes' node.
            val fp4Of: Map<DxirNode, Pair<DxirNode, DxirNode>> = sources.withIndex()
                .filter { it.value.fp4 == Fp4Slot.CODES }
                .associate { (i, src) -> w[i] to (w[i + 1] to w[i + 2]) }
            fun weight(role: DecoderWeightRole): DxirNode = byRole.getValue(role)
            // The MTP head's layer is layer index numLayers.
            val mtpLayer = m.numLayers
            val dflash = config.dflash?.takeIf { config.mtpDraftTokens > 0 }
            fun layerWeight(l: Int, part: DecoderLayerPart): DxirNode = weight(
                when {
                    dflash != null && l >= mtpLayer -> DecoderWeightRole.DraftLayer(l - mtpLayer, part)
                    l == mtpLayer -> DecoderWeightRole.MtpLayer(part)
                    else -> DecoderWeightRole.Layer(l, part)
                },
            )

            // ---- helpers ------------------------------------------------
            val epsConsts = HashMap<Pair<List<Int>, Float>, DxirNode>()

            /** A weight as f32: the slot itself, or its exact widening from bf16. */
            fun f32(x: DxirNode): DxirNode =
                if (x.type.dtype == F32) x else op(OpKind.CAST, listOf(x), DxirType(F32, x.type.dims))

            /**
             * `x @ W` for a staged weight `W` (`[in, out]`). With BF16 weights
             * the f32 input is rounded to bf16 and the product is taken into
             * an f32 result: exact products, f32 sums.
             *
             * An int8 weight (see [WeightQuant.INT8]) is widened to the
             * config's weight dtype (exact), multiplied the same way, and each
             * output column of the f32 result is multiplied by its scale.
             */
            val fp8QuantCache = HashMap<DxirNode, Pair<DxirNode, DxirNode>>()

            fun quantizeRowFp8(x: DxirNode): Pair<DxirNode, DxirNode> = fp8QuantCache.getOrPut(x) {
                val rows = x.type.dims[0]
                val tRow = DxirType(F32, listOf(rows))
                // Compute row absmax in x's own dtype (exact for BF16/F32) so f32(x) has a single
                // consumer and fuses directly into the FP8 quantization pass without materializing F32 x.
                val absX = op(OpKind.ABS, listOf(x), x.type)
                val maxRow = f32(op(OpKind.MAX, listOf(absX), DxirType(x.type.dtype, listOf(rows)), attrs = mapOf("reduction_dims" to listOf(1))))
                val floor = const(1e-12f, tRow)
                val small = op(OpKind.COMPARE, listOf(maxRow, floor), DxirType(io.tlaloc.core.Bool, listOf(rows)), attrs = mapOf("direction" to "LT"))
                val safeMax = op(OpKind.WHERE, listOf(small, floor, maxRow), tRow)
                val aScale = op(OpKind.DIV, listOf(safeMax, const(447.5f, tRow)), tRow)
                val invScale = op(OpKind.DIV, listOf(const(447.5f, tRow), safeMax), tRow)
                val xf = f32(x)
                val invB = op(OpKind.BROADCAST, listOf(invScale), xf.type, attrs = mapOf("broadcast_dimensions" to listOf(0)))
                val xFp8 = op(OpKind.CAST, listOf(op(OpKind.MUL, listOf(xf, invB), xf.type)), DxirType(F8E4M3FN, xf.type.dims))
                xFp8 to aScale
            }

            fun canRawFp8Proj(rows: Int, inDim: Int, wt: DxirNode, out: Int): Boolean =
                scaleOf[wt] != null && wt.type.dtype == F8E4M3FN &&
                    spec.kind == DecodeGraphKind.PREFILL && rows >= 128 &&
                    rows % 16 == 0 && inDim % 16 == 0 && out % 16 == 0

            fun projRawFp8(x: DxirNode, wt: DxirNode, out: Int): Triple<DxirNode, DxirNode, DxirNode>? {
                val rows = x.type.dims[0]
                if (!canRawFp8Proj(rows, x.type.dims[1], wt, out)) return null
                val (xFp8, aScale) = quantizeRowFp8(x)
                val raw = op(OpKind.MATMUL, listOf(xFp8, wt), DxirType(BF16, listOf(rows, out)))
                return Triple(raw, aScale, scaleOf[wt]!!)
            }

            fun proj(x: DxirNode, wt: DxirNode, out: Int, outDtype: io.tlaloc.core.DType = F32): DxirNode {
                val rows = x.type.dims[0]
                fp4Of[wt]?.let { (scales, scale2) ->
                    // A prefill entry's rows on the FP4 tensor cores (W4A4), where the kernel's tiles fit.
                    val a4 = m.prefillDenseActFp4 && spec.kind == DecodeGraphKind.PREFILL &&
                        rows > io.tlaloc.ir.Nvfp4MatmulAttrs.KERNEL_MAX_ROWS && io.tlaloc.ir.Nvfp4MatmulAttrs.actFp4Shape(x.type.dims[1], out)
                    val res = op(
                        OpKind.NVFP4_MATMUL, listOf(x, wt, scales, scale2), DxirType(F32, listOf(rows, out)),
                        if (a4) {
                            mapOf(io.tlaloc.ir.Nvfp4MatmulAttrs.FUSED_KERNEL to true, io.tlaloc.ir.Nvfp4MatmulAttrs.ACT_QUANT to io.tlaloc.ir.Nvfp4MatmulAttrs.NVFP4)
                        } else {
                            mapOf(io.tlaloc.ir.Nvfp4MatmulAttrs.FUSED_KERNEL to true)
                        },
                    )
                    return if (outDtype == F32) res else op(OpKind.CAST, listOf(res), DxirType(outDtype, res.type.dims))
                }
                val scales = scaleOf[wt]
                if (scales != null && wt.type.dtype == F8E4M3FN &&
                    spec.kind == DecodeGraphKind.PREFILL && rows >= 128 &&
                    rows % 16 == 0 && x.type.dims[1] % 16 == 0 && out % 16 == 0
                ) {
                    val (xFp8, aScale) = quantizeRowFp8(x)
                    return op(OpKind.FP8_MATMUL, listOf(xFp8, wt, aScale, scales), DxirType(outDtype, listOf(rows, out)))
                }
                val rhs = if (scales == null) wt else op(OpKind.CAST, listOf(wt), DxirType(wdt, wt.type.dims))
                val lhs = if (x.type.dtype == rhs.type.dtype) {
                    x
                } else {
                    op(OpKind.CAST, listOf(x), DxirType(rhs.type.dtype, x.type.dims))
                }
                val y = op(OpKind.MATMUL, listOf(lhs, rhs), DxirType(F32, listOf(rows, out)))
                val scaled = if (scales == null) {
                    y
                } else {
                    val scaleRow = op(OpKind.RESHAPE, listOf(scales), DxirType(F32, listOf(1, out)))
                    val scaleB = op(
                        OpKind.BROADCAST, listOf(scaleRow), y.type,
                        attrs = mapOf("broadcast_dimensions" to listOf(0, 1)),
                    )
                    op(OpKind.MUL, listOf(y, scaleB), y.type)
                }
                return if (outDtype == F32) scaled else op(OpKind.CAST, listOf(scaled), DxirType(outDtype, scaled.type.dims))
            }

            /**
             * RMSNorm over the last axis of [dims]:
             * `x * rsqrt(mean(x^2) + eps)`, times `gain` (or `1 + gain` when
             * [plusOne]) when there is one. Rank 2 for the hidden-state norms,
             * rank 3 (`[rows, heads, headDim]`) for the per-head q/k norms.
             */
            fun rmsNorm(
                x: DxirNode,
                gain: DxirNode?,
                dims: List<Int>,
                eps: Double = config.rmsNormEps,
                plusOne: Boolean = false,
            ): DxirNode {
                val rank = dims.size
                val tX = DxirType(F32, dims)
                val rowDims = dims.dropLast(1) + 1
                val tRow = DxirType(F32, rowDims)
                val epsF = eps.toFloat()
                val epsConst = epsConsts.getOrPut(rowDims to epsF) {
                    const(FloatArray(rowDims.fold(1) { a, n -> a * n }) { epsF }, tRow)
                }
                val sq = op(OpKind.MUL, listOf(x, x), tX)
                val mean = op(
                    OpKind.MEAN, listOf(sq), tRow,
                    attrs = mapOf("reduction_dims" to listOf(rank - 1)),
                )
                val rsq = op(OpKind.RSQRT, listOf(op(OpKind.ADD, listOf(mean, epsConst), tRow)), tRow)
                val scaled = op(OpKind.MUL, listOf(x, rsq), tX)
                if (gain == null) return scaled
                val n = dims.last()
                var g = f32(gain)
                if (plusOne) {
                    g = op(OpKind.ADD, listOf(g, const(1f, DxirType(F32, listOf(n)))), g.type)
                }
                val gainRow = op(
                    OpKind.RESHAPE, listOf(g), DxirType(F32, List(rank - 1) { 1 } + n),
                )
                val gainB = op(
                    OpKind.BROADCAST, listOf(gainRow), tX,
                    attrs = mapOf("broadcast_dimensions" to (0 until rank).toList()),
                )
                return op(OpKind.MUL, listOf(scaled, gainB), tX)
            }

            /** `x * c` for a scalar constant [c] (a splat). */
            fun times(x: DxirNode, c: Double): DxirNode =
                op(OpKind.MUL, listOf(x, const(c.toFloat(), x.type)), x.type)

            /** [x] (`[1]`) as a tensor of type [to], every entry its value. */
            fun bcastScalar(x: DxirNode, to: DxirType): DxirNode = op(
                OpKind.BROADCAST, listOf(op(OpKind.RESHAPE, listOf(x), DxirType(x.type.dtype, List(to.rank) { 1 }))), to,
                attrs = mapOf("broadcast_dimensions" to (0 until to.rank).toList()),
            )

            /** `min(x, c)`, as torch's clamp treats a NaN: it stays. */
            fun atMost(x: DxirNode, c: Double): DxirNode {
                val cn = const(c.toFloat(), x.type)
                return op(OpKind.WHERE, listOf(op(OpKind.COMPARE, listOf(x, cn), DxirType(io.tlaloc.core.Bool, x.type.dims), attrs = mapOf("direction" to "GT")), cn, x), x.type)
            }

            /** `max(x, c)`, as torch's clamp treats a NaN: it stays. */
            fun atLeast(x: DxirNode, c: Double): DxirNode {
                val cn = const(c.toFloat(), x.type)
                return op(OpKind.WHERE, listOf(op(OpKind.COMPARE, listOf(x, cn), DxirType(io.tlaloc.core.Bool, x.type.dims), attrs = mapOf("direction" to "LT")), cn, x), x.type)
            }

            /** HF `rotate_half` over the rotary channels: `cat(-x[..., d/2:], x[..., :d/2])`. */
            fun rotateHalf(x: DxirNode, heads: Int): DxirNode {
                // The rotated part's own width — a draft's differs from the target's.
                val rd = x.type.dims[2]
                val half = rd / 2
                val r = x.type.dims[0]
                val t3 = DxirType(F32, listOf(r, heads, rd))
                val tHalf = DxirType(F32, listOf(r, heads, half))
                val x2 = op(
                    OpKind.SLICE, listOf(x), tHalf,
                    attrs = mapOf(
                        "start_indices" to listOf(0, 0, half),
                        "limit_indices" to listOf(r, heads, rd),
                        "strides" to listOf(1, 1, 1),
                    ),
                )
                val x1 = op(
                    OpKind.SLICE, listOf(x), tHalf,
                    attrs = mapOf(
                        "start_indices" to listOf(0, 0, 0),
                        "limit_indices" to listOf(r, heads, half),
                        "strides" to listOf(1, 1, 1),
                    ),
                )
                val negX2 = op(OpKind.NEG, listOf(x2), tHalf)
                return op(
                    OpKind.CONCAT, listOf(negX2, x1), t3,
                    attrs = mapOf("dimension" to 2),
                )
            }

            // ---- the RoPE angles for THIS step's positions ---------------
            // `positions` is [B, T] I32 and is an OPERAND, never derived from
            // seqLens (H1c's decision — a padded row has no correct position
            // to derive, so the convention STATES one). Gathering cos/sin out
            // of a constant table by that operand is an EMBEDDING: the same
            // gather the token lookup is, over a different table.
            val posFlat = op(OpKind.RESHAPE, listOf(positions), DxirType(idx, listOf(r)))
            val anyRope = (0 until m.numLayers).any { config.layer(it).rope }
            val cosT by lazy { const(cosTable, DxirType(F32, listOf(ropePositions, rd))) }
            val sinT by lazy { const(sinTable, DxirType(F32, listOf(ropePositions, rd))) }

            fun bcastToHeads(row: DxirNode, heads: Int, rdO: Int? = null): DxirNode {
                val rd = rdO ?: rd
                val r = row.type.dims[0]
                val unsq = op(OpKind.RESHAPE, listOf(row), DxirType(F32, listOf(r, 1, rd)))
                return op(
                    OpKind.BROADCAST, listOf(unsq), DxirType(F32, listOf(r, heads, rd)),
                    attrs = mapOf("broadcast_dimensions" to listOf(0, 1, 2)),
                )
            }

            /** The cos and sin rows at [pos] (`[rows]`), `[rows, rd]` each; a draft's own tables and width when given. */
            fun ropeRows(pos: DxirNode, rdO: Int? = null, cos: DxirNode = cosT, sin: DxirNode = sinT): Pair<DxirNode, DxirNode> {
                val rd = rdO ?: rd
                val n = pos.type.dims[0]
                return op(OpKind.EMBEDDING, listOf(cos, pos), DxirType(F32, listOf(n, rd))) to
                    op(OpKind.EMBEDDING, listOf(sin, pos), DxirType(F32, listOf(n, rd)))
            }

            /** The (cos, sin) rows of the query heads and of the KV heads at [pos] (`[rows]`). */
            fun ropeAt(
                pos: DxirNode,
                rdO: Int? = null,
                cos: DxirNode = cosT,
                sin: DxirNode = sinT,
                headsO: Int? = null,
                kvHeadsO: Int? = null,
            ): Pair<Pair<DxirNode, DxirNode>, Pair<DxirNode, DxirNode>> {
                val (c, sn) = ropeRows(pos, rdO, cos, sin)
                val nh = headsO ?: config.numHeads
                val nkv = kvHeadsO ?: config.numKvHeads
                return (bcastToHeads(c, nh, rdO) to bcastToHeads(sn, nh, rdO)) to
                    (bcastToHeads(c, nkv, rdO) to bcastToHeads(sn, nkv, rdO))
            }
            val ropeQK = if (anyRope) ropeAt(posFlat) else null
            val ropeQ = ropeQK?.first
            val ropeK = ropeQK?.second

            /**
             * `x*cos + rotate_half(x)*sin`, HF's `apply_rotary_pos_emb`, on
             * the first [rd] channels of each head; the rest pass through.
             */
            fun rope(x: DxirNode, heads: Int, cs: Pair<DxirNode, DxirNode>, rdO: Int? = null): DxirNode {
                val rd = rdO ?: rd
                val r = x.type.dims[0]
                val hd = x.type.dims[2]
                val tRot = DxirType(F32, listOf(r, heads, rd))
                fun channels(from: Int, until: Int) = op(
                    OpKind.SLICE, listOf(x), DxirType(F32, listOf(r, heads, until - from)),
                    attrs = mapOf(
                        "start_indices" to listOf(0, 0, from),
                        "limit_indices" to listOf(r, heads, until),
                        "strides" to listOf(1, 1, 1),
                    ),
                )
                val xr = if (rd == hd) x else channels(0, rd)
                val rotated = op(
                    OpKind.ADD,
                    listOf(
                        op(OpKind.MUL, listOf(xr, cs.first), tRot),
                        op(OpKind.MUL, listOf(rotateHalf(xr, heads), cs.second), tRot),
                    ),
                    tRot,
                )
                if (rd == hd) return rotated
                return op(
                    OpKind.CONCAT, listOf(rotated, channels(rd, hd)), DxirType(F32, listOf(r, heads, hd)),
                    attrs = mapOf("dimension" to 2),
                )
            }

            // ---- attention rows -------------------------------------------
            // Decode: one row per sequence, the operands as given. Prefill:
            // one row per token with a causal length of position + 1; the T
            // rows of a sequence share its block table (PAGED_ATTENTION reads
            // table r / T for row r), so the pages are gathered once per
            // sequence and not once per token. The windowed layers read their
            // own tables the same way.
            val rowTables = blockTables
            // A windowed layer reads only its ring: column j of its table is
            // ring page j (logical block b is on column b % ringPages), so the
            // first ringPages columns are the whole ring and the op reads them
            // as one (PagedAttentionAttrs.RING). A sliding layer then scores
            // at most ringPages * blockSize positions, not the bucket's
            // context. When the bucket is no longer than the ring, the table
            // never wraps and is read as it is.
            val ringPages = m.windowedKv?.ringPages
            val ringRead = ringPages != null && ringPages < maxBlocks
            val windowRowTables = if (windowTables == null || !ringRead) {
                windowTables
            } else {
                op(
                    OpKind.SLICE, listOf(windowTables), DxirType(spec.blockTablesType.dtype, listOf(b, ringPages!!)),
                    attrs = mapOf(
                        "start_indices" to listOf(0, 0),
                        "limit_indices" to listOf(b, ringPages),
                        "strides" to listOf(1, 1),
                    ),
                )
            }
            val rowLens: DxirNode
            // A verify step (speculative decode) is causal over its tokens, as a prefill chunk is.
            if (spec.kind == DecodeGraphKind.DECODE && !spec.speculative) {
                rowLens = seqLens
            } else {
                rowLens = op(
                    OpKind.ADD,
                    listOf(posFlat, const(1, DxirType(idx, listOf(r)))),
                    DxirType(spec.seqLensType.dtype, listOf(r)),
                )
            }

            // ---- packed rows ---------------------------------------------
            // A packed prefill entry runs its row-wise ops on the live tokens only: rows are
            // gathered by packIndex (B x T -> packed) and unpackIndex (packed -> B x T), each
            // clamped at 0. A padding row gathers some live row's values; padding tokens are dead
            // to attention (length 1, slot -1) and to the linear-attention steps (slot -1), and a
            // packed padding row writes no KV (its slot is -1).
            require(config.residualMultiplier == 1.0 || (config.hyper == null && config.gatedResidual == null)) {
                "HfDecoderGraph.build: residual_multiplier is applied to plain residual adds, not to hyper-connections or gated residual streams"
            }
            val packed = spec.packedTokens != null
            if (packed) {
                require(m.windowedKv == null && config.mla == null && config.hyper == null && config.gatedResidual == null &&
                    (0 until m.numLayers).none { config.layer(it).indexer || config.layer(it).ple }) {
                    "HfDecoderGraph.build: packed prefill entries are built for models without windowed KV pools, MLA, " +
                        "hyper-connections, gated residual streams, n-gram memory or indexed attention"
                }
            }
            val rp = spec.rows
            fun clampAt0(ix: DxirNode) = op(
                OpKind.WHERE,
                listOf(
                    op(OpKind.COMPARE, listOf(ix, const(0, ix.type)), DxirType(io.tlaloc.core.Bool, ix.type.dims), attrs = mapOf("direction" to "GE")),
                    ix, const(0, ix.type),
                ),
                ix.type,
            )
            val packAt = packIndex?.let { clampAt0(it) }
            val unpackAt = unpackIndex?.let { clampAt0(it) }
            /** Rows [x] (`[n, ...]`) gathered at [at]. */
            fun gatherRows(x: DxirNode, at: DxirNode): DxirNode {
                val n = x.type.dims[0]
                val rest = x.type.dims.drop(1)
                val w = rest.fold(1) { a, c -> a * c }
                val table = op(OpKind.RESHAPE, listOf(x), DxirType(x.type.dtype, listOf(n, w)))
                val g = op(OpKind.EMBEDDING, listOf(table, at), DxirType(x.type.dtype, listOf(at.type.dims[0], w)))
                return op(OpKind.RESHAPE, listOf(g), DxirType(x.type.dtype, listOf(at.type.dims[0]) + rest))
            }
            /** B x T token rows -> packed rows (identity unpacked). */
            fun packRows(x: DxirNode): DxirNode = if (packAt == null) x else gatherRows(x, packAt)
            /** Packed rows -> B x T token rows (identity unpacked). */
            fun unpackRows(x: DxirNode): DxirNode = if (unpackAt == null) x else gatherRows(x, unpackAt)

            // ---- embed ---------------------------------------------------
            var h = if (!packed) {
                val embed3 = op(
                    OpKind.EMBEDDING, listOf(weight(DecoderWeightRole.EmbedTokens), tokenIds),
                    DxirType(wdt, listOf(b, t, d)),
                )
                f32(op(OpKind.RESHAPE, listOf(embed3), DxirType(wdt, listOf(r, d))))
            } else {
                val ids = op(OpKind.RESHAPE, listOf(packRows(op(OpKind.RESHAPE, listOf(tokenIds), DxirType(idx, listOf(r, 1))))), DxirType(idx, listOf(rp)))
                f32(op(OpKind.EMBEDDING, listOf(weight(DecoderWeightRole.EmbedTokens), ids), DxirType(wdt, listOf(rp, d))))
            }
            if (config.embeddingNorm) h = rmsNorm(h, null, listOf(rp, d))
            config.embedScale?.let { h = times(h, it) }
            // What a value residual blends with (DecoderLayerSpec.valueResidual).
            val embedded = h
            // The KV slots and RoPE rows of the row-wise attention inputs (packed: a padding row's slot is -1).
            val rowSlots = if (!packed) slotMapping else op(
                OpKind.WHERE,
                listOf(
                    op(OpKind.COMPARE, listOf(packIndex!!, const(0, packIndex.type)), DxirType(io.tlaloc.core.Bool, packIndex.type.dims), attrs = mapOf("direction" to "GE")),
                    op(OpKind.RESHAPE, listOf(packRows(op(OpKind.RESHAPE, listOf(slotMapping), DxirType(idx, listOf(r, 1))))), DxirType(idx, listOf(rp))),
                    const(-1, packIndex.type),
                ),
                packIndex.type,
            )
            val ropeQKRows = if (!packed || !anyRope) ropeQK else ropeAt(op(OpKind.RESHAPE, listOf(packRows(op(OpKind.RESHAPE, listOf(posFlat), DxirType(idx, listOf(r, 1))))), DxirType(idx, listOf(rp))))
            val tQ3 = DxirType(F32, listOf(r, config.numHeads, hd))
            val tKv3 = DxirType(F32, listOf(r, config.numKvHeads, hd))
            val plusOne = config.layerNormGainPlusOne

            // ---- linear-attention token slots ---------------------------
            // Each token's state slot: its row's stateSlots entry, or -1 where
            // slotMapping marks it padding (the row rules of LinearStateRows).
            val tokenSlots: DxirNode? = stateSlots?.let { ss ->
                val tIdx = DxirType(idx, listOf(b, t))
                val rowSlots = op(
                    OpKind.BROADCAST, listOf(op(OpKind.RESHAPE, listOf(ss), DxirType(idx, listOf(b, 1)))), tIdx,
                    attrs = mapOf("broadcast_dimensions" to listOf(0, 1)),
                )
                val slots2 = op(OpKind.RESHAPE, listOf(slotMapping), tIdx)
                val live = op(
                    OpKind.COMPARE, listOf(slots2, const(0, tIdx)), DxirType(io.tlaloc.core.Bool, listOf(b, t)),
                    attrs = mapOf("direction" to "GE"),
                )
                op(OpKind.WHERE, listOf(live, rowSlots, const(-1, tIdx)), tIdx)
            }
            val positions2 = stateSlots?.let { op(OpKind.RESHAPE, listOf(positions), DxirType(idx, listOf(b, t))) }

            /** The norm before the MLP, SwiGLU, down_proj, the optional output norm, and the residual add. */
            /** The MLP (or the experts) of layer [l] over its normalized input [hn2], without the residual. */
            fun mlpOut(hn2: DxirNode, l: Int, layerSpec: DecoderLayerSpec, interOverride: Int? = null): DxirNode {
                val r = hn2.type.dims[0]
                val inter0 = interOverride ?: config.intermediateSize
                val tFf = DxirType(F32, listOf(r, inter0))
                if (layerSpec.mlp == MlpKind.MOE) {
                    return moeMlp(
                        this, config, l, layerSpec, hn2, r, ::layerWeight, { xx, wt, out -> proj(xx, wt, out) }, m.cudaKernels,
                        m.prefillExpertActFp4 && spec.kind == DecodeGraphKind.PREFILL, { fp4Of[it] },
                    ) { scaleOf[it] }
                }
                val inter = inter0
                val (gate, up) = if (fusedGroups(config)[DecoderLayerPart.GATE_PROJ] != null) {
                    val gu = proj(hn2, layerWeight(l, DecoderLayerPart.GATE_PROJ), 2 * inter)
                    fun half(i: Int) = op(
                        OpKind.SLICE, listOf(gu), DxirType(F32, listOf(r, inter)),
                        attrs = mapOf(
                            "start_indices" to listOf(0, i * inter),
                            "limit_indices" to listOf(r, (i + 1) * inter),
                            "strides" to listOf(1, 1),
                        ),
                    )
                    half(0) to half(1)
                } else {
                    proj(hn2, layerWeight(l, DecoderLayerPart.GATE_PROJ), inter) to
                        proj(hn2, layerWeight(l, DecoderLayerPart.UP_PROJ), inter)
                }
                val clamp = config.ffnClampThreshold?.takeIf { l < m.numLayers }
                val swiglu = op(
                    OpKind.MUL,
                    // A draft's layers (past the target's) have no clamp.
                    listOf(
                        op(OpKind.SILU, listOf(clamp?.let { atMost(gate, it) } ?: gate), tFf),
                        clamp?.let { atLeast(atMost(up, it), -it) } ?: up,
                    ),
                    tFf,
                )
                var down = proj(swiglu, layerWeight(l, DecoderLayerPart.DOWN_PROJ), d)
                if (layerSpec.postFeedforwardNorm) {
                    down = rmsNorm(
                        down, layerWeight(l, DecoderLayerPart.FEEDFORWARD_OUTPUT_NORM), listOf(r, d),
                        eps = config.outputNormEps, plusOne = plusOne,
                    )
                }
                return down
            }

            /** A layer's attention or MLP output before its residual add, times `residual_multiplier`. */
            fun residualScaled(x: DxirNode): DxirNode =
                if (config.residualMultiplier == 1.0) x else times(x, config.residualMultiplier)

            fun mlp(hAttn: DxirNode, l: Int, layerSpec: DecoderLayerSpec): DxirNode {
                val r = hAttn.type.dims[0]
                val hn2 = rmsNorm(
                    hAttn, layerWeight(l, DecoderLayerPart.POST_ATTENTION_LAYERNORM), listOf(r, d),
                    plusOne = plusOne,
                )
                return op(OpKind.ADD, listOf(hAttn, residualScaled(mlpOut(hn2, l, layerSpec))), hAttn.type)
            }

            fun sliceAt(x: DxirNode, start: List<Int>, limit: List<Int>, strides: List<Int>? = null): DxirNode {
                val st = strides ?: List(start.size) { 1 }
                val dims = limit.indices.map { (limit[it] - start[it] + st[it] - 1) / st[it] }
                return op(OpKind.SLICE, listOf(x), DxirType(x.type.dtype, dims), attrs = mapOf("start_indices" to start, "limit_indices" to limit, "strides" to st))
            }
            fun transpose(x: DxirNode, perm: List<Int>): DxirNode =
                op(OpKind.TRANSPOSE, listOf(x), DxirType(x.type.dtype, perm.map { x.type.dims[it] }), attrs = mapOf("permutation" to perm))
            fun bcast(x: DxirNode, to: List<Int>, dims: List<Int>): DxirNode =
                op(OpKind.BROADCAST, listOf(x), DxirType(x.type.dtype, to), attrs = mapOf("broadcast_dimensions" to dims))
            fun cat(xs: List<DxirNode>, dim: Int): DxirNode {
                val dims = xs[0].type.dims.toMutableList()
                dims[dim] = xs.sumOf { it.type.dims[dim] }
                return op(OpKind.CONCAT, xs, DxirType(xs[0].type.dtype, dims), attrs = mapOf("dimension" to dim))
            }

            // ---- multi-head latent attention (MlaConfig) ------------------
            val mla = config.mla
            val mlaRope by lazy {
                // cos/sin of each position and rope frequency: [positions, rope / 2].
                val half = mla!!.ropeDim / 2
                val c = FloatArray(ropePositions * half)
                val s = FloatArray(ropePositions * half)
                for (p in 0 until ropePositions) for (i in 0 until half) {
                    val a = (p.toFloat() * mla.invFreq[i].toFloat()).toDouble()
                    c[p * half + i] = cos(a).toFloat()
                    s[p * half + i] = sin(a).toFloat()
                }
                val tTab = DxirType(F32, listOf(ropePositions, half))
                val tRow = DxirType(F32, listOf(r, half))
                op(OpKind.EMBEDDING, listOf(const(c, tTab), posFlat), tRow) to op(OpKind.EMBEDDING, listOf(const(s, tTab), posFlat), tRow)
            }

            /**
             * RoPE on interleaved pairs of [x]'s last axis (`[rows, heads, rope]`), as transformers'
             * `apply_rotary_pos_emb_interleave`: pair i of (x[2i], x[2i + 1]) rotated by frequency i,
             * the rotated evens first, then the odds.
             */
            fun ropeInterleaved(x: DxirNode): DxirNode {
                val (rr, heads, rope) = x.type.dims
                val half = rope / 2
                val (c, s) = mlaRope
                val t3 = DxirType(F32, listOf(rr, heads, half))
                val cb = bcast(c, t3.dims, listOf(0, 2))
                val sb = bcast(s, t3.dims, listOf(0, 2))
                val ev = sliceAt(x, listOf(0, 0, 0), listOf(rr, heads, rope), listOf(1, 1, 2))
                val od = sliceAt(x, listOf(0, 0, 1), listOf(rr, heads, rope), listOf(1, 1, 2))
                fun mul(a: DxirNode, b: DxirNode) = op(OpKind.MUL, listOf(a, b), t3)
                val first = op(OpKind.SUB, listOf(mul(ev, cb), mul(od, sb)), t3)
                val second = op(OpKind.ADD, listOf(mul(od, cb), mul(ev, sb)), t3)
                return cat(listOf(first, second), 2)
            }

            /**
             * MLA for layer [l] over its normalized input [xn]: queries and the new latent, the
             * latent and rope key written to the pool at [slots], attention over the pool in the
             * latent (heads' nope queries through their key blocks of kv_b_proj, outputs back
             * through their value blocks), o_proj. Returns the output and the updated pool.
             */
            fun mlaAttention(l: Int, xn: DxirNode, keyIn: DxirNode, slots: DxirNode, tables: DxirNode, lens: DxirNode): Pair<DxirNode, DxirNode> {
                val c = mla!!
                val rr = xn.type.dims[0]
                val heads = config.numHeads
                val qa = rmsNorm(proj(xn, layerWeight(l, DecoderLayerPart.Q_A_PROJ), c.qLoraRank), layerWeight(l, DecoderLayerPart.Q_A_NORM), listOf(rr, c.qLoraRank))
                val q = op(OpKind.RESHAPE, listOf(proj(qa, layerWeight(l, DecoderLayerPart.Q_B_PROJ), heads * (c.nopeDim + c.ropeDim))), DxirType(F32, listOf(rr, heads, c.nopeDim + c.ropeDim)))
                val qNope = sliceAt(q, listOf(0, 0, 0), listOf(rr, heads, c.nopeDim))
                val qRope = ropeInterleaved(sliceAt(q, listOf(0, 0, c.nopeDim), listOf(rr, heads, c.nopeDim + c.ropeDim)))
                val kva = proj(xn, layerWeight(l, DecoderLayerPart.KV_A_PROJ), c.kvLoraRank + c.ropeDim)
                val latent = rmsNorm(sliceAt(kva, listOf(0, 0), listOf(rr, c.kvLoraRank)), layerWeight(l, DecoderLayerPart.KV_A_NORM), listOf(rr, c.kvLoraRank))
                val kRope = ropeInterleaved(op(OpKind.RESHAPE, listOf(sliceAt(kva, listOf(0, c.kvLoraRank), listOf(rr, c.kvLoraRank + c.ropeDim))), DxirType(F32, listOf(rr, 1, c.ropeDim))))
                // kv_b_proj as stored, [heads, nope + v, kvLora]: each head's key block, then its value block.
                val kvb = f32(op(OpKind.RESHAPE, listOf(layerWeight(l, DecoderLayerPart.KV_B_PROJ)), DxirType(wdt, listOf(heads, c.nopeDim + c.valueDim, c.kvLoraRank))))
                val wUk = sliceAt(kvb, listOf(0, 0, 0), listOf(heads, c.nopeDim, c.kvLoraRank))
                val wUv = sliceAt(kvb, listOf(0, c.nopeDim, 0), listOf(heads, c.nopeDim + c.valueDim, c.kvLoraRank))
                val qLat = transpose(
                    op(OpKind.MATMUL, listOf(transpose(qNope, listOf(1, 0, 2)), wUk), DxirType(F32, listOf(heads, rr, c.kvLoraRank))),
                    listOf(1, 0, 2),
                )
                val qFull = cat(listOf(qLat, qRope), 2)
                val entry = cat(listOf(op(OpKind.RESHAPE, listOf(latent), DxirType(F32, listOf(rr, 1, c.kvLoraRank))), kRope), 2)
                val kc = op(OpKind.KV_CACHE_WRITE, listOf(keyIn, entry, slots), keyIn.type)
                val att = op(
                    OpKind.PAGED_ATTENTION, listOf(qFull, kc, kc, tables, lens), DxirType(F32, listOf(rr, heads, c.poolDim)),
                    mapOf("scale" to c.scale),
                )
                val oLat = sliceAt(att, listOf(0, 0, 0), listOf(rr, heads, c.kvLoraRank))
                val o = transpose(
                    op(OpKind.MATMUL, listOf(transpose(oLat, listOf(1, 0, 2)), transpose(wUv, listOf(0, 2, 1))), DxirType(F32, listOf(heads, rr, c.valueDim))),
                    listOf(1, 0, 2),
                )
                val oFlat = op(OpKind.RESHAPE, listOf(o), DxirType(F32, listOf(rr, heads * c.valueDim)))
                return proj(oFlat, layerWeight(l, DecoderLayerPart.O_PROJ), d) to kc
            }

            // ---- hyper-connections (HyperConnectionConfig) -----------------
            /**
             * One mixing of the streams [s] (`[rows, n, d]`): the pre weights' combination of
             * the streams (the sublayer's input), the post weights, and the doubly stochastic
             * mixing matrix (`[rows, n, n]`), from the map [fnW] with biases [baseW] and scales [scaleW].
             */
            fun hyperMix(s: DxirNode, fnW: DxirNode, baseW: DxirNode, scaleW: DxirNode): Triple<DxirNode, DxirNode, DxirNode> {
                val hc = config.hyper!!
                val n = hc.streams
                val rr = s.type.dims[0]
                val flat = op(OpKind.RESHAPE, listOf(s), DxirType(F32, listOf(rr, n * d)))
                val mix = proj(rmsNorm(flat, null, listOf(rr, n * d)), fnW, hc.mixOutputs)
                fun cols(from: Int, until: Int) = sliceAt(mix, listOf(0, from), listOf(rr, until))
                fun base(from: Int, until: Int) = bcast(sliceAt(f32(baseW), listOf(from), listOf(until)), listOf(rr, until - from), listOf(1))
                fun scale(i: Int, width: Int) = bcast(op(OpKind.RESHAPE, listOf(sliceAt(f32(scaleW), listOf(i), listOf(i + 1))), DxirType(F32, emptyList())), listOf(rr, width), emptyList())
                fun affine(x: DxirNode, i: Int, from: Int, until: Int) = op(OpKind.ADD, listOf(op(OpKind.MUL, listOf(x, scale(i, until - from)), x.type), base(from, until)), x.type)
                val tN = DxirType(F32, listOf(rr, n))
                val pre = op(OpKind.SIGMOID, listOf(affine(cols(0, n), 0, 0, n)), tN)
                val post = times(op(OpKind.SIGMOID, listOf(affine(cols(n, 2 * n), 1, n, 2 * n)), tN), 2.0)
                val tNN = DxirType(F32, listOf(rr, n, n))
                var logits: DxirNode = op(OpKind.RESHAPE, listOf(affine(cols(2 * n, hc.mixOutputs), 2, 2 * n, hc.mixOutputs)), tNN)
                fun clampTo(x: DxirNode, v: Double, dir: String): DxirNode {
                    val c = const(v.toFloat(), x.type)
                    val cond = op(OpKind.COMPARE, listOf(x, c), DxirType(io.tlaloc.core.Bool, x.type.dims), attrs = mapOf("direction" to dir))
                    return op(OpKind.WHERE, listOf(cond, c, x), x.type)
                }
                logits = clampTo(clampTo(logits, hc.clampMin, "LT"), hc.clampMax, "GT")
                val rowMax = op(OpKind.MAX, listOf(logits), DxirType(F32, listOf(rr, n)), attrs = mapOf("reduction_dims" to listOf(2)))
                var comb = op(OpKind.EXP, listOf(op(OpKind.SUB, listOf(logits, bcast(rowMax, tNN.dims, listOf(0, 1))), tNN)), tNN)
                val eps = const(hc.eps.toFloat(), DxirType(F32, listOf(rr, n)))
                repeat(hc.sinkhornIters) {
                    // Rows (the last axis) sum to one, then columns.
                    val rs = op(OpKind.ADD, listOf(op(OpKind.SUM, listOf(comb), DxirType(F32, listOf(rr, n)), attrs = mapOf("reduction_dims" to listOf(2))), eps), DxirType(F32, listOf(rr, n)))
                    comb = op(OpKind.DIV, listOf(comb, bcast(rs, tNN.dims, listOf(0, 1))), tNN)
                    val cs = op(OpKind.ADD, listOf(op(OpKind.SUM, listOf(comb), DxirType(F32, listOf(rr, n)), attrs = mapOf("reduction_dims" to listOf(1))), eps), DxirType(F32, listOf(rr, n)))
                    comb = op(OpKind.DIV, listOf(comb, bcast(cs, tNN.dims, listOf(0, 2))), tNN)
                }
                val tS = s.type
                val collapsed = op(
                    OpKind.SUM, listOf(op(OpKind.MUL, listOf(bcast(pre, tS.dims, listOf(0, 1)), s), tS)), DxirType(F32, listOf(rr, d)),
                    attrs = mapOf("reduction_dims" to listOf(1)),
                )
                return Triple(collapsed, post, comb)
            }

            /** The streams after a sublayer: `post_i * out + sum_j comb_ij * stream_j`. */
            fun hyperAdd(s: DxirNode, out: DxirNode, post: DxirNode, comb: DxirNode): DxirNode {
                val tS = s.type
                val added = op(OpKind.MUL, listOf(bcast(post, tS.dims, listOf(0, 1)), bcast(out, tS.dims, listOf(0, 2))), tS)
                return op(OpKind.ADD, listOf(added, op(OpKind.MATMUL, listOf(comb, s), tS)), tS)
            }

            /**
             * The attention half of attention layer [l] over the rows of [hn]
             * (its input norm), with RoPE rows [rq] and [rk], writing K/V at
             * [slots] and reading [tables] up to [lens]: returns `h + attention`
             * and the two updated pools.
             */
            fun attention(
                l: Int,
                layerSpec: DecoderLayerSpec,
                h: DxirNode?,
                hn: DxirNode,
                keyIn: DxirNode,
                valIn: DxirNode,
                slots: DxirNode,
                tables: DxirNode,
                lens: DxirNode,
                rq: Pair<DxirNode, DxirNode>?,
                rk: Pair<DxirNode, DxirNode>?,
                ring: Boolean,
                keep: DxirNode? = null,
                coreIn: (DxirNode) -> DxirNode = { it },
                coreOut: (DxirNode) -> DxirNode = { it },
                hdO: Int? = null,
                qOutO: Int? = null,
                kvOutO: Int? = null,
                rdO: Int? = null,
                qkNormPlusOneO: Boolean? = null,
                headsO: Int? = null,
                kvHeadsO: Int? = null,
                bf16GateAndRawOProj: Boolean = false,
                rawOutConsumer: ((DxirNode, DxirNode, DxirNode) -> Unit)? = null,
            ): Triple<DxirNode, DxirNode, DxirNode> {
                // A DFlash2 draft's own head dim, projection widths and rotary width, when they differ.
                val hd = hdO ?: hd
                val nh = headsO ?: config.numHeads
                val nkv = kvHeadsO ?: config.numKvHeads
                val qOut = qOutO ?: qOut
                val kvOut = kvOutO ?: kvOut
                val rd = rdO ?: rd
                val attScale = config.attentionScale?.toFloat() ?: (1.0f / sqrt(hd.toFloat()))
                val r = hn.type.dims[0]
                val tQ3 = DxirType(F32, listOf(r, nh, hd))
                val tKv3 = DxirType(F32, listOf(r, nkv, hd))
                // With a query gate, q_proj gives [query | gate] per head.
                val qWideDt = if (bf16GateAndRawOProj && layerSpec.queryGate) BF16 else F32
                val qWide = proj(
                    hn, layerWeight(l, DecoderLayerPart.Q_PROJ), if (layerSpec.queryGate) 2 * qOut else qOut, qWideDt,
                )
                val (q, queryGate) = if (!layerSpec.queryGate) {
                    qWide to null
                } else {
                    val w3 = op(OpKind.RESHAPE, listOf(qWide), DxirType(qWideDt, listOf(r, nh, 2 * hd)))
                    val tSlice = DxirType(qWideDt, listOf(r, nh, hd))
                    fun half(from: Int, asF32: Boolean): DxirNode {
                        val sliced = op(
                            OpKind.SLICE, listOf(w3), tSlice,
                            attrs = mapOf(
                                "start_indices" to listOf(0, 0, from),
                                "limit_indices" to listOf(r, nh, from + hd),
                                "strides" to listOf(1, 1, 1),
                            ),
                        )
                        val flat = op(OpKind.RESHAPE, listOf(sliced), DxirType(qWideDt, listOf(r, qOut)))
                        return if (asF32) f32(flat) else flat
                    }
                    half(0, asF32 = true) to half(hd, asF32 = !bf16GateAndRawOProj)
                }
                val k = proj(hn, layerWeight(l, DecoderLayerPart.K_PROJ), kvOut)
                val valueIn = if (!layerSpec.valueResidual) hn else {
                    // torch.lerp(x0, x, sigmoid(w)) = x0 + sigmoid(w) (x - x0)
                    val w = f32(layerWeight(l, DecoderLayerPart.VALUE_RES_LAMBDA))
                    val blend = bcastScalar(op(OpKind.SIGMOID, listOf(w), w.type), hn.type)
                    op(OpKind.ADD, listOf(embedded, op(OpKind.MUL, listOf(blend, op(OpKind.SUB, listOf(hn, embedded), hn.type)), hn.type)), hn.type)
                }
                val v = proj(valueIn, layerWeight(l, DecoderLayerPart.V_PROJ), kvOut)

                var q3: DxirNode = op(OpKind.RESHAPE, listOf(q), tQ3)
                var k3: DxirNode = op(OpKind.RESHAPE, listOf(k), tKv3)
                val v3 = op(OpKind.RESHAPE, listOf(v), tKv3)
                if (layerSpec.qkNorm) {
                    // RMSNorm over each head's head_dim, before RoPE.
                    val g = layerSpec.qkNormGain
                    val po = qkNormPlusOneO ?: config.qkNormGainPlusOne
                    q3 = rmsNorm(q3, if (g) layerWeight(l, DecoderLayerPart.Q_NORM) else null, tQ3.dims, plusOne = po)
                    k3 = rmsNorm(k3, if (g) layerWeight(l, DecoderLayerPart.K_NORM) else null, tKv3.dims, plusOne = po)
                }
                if (config.queryScale != 1.0) q3 = times(q3, config.queryScale)

                val qRot = if (layerSpec.rope) rope(q3, nh, rq!!, rd) else q3
                val kRot = if (layerSpec.rope) rope(k3, nkv, rk!!, rd) else k3

                val kc = op(OpKind.KV_CACHE_WRITE, listOf(keyIn, kRot, slots), keyIn.type)
                val vc = op(OpKind.KV_CACHE_WRITE, listOf(valIn, v3, slots), valIn.type)

                val attAttrs = buildMap<String, Any> {
                    put("scale", attScale.toDouble())
                    if (layerSpec.attention == AttentionKind.SLIDING) {
                        put(io.tlaloc.ir.PagedAttentionAttrs.SLIDING_WINDOW, layerSpec.slidingWindow!!)
                    }
                    if (ring) put(io.tlaloc.ir.PagedAttentionAttrs.RING, true)
                    if (m.cudaKernels) {
                        put(io.tlaloc.ir.PagedAttentionAttrs.FUSED_KERNEL, true)
                        put(io.tlaloc.ir.PagedAttentionAttrs.PREFILL_F16, true)
                    }
                    if (keep != null && config.indexer != null &&
                        keep.type.dims[1] * 32 * config.indexer.chunk == tables.type.dims[1] * m.blockSize
                    ) {
                        put(io.tlaloc.ir.PagedAttentionAttrs.KEEP_BITPACKED, true)
                    }
                }
                // Attention reads each sequence as a row of T (packed rows are unpacked for it).
                val qCore = coreIn(qRot)
                val att = coreOut(
                    op(
                        OpKind.PAGED_ATTENTION,
                        listOfNotNull(qCore, kc, vc, tables, lens, keep),
                        DxirType(F32, listOf(qCore.type.dims[0], nh, hd)),
                        attAttrs,
                    ),
                )
                var attFlat = op(OpKind.RESHAPE, listOf(att), DxirType(F32, listOf(r, qOut)))
                val oProjW = layerWeight(l, DecoderLayerPart.O_PROJ)
                val fuseAttnGateFp8 = bf16GateAndRawOProj && m.cudaKernels && queryGate != null &&
                    !layerSpec.attentionOutputGate && !layerSpec.postAttentionOutputNorm && h == null &&
                    canRawFp8Proj(r, qOut, oProjW, d)
                if (fuseAttnGateFp8) {
                    val qGateOp = opMulti(
                        OpKind.GDN_OUT_NORM_FP8,
                        listOf(attFlat, queryGate!!),
                        listOf(DxirType(F8E4M3FN, listOf(r, qOut)), DxirType(F32, listOf(r))),
                        mapOf(
                            io.tlaloc.ir.GdnOutNormFp8Attrs.HV to 1,
                            io.tlaloc.ir.GdnOutNormFp8Attrs.DV to qOut,
                            io.tlaloc.ir.GdnOutNormFp8Attrs.SIGMOID_GATE to true,
                        ),
                    )
                    val attFp8 = qGateOp.result(0)
                    val attScaleA = qGateOp.result(1)
                    if (rawOutConsumer != null) {
                        val rawO = op(OpKind.MATMUL, listOf(attFp8, oProjW), DxirType(BF16, listOf(r, d)))
                        rawOutConsumer(rawO, attScaleA, scaleOf[oProjW]!!)
                        return Triple(rawO, kc, vc)
                    }
                    val attProj = op(OpKind.FP8_MATMUL, listOf(attFp8, oProjW, attScaleA, scaleOf[oProjW]!!), DxirType(F32, listOf(r, d)))
                    return Triple(attProj, kc, vc)
                }
                if (queryGate != null) {
                    val qgF32 = f32(queryGate)
                    attFlat = op(
                        OpKind.MUL, listOf(attFlat, op(OpKind.SIGMOID, listOf(qgF32), qgF32.type)), attFlat.type,
                    )
                }
                if (layerSpec.attentionOutputGate) {
                    val gate = proj(hn, layerWeight(l, DecoderLayerPart.ATTN_GATE_PROJ), qOut)
                    attFlat = op(
                        OpKind.MUL, listOf(attFlat, op(OpKind.SIGMOID, listOf(gate), gate.type)), attFlat.type,
                    )
                }
                if (rawOutConsumer != null && !layerSpec.postAttentionOutputNorm && h == null) {
                    projRawFp8(attFlat, oProjW, d)?.let { (rawO, sA, sB) ->
                        rawOutConsumer(rawO, sA, sB)
                        return Triple(rawO, kc, vc)
                    }
                }
                var attProj = proj(attFlat, oProjW, d)
                if (layerSpec.postAttentionOutputNorm) {
                    attProj = rmsNorm(
                        attProj, layerWeight(l, DecoderLayerPart.ATTENTION_OUTPUT_NORM), listOf(r, d),
                        eps = config.outputNormEps, plusOne = plusOne,
                    )
                }
                return Triple(if (h == null) attProj else op(OpKind.ADD, listOf(h, residualScaled(attProj)), h.type), kc, vc)
            }

            // ---- gated residual streams (GatedResidualConfig) -------------
            val gr = config.gatedResidual

            /** Each stream of [s] (`[rows, n, d]`) RMS-normalized on its own, times `1 + gain` (`[n * d]`). */
            fun streamNorm(s: DxirNode, gain: DxirNode): DxirNode {
                val (rr, n, dd) = s.type.dims
                val sf = f32(s)
                val normed = rmsNorm(sf, null, listOf(rr, n, dd))
                val g = op(OpKind.ADD, listOf(f32(gain), const(1f, DxirType(F32, listOf(n * dd)))), DxirType(F32, listOf(n * dd)))
                val gB = bcast(op(OpKind.RESHAPE, listOf(g), DxirType(F32, listOf(n, dd))), listOf(rr, n, dd), listOf(1, 2))
                return op(OpKind.MUL, listOf(normed, gB), sf.type)
            }

            /**
             * The gated mix of the streams [s] by a norm gain and the low-rank map [down], [up]:
             * the sublayer's input `[rows, d]`, and either the normalized streams `[rows, n d]`
             * (when [injectW] is null) or the precomputed inject weights `[rows, n]` (when
             * [injectW] is given, avoiding keeping `[rows, n d]` alive across the sublayer).
             */
            fun gatedMix(s: DxirNode, norm: DxirNode, down: DxirNode, up: DxirNode, injectW: DxirNode? = null): Pair<DxirNode, DxirNode> {
                val (rr, n, dd) = s.type.dims
                val snF32 = streamNorm(s, norm)
                val compact = s.type.dtype == BF16
                val sn = if (compact) op(OpKind.CAST, listOf(snF32), DxirType(BF16, snF32.type.dims)) else snF32
                val flat = op(OpKind.RESHAPE, listOf(sn), DxirType(sn.type.dtype, listOf(rr, n * dd)))
                val low = proj(flat, down, gr!!.lowRank)
                val injectWts = injectW?.let { w ->
                    val a = proj(flat, w, n)
                    times(op(OpKind.SIGMOID, listOf(op(OpKind.DIV, listOf(a, const(n.toFloat(), a.type)), a.type)), a.type), 2.0)
                }
                val lowAct = op(OpKind.SILU, listOf(op(OpKind.DIV, listOf(low, const(n.toFloat(), low.type)), low.type)), low.type)
                val upOut = proj(lowAct, up, n * dd)
                val wts = op(OpKind.SIGMOID, listOf(upOut), upOut.type)
                val mixed = op(OpKind.MUL, listOf(op(OpKind.RESHAPE, listOf(wts), snF32.type), f32(sn)), snF32.type)
                val x = op(OpKind.MEAN, listOf(mixed), DxirType(F32, listOf(rr, dd)), attrs = mapOf("reduction_dims" to listOf(1)))
                return x to (injectWts ?: flat)
            }

            /**
             * Fused CUDA gated-residual mix for large prefill chunks: optionally fuses the prior
             * sublayer's inject, runs per-stream RMSNorm + row-absmax FP8 quant + injectW projection
             * in `@tlaloc_hc_prep`, runs `HC DOWN` FP8 GEMM and unscaled BF16 `HC UP` FP8 GEMM, and
             * fuses scale epilogue + `mean_s(sigmoid(up) * sn)` in `@tlaloc_hc_mix`.
             */
            fun canFuseGatedMix(s: DxirNode, down: DxirNode, up: DxirNode): Boolean {
                val (rr, n, dd) = s.type.dims
                return m.cudaKernels && spec.kind == DecodeGraphKind.PREFILL && s.type.dtype == BF16 &&
                    rr >= 128 && rr % 16 == 0 && (n * dd) % 16 == 0 && gr!!.lowRank % 16 == 0 &&
                    down.type.dtype == F8E4M3FN && up.type.dtype == F8E4M3FN &&
                    scaleOf[down] != null && scaleOf[up] != null
            }

            /**
             * Fused CUDA gated-residual mix for decode steps: uses BF16 `@tlaloc_hc_prep` so
             * `HC DOWN` stays on XLA's Triton GEMM (never emitting an FP8 `dot_general`, which
             * disables Triton GEMM on SM121), then uses fused Up+Mix `@tlaloc_hc_mix` for
             * `R >= 32` (batch 4..16) or Triton `HC UP` + unscaled `@tlaloc_hc_mix` for `R < 32`.
             */
            fun canFuseGatedMixDecode(s: DxirNode, down: DxirNode, up: DxirNode): Boolean {
                val (_, n, dd) = s.type.dims
                return m.cudaKernels && spec.kind == DecodeGraphKind.DECODE && s.type.dtype == BF16 &&
                    (n * dd) % 16 == 0 && gr!!.lowRank % 16 == 0 &&
                    down.type.dtype == F8E4M3FN && up.type.dtype == F8E4M3FN &&
                    scaleOf[up] != null
            }

            fun gatedMixFusedDecode(
                s: DxirNode,
                norm: DxirNode,
                down: DxirNode,
                up: DxirNode,
                injectW: DxirNode,
                prevInject: PendingInject? = null,
            ): Triple<DxirNode, DxirNode, DxirNode> {
                val (rr, n, dd) = s.type.dims
                val nd = n * dd
                val prepAttrs = mapOf<String, Any>(io.tlaloc.ir.GatedResidualPrepAttrs.EPS to config.rmsNormEps)
                val (sOut, flatBf16, invRms, nextWts) = if (prevInject != null) {
                    val prepOps = buildList {
                        add(s); add(norm); add(injectW); add(prevInject.subOut); add(prevInject.wts)
                        if (prevInject.scaleA != null && prevInject.scaleB != null) {
                            add(prevInject.scaleA); add(prevInject.scaleB)
                        }
                    }
                    val prep = opMulti(
                        OpKind.GATED_RESIDUAL_PREP,
                        prepOps,
                        listOf(
                            s.type,
                            DxirType(BF16, listOf(rr, nd)),
                            DxirType(F32, listOf(rr, n)),
                            DxirType(F32, listOf(rr, n)),
                        ),
                        prepAttrs,
                    )
                    listOf(prep.result(0), prep.result(1), prep.result(2), prep.result(3))
                } else {
                    val prep = opMulti(
                        OpKind.GATED_RESIDUAL_PREP,
                        listOf(s, norm, injectW),
                        listOf(
                            DxirType(BF16, listOf(rr, nd)),
                            DxirType(F32, listOf(rr, n)),
                            DxirType(F32, listOf(rr, n)),
                        ),
                        prepAttrs,
                    )
                    listOf(s, prep.result(0), prep.result(1), prep.result(2))
                }
                val low = proj(flatBf16, down, gr!!.lowRank)
                val x = if (rr >= 32) {
                    op(
                        OpKind.GATED_RESIDUAL_MIX,
                        listOf(sOut, invRms, norm, low, up, scaleOf[up]!!),
                        DxirType(F32, listOf(rr, dd)),
                    )
                } else {
                    val lowAct = op(OpKind.SILU, listOf(op(OpKind.DIV, listOf(low, const(n.toFloat(), low.type)), low.type)), low.type)
                    val upOut = proj(lowAct, up, nd)
                    op(
                        OpKind.GATED_RESIDUAL_MIX,
                        listOf(sOut, invRms, norm, upOut),
                        DxirType(F32, listOf(rr, dd)),
                    )
                }
                return Triple(sOut, x, nextWts)
            }

            fun gatedMixFused(
                s: DxirNode,
                norm: DxirNode,
                down: DxirNode,
                up: DxirNode,
                injectW: DxirNode,
                prevInject: PendingInject? = null,
                emitXFp8: Boolean = false,
            ): Triple<DxirNode, DxirNode, DxirNode> {
                val (rr, n, dd) = s.type.dims
                val nd = n * dd
                val prepAttrs = mapOf<String, Any>(io.tlaloc.ir.GatedResidualPrepAttrs.EPS to config.rmsNormEps)
                val (sOut, flatFp8, aScale, invRms, nextWts) = if (prevInject != null) {
                    val prepOps = buildList {
                        add(s); add(norm); add(injectW); add(prevInject.subOut); add(prevInject.wts)
                        if (prevInject.scaleA != null && prevInject.scaleB != null) {
                            add(prevInject.scaleA); add(prevInject.scaleB)
                        }
                    }
                    val prep = opMulti(
                        OpKind.GATED_RESIDUAL_PREP,
                        prepOps,
                        listOf(
                            s.type,
                            DxirType(F8E4M3FN, listOf(rr, nd)),
                            DxirType(F32, listOf(rr)),
                            DxirType(F32, listOf(rr, n)),
                            DxirType(F32, listOf(rr, n)),
                        ),
                        prepAttrs,
                    )
                    listOf(prep.result(0), prep.result(1), prep.result(2), prep.result(3), prep.result(4))
                } else {
                    val prep = opMulti(
                        OpKind.GATED_RESIDUAL_PREP,
                        listOf(s, norm, injectW),
                        listOf(
                            DxirType(F8E4M3FN, listOf(rr, nd)),
                            DxirType(F32, listOf(rr)),
                            DxirType(F32, listOf(rr, n)),
                            DxirType(F32, listOf(rr, n)),
                        ),
                        prepAttrs,
                    )
                    listOf(s, prep.result(0), prep.result(1), prep.result(2), prep.result(3))
                }
                val low = op(
                    OpKind.FP8_MATMUL,
                    listOf(flatFp8, down, aScale, scaleOf[down]!!),
                    DxirType(F32, listOf(rr, gr!!.lowRank)),
                )
                // Fused Up+Mix: computes silu(low / N) @ up * upScaleB and mean_s(sigmoid(up) * sn)
                // in registers inside @tlaloc_hc_mix without materializing [R, N*D] up in HBM.
                val x = if (emitXFp8) {
                    val mix = opMulti(
                        OpKind.GATED_RESIDUAL_MIX,
                        listOf(sOut, invRms, norm, low, up, scaleOf[up]!!),
                        listOf(
                            DxirType(F32, listOf(rr, dd)),
                            DxirType(F8E4M3FN, listOf(rr, dd)),
                            DxirType(F32, listOf(rr)),
                        ),
                    )
                    val xNode = mix.result(0)
                    fp8QuantCache[xNode] = mix.result(1) to mix.result(2)
                    xNode
                } else {
                    op(
                        OpKind.GATED_RESIDUAL_MIX,
                        listOf(sOut, invRms, norm, low, up, scaleOf[up]!!),
                        DxirType(F32, listOf(rr, dd)),
                    )
                }
                return Triple(sOut, x, nextWts)
            }

            /** The streams [s] plus a sublayer's [out], added to stream i times precomputed [wts] (`[rows, n]`). */
            fun injectWithWts(s: DxirNode, wts: DxirNode, out: DxirNode): DxirNode {
                val sf = f32(s)
                val added = op(OpKind.MUL, listOf(bcast(wts, sf.type.dims, listOf(0, 1)), bcast(out, sf.type.dims, listOf(0, 2))), sf.type)
                val sum = op(OpKind.ADD, listOf(sf, added), sf.type)
                return if (s.type.dtype == F32) sum else op(OpKind.CAST, listOf(sum), s.type)
            }

            /** The streams [s] plus a sublayer's [out], added to stream i times `2 sigmoid(inject(flat) / n)[i]`. */
            fun inject(s: DxirNode, flat: DxirNode, injectW: DxirNode, out: DxirNode): DxirNode {
                val n = s.type.dims[1]
                val a = proj(flat, injectW, n)
                val wts = times(op(OpKind.SIGMOID, listOf(op(OpKind.DIV, listOf(a, const(n.toFloat(), a.type)), a.type)), a.type), 2.0)
                return injectWithWts(s, wts, out)
            }

            // ---- the n-gram memory (PleConfig) ---------------------------
            /**
             * The n-gram memory of layer [l] over the streams [s] (`[rows, n, d]`): the term added
             * to them, and its updated history and conv pools. Each token's history (the tokens
             * before it, an eos ending it) comes from a causal conv over `id - eos`, whose channel
             * c picks the token c + 1 back; the hashed rows of the table give the embedding; the
             * dilated conv runs as an undilated one with zeros between its taps.
             */
            fun pleTerm(l: Int, s: DxirNode, historyIn: DxirNode, convIn: DxirNode): Triple<DxirNode, DxirNode, DxirNode> {
                val p = config.ple!!
                val (rr, n, dd) = s.type.dims
                val wd = n * dd
                val ng = p.ngramSize
                val eos = p.eosTokenId
                val histCommit = commitOf("pleHistoryRecords$l")
                val convCommit = commitOf("pleConvRecords$l")
                fun lw(part: DecoderLayerPart) = layerWeight(l, part)
                val tIdx = DxirType(idx, listOf(b, t))
                val rel = op(OpKind.CAST, listOf(op(OpKind.SUB, listOf(tokenIds, const(eos, tIdx)), tIdx)), DxirType(F32, listOf(b, t)))
                val relC = bcast(op(OpKind.RESHAPE, listOf(rel), DxirType(F32, listOf(b, t, 1))), listOf(b, t, ng - 1), listOf(0, 1, 2))
                val pick = FloatArray(ng * (ng - 1)) { i -> if (i / (ng - 1) == ng - 2 - i % (ng - 1)) 1f else 0f }
                val hist = causalConv(this, relC, const(pick, DxirType(F32, listOf(ng, ng - 1))), historyIn, tokenSlots!!, positions2!!, histCommit, m.cudaKernels)
                val eosR = const(eos, DxirType(idx, listOf(rr, 1)))
                val back = ArrayList<DxirNode>()
                for (c in 0 until ng - 1) {
                    val ch = sliceAt(hist.result(0), listOf(0, 0, c), listOf(b, t, c + 1))
                    var tok = op(OpKind.ADD, listOf(op(OpKind.CAST, listOf(op(OpKind.RESHAPE, listOf(ch), DxirType(F32, listOf(rr, 1)))), DxirType(idx, listOf(rr, 1))), eosR), DxirType(idx, listOf(rr, 1)))
                    if (c > 0) {
                        val ended = op(OpKind.COMPARE, listOf(back.last(), eosR), DxirType(io.tlaloc.core.Bool, listOf(rr, 1)), attrs = mapOf("direction" to "EQ"))
                        tok = op(OpKind.WHERE, listOf(ended, eosR, tok), tok.type)
                    }
                    back += tok
                }
                val pleIndex = p.layers.indexOf(l)
                val ids = op(
                    OpKind.NGRAM_HASH, listOf(cat(listOf(op(OpKind.RESHAPE, listOf(tokenIds), DxirType(idx, listOf(rr, 1)))) + back, 1)),
                    DxirType(io.tlaloc.core.I32, listOf(rr, p.heads)),
                    attrs = mapOf("multipliers" to p.multipliers(pleIndex), "orders" to p.orders, "moduli" to p.moduli(pleIndex), "offsets" to p.offsets(pleIndex)),
                )
                val table = lw(DecoderLayerPart.PLE_TABLE)
                val emb = fp4Of[table]?.let { (scales, scale2) ->
                    val rows = op(OpKind.NVFP4_EMBEDDING, listOf(table, scales, scale2, ids), DxirType(F32, listOf(rr, p.heads, p.headDim)))
                    op(OpKind.RESHAPE, listOf(rows), DxirType(F32, listOf(rr, p.embedDim)))
                } ?: run {
                    val rows = op(OpKind.EMBEDDING, listOf(table, ids), DxirType(table.type.dtype, listOf(rr, p.heads, p.headDim)))
                    f32(op(OpKind.RESHAPE, listOf(rows), DxirType(table.type.dtype, listOf(rr, p.embedDim))))
                }
                val key = streamNorm(op(OpKind.RESHAPE, listOf(proj(emb, lw(DecoderLayerPart.PLE_KEY_PROJ), wd)), s.type), lw(DecoderLayerPart.PLE_NORM_KEY))
                val value = proj(emb, lw(DecoderLayerPart.PLE_VALUE_PROJ), dd)
                val query = streamNorm(s, lw(DecoderLayerPart.PLE_NORM_QUERY))
                val tN = DxirType(F32, listOf(rr, n))
                val agree = op(OpKind.SUM, listOf(op(OpKind.MUL, listOf(key, query), s.type)), tN, attrs = mapOf("reduction_dims" to listOf(2)))
                val gate = op(OpKind.DIV, listOf(agree, const(sqrt(dd.toDouble()).toFloat(), tN)), tN)
                // sqrt(max(|gate|, 1e-6)) * sign(gate)
                val mag = op(OpKind.ABS, listOf(gate), tN)
                val floor = const(1e-6f, tN)
                val small = op(OpKind.COMPARE, listOf(mag, floor), DxirType(io.tlaloc.core.Bool, listOf(rr, n)), attrs = mapOf("direction" to "LT"))
                val root = op(OpKind.SQRT, listOf(op(OpKind.WHERE, listOf(small, floor, mag), tN)), tN)
                val signed = op(OpKind.MUL, listOf(root, op(OpKind.SIGN, listOf(gate), tN)), tN)
                val gated = op(
                    OpKind.MUL,
                    listOf(bcast(op(OpKind.SIGMOID, listOf(signed), tN), s.type.dims, listOf(0, 1)), bcast(value, s.type.dims, listOf(0, 2))),
                    s.type,
                )
                val normed = op(OpKind.RESHAPE, listOf(streamNorm(gated, lw(DecoderLayerPart.PLE_NORM_CONV))), DxirType(F32, listOf(b, t, wd)))
                // The kernel [K, wd] with dilation - 1 rows of zeros between its taps.
                val kernel = f32(lw(DecoderLayerPart.PLE_CONV1D))
                val taps = ArrayList<DxirNode>()
                for (k in 0 until p.convKernel) {
                    taps += sliceAt(kernel, listOf(k, 0), listOf(k + 1, wd))
                    if (k < p.convKernel - 1 && p.dilation > 1) taps += const(0f, DxirType(F32, listOf(p.dilation - 1, wd)))
                }
                val dense = cat(taps, 0)
                val conv = causalConv(this, normed, dense, convIn, tokenSlots, positions2, convCommit, m.cudaKernels)
                if (histCommit != null) {
                    extraOut["pleHistoryRecords$l"] = hist.result(2)
                    extraOut["pleConvRecords$l"] = conv.result(2)
                }
                val convOut = op(OpKind.RESHAPE, listOf(op(OpKind.SILU, listOf(conv.result(0)), normed.type)), s.type)
                val flatGated = gated
                return Triple(op(OpKind.ADD, listOf(flatGated, convOut), s.type), hist.result(1), conv.result(1))
            }

            // ---- the indexer of query-selective sparse attention ---------
            /**
             * The pool slot of each position in [pos] (`[n]`) of the sequence of table row
             * [tableRow] (`[n]`), through [blockTables]; a position past the table's last page
             * reads its last column.
             */
            fun slotOf(pos: DxirNode, tableRow: DxirNode): DxirNode {
                val n = pos.type.dims[0]
                val bs = m.blockSize
                val iT = DxirType(idx, listOf(n))
                fun splat(v: Int) = const(v, iT)
                val page = op(OpKind.DIV, listOf(pos, splat(bs)), iT)
                val beyond = op(OpKind.COMPARE, listOf(page, splat(maxBlocks - 1)), DxirType(io.tlaloc.core.Bool, listOf(n)), attrs = mapOf("direction" to "GT"))
                val col = op(OpKind.WHERE, listOf(beyond, splat(maxBlocks - 1), page), iT)
                val at = op(OpKind.ADD, listOf(op(OpKind.MUL, listOf(tableRow, splat(maxBlocks)), iT), col), iT)
                val pageId = op(OpKind.RESHAPE, listOf(op(OpKind.EMBEDDING, listOf(op(OpKind.RESHAPE, listOf(blockTables), DxirType(idx, listOf(b * maxBlocks, 1))), at), DxirType(idx, listOf(n, 1)))), iT)
                val within = op(OpKind.SUB, listOf(pos, op(OpKind.MUL, listOf(page, splat(bs)), iT)), iT)
                return op(OpKind.ADD, listOf(op(OpKind.MUL, listOf(pageId, splat(bs)), iT), within), iT)
            }

            /**
             * The indexer of attention layer [l] over its input [x] at positions [pos]: its key
             * written to [keysIn] at [slots]; the pooled key of the chunk a row completes (the mean
             * of the chunk's keys, normalized and rotated at the chunk's first position) written
             * to [chunksIn] at the row's slot; and the chunks each row keeps, or null when this
             * entry's context keeps every chunk. Returns (keep, keys, chunk keys).
             */
            fun indexerKeep(
                l: Int,
                x: DxirNode,
                pos: DxirNode,
                slots: DxirNode,
                tables: DxirNode,
                lens: DxirNode,
                rowsPerTable: Int,
                keysIn: DxirNode,
                chunksIn: DxirNode,
            ): Triple<DxirNode?, DxirNode, DxirNode> {
                val ix = config.indexer!!
                val rr = x.type.dims[0]
                val hI = ix.heads
                val dI = ix.headDim
                val c = ix.chunk
                fun lw(part: DecoderLayerPart) = layerWeight(l, part)
                val iT = DxirType(idx, listOf(rr))
                fun splat(v: Int) = const(v, iT)
                val qk = proj(x, lw(DecoderLayerPart.INDEXER_QK_PROJ), (hI + 1) * dI)
                val q = op(OpKind.RESHAPE, listOf(sliceAt(qk, listOf(0, 0), listOf(rr, hI * dI))), DxirType(F32, listOf(rr, hI, dI)))
                val k = op(OpKind.RESHAPE, listOf(sliceAt(qk, listOf(0, hI * dI), listOf(rr, (hI + 1) * dI))), DxirType(F32, listOf(rr, 1, dI)))
                val qn = rmsNorm(q, lw(DecoderLayerPart.INDEXER_Q_NORM), q.type.dims, plusOne = true)
                val (cq, sq) = ropeRows(pos)
                val qr = rope(qn, hI, bcastToHeads(cq, hI) to bcastToHeads(sq, hI))
                val keys = op(OpKind.KV_CACHE_WRITE, listOf(keysIn, k, slots), keysIn.type)
                val tableRow = const(FloatArray(rr) { (it / rowsPerTable).toFloat() }, iT)
                val early = op(OpKind.COMPARE, listOf(pos, splat(c - 1)), DxirType(io.tlaloc.core.Bool, listOf(rr)), attrs = mapOf("direction" to "LT"))
                val start = op(OpKind.WHERE, listOf(early, splat(0), op(OpKind.SUB, listOf(pos, splat(c - 1)), iT)), iT)
                val flatKeys = op(OpKind.RESHAPE, listOf(keys), DxirType(keys.type.dtype, listOf(keys.type.dims[0] * keys.type.dims[1], dI)))
                val members = (0 until c).map { j ->
                    val at = slotOf(op(OpKind.ADD, listOf(start, splat(j)), iT), tableRow)
                    f32(op(OpKind.RESHAPE, listOf(op(OpKind.EMBEDDING, listOf(flatKeys, at), DxirType(keys.type.dtype, listOf(rr, dI)))), DxirType(keys.type.dtype, listOf(rr, 1, dI))))
                }
                val mean = op(OpKind.MEAN, listOf(cat(members, 1)), DxirType(F32, listOf(rr, dI)), attrs = mapOf("reduction_dims" to listOf(1)))
                val kn = rmsNorm(op(OpKind.RESHAPE, listOf(mean), DxirType(F32, listOf(rr, 1, dI))), lw(DecoderLayerPart.INDEXER_K_NORM), listOf(rr, 1, dI), plusOne = true)
                val (ck, sk) = ropeRows(start)
                val kr = rope(kn, 1, bcastToHeads(ck, 1) to bcastToHeads(sk, 1))
                // A row completes a chunk when position + 1 is a multiple of the chunk.
                val next = op(OpKind.ADD, listOf(pos, splat(1)), iT)
                val rem = op(OpKind.SUB, listOf(next, op(OpKind.MUL, listOf(op(OpKind.DIV, listOf(next, splat(c)), iT), splat(c)), iT)), iT)
                val completes = op(OpKind.COMPARE, listOf(rem, splat(0)), DxirType(io.tlaloc.core.Bool, listOf(rr)), attrs = mapOf("direction" to "EQ"))
                val chunks = op(OpKind.KV_CACHE_WRITE, listOf(chunksIn, kr, op(OpKind.WHERE, listOf(completes, slots, splat(-1)), iT)), chunksIn.type)
                val ctx = maxBlocks * m.blockSize
                val keep = if (ctx <= ix.denseContext) {
                    null
                } else {
                    val numChunks = ctx / c
                    val bitpacked = m.cudaKernels && numChunks >= 512 && numChunks % 32 == 0
                    val keepCols = if (bitpacked) numChunks / 32 else numChunks
                    op(
                        OpKind.INDEXER_TOPK, listOf(qr, chunks, tables, lens), DxirType(io.tlaloc.core.I32, listOf(rr, keepCols)),
                        attrs = buildMap {
                            put("chunk", c)
                            put("top_k", ix.topK)
                            put("scale", 1.0 / sqrt(dI.toDouble()))
                            if (m.cudaKernels) put(io.tlaloc.ir.IndexerTopkAttrs.FUSED_KERNEL, true)
                            if (bitpacked) put(io.tlaloc.ir.IndexerTopkAttrs.BITPACKED, true)
                        },
                    )
                }
                return Triple(keep, keys, chunks)
            }

            // ---- decoder layers -----------------------------------------
            val poolOuts = ArrayList<DxirNode>(2 * m.numLayers)
            val draftTaps = ArrayList<DxirNode>()
            val debugTaps = ArrayList<DxirNode>()
            // Hyper-connected or gated residual streams: the embedding starts every stream.
            // During large prefill chunks with BF16 weights, keep gated residual streams in BF16
            // to halve [rows, 4, hidden] memory bandwidth across all layers.
            val numStreams = config.hyper?.streams ?: gr?.streams
            // The wide residual's reader/writer compute in F32; its streams stay F32.
            val wide = gr?.hasRetention == true
            val bf16Prefill = gr != null && !wide && spec.kind == DecodeGraphKind.PREFILL && r >= 512 && wdt == BF16
            val bf16Streams = bf16Prefill || (gr != null && !wide && m.cudaKernels && spec.kind == DecodeGraphKind.DECODE && wdt == BF16)
            var streams: DxirNode? = numStreams?.let { n ->
                val hInit = if (bf16Streams) op(OpKind.CAST, listOf(h), DxirType(BF16, h.type.dims)) else h
                val s3 = bcast(hInit, listOf(r, n, d), listOf(0, 2))
                // The wide residual's reader/writer take the streams flat, [rows, n*d].
                if (wide) op(OpKind.RESHAPE, listOf(s3), DxirType(s3.type.dtype, listOf(r, n * d))) else s3
            }
            var pendingInject: PendingInject? = null
            fun flushPendingInject() {
                pendingInject?.let { pi ->
                    val scaledOut = if (pi.scaleA != null && pi.scaleB != null) {
                        val rawF = f32(pi.subOut)
                        val saB = bcast(pi.scaleA, rawF.type.dims, listOf(0))
                        val sbB = bcast(pi.scaleB, rawF.type.dims, listOf(1))
                        op(OpKind.MUL, listOf(op(OpKind.MUL, listOf(rawF, saB), rawF.type), sbB), rawF.type)
                    } else {
                        pi.subOut
                    }
                    streams = injectWithWts(streams!!, pi.wts, scaledOut)
                    pendingInject = null
                }
            }
            /**
             * One plain-residual layer over the given pools: the Gated DeltaNet
             * or full-attention branch of the layer loop, shared by the stock
             * pass and LoopRes's extra passes (which run the same weights over
             * their own pools). [emit] receives the layer's two updated pools.
             */
            fun runPlainLayer(
                l: Int,
                poolA: DxirNode,
                poolB: DxirNode,
                hIn: DxirNode,
                recSuffix: String = "",
                emit: (DxirNode, DxirNode) -> Unit,
            ): DxirNode {
                val layerSpec = config.layer(l)
                val hn = rmsNorm(
                    hIn, layerWeight(l, DecoderLayerPart.INPUT_LAYERNORM), listOf(rp, d), plusOne = plusOne,
                )
                if (layerSpec.mixer == TokenMixer.GATED_DELTA_NET) {
                    val net = gatedDeltaNet(
                        this, config, l, hn, b, t, ::layerWeight, { xx, wt, out, dt -> proj(xx, wt, out, dt) },
                        poolA, poolB, tokenSlots!!, positions2!!,
                        { x, gain, dims -> rmsNorm(x, gain, dims) },
                        cudaKernels = m.cudaKernels,
                        unpack = ::unpackRows, pack = ::packRows,
                        commit = commitOf("recurrentRecords$l$recSuffix"),
                        convCommit = commitOf("convRecords$l$recSuffix"),
                    )
                    emit(net.conv, net.state)
                    net.records?.let { extraOut["recurrentRecords$l$recSuffix"] = it }
                    net.convRecords?.let { extraOut["convRecords$l$recSuffix"] = it }
                    val hOut = mlp(op(OpKind.ADD, listOf(hIn, net.out), hIn.type), l, layerSpec)
                    // Under LoopRes a core layer runs once per pass; the draft reads the FINAL
                // pass's hidden state, so tap only that execution (or the single one
                // outside the core).
                if (dflash != null && l in dflash.targetLayers &&
                    (recSuffix.isNotEmpty() || m.loopRes == null || l < m.loopRes.loopStart || l >= m.loopRes.loopEnd)
                ) draftTaps += hOut
                    return hOut
                }
                val windowed = spec.isWindowed(l)
                val (hAttn, kc, vc) = attention(
                    l, layerSpec, hIn, hn, poolA, poolB,
                    if (windowed) windowSlots!! else rowSlots,
                    if (windowed) windowRowTables!! else rowTables,
                    rowLens, ropeQKRows?.first, ropeQKRows?.second, windowed && ringRead,
                    coreIn = ::unpackRows, coreOut = ::packRows,
                )
                emit(kc, vc)
                val hOut = mlp(hAttn, l, layerSpec)
                // Under LoopRes a core layer runs once per pass; the draft reads the FINAL
                // pass's hidden state, so tap only that execution (or the single one
                // outside the core).
                if (dflash != null && l in dflash.targetLayers &&
                    (recSuffix.isNotEmpty() || m.loopRes == null || l < m.loopRes.loopStart || l >= m.loopRes.loopEnd)
                ) draftTaps += hOut
                return hOut
            }

            val loopRes = m.loopRes
            if (loopRes != null) {
                // The LoopRes schedule (the reference plugin's forward): prelude and
                // pass 1 run the layers in order, banking the prelude's output and
                // every superblock output; each later pass routes before every
                // superblock and once at the exit, over its OWN pools; the coda runs
                // last. Pass 1's pool outputs stay in layer order; the extra passes'
                // go to extraOut under their pool names.
                val lrH = loopRes.numHeads
                val lrDh = d / lrH
                val lrScale = 1.0 / sqrt(lrDh.toDouble())
                val wNormKey = weight(DecoderWeightRole.LoopRes(LoopResPart.NORM_KEY))
                val wNormQuery = if (loopRes.queryRank > 0) weight(DecoderWeightRole.LoopRes(LoopResPart.NORM_QUERY)) else null
                val wKLoop = weight(DecoderWeightRole.LoopRes(LoopResPart.K_LOOP))
                val wWPseudo = weight(DecoderWeightRole.LoopRes(LoopResPart.W_PSEUDO))
                val wRelBias = weight(DecoderWeightRole.LoopRes(LoopResPart.REL_BIAS))
                val bank = LinkedHashMap<String, DxirNode>()
                val normBank = LinkedHashMap<String, DxirNode>()
                fun bankInsert(key: String, v: DxirNode) {
                    bank[key] = v
                    normBank[key] = rmsNorm(v, wNormKey, listOf(rp, d), plusOne = true)
                }

                /**
                 * The router call at ([passIdx], [siteIdx]): a per-token, per-head
                 * softmax mixture over the banked states, in FP32. The query is the
                 * site's pseudo-query plus a SiLU low-rank correction of the current
                 * hidden state; the keys are the normalized bank plus `k_loop`; the
                 * logits add the site's `rel_bias`. Port of ServingLoopResRouter.route.
                 */
                fun route(passIdx: Int, siteIdx: Int): DxirNode {
                    val (keys, kids, rids) = loopRes.sources(passIdx, siteIdx)
                    val k = keys.size
                    val hCurr = bank.getValue(keys.last())
                    val pIdx = minOf(passIdx - 2, loopRes.passSlots - 1)
                    val wp = op(
                        OpKind.RESHAPE,
                        listOf(sliceAt(wWPseudo, listOf(pIdx, siteIdx, 0), listOf(pIdx + 1, siteIdx + 1, d))),
                        DxirType(F32, listOf(d)),
                    )
                    var q = bcast(wp, listOf(rp, d), listOf(1))
                    if (loopRes.queryRank > 0) {
                        val hc = rmsNorm(hCurr, wNormQuery, listOf(rp, d), plusOne = true)
                        val aq = weight(DecoderWeightRole.LoopResQuery(siteIdx, up = false))
                        val bq = weight(DecoderWeightRole.LoopResQuery(siteIdx, up = true))
                        val low = proj(hc, aq, loopRes.queryRank)
                        q = op(OpKind.ADD, listOf(q, proj(op(OpKind.SILU, listOf(low), low.type), bq, d)), q.type)
                    }
                    val qh = op(OpKind.RESHAPE, listOf(q), DxirType(F32, listOf(rp, lrH, lrDh)))
                    val tRH1 = DxirType(F32, listOf(rp, lrH, 1))
                    val logits = ArrayList<DxirNode>(k)
                    val biasCols = ArrayList<DxirNode>(k)
                    for (j in 0 until k) {
                        val kl = op(
                            OpKind.RESHAPE,
                            listOf(sliceAt(wKLoop, listOf(kids[j], 0), listOf(kids[j] + 1, d))),
                            DxirType(F32, listOf(1, lrH, lrDh)),
                        )
                        val klB = bcast(kl, listOf(rp, lrH, lrDh), listOf(0, 1, 2))
                        val nk = op(OpKind.RESHAPE, listOf(normBank.getValue(keys[j])), DxirType(F32, listOf(rp, lrH, lrDh)))
                        val kh = op(OpKind.ADD, listOf(nk, klB), nk.type)
                        val dot = op(
                            OpKind.SUM, listOf(op(OpKind.MUL, listOf(qh, kh), kh.type)),
                            DxirType(F32, listOf(rp, lrH)), attrs = mapOf("reduction_dims" to listOf(2)),
                        )
                        logits += op(OpKind.RESHAPE, listOf(times(dot, lrScale)), tRH1)
                        val rb = if (lrH == 1) {
                            sliceAt(wRelBias, listOf(siteIdx, rids[j]), listOf(siteIdx + 1, rids[j] + 1))
                        } else {
                            sliceAt(wRelBias, listOf(siteIdx, 0, rids[j]), listOf(siteIdx + 1, lrH, rids[j] + 1))
                        }
                        biasCols += op(OpKind.RESHAPE, listOf(rb), DxirType(F32, listOf(1, lrH, 1)))
                    }
                    val tLog = DxirType(F32, listOf(rp, lrH, k))
                    val biasB = bcast(cat(biasCols, 2), listOf(rp, lrH, k), listOf(0, 1, 2))
                    val alpha = op(OpKind.SOFTMAX, listOf(op(OpKind.ADD, listOf(cat(logits, 2), biasB), tLog)), tLog)
                    var acc: DxirNode? = null
                    for (j in 0 until k) {
                        val aj = sliceAt(alpha, listOf(0, 0, j), listOf(rp, lrH, j + 1))
                        val aB = op(
                            OpKind.RESHAPE, listOf(bcast(aj, listOf(rp, lrH, lrDh), listOf(0, 1, 2))),
                            DxirType(F32, listOf(rp, d)),
                        )
                        val term = op(OpKind.MUL, listOf(aB, bank.getValue(keys[j])), aB.type)
                        acc = acc?.let { op(OpKind.ADD, listOf(it, term), it.type) } ?: term
                    }
                    return acc!!
                }

                fun stockLayer(l: Int) {
                    h = runPlainLayer(l, pools[l]!!.first, pools[l]!!.second, h) { a, bb -> poolOuts += a; poolOuts += bb }
                }
                if (loopRes.loopStart == 0) bankInsert("pre", h)
                for (l in 0 until loopRes.loopEnd) {
                    stockLayer(l)
                    if (l == loopRes.loopStart - 1) bankInsert("pre", h)
                    if (l >= loopRes.loopStart && (l - loopRes.loopStart + 1) % LoopResConfig.SUPERBLOCK == 0) {
                        bankInsert("1_${(l - loopRes.loopStart) / LoopResConfig.SUPERBLOCK}", h)
                    }
                }
                for (r in 2..loopRes.numLoops) {
                    for (s in 0 until loopRes.numSuperblocks) {
                        h = route(r, s)
                        for (k in 0 until LoopResConfig.SUPERBLOCK) {
                            val l = loopRes.loopStart + LoopResConfig.SUPERBLOCK * s + k
                            val (na, nb) = spec.poolNames(l)
                            h = runPlainLayer(l, extraIn.getValue("${na}P$r"), extraIn.getValue("${nb}P$r"), h, "P$r") { a, bb ->
                                extraOut["${na}P$r"] = a
                                extraOut["${nb}P$r"] = bb
                            }
                        }
                        bankInsert("${r}_$s", h)
                    }
                    if (loopRes.exitAttn) h = route(r, loopRes.numSuperblocks)
                }
                for (l in loopRes.loopEnd until m.numLayers) stockLayer(l)
            }
            // The stock single-pass layer loop; empty under LoopRes, whose schedule above ran the layers.
            for (l in 0 until (if (loopRes == null) m.numLayers else 0)) {
                val layerSpec = config.layer(l)
                if (layerSpec.wideResidual) {
                    // NemoChonk: reader → norm → mixer → writer, then the optional FFN sublayer
                    // with its own reader/writer. Mixer-only / mlp-only layers skip the absent one.
                    val maxForget = config.gatedResidual!!.retentionMaxForget!!.toFloat()
                    fun lw(part: DecoderLayerPart) = layerWeight(l, part)
                    val s0 = streams!!
                    // The routed MoE branch reads the BLOCK INPUT, before the mixer writes
                    // back (the fork's ShortcutMoELayer: routing never observes the mixer
                    // output); the shared branch reads after, from the FFN reader.
                    val routedInput = if (layerSpec.mlp == MlpKind.MOE) {
                        rmsNorm(wideResidualRead(s0, lw(DecoderLayerPart.SHORTCUT_MOE_READ)), lw(DecoderLayerPart.SHORTCUT_MOE_PRE_NORM), listOf(r, d), plusOne = plusOne)
                    } else {
                        null
                    }
                    if (layerSpec.mixer != TokenMixer.NONE) {
                        val x = wideResidualRead(s0, lw(DecoderLayerPart.WIDE_RES_ATTN_READ))
                        val xn = rmsNorm(x, lw(DecoderLayerPart.INPUT_LAYERNORM), listOf(r, d), plusOne = plusOne)
                        val mixed = when (layerSpec.mixer) {
                            TokenMixer.GATED_DELTA_NET -> {
                                val la = config.linearAttention!!
                                val nhh = la.numHouseholder
                                val (convIn, stateIn) = pools[l]!!
                                // The one conv pool holds the q | k | v conv states as channel ranges.
                                val slotsN = convIn.type.dims[0]
                                val km1 = convIn.type.dims[1]
                                fun convSlice(from: Int, width: Int): DxirNode = op(
                                    OpKind.SLICE, listOf(convIn), DxirType(convIn.type.dtype, listOf(slotsN, km1, width)),
                                    attrs = mapOf(
                                        "start_indices" to listOf(0, 0, from),
                                        "limit_indices" to listOf(slotsN, km1, from + width),
                                        "strides" to listOf(1, 1, 1),
                                    ),
                                )
                                val qCh = la.keyWidth
                                val kCh = nhh * la.keyWidth
                                val net = gatedDeltaProductMixer(
                                    this, config, l, xn, b, t, ::layerWeight, { xx, wt, out, dt -> proj(xx, wt, out, dt) },
                                    convSlice(0, qCh), convSlice(qCh, kCh), convSlice(qCh + kCh, nhh * la.valueWidth),
                                    stateIn, tokenSlots!!, positions2!!,
                                    { xx, gain, dims -> rmsNorm(xx, gain, dims) },
                                    cudaKernels = m.cudaKernels,
                                    commit = commitOf("recurrentRecords$l"),
                                    convCommit = commitOf("convRecords$l"),
                                )
                                poolOuts += op(OpKind.CONCAT, listOf(net.qConv, net.kConv, net.vConv), convIn.type, attrs = mapOf("dimension" to 2))
                                poolOuts += net.state
                                // The three convs share one records pool as channel ranges, as the conv pool does.
                                if (net.qConvRecords != null) {
                                    extraOut["convRecords$l"] = op(
                                        OpKind.CONCAT, listOf(net.qConvRecords!!, net.kConvRecords!!, net.vConvRecords!!),
                                        extraIn.getValue("convRecords$l").type, attrs = mapOf("dimension" to 2),
                                    )
                                }
                                net.stateRecords?.let { extraOut["recurrentRecords$l"] = it }
                                net.out
                            }
                            TokenMixer.DSA -> {
                                // DSA (DeepSeek-V3.2 style): sparse MQA over the indexer's
                                // token-level top-k selection. No RoPE (rope_dim = 0).
                                val dsa = config.dsa!!
                                val (keyIn, valIn) = pools[l]!!
                                val nh = config.numHeads
                                val nkv = config.numKvHeads
                                val hd = config.headDim
                                val q3 = op(OpKind.RESHAPE, listOf(proj(xn, lw(DecoderLayerPart.DSA_Q_PROJ), nh * hd, F32)), DxirType(F32, listOf(r, nh, hd)))
                                val k3 = op(OpKind.RESHAPE, listOf(proj(xn, lw(DecoderLayerPart.DSA_K_PROJ), nkv * hd, F32)), DxirType(F32, listOf(r, nkv, hd)))
                                val v3 = op(OpKind.RESHAPE, listOf(proj(xn, lw(DecoderLayerPart.DSA_V_PROJ), nkv * hd, F32)), DxirType(F32, listOf(r, nkv, hd)))
                                val kc = op(OpKind.KV_CACHE_WRITE, listOf(keyIn, k3, slotMapping), keyIn.type)
                                val vc = op(OpKind.KV_CACHE_WRITE, listOf(valIn, v3, slotMapping), valIn.type)
                                poolOuts += kc
                                poolOuts += vc
                                // The indexer's norms are LayerNorms (weight + bias, mean-subtracting).
                                fun layerNorm(x: DxirNode, gain: DxirNode, bias: DxirNode, eps: Float): DxirNode {
                                    val rows = x.type.dims[0]
                                    val n = x.type.dims[1]
                                    val tX = DxirType(F32, listOf(rows, n))
                                    val tRow = DxirType(F32, listOf(rows, 1))
                                    val mean = op(OpKind.MEAN, listOf(x), tRow, attrs = mapOf("reduction_dims" to listOf(1)))
                                    val xc = op(OpKind.SUB, listOf(x, mean), tX)
                                    val varr = op(OpKind.MEAN, listOf(op(OpKind.MUL, listOf(xc, xc), tX)), tRow, attrs = mapOf("reduction_dims" to listOf(1)))
                                    val rsq = op(OpKind.RSQRT, listOf(op(OpKind.ADD, listOf(varr, const(eps, tRow)), tRow)), tRow)
                                    val normed = op(OpKind.MUL, listOf(xc, rsq), tX)
                                    val g = op(OpKind.RESHAPE, listOf(f32(gain)), DxirType(F32, listOf(1, n)))
                                    val bb = op(OpKind.RESHAPE, listOf(f32(bias)), DxirType(F32, listOf(1, n)))
                                    return op(OpKind.ADD, listOf(op(OpKind.MUL, listOf(normed, g), tX), bb), tX)
                                }
                                val eps = dsa.normEps.toFloat()
                                val xLn = layerNorm(xn, lw(DecoderLayerPart.DSA_Q_INPUT_NORM), lw(DecoderLayerPart.DSA_Q_INPUT_NORM_BIAS), eps)
                                val qIdx = op(
                                    OpKind.RESHAPE, listOf(proj(xLn, lw(DecoderLayerPart.DSA_WQ_B), dsa.heads * dsa.headDim, F32)),
                                    DxirType(F32, listOf(r, dsa.heads, dsa.headDim)),
                                )
                                val kIdx = layerNorm(
                                    proj(xn, lw(DecoderLayerPart.DSA_WK), dsa.headDim, F32),
                                    lw(DecoderLayerPart.DSA_K_NORM), lw(DecoderLayerPart.DSA_K_NORM_BIAS), eps,
                                )
                                val weights = proj(xn, lw(DecoderLayerPart.DSA_WEIGHTS_PROJ), dsa.heads, F32)
                                val indexKeysIn = extraIn.getValue("indexKeys$l")
                                val kIdx3 = op(OpKind.RESHAPE, listOf(kIdx), DxirType(F32, listOf(r, 1, dsa.headDim)))
                                val ik = op(OpKind.KV_CACHE_WRITE, listOf(indexKeysIn, kIdx3, slotMapping), indexKeysIn.type)
                                extraOut["indexKeys$l"] = ik
                                // Token-level top-k with the per-head weights (the weights_proj
                                // output, scaled by softmax_scale * n_head_scale as the fork's
                                // Indexer does); dense while the whole context fits top_k.
                                val ctx = maxBlocks * m.blockSize
                                val keep = if (ctx <= dsa.topk) {
                                    null
                                } else {
                                    op(
                                        OpKind.INDEXER_TOPK, listOf(qIdx, ik, rowTables, rowLens, weights),
                                        DxirType(io.tlaloc.core.I32, listOf(r, ctx)),
                                        attrs = buildMap {
                                            put("chunk", 1)
                                            put("top_k", dsa.topk)
                                            put("scale", (1.0 / sqrt(dsa.headDim.toDouble())) * (1.0 / sqrt(dsa.heads.toDouble())))
                                            if (m.cudaKernels) put(io.tlaloc.ir.IndexerTopkAttrs.FUSED_KERNEL, true)
                                        },
                                    )
                                }
                                val att = op(
                                    OpKind.PAGED_ATTENTION, listOfNotNull(q3, kc, vc, rowTables, rowLens, keep),
                                    DxirType(F32, listOf(r, nh, hd)),
                                    attrs = mapOf("scale" to 1.0 / sqrt(hd.toDouble())),
                                )
                                proj(op(OpKind.RESHAPE, listOf(att), DxirType(F32, listOf(r, nh * hd))), lw(DecoderLayerPart.DSA_O_PROJ), config.hiddenSize, F32)
                            }
                            else -> throw IllegalArgumentException(
                                "HfDecoderGraph: layer $l's ${layerSpec.mixer} mixer is not a NemoChonk mixer " +
                                    "(the wide residual carries GDP or DSA)",
                            )
                        }
                        streams = wideResidualWrite(s0, mixed, lw(DecoderLayerPart.WIDE_RES_ATTN_WRITE), lw(DecoderLayerPart.WIDE_RES_ATTN_RETENTION), maxForget)
                    }
                    when (layerSpec.mlp) {
                        MlpKind.NONE -> {}
                        MlpKind.DENSE -> {
                            // Squared-ReLU dense FFN: read → norm → up → relu(clamp·tanh(x/clamp))² → down → write.
                            val x = rmsNorm(wideResidualRead(streams!!, lw(DecoderLayerPart.WIDE_RES_FFN_READ)), lw(DecoderLayerPart.POST_ATTENTION_LAYERNORM), listOf(r, d), plusOne = plusOne)
                            val clamp = (config.moe?.clamp ?: io.tlaloc.ir.MoeExpertsAttrs.DEFAULT_CLAMP).toFloat()
                            val up = proj(x, lw(DecoderLayerPart.UP_PROJ), config.intermediateSize, F32)
                            val out = proj(squaredReluClamped(up, clamp), lw(DecoderLayerPart.DOWN_PROJ), d, F32)
                            streams = wideResidualWrite(streams!!, out, lw(DecoderLayerPart.WIDE_RES_FFN_WRITE), lw(DecoderLayerPart.WIDE_RES_FFN_RETENTION), maxForget)
                        }
                        MlpKind.MOE -> {
                            // Latent MoE: the router reads the full hidden routed input; the
                            // experts run in the latent space (down → experts → norm → up);
                            // the shared expert reads the post-mixer streams and sums in.
                            val m = config.moe!!
                            val latent = m.expertLatentDim!!
                            val xin = routedInput!!
                            val logits = proj(xin, lw(DecoderLayerPart.ROUTER), m.numExperts, F32)
                            val z = proj(xin, lw(DecoderLayerPart.ROUTED_EXPERT_DOWN_PROJ), latent, F32)
                            // Quantized experts (FP8/int8 per-output-channel codes + scales) run
                            // through the same squared-ReLU lowering; the rows go in the weights'
                            // compute dtype, as moeMlp does.
                            val gu = lw(DecoderLayerPart.EXPERTS_GATE_UP)
                            val dn = lw(DecoderLayerPart.EXPERTS_DOWN)
                            val guScale = scaleOf[gu]
                            val quantized = guScale != null
                            val wdt = if (quantized) config.weightDType else gu.type.dtype
                            val xw = if (wdt == F32) z else op(OpKind.CAST, listOf(z), DxirType(wdt, z.type.dims))
                            val experts = if (quantized) listOf(gu, guScale!!, dn, scaleOf[dn]!!) else listOf(gu, dn)
                            val routing = buildMap<String, Any> {
                                put("top_k", m.topK)
                                put("routing", io.tlaloc.ir.MoeExpertsAttrs.LOGIT_BIAS)
                                put("routed_scale", m.routedScale)
                                put(io.tlaloc.ir.MoeExpertsAttrs.ACTIVATION, io.tlaloc.ir.MoeExpertsAttrs.SQUARED_RELU_CLAMPED)
                                put(io.tlaloc.ir.MoeExpertsAttrs.CLAMP, m.clamp)
                                if (spec.model.cudaKernels) put(io.tlaloc.ir.MoeExpertsAttrs.ROUTE_KERNEL, true)
                            }
                            val routedLatent = op(
                                OpKind.MOE_EXPERTS,
                                listOf(xw, logits) + experts + listOf(f32(lw(DecoderLayerPart.ROUTER_BIAS))),
                                DxirType(F32, listOf(r, latent)),
                                attrs = routing,
                            )
                            // The latent norm is on the expert OUTPUT (the fork's fc2_norm), before up.
                            val zn = rmsNorm(routedLatent, lw(DecoderLayerPart.ROUTED_EXPERT_NORM), listOf(r, latent))
                            val routedOut = proj(zn, lw(DecoderLayerPart.ROUTED_EXPERT_UP_PROJ), d, F32)
                            val xs = rmsNorm(wideResidualRead(streams!!, lw(DecoderLayerPart.WIDE_RES_FFN_READ)), lw(DecoderLayerPart.POST_ATTENTION_LAYERNORM), listOf(r, d), plusOne = plusOne)
                            val sup = proj(xs, lw(DecoderLayerPart.SHARED_UP_PROJ), m.sharedIntermediate, F32)
                            val sharedOut = proj(squaredReluClamped(sup, m.clamp.toFloat()), lw(DecoderLayerPart.SHARED_DOWN_PROJ), d, F32)
                            val out = op(OpKind.ADD, listOf(routedOut, sharedOut), DxirType(F32, listOf(r, d)))
                            streams = wideResidualWrite(streams!!, out, lw(DecoderLayerPart.WIDE_RES_FFN_WRITE), lw(DecoderLayerPart.WIDE_RES_FFN_RETENTION), maxForget)
                        }
                        else -> throw IllegalArgumentException(
                            "HfDecoderGraph: layer $l's ${layerSpec.mlp} sublayer is not a NemoChonk FFN " +
                                "(the wide residual carries a dense squared-ReLU FFN or a latent MoE)",
                        )
                    }
                    continue
                }
                if (layerSpec.gatedResidual) {
                    fun lw(part: DecoderLayerPart) = layerWeight(l, part)
                    if (layerSpec.ple || l in spec.tapLayers) flushPendingInject()
                    if (layerSpec.ple) {
                        val s0 = streams!!
                        val s0f = f32(s0)
                        val (term, historyOut, convOut) = pleTerm(l, s0f, extraIn.getValue("pleHistory$l"), extraIn.getValue("pleConv$l"))
                        extraOut["pleHistory$l"] = historyOut
                        extraOut["pleConv$l"] = convOut
                        val added = op(OpKind.ADD, listOf(s0f, term), s0f.type)
                        streams = if (s0.type.dtype == F32) added else op(OpKind.CAST, listOf(added), s0.type)
                    }
                    if (l in spec.tapLayers) debugTaps += f32(streams!!)
                    val attnDown = lw(DecoderLayerPart.ATTN_HC_DOWN)
                    val attnUp = lw(DecoderLayerPart.ATTN_HC_UP)
                    val mlpDown = lw(DecoderLayerPart.MLP_HC_DOWN)
                    val mlpUp = lw(DecoderLayerPart.MLP_HC_UP)
                    val nextMlpFuses = canFuseGatedMix(streams!!, mlpDown, mlpUp)
                    val (s0, x, attnInjectWts) = if (canFuseGatedMix(streams!!, attnDown, attnUp)) {
                        gatedMixFused(
                            streams!!, lw(DecoderLayerPart.ATTN_HC_NORM), attnDown, attnUp,
                            lw(DecoderLayerPart.ATTN_HC_INJECT), pendingInject, emitXFp8 = true,
                        ).also { pendingInject = null }
                    } else if (canFuseGatedMixDecode(streams!!, attnDown, attnUp)) {
                        gatedMixFusedDecode(
                            streams!!, lw(DecoderLayerPart.ATTN_HC_NORM), attnDown, attnUp,
                            lw(DecoderLayerPart.ATTN_HC_INJECT), pendingInject,
                        ).also { pendingInject = null }
                    } else {
                        flushPendingInject()
                        val (xx, wts) = gatedMix(
                            streams!!, lw(DecoderLayerPart.ATTN_HC_NORM), attnDown, attnUp,
                            lw(DecoderLayerPart.ATTN_HC_INJECT),
                        )
                        Triple(streams!!, xx, wts)
                    }
                    streams = s0
                    var rawSubOut: Triple<DxirNode, DxirNode, DxirNode>? = null
                    val mixed = if (layerSpec.mixer == TokenMixer.GATED_DELTA_NET) {
                        val (convIn, stateIn) = pools[l]!!
                        val net = gatedDeltaNet(
                            this, config, l, x, b, t, ::layerWeight, { xx, wt, out, dt -> proj(xx, wt, out, dt) },
                            convIn, stateIn, tokenSlots!!, positions2!!,
                            { xx, gain, dims -> rmsNorm(xx, gain, dims) },
                            cudaKernels = m.cudaKernels,
                            bf16Prefill = bf16Prefill,
                            commit = commitOf("recurrentRecords$l"),
                            convCommit = commitOf("convRecords$l"),
                            projRawFp8 = { xx, wt, out -> projRawFp8(xx, wt, out) },
                            fp8ScaleOf = { wt -> scaleOf[wt] },
                            allowRawOutProj = nextMlpFuses,
                        )
                        poolOuts += net.conv
                        poolOuts += net.state
                        net.records?.let { extraOut["recurrentRecords$l"] = it }
                        net.convRecords?.let { extraOut["convRecords$l"] = it }
                        if (net.outScaleA != null && net.outScaleB != null) {
                            rawSubOut = Triple(net.out, net.outScaleA, net.outScaleB)
                        }
                        net.out
                    } else {
                        val (keyIn, valIn) = pools[l]!!
                        val keep = if (layerSpec.indexer) {
                            val (kp, keysOut, chunksOut) = indexerKeep(
                                l, x, posFlat, slotMapping, rowTables, rowLens, t,
                                extraIn.getValue("indexKeys$l"), extraIn.getValue("chunkKeys$l"),
                            )
                            extraOut["indexKeys$l"] = keysOut
                            extraOut["chunkKeys$l"] = chunksOut
                            kp
                        } else {
                            null
                        }
                        val (att, kc, vc) = attention(
                            l, layerSpec, null, x, keyIn, valIn, slotMapping, rowTables, rowLens, ropeQ, ropeK, false, keep,
                            bf16GateAndRawOProj = bf16Prefill,
                            rawOutConsumer = if (nextMlpFuses) { raw, sA, sB -> rawSubOut = Triple(raw, sA, sB) } else null,
                        )
                        poolOuts += kc
                        poolOuts += vc
                        att
                    }
                    // A DFlash tap of a gated-residual target (SGLang qwen3_vl.py + qwen4_exp.py):
                    // target_layer_id t is captured at layer t + 1's attention-stage entry
                    // (attn_boundary.prepare = the GR Read's mixed hidden x entering layer t + 1).
                    if (dflash != null && (l - 1) in dflash.targetLayers) draftTaps += x
                    pendingInject = if (rawSubOut != null) {
                        PendingInject(rawSubOut!!.first, attnInjectWts, rawSubOut!!.second, rawSubOut!!.third)
                    } else {
                        PendingInject(mixed, attnInjectWts)
                    }
                    val (s1, x2, mlpInjectWts) = if (canFuseGatedMix(streams!!, mlpDown, mlpUp)) {
                        gatedMixFused(
                            streams!!, lw(DecoderLayerPart.MLP_HC_NORM), mlpDown, mlpUp,
                            lw(DecoderLayerPart.MLP_HC_INJECT), pendingInject,
                        ).also { pendingInject = null }
                    } else if (canFuseGatedMixDecode(streams!!, mlpDown, mlpUp)) {
                        gatedMixFusedDecode(
                            streams!!, lw(DecoderLayerPart.MLP_HC_NORM), mlpDown, mlpUp,
                            lw(DecoderLayerPart.MLP_HC_INJECT), pendingInject,
                        ).also { pendingInject = null }
                    } else {
                        flushPendingInject()
                        val (xx, wts) = gatedMix(
                            streams!!, lw(DecoderLayerPart.MLP_HC_NORM), mlpDown, mlpUp,
                            lw(DecoderLayerPart.MLP_HC_INJECT),
                        )
                        Triple(streams!!, xx, wts)
                    }
                    streams = s1
                    pendingInject = PendingInject(mlpOut(x2, l, layerSpec), mlpInjectWts)
                    if (l in spec.tapLayers) {
                        flushPendingInject()
                        debugTaps += f32(streams!!)
                    }
                    continue
                }
                if (layerSpec.hyperConnections) {
                    require(layerSpec.mixer == TokenMixer.MLA) { "HfDecoderGraph: hyper-connections are implemented with MLA layers, layer $l is ${layerSpec.mixer}" }
                    val s0 = streams!!
                    val (keyIn, valIn) = pools[l]!!
                    val (col, post, comb) = hyperMix(s0, layerWeight(l, DecoderLayerPart.ATTN_HC_FN), layerWeight(l, DecoderLayerPart.ATTN_HC_BASE), layerWeight(l, DecoderLayerPart.ATTN_HC_SCALE))
                    val (attOut, kc) = mlaAttention(l, rmsNorm(col, layerWeight(l, DecoderLayerPart.INPUT_LAYERNORM), listOf(r, d)), keyIn, slotMapping, rowTables, rowLens)
                    poolOuts += kc
                    poolOuts += valIn  // MLA keeps the latent in the key pool; the value pool is unused
                    val s1 = hyperAdd(s0, attOut, post, comb)
                    val (col2, post2, comb2) = hyperMix(s1, layerWeight(l, DecoderLayerPart.FFN_HC_FN), layerWeight(l, DecoderLayerPart.FFN_HC_BASE), layerWeight(l, DecoderLayerPart.FFN_HC_SCALE))
                    val ffn = mlpOut(rmsNorm(col2, layerWeight(l, DecoderLayerPart.POST_ATTENTION_LAYERNORM), listOf(r, d)), l, layerSpec)
                    streams = hyperAdd(s1, ffn, post2, comb2)
                    continue
                }
                h = runPlainLayer(l, pools[l]!!.first, pools[l]!!.second, h) { a, bb -> poolOuts += a; poolOuts += bb }
            }
            flushPendingInject()
            // The tail reads each sequence as a row of T.
            if (packed) h = unpackRows(h)
            // The hyper-connected streams' mean is the final hidden state; gated streams take a last mix.
            if (config.hyper != null) {
                streams?.let { s -> h = op(OpKind.MEAN, listOf(s), DxirType(F32, listOf(r, d)), attrs = mapOf("reduction_dims" to listOf(1))) }
            }
            poolOuts += spec.extraPools.map { (name, _, _) -> extraOut.getValue(name) }

            /**
             * The rest of a speculative entry after the target's layers (see
             * docs/work-log/mtp-plan.md): the greedy tokens, the accepted
             * drafts, the carried hidden states, the MTP head over the step's
             * positions and its k drafts.
             */
            fun speculativeTail(): List<DxirNode> {
                val k = spec.draftTokens
                val verify = spec.kind == DecodeGraphKind.DECODE
                val bs = m.blockSize
                val boolType = io.tlaloc.core.Bool
                fun iT(vararg dims: Int) = DxirType(idx, dims.toList())
                fun ints(vals: IntArray, vararg dims: Int) = const(FloatArray(vals.size) { vals[it].toFloat() }, iT(*dims))
                fun reshape(x: DxirNode, vararg dims: Int) = op(OpKind.RESHAPE, listOf(x), DxirType(x.type.dtype, dims.toList()))
                fun slice(x: DxirNode, start: List<Int>, limit: List<Int>) = op(
                    OpKind.SLICE, listOf(x), DxirType(x.type.dtype, limit.zip(start).map { (a, z) -> a - z }),
                    attrs = mapOf("start_indices" to start, "limit_indices" to limit, "strides" to List(start.size) { 1 }),
                )
                fun concat(xs: List<DxirNode>, dim: Int): DxirNode {
                    if (xs.size == 1) return xs[0]
                    val dims = xs[0].type.dims.toMutableList()
                    dims[dim] = xs.sumOf { it.type.dims[dim] }
                    return op(OpKind.CONCAT, xs, DxirType(xs[0].type.dtype, dims), attrs = mapOf("dimension" to dim))
                }
                fun cmp(x: DxirNode, y: DxirNode, dir: String) =
                    op(OpKind.COMPARE, listOf(x, y), DxirType(boolType, x.type.dims), attrs = mapOf("direction" to dir))
                fun where(c: DxirNode, x: DxirNode, y: DxirNode) = op(OpKind.WHERE, listOf(c, x, y), x.type)
                fun add(x: DxirNode, y: DxirNode) = op(OpKind.ADD, listOf(x, y), x.type)
                fun mul(x: DxirNode, y: DxirNode) = op(OpKind.MUL, listOf(x, y), x.type)
                fun splat(v: Int, x: DxirNode) = const(v, DxirType(idx, x.type.dims))
                /** 1 where [c] holds, else 0. */
                fun flag(c: DxirNode) = where(c, splat(1, c), splat(0, c))
                fun isOne(x: DxirNode) = cmp(x, splat(1, x), "EQ")
                fun head(x: DxirNode): DxirNode = if (headReadsEmbedding(config)) {
                    tiedHead(this, x, weight(DecoderWeightRole.EmbedTokens))
                } else {
                    proj(x, weight(DecoderWeightRole.LmHead), config.vocabSize)
                }
                /** The drafts' head: [DecoderWeightRole.DraftHead] when there is one. */
                fun draftHead(x: DxirNode): DxirNode = if (config.mtpDraftHeadQuant == WeightQuant.NONE) {
                    head(x)
                } else {
                    proj(x, weight(DecoderWeightRole.DraftHead), config.draftVocab)
                }
                fun argmax(logits: DxirNode) = op(
                    OpKind.ARGMAX, listOf(logits), DxirType(idx, logits.type.dims.dropLast(1)),
                    attrs = mapOf("axis" to logits.type.rank - 1),
                )
                /** The drafts' token: the draft head's argmax, a tail row mapped back to its id. */
                fun draftToken(x: DxirNode): DxirNode {
                    val i = argmax(draftHead(x))
                    val p = config.mtpDraftVocab
                    if (config.mtpDraftVocabTail == 0) return i
                    val shift = config.vocabSize - config.mtpDraftVocabTail - p
                    return where(cmp(i, splat(p - 1, i), "GT"), add(i, splat(shift, i)), i)
                }
                fun mtpWeight(part: MtpPart) = weight(DecoderWeightRole.Mtp(part))
                val plusOne = config.finalNormGainPlusOne
                /** The KV slot of position [pos] in batch row [row] (both `[n]`), -1 where [live] is 0. */
                fun kvSlot(pos: DxirNode, row: DxirNode, live: DxirNode, tables: DxirNode = blockTables): DxirNode {
                    val n = pos.type.dims[0]
                    val page = op(OpKind.DIV, listOf(pos, splat(bs, pos)), pos.type)
                    val col = where(cmp(page, splat(maxBlocks - 1, page), "GT"), splat(maxBlocks - 1, page), page)
                    val table = reshape(tables, b * maxBlocks, 1)
                    val at = add(mul(row, splat(maxBlocks, row)), col)
                    val pageId = reshape(op(OpKind.EMBEDDING, listOf(table, at), iT(n, 1)), n)
                    val slot = add(mul(pageId, splat(bs, pageId)), op(OpKind.SUB, listOf(pos, mul(page, splat(bs, page))), pos.type))
                    return where(isOne(live), slot, splat(-1, slot))
                }
                // The hidden state the head reads: the final-norm output, or the residual streams before their last mix.
                val dH = (gr?.streams ?: 1) * d

                /**
                 * The MTP head over rows of [tokens] and hidden states [hidden] (`[n, dH]`), RoPE at
                 * [pos], its layer's pools [mp] (key, value, then the indexer's keys and chunk keys):
                 * the output the drafts' head reads, the hidden state the next draft reads, the pools.
                 */
                fun mtpHead(
                    tokens: DxirNode, hidden: DxirNode, pos: DxirNode, slots: DxirNode, mp: List<DxirNode>,
                ): Triple<DxirNode, DxirNode, List<DxirNode>> {
                    val n = tokens.type.dims[0]
                    val ls = config.mtpLayerSpec
                    val e = f32(op(OpKind.EMBEDDING, listOf(weight(DecoderWeightRole.EmbedTokens), tokens), DxirType(wdt, listOf(n, d))))
                    val en = rmsNorm(e, mtpWeight(MtpPart.PRE_FC_NORM_EMBEDDING), listOf(n, d), plusOne = plusOne)
                    val hn2 = rmsNorm(hidden, mtpWeight(MtpPart.PRE_FC_NORM_HIDDEN), listOf(n, dH), plusOne = plusOne)
                    val (rq, rk) = ropeAt(pos)
                    val lens = op(OpKind.ADD, listOf(pos, splat(1, pos)), DxirType(spec.seqLensType.dtype, listOf(n)))
                    if (gr == null) {
                        val x = proj(concat(listOf(en, hn2), 1), mtpWeight(MtpPart.FC), d)
                        val xn = rmsNorm(x, layerWeight(mtpLayer, DecoderLayerPart.INPUT_LAYERNORM), listOf(n, d), plusOne = config.layerNormGainPlusOne)
                        val (hA, kc, vc) = attention(mtpLayer, ls, x, xn, mp[0], mp[1], slots, blockTables, lens, rq, rk, false)
                        val o = rmsNorm(mlp(hA, mtpLayer, ls), mtpWeight(MtpPart.NORM), listOf(n, d), plusOne = plusOne)
                        return Triple(o, o, listOf(kc, vc))
                    }
                    // Stream i: fc_hidden(stream i) + fc_embedding(embedding).
                    val ns = gr.streams
                    val tS = DxirType(F32, listOf(n, ns, d))
                    val fh = reshape(proj(reshape(hn2, n * ns, d), mtpWeight(MtpPart.FC_HIDDEN), d), n, ns, d)
                    val s0 = add(fh, bcast(proj(en, mtpWeight(MtpPart.FC_EMBEDDING), d), tS.dims, listOf(0, 2)))
                    fun lw(part: DecoderLayerPart) = layerWeight(mtpLayer, part)
                    val (x, flat) = gatedMix(s0, lw(DecoderLayerPart.ATTN_HC_NORM), lw(DecoderLayerPart.ATTN_HC_DOWN), lw(DecoderLayerPart.ATTN_HC_UP))
                    val outs = ArrayList<DxirNode>()
                    val keep = if (ls.indexer) {
                        val (kp, keysOut, chunksOut) = indexerKeep(mtpLayer, x, pos, slots, blockTables, lens, n / b, mp[2], mp[3])
                        outs += keysOut
                        outs += chunksOut
                        kp
                    } else {
                        null
                    }
                    val (att, kc, vc) = attention(mtpLayer, ls, null, x, mp[0], mp[1], slots, blockTables, lens, rq, rk, false, keep)
                    val s1 = inject(s0, flat, lw(DecoderLayerPart.ATTN_HC_INJECT), att)
                    val (x2, flat2) = gatedMix(s1, lw(DecoderLayerPart.MLP_HC_NORM), lw(DecoderLayerPart.MLP_HC_DOWN), lw(DecoderLayerPart.MLP_HC_UP))
                    val s2 = inject(s1, flat2, lw(DecoderLayerPart.MLP_HC_INJECT), mlpOut(x2, mtpLayer, ls))
                    val o = gatedMix(s2, mtpWeight(MtpPart.MIXER_NORM), mtpWeight(MtpPart.MIXER_DOWN), mtpWeight(MtpPart.MIXER_UP)).first
                    return Triple(o, reshape(s2, n, dH), listOf(kc, vc) + outs)
                }

                // 1. The target's final norm (or the streams' last mix) on every row, and its greedy tokens.
                val hn = if (gr == null) {
                    rmsNorm(h, weight(DecoderWeightRole.FinalNorm), listOf(r, d), plusOne = plusOne)
                } else {
                    gatedMix(
                        streams!!, weight(DecoderWeightRole.Mixer(MixerPart.NORM)), weight(DecoderWeightRole.Mixer(MixerPart.DOWN)),
                        weight(DecoderWeightRole.Mixer(MixerPart.UP)),
                    ).first
                }
                // The hidden state each row passes to the head.
                val hc = if (gr == null) hn else reshape(f32(streams!!), r, dH)
                val hc3 = reshape(hc, b, t, dH)
                /**
                 * The target's tokens for [rows] rows of [logits] (`[b * rows, V]`): the argmax, or,
                 * with sampling, drawn ([OpKind.SAMPLE_TOKENS]) with each sequence's parameters, the
                 * row's draft (the next input token, -1 for the last row), keyed by the position of
                 * the token drawn.
                 */
                fun targetTokens(logits: DxirNode, rows: Int, lastPositions: DxirNode): DxirNode {
                    val sp = samplingIn ?: return reshape(argmax(logits), b, rows)
                    val n = b * rows
                    fun column(c: Int) = reshape(slice(sp, listOf(0, c), listOf(b, c + 1)), b)
                    fun perRow(x: DxirNode) = reshape(
                        op(OpKind.BROADCAST, listOf(reshape(x, b, 1)), DxirType(x.type.dtype, listOf(b, rows)), attrs = mapOf("broadcast_dimensions" to listOf(0, 1))),
                        n,
                    )
                    fun scaled(c: Int, scale: Float) = perRow(
                        op(OpKind.MUL, listOf(op(OpKind.CAST, listOf(column(c)), DxirType(F32, listOf(b))), const(scale, DxirType(F32, listOf(b)))), DxirType(F32, listOf(b))),
                    )
                    val draft = if (rows == 1) {
                        const(-1, iT(n))
                    } else {
                        reshape(concat(listOf(slice(tokenIds, listOf(0, 1), listOf(b, rows)), const(-1, iT(b, 1))), 1), n)
                    }
                    val pos = add(reshape(lastPositions, n), splat(1, reshape(lastPositions, n)))
                    val tok = op(
                        OpKind.SAMPLE_TOKENS,
                        listOf(logits, draft, scaled(0, 1f / 65536f), scaled(1, 1f / 16777216f), perRow(column(2)), perRow(column(3)), pos),
                        iT(n),
                        // The CUDA kernel where the CUDA kernels are served; the StableHLO form elsewhere.
                        attrs = if (m.cudaKernels) mapOf(io.tlaloc.ir.SampleTokensAttrs.KERNEL to true) else emptyMap(),
                    )
                    return reshape(tok, b, rows)
                }
                val g = if (verify) {
                    targetTokens(head(hn), t, positions)
                } else {
                    targetTokens(
                        head(reshape(slice(reshape(hn, b, t, d), listOf(0, t - 1, 0), listOf(b, t, d)), b, d)), 1,
                        slice(positions, listOf(0, t - 1), listOf(b, t)),
                    )
                }
                val liveTok = flag(cmp(reshape(slotMapping, b, t), const(0, iT(b, t)), "GE"))

                // 2. Accepted drafts: the leading run of tokenIds[:, i + 1] == g[:, i].
                val accepted = if (verify && k > 0) {
                    var run: DxirNode = const(1, iT(b, 1))
                    var acc: DxirNode = const(0, iT(b, 1))
                    for (i in 0 until k) {
                        val eq = flag(cmp(slice(tokenIds, listOf(0, i + 1), listOf(b, i + 2)), slice(g, listOf(0, i), listOf(b, i + 1)), "EQ"))
                        run = mul(run, eq)
                        acc = add(acc, run)
                    }
                    reshape(acc, b)
                } else {
                    const(0, iT(b))
                }

                if (dflash != null) {
                    val liveB = reshape(slice(liveTok, listOf(0, t - 1), listOf(b, t)), b)
                    // 3. The context: the target's tapped layer outputs at every row it ran go into
                    // each draft layer's pools as K and V. A rejected draft's position is written
                    // over by the query rows below, which start right after the accepted ones.
                    val draftPlusOne = dflash.useGemmaNorm
                    val context = rmsNorm(
                        proj(concat(draftTaps.map { unpackRows(it) }, 1), weight(DecoderWeightRole.Draft(DraftPart.FC)), d),
                        weight(DecoderWeightRole.Draft(DraftPart.HIDDEN_NORM)), listOf(r, d), plusOne = draftPlusOne,
                    )
                    // The draft's own head dim, rotary width and MLP intermediate
                    // (Qwen4: 128, 128, 6144; Ripple: the target's).
                    val dhd = if (dflash.headDim > 0) dflash.headDim else hd
                    val drd = if (dflash.rotaryDim > 0) dflash.rotaryDim else rd
                    // The draft's own head counts (the stock Qwen3.8 DFlash2 drafter is
                    // 32/8 against the looped target's 24/8); 0 reads the target's.
                    val dnh = if (dflash.numHeads > 0) dflash.numHeads else config.numHeads
                    val dnkv = if (dflash.numKvHeads > 0) dflash.numKvHeads else config.numKvHeads
                    val dkvOut = dnkv * dhd
                    val dqOut = dnh * dhd
                    val dint = if (dflash.intermediateSize > 0) dflash.intermediateSize else config.intermediateSize
                    val dRope by lazy { ropeTables(config.ropeTheta, drd, ropePositions) }
                    val dCosT by lazy { const(dRope.first, DxirType(F32, listOf(ropePositions, drd))) }
                    val dSinT by lazy { const(dRope.second, DxirType(F32, listOf(ropePositions, drd))) }
                    val dCos: DxirNode = if (drd == rd) cosT else dCosT
                    val dSin: DxirNode = if (drd == rd) sinT else dSinT
                    val (_, contextRope) = ropeAt(posFlat, drd, dCos, dSin, kvHeadsO = dnkv)
                    val tContext = DxirType(F32, listOf(r, dnkv, dhd))
                    val draftPools = ArrayList<DxirNode>(mtpPools)
                    // A draft layer with a ring (DecodeModelShape.draftWindowedKv) writes and reads
                    // its class's pages; the others the full-history pages.
                    val firstDraftClass = if (m.windowedKv == null) 0 else 1
                    fun draftWindow(i: Int) = m.draftWindowClass(i)?.let { draftWindows[it - firstDraftClass] }
                    fun draftRing(i: Int) = m.draftWindowClass(i)?.let { m.windowClasses[it].ringPages }?.takeIf { it < maxBlocks }
                    for ((i, ls) in dflash.layers.withIndex()) {
                        val l = mtpLayer + i
                        var key = rmsNorm(reshape(proj(context, layerWeight(l, DecoderLayerPart.K_PROJ), dkvOut), r, dnkv, dhd), layerWeight(l, DecoderLayerPart.K_NORM), tContext.dims, plusOne = draftPlusOne)
                        if (ls.rope) key = rope(key, dnkv, contextRope, drd)
                        val value = reshape(proj(context, layerWeight(l, DecoderLayerPart.V_PROJ), dkvOut), r, dnkv, dhd)
                        val contextSlots = draftWindow(i)?.second ?: slotMapping
                        draftPools[2 * i] = op(OpKind.KV_CACHE_WRITE, listOf(draftPools[2 * i], key, contextSlots), draftPools[2 * i].type)
                        draftPools[2 * i + 1] = op(OpKind.KV_CACHE_WRITE, listOf(draftPools[2 * i + 1], value, contextSlots), draftPools[2 * i + 1].type)
                    }

                    // 4. The query rows: the next token and k mask tokens at the positions after it.
                    val t2 = k + 1
                    val n = b * t2
                    val anchor = if (verify) {
                        op(OpKind.EMBEDDING, listOf(reshape(g, b * t2, 1), add(ints(IntArray(b) { it * t2 }, b), accepted)), iT(b, 1))
                    } else {
                        g
                    }
                    val pos0 = if (verify) {
                        add(reshape(slice(positions, listOf(0, 0), listOf(b, 1)), b), add(accepted, const(1, iT(b))))
                    } else {
                        add(reshape(slice(positions, listOf(0, t - 1), listOf(b, t)), b), const(1, iT(b)))
                    }
                    val pos0B = op(OpKind.BROADCAST, listOf(reshape(pos0, b, 1)), iT(b, t2), attrs = mapOf("broadcast_dimensions" to listOf(0, 1)))
                    val posQ = add(pos0B, ints(IntArray(n) { it % t2 }, b, t2))
                    val lastCap = maxBlocks * bs - 1
                    val posQFlat = reshape(where(cmp(posQ, const(lastCap, iT(b, t2)), "GT"), const(lastCap, iT(b, t2)), posQ), n)
                    val liveQ = op(OpKind.BROADCAST, listOf(reshape(liveB, b, 1)), iT(b, t2), attrs = mapOf("broadcast_dimensions" to listOf(0, 1)))
                    val rowsQ = ints(IntArray(n) { it / t2 }, n)
                    val slotsQ = kvSlot(posQFlat, rowsQ, reshape(liveQ, n))
                    val windowSlotsQ = draftWindows.map { (tables, _) -> kvSlot(posQFlat, rowsQ, reshape(liveQ, n), tables) }
                    fun draftTables(i: Int): DxirNode {
                        val tables = draftWindow(i)?.first ?: return blockTables
                        val ring = draftRing(i) ?: return tables
                        return op(
                            OpKind.SLICE, listOf(tables), DxirType(spec.blockTablesType.dtype, listOf(b, ring)),
                            attrs = mapOf("start_indices" to listOf(0, 0), "limit_indices" to listOf(b, ring), "strides" to listOf(1, 1)),
                        )
                    }
                    // Causal (the Qwen4 drafter): each row attends up to its own position.
                    // Not causal (Ripple): every row attends up to the block's end.
                    val endQ = if (dflash.causal) {
                        add(posQ, const(1, iT(b, t2)))
                    } else {
                        val end = add(reshape(slice(posQ, listOf(0, k), listOf(b, t2)), b), const(1, iT(b)))
                        op(OpKind.BROADCAST, listOf(reshape(end, b, 1)), iT(b, t2), attrs = mapOf("broadcast_dimensions" to listOf(0, 1)))
                    }
                    val endB = endQ
                    val lensQ = reshape(where(cmp(endB, const(lastCap + 1, iT(b, t2)), "GT"), const(lastCap + 1, iT(b, t2)), endB), n)
                    val tokensQ = concat(listOf(anchor, const(dflash.maskTokenId, iT(b, k))), 1)
                    val (rq, rk) = ropeAt(posQFlat, drd, dCos, dSin, headsO = dnh, kvHeadsO = dnkv)

                    // 5. The layers, each sublayer inside its dynamic convolution.
                    val groups = d / dflash.convGroupSize
                    val taps = dflash.convTaps
                    /** Each row's kernel changes for both sides, `[b, t2, 2, taps, groups]`. */
                    fun convDelta(x: DxirNode, projection: DxirNode) =
                        reshape(proj(x, projection, 2 * taps * groups), b, t2, 2, taps, groups)
                    /** One side of a conv over the block of each sequence, as `[n, d]`. */
                    fun convolve(x: DxirNode, base: DxirNode, delta: DxirNode, side: Int): DxirNode {
                        val gs = dflash.convGroupSize
                        val dims = listOf(b, t2, groups, gs)
                        val blocks = reshape(x, b, t2, groups, gs)
                        val kernel = reshape(slice(f32(base), listOf(side, 0, 0), listOf(side + 1, taps, d)), taps, groups, gs)
                        var out: DxirNode? = null
                        for (tap in 0 until taps) {
                            val constant = bcast(reshape(slice(kernel, listOf(tap, 0, 0), listOf(tap + 1, groups, gs)), 1, 1, groups, gs), dims, listOf(0, 1, 2, 3))
                            val changing = bcast(
                                reshape(slice(delta, listOf(0, 0, side, tap, 0), listOf(b, t2, side + 1, tap + 1, groups)), b, t2, groups, 1),
                                dims, listOf(0, 1, 2, 3),
                            )
                            val shifted = if (tap == 0) blocks else concat(
                                listOf(const(0f, DxirType(F32, listOf(b, tap, groups, gs))), slice(blocks, listOf(0, 0, 0, 0), listOf(b, t2 - tap, groups, gs))), 1,
                            )
                            val term = mul(add(constant, changing), shifted)
                            out = out?.let { add(it, term) } ?: term
                        }
                        return reshape(out!!, n, d)
                    }
                    var q: DxirNode = f32(op(OpKind.EMBEDDING, listOf(weight(DecoderWeightRole.EmbedTokens), reshape(tokensQ, n)), DxirType(wdt, listOf(n, d))))
                    for ((i, ls) in dflash.layers.withIndex()) {
                        val l = mtpLayer + i
                        // The draft's own norm convention (use_gemma_norm in draft config; false for Qwen4 and Ripple),
                        // independent of the target's layerNormGainPlusOne / qkNormGainPlusOne.
                        val x = rmsNorm(q, layerWeight(l, DecoderLayerPart.INPUT_LAYERNORM), listOf(n, d), plusOne = draftPlusOne)
                        val attDelta = convDelta(x, layerWeight(l, DecoderLayerPart.ATTN_CONV_PROJ))
                        val attBase = layerWeight(l, DecoderLayerPart.ATTN_CONV_BASE)
                        val (att, kc, vc) = attention(
                            l, ls, null, convolve(x, attBase, attDelta, 0), draftPools[2 * i], draftPools[2 * i + 1],
                            m.draftWindowClass(i)?.let { windowSlotsQ[it - firstDraftClass] } ?: slotsQ, draftTables(i), lensQ, rq, rk,
                            draftRing(i) != null, hdO = dhd, qOutO = dqOut, kvOutO = dkvOut, rdO = drd, qkNormPlusOneO = draftPlusOne,
                            headsO = dnh, kvHeadsO = dnkv,
                        )
                        draftPools[2 * i] = kc
                        draftPools[2 * i + 1] = vc
                        val hA = add(q, convolve(att, attBase, attDelta, 1))
                        val y = rmsNorm(hA, layerWeight(l, DecoderLayerPart.POST_ATTENTION_LAYERNORM), listOf(n, d), plusOne = draftPlusOne)
                        val mlpDelta = convDelta(y, layerWeight(l, DecoderLayerPart.MLP_CONV_PROJ))
                        val mlpBase = layerWeight(l, DecoderLayerPart.MLP_CONV_BASE)
                        q = add(hA, convolve(mlpOut(convolve(y, mlpBase, mlpDelta, 0), l, ls, interOverride = dint), mlpBase, mlpDelta, 1))
                    }

                    // 6. Each mask row's top candidates through the head, and a walk through the selector.
                    val rowsK = b * k
                    val top = dflash.selectorTopK
                    val rank = dflash.selectorRank
                    val final = reshape(rmsNorm(q, weight(DecoderWeightRole.Draft(DraftPart.NORM)), listOf(n, d), plusOne = draftPlusOne), b, t2, d)
                    val hidden = reshape(slice(final, listOf(0, 1, 0), listOf(b, t2, d)), rowsK, d)
                    val logits = draftHead(hidden)
                    // XLA's buffer assignment refuses a slice feeding the TopK custom-call once the
                    // draft head fuses into it ("BufferAllocation::Slice not assigned for instruction
                    // slice.N at index {}") — the LoopRes prefill graph fuses that way, the decode one
                    // does not. A barrier materializes the logits (already read by TAKE_ALONG below)
                    // so the selector's top-k reads an assigned buffer instead of a fused slice.
                    val logitsRow = op(OpKind.OPTIMIZATION_BARRIER, listOf(logits), logits.type)
                    val candidates = op(OpKind.TOP_K, listOf(logitsRow), iT(rowsK, top), attrs = mapOf("k" to top))
                    val unary = op(OpKind.TAKE_ALONG, listOf(logitsRow, candidates), DxirType(F32, listOf(rowsK, top)))
                    // Map restricted draft-head tail rows back to their true vocabulary ids for the selector codebooks and output.
                    val vocabCandidates = if (config.mtpDraftVocabTail == 0) {
                        candidates
                    } else {
                        val p = config.mtpDraftVocab
                        val shift = config.vocabSize - config.mtpDraftVocabTail - p
                        where(cmp(candidates, splat(p - 1, candidates), "GT"), add(candidates, splat(shift, candidates)), candidates)
                    }
                    val anchorRows = op(OpKind.BROADCAST, listOf(reshape(anchor, b, 1, 1)), iT(b, 1, top), attrs = mapOf("broadcast_dimensions" to listOf(0, 1, 2)))
                    val cand3 = reshape(vocabCandidates, b, k, top)
                    val before = if (k == 1) anchorRows else concat(listOf(anchorRows, slice(cand3, listOf(0, 0, 0), listOf(b, k - 1, top))), 1)
                    fun codes(table: DraftPart, ids: DxirNode) = reshape(
                        f32(op(OpKind.EMBEDDING, listOf(weight(DecoderWeightRole.Draft(table)), reshape(ids, rowsK * top)), DxirType(wdt, listOf(rowsK * top, rank)))),
                        rowsK, top, rank,
                    )
                    val view = reshape(proj(hidden, weight(DecoderWeightRole.Draft(DraftPart.SELECTOR_HIDDEN)), rank), rowsK, 1, rank)
                    val tCodes = listOf(rowsK, top, rank)
                    val edges = op(
                        OpKind.MATMUL,
                        listOf(mul(codes(DraftPart.SELECTOR_PREDECESSOR, before), bcast(view, tCodes, listOf(0, 1, 2))), transpose(codes(DraftPart.SELECTOR_SUCCESSOR, vocabCandidates), listOf(0, 2, 1))),
                        DxirType(F32, listOf(rowsK, top, top)),
                    )
                    val scores = add(edges, bcast(reshape(unary, rowsK, 1, top), listOf(rowsK, top, top), listOf(0, 1, 2)))
                    val scoreRows = reshape(scores, rowsK * top, top)
                    val candRows = reshape(vocabCandidates, rowsK * top, 1)
                    var from: DxirNode = const(0, iT(b))
                    val walked = ArrayList<DxirNode>(k)
                    for (j in 0 until k) {
                        val rowBase = ints(IntArray(b) { (it * k + j) * top }, b)
                        val choice = argmax(op(OpKind.EMBEDDING, listOf(scoreRows, add(rowBase, from)), DxirType(F32, listOf(b, top))))
                        walked += op(OpKind.EMBEDDING, listOf(candRows, add(rowBase, choice)), iT(b, 1))
                        from = choice
                    }
                    val draftsOut = concat(walked, 1)

                    // 7. The next verify step's inputs: the query rows' tokens and places, with the walk's tokens.
                    val nextTokens = if (verify) g else concat(listOf(g, const(0, iT(b, k))), 1)
                    val chain: List<DxirNode> = if (verify) {
                        val liveNext = isOne(liveQ)
                        val base4 = listOf(
                            where(liveNext, concat(listOf(anchor, draftsOut), 1), tokenIds),
                            where(liveNext, posQ, positions),
                            where(isOne(liveB), add(pos0, const(t2, iT(b))), seqLens),
                            where(isOne(reshape(liveQ, n)), slotsQ, slotMapping),
                        )
                        // A target with linear state (Qwen4's GDN) chains its state slots and commit too.
                        if (spec.commitsState) {
                            fun col(j: Int) = slice(stateCommit!!, listOf(0, j), listOf(b, j + 1))
                            val commit2 = concat(listOf(col(1), col(0), reshape(add(accepted, const(1, iT(b))), b, 1)), 1)
                            val live3 = op(
                                OpKind.BROADCAST, listOf(reshape(isOne(liveB), b, 1)), DxirType(boolType, listOf(b, 3)),
                                attrs = mapOf("broadcast_dimensions" to listOf(0, 1)),
                            )
                            base4 + listOf(where(isOne(liveB), reshape(col(1), b), stateSlots!!), where(live3, commit2, stateCommit!!))
                        } else {
                            base4
                        }
                    } else {
                        val base4 = listOf(const(0, iT(b, t2)), const(0, iT(b, t2)), const(1, iT(b)), const(-1, iT(n)))
                        if (spec.commitsState) base4 + listOf(const(0, iT(b)), const(0, iT(b, 3))) else base4
                    }
                    return listOf(nextTokens, accepted, draftsOut) + chain + poolOuts + draftPools + debugTaps
                }

                val nSlots = m.linearState!!.numSlots
                // 3. The target's hidden state after each token, committed per call as the
                // layers' states are (DecodeGraphSpec.stateCommitType): the carried state is
                // the base's own (count 0) or its record count - 1; a verify step writes it at
                // the target with a record per token, a prefill chunk its last token's at the base.
                val mtpHiddenIn = mtpPools[2]
                val mtpRecordsIn = mtpPools[3]
                val nRec = spec.recordTokens
                fun commitCol(j: Int) = reshape(slice(stateCommit!!, listOf(0, j), listOf(b, j + 1)), b)
                val baseSlot = commitCol(0)
                val targetSlot = commitCol(1)
                val count = commitCol(2)
                val fromBase = op(OpKind.EMBEDDING, listOf(reshape(mtpHiddenIn, nSlots, dH), baseSlot), DxirType(F32, listOf(b, dH)))
                val hasRecord = cmp(count, const(0, iT(b)), "GT")
                val lastRecord = add(mul(baseSlot, const(nRec, iT(b))), where(hasRecord, add(count, const(-1, iT(b))), const(0, iT(b))))
                val fromRecords = op(
                    OpKind.EMBEDDING, listOf(reshape(mtpRecordsIn, nSlots * nRec, dH), lastRecord), DxirType(F32, listOf(b, dH)),
                )
                val anyRecord = op(
                    OpKind.BROADCAST, listOf(reshape(hasRecord, b, 1)), DxirType(boolType, listOf(b, dH)),
                    attrs = mapOf("broadcast_dimensions" to listOf(0, 1)),
                )
                val carried = where(anyRecord, fromRecords, fromBase)
                val (hiddenOut, recordsOut) = if (verify) {
                    val anyLive = isOne(reshape(slice(liveTok, listOf(0, t - 1), listOf(b, t)), b))
                    val at = where(anyLive, targetSlot, const(-1, iT(b)))
                    val recSlots = add(
                        op(OpKind.BROADCAST, listOf(reshape(mul(targetSlot, const(nRec, iT(b))), b, 1)), iT(b, t), attrs = mapOf("broadcast_dimensions" to listOf(0, 1))),
                        ints(IntArray(b * t) { it % t }, b, t),
                    )
                    op(OpKind.KV_CACHE_WRITE, listOf(mtpHiddenIn, reshape(carried, b, 1, dH), at), mtpHiddenIn.type) to
                        op(
                            OpKind.KV_CACHE_WRITE,
                            listOf(mtpRecordsIn, reshape(hc, r, 1, dH), reshape(where(isOne(liveTok), recSlots, const(-1, iT(b, t))), r)),
                            mtpRecordsIn.type,
                        )
                } else {
                    val lastCol = ints(IntArray(b * t) { if (it % t == t - 1) 1 else 0 }, b, t)
                    val rowSlot = op(
                        OpKind.BROADCAST, listOf(reshape(baseSlot, b, 1)), iT(b, t),
                        attrs = mapOf("broadcast_dimensions" to listOf(0, 1)),
                    )
                    val writes = reshape(where(isOne(mul(lastCol, liveTok)), rowSlot, const(-1, iT(b, t))), r)
                    op(OpKind.KV_CACHE_WRITE, listOf(mtpHiddenIn, reshape(hc, r, 1, dH), writes), mtpHiddenIn.type) to mtpRecordsIn
                }

                // 4. The head over T + 1 rows per sequence: row j < T at the position before
                // target row j (token: that row's token; hidden: the row before, or the carried
                // state), and row T at the last position (token: the greedy one). A verify
                // step's rows after its first take the target's greedy tokens, which equal the
                // accepted drafts and replace the first rejected one.
                val t1 = t + 1
                val n2 = b * t1
                val tokensM = if (verify) {
                    concat(listOf(slice(tokenIds, listOf(0, 0), listOf(b, 1)), g), 1)
                } else {
                    concat(listOf(tokenIds, g), 1)
                }
                val prevDead = concat(listOf(const(1, iT(b, 1)), op(OpKind.SUB, listOf(const(1, iT(b, t)), liveTok), iT(b, t))), 1)
                val carriedB = op(
                    OpKind.BROADCAST, listOf(reshape(carried, b, 1, dH)), DxirType(F32, listOf(b, t1, dH)),
                    attrs = mapOf("broadcast_dimensions" to listOf(0, 1, 2)),
                )
                val prevDeadB = op(
                    OpKind.BROADCAST, listOf(reshape(isOne(prevDead), b, t1, 1)), DxirType(boolType, listOf(b, t1, dH)),
                    attrs = mapOf("broadcast_dimensions" to listOf(0, 1, 2)),
                )
                val hidM = where(prevDeadB, carriedB, concat(listOf(reshape(carried, b, 1, dH), hc3), 1))
                val posM = concat(
                    listOf(op(OpKind.SUB, listOf(positions, const(1, iT(b, t))), iT(b, t)), slice(positions, listOf(0, t - 1), listOf(b, t))), 1,
                )
                val posPositive = flag(cmp(slice(posM, listOf(0, 0), listOf(b, t)), const(0, iT(b, t)), "GE"))
                val liveM = concat(listOf(mul(liveTok, posPositive), slice(liveTok, listOf(0, t - 1), listOf(b, t))), 1)
                val posMc = where(isOne(liveM), posM, const(0, iT(b, t1)))
                val rowsM = ints(IntArray(n2) { it / t1 }, n2)
                val slotsM = kvSlot(reshape(posMc, n2), rowsM, reshape(liveM, n2))
                val (o, next, mp0) = mtpHead(reshape(tokensM, n2), reshape(hidM, n2, dH), reshape(posMc, n2), slotsM, mtpPools.take(2) + mtpPools.drop(4))
                var mp = mp0

                // 5. Drafts: the first from row (accepted + 1) of a verify step or row T of a
                // prefill chunk, then k - 1 single steps feeding the head its own output (with
                // gated residual streams, its streams before their last mix).
                val sel = if (verify) add(accepted, const(1, iT(b))) else const(t, iT(b))
                val selFlat = add(ints(IntArray(b) { it * t1 }, b), sel)
                val oPrev = op(OpKind.EMBEDDING, listOf(o, selFlat), DxirType(F32, listOf(b, d)))
                var hPrev: DxirNode = if (gr == null) oPrev else op(OpKind.EMBEDDING, listOf(next, selFlat), DxirType(F32, listOf(b, dH)))
                var pos: DxirNode = reshape(op(OpKind.EMBEDDING, listOf(reshape(posMc, n2, 1), selFlat), iT(b, 1)), b)
                val liveB = reshape(slice(liveTok, listOf(0, t - 1), listOf(b, t)), b)
                val rowsB = ints(IntArray(b) { it }, b)
                val drafts = ArrayList<DxirNode>(k)
                drafts += draftToken(oPrev)
                for (j in 1 until k) {
                    pos = add(pos, const(1, iT(b)))
                    val (oj, nj, mpj) = mtpHead(drafts.last(), hPrev, pos, kvSlot(pos, rowsB, liveB), mp)
                    mp = mpj
                    hPrev = nj
                    drafts += draftToken(oj)
                }
                val draftsOut = concat(drafts.map { reshape(it, b, 1) }, 1)
                val nextTokens = if (verify) g else concat(listOf(g, const(0, iT(b, k))), 1)

                // 6. The next verify step's inputs (DecodeGraphSpec.chainRoles): a live row
                // continues after its accepted drafts; a padding row (and a prefill chunk's
                // rows, which do not chain) keeps the padding convention.
                val t2 = k + 1
                val chain: List<DxirNode> = if (verify) {
                    val live = isOne(liveB)
                    val liveBT = op(
                        OpKind.BROADCAST, listOf(reshape(live, b, 1)), DxirType(boolType, listOf(b, t2)),
                        attrs = mapOf("broadcast_dimensions" to listOf(0, 1)),
                    )
                    val rowBase = ints(IntArray(b) { it * t2 }, b)
                    val at = add(rowBase, accepted)
                    val pending = op(OpKind.EMBEDDING, listOf(reshape(g, b * t2, 1), at), iT(b, 1))
                    val tokens2 = concat(listOf(pending, draftsOut), 1)
                    val pos0 = add(reshape(slice(positions, listOf(0, 0), listOf(b, 1)), b), add(accepted, const(1, iT(b))))
                    val pos0B = op(OpKind.BROADCAST, listOf(reshape(pos0, b, 1)), iT(b, t2), attrs = mapOf("broadcast_dimensions" to listOf(0, 1)))
                    val positions2 = add(pos0B, ints(IntArray(b * t2) { it % t2 }, b, t2))
                    val lens2 = add(pos0, const(t2, iT(b)))
                    val slots2 = kvSlot(reshape(positions2, b * t2), ints(IntArray(b * t2) { it / t2 }, b * t2), reshape(flag(liveBT), b * t2))
                    // The next commit: from this step's target (the next base), the accepted records.
                    fun col(j: Int) = slice(stateCommit!!, listOf(0, j), listOf(b, j + 1))
                    val commit2 = concat(listOf(col(1), col(0), reshape(add(accepted, const(1, iT(b))), b, 1)), 1)
                    val live3 = op(
                        OpKind.BROADCAST, listOf(reshape(live, b, 1)), DxirType(boolType, listOf(b, 3)),
                        attrs = mapOf("broadcast_dimensions" to listOf(0, 1)),
                    )
                    listOf(
                        where(liveBT, tokens2, tokenIds),
                        where(liveBT, positions2, positions),
                        where(live, lens2, seqLens),
                        where(isOne(reshape(flag(liveBT), b * t2)), slots2, slotMapping),
                        where(live, targetSlot, stateSlots!!),
                        where(live3, commit2, stateCommit!!),
                    )
                } else {
                    listOf(
                        const(0, iT(b, t2)), const(0, iT(b, t2)), const(1, iT(b)), const(-1, iT(b * t2)),
                        const(0, iT(b)), const(0, iT(b, 3)),
                    )
                }
                return listOf(nextTokens, accepted, draftsOut) + chain + poolOuts + listOf(mp[0], mp[1], hiddenOut, recordsOut) + mp.drop(2)
            }

            if (spec.speculative) return@function speculativeTail()

            // ---- a scoring entry: every row through the head, top-k -------
            spec.scoreTopK?.let { k ->
                val rows = b * t
                val hAll = if (gr != null && gr.hasRetention) {
                    val read = wideResidualRead(f32(streams!!), weight(DecoderWeightRole.WideResidualReadout))
                    rmsNorm(read, weight(DecoderWeightRole.FinalNorm), listOf(rows, d), plusOne = config.finalNormGainPlusOne)
                } else if (gr != null) {
                    val s3 = op(OpKind.RESHAPE, listOf(f32(streams!!)), DxirType(F32, listOf(rows, gr.streams, d)))
                    gatedMix(
                        s3, weight(DecoderWeightRole.Mixer(MixerPart.NORM)), weight(DecoderWeightRole.Mixer(MixerPart.DOWN)),
                        weight(DecoderWeightRole.Mixer(MixerPart.UP)),
                    ).first
                } else {
                    rmsNorm(op(OpKind.RESHAPE, listOf(h), DxirType(F32, listOf(rows, d))), weight(DecoderWeightRole.FinalNorm), listOf(rows, d), plusOne = config.finalNormGainPlusOne)
                }
                var z = if (headReadsEmbedding(config)) tiedHead(this, hAll, weight(DecoderWeightRole.EmbedTokens)) else proj(hAll, weight(DecoderWeightRole.LmHead), config.vocabSize)
                z = f32(z)
                if (config.logitMultiplier != 1.0) z = times(z, config.logitMultiplier)
                config.finalLogitSoftcap?.let { cap ->
                    val capConst = const(cap.toFloat(), z.type)
                    val q = op(OpKind.DIV, listOf(z, capConst), z.type)
                    z = op(OpKind.MUL, listOf(op(OpKind.TANH, listOf(q), q.type), capConst), q.type)
                }
                val ls = op(OpKind.LOG_SOFTMAX, listOf(z), z.type, attrs = mapOf("axis" to 1))
                val ids = op(OpKind.TOP_K, listOf(z), DxirType(io.tlaloc.core.I32, listOf(rows, k)), attrs = mapOf("k" to k))
                val lp = op(OpKind.TAKE_ALONG, listOf(ls, ids), DxirType(F32, listOf(rows, k)))
                return@function listOf(
                    op(OpKind.RESHAPE, listOf(ids), spec.scoreIdsType),
                    op(OpKind.RESHAPE, listOf(lp), spec.scoreLogprobsType),
                ) + poolOuts
            }

            // ---- the last row of each sequence ---------------------------
            val last = if (t == 1) {
                h
            } else {
                val h3 = op(OpKind.RESHAPE, listOf(h), DxirType(F32, listOf(b, t, d)))
                val lastRow = op(
                    OpKind.SLICE, listOf(h3), DxirType(F32, listOf(b, 1, d)),
                    attrs = mapOf(
                        "start_indices" to listOf(0, t - 1, 0),
                        "limit_indices" to listOf(b, t, d),
                        "strides" to listOf(1, 1, 1),
                    ),
                )
                op(OpKind.RESHAPE, listOf(lastRow), DxirType(F32, listOf(b, d)))
            }

            // ---- final norm (or the streams' last mix) + head -------------
            val hf = if (gr != null && gr.hasRetention) {
                // The wide residual's last row reads out through the learned readout logits,
                // then the final norm (the checkpoint's wide_residual_readout.read_logit + norm.weight).
                val sAll = streams!!
                val lastS = if (t == 1) {
                    sAll
                } else {
                    val s4 = op(OpKind.RESHAPE, listOf(sAll), DxirType(sAll.type.dtype, listOf(b, t, gr.streams, d)))
                    op(OpKind.RESHAPE, listOf(sliceAt(s4, listOf(0, t - 1, 0, 0), listOf(b, t, gr.streams, d))), DxirType(sAll.type.dtype, listOf(b, gr.streams * d)))
                }
                val read = wideResidualRead(lastS, weight(DecoderWeightRole.WideResidualReadout))
                rmsNorm(read, weight(DecoderWeightRole.FinalNorm), listOf(b, d), plusOne = config.finalNormGainPlusOne)
            } else if (gr != null) {
                val sAll = streams!!
                val lastS = if (t == 1) {
                    sAll
                } else {
                    val s4 = op(OpKind.RESHAPE, listOf(sAll), DxirType(sAll.type.dtype, listOf(b, t, gr.streams, d)))
                    op(OpKind.RESHAPE, listOf(sliceAt(s4, listOf(0, t - 1, 0, 0), listOf(b, t, gr.streams, d))), DxirType(sAll.type.dtype, listOf(b, gr.streams, d)))
                }
                gatedMix(
                    lastS, weight(DecoderWeightRole.Mixer(MixerPart.NORM)), weight(DecoderWeightRole.Mixer(MixerPart.DOWN)),
                    weight(DecoderWeightRole.Mixer(MixerPart.UP)),
                ).first
            } else {
                rmsNorm(last, weight(DecoderWeightRole.FinalNorm), listOf(b, d), plusOne = config.finalNormGainPlusOne)
            }
            var logits2 = if (headReadsEmbedding(config)) {
                tiedHead(this, hf, weight(DecoderWeightRole.EmbedTokens))
            } else {
                proj(hf, weight(DecoderWeightRole.LmHead), config.vocabSize)
            }
            if (config.logitMultiplier != 1.0) logits2 = times(logits2, config.logitMultiplier)
            val cap = config.finalLogitSoftcap
            if (cap != null) {
                // cap * tanh(z / cap), in the reference's order of operations.
                val capConst = const(cap.toFloat(), logits2.type)
                val z = op(OpKind.DIV, listOf(logits2, capConst), logits2.type)
                logits2 = op(OpKind.MUL, listOf(op(OpKind.TANH, listOf(z), z.type), capConst), z.type)
            }
            listOf(op(OpKind.RESHAPE, listOf(logits2), spec.logitsType)) + poolOuts
        }
        spec.verifySignature(fn, "HfDecoderGraph")
        return fn
    }

    /**
     * A mixture-of-experts MLP over [hn] (`[rows, hidden]`), transformers'
     * `Qwen3_5MoeSparseMoeBlock`: the routed experts ([OpKind.MOE_EXPERTS])
     * plus the shared expert scaled by `sigmoid(hn · g)`. The router logits,
     * the shared expert's gate and up and its output gate are one matmul
     * against the fused `moeIn` weight, or, quantized, the shared expert's
     * gate and up are ([fusedGroups]).
     */
    private fun moeMlp(
        bld: DxirBuilder,
        config: HfDecoderConfig,
        l: Int,
        layerSpec: DecoderLayerSpec,
        hn: DxirNode,
        r: Int,
        layerWeight: (Int, DecoderLayerPart) -> DxirNode,
        proj: (DxirNode, DxirNode, Int) -> DxirNode,
        cudaKernels: Boolean,
        actFp4: Boolean,
        fp4Of: (DxirNode) -> Pair<DxirNode, DxirNode>?,
        scaleOf: (DxirNode) -> DxirNode?,
    ): DxirNode = with(bld) {
        val m = config.moe!!
        val d = config.hiddenSize
        val e = m.numExperts
        val si = m.sharedIntermediate
        fun w(part: DecoderLayerPart) = layerWeight(l, part)
        fun cols(x: DxirNode, from: Int, width: Int) = op(
            OpKind.SLICE, listOf(x), DxirType(F32, listOf(r, width)),
            attrs = mapOf("start_indices" to listOf(0, from), "limit_indices" to listOf(r, from + width), "strides" to listOf(1, 1)),
        )
        val groups = fusedGroups(config)
        // NVFP4 experts and an NVFP4 shared expert of the experts' width (its gate and up one
        // weight): the shared expert runs inside the experts' kernel as one more expert.
        val fuseShared = fp4Of(w(DecoderLayerPart.EXPERTS_GATE_UP)) != null &&
            groups.containsKey(DecoderLayerPart.SHARED_GATE_PROJ) && !groups.containsKey(DecoderLayerPart.ROUTER) &&
            fp4Of(w(DecoderLayerPart.SHARED_GATE_PROJ)) != null && fp4Of(w(DecoderLayerPart.SHARED_DOWN_PROJ)) != null &&
            si == m.expertIntermediate
        if (fuseShared) {
            val logits = proj(hn, w(DecoderLayerPart.ROUTER), e)
            val sOut = if (layerSpec.sharedExpertGate) proj(hn, w(DecoderLayerPart.SHARED_EXPERT_GATE), 1) else null
            val tR = DxirType(F32, listOf(r))
            val sharedWeight = if (sOut != null) op(OpKind.RESHAPE, listOf(op(OpKind.SIGMOID, listOf(sOut), sOut.type)), tR) else const(1f, tR)
            val routing0: Map<String, Any> = if (m.routing == MoeRouting.SIGMOID_BIAS) {
                mapOf("top_k" to m.topK, "routing" to io.tlaloc.ir.MoeExpertsAttrs.SIGMOID_BIAS, "routed_scale" to m.routedScale)
            } else {
                mapOf("top_k" to m.topK)
            }
            val routing = routing0 + (io.tlaloc.ir.MoeExpertsAttrs.ROUTE_KERNEL to true) +
                if (actFp4) mapOf(io.tlaloc.ir.MoeExpertsAttrs.ACT_QUANT to io.tlaloc.ir.MoeExpertsAttrs.NVFP4) else emptyMap()
            val bias: List<DxirNode> = if (m.routing == MoeRouting.SIGMOID_BIAS) {
                val b = w(DecoderLayerPart.ROUTER_BIAS)
                listOf(if (b.type.dtype == F32) b else op(OpKind.CAST, listOf(b), DxirType(F32, b.type.dims)))
            } else {
                emptyList()
            }
            val gu = w(DecoderLayerPart.EXPERTS_GATE_UP)
            val dn = w(DecoderLayerPart.EXPERTS_DOWN)
            val sgu = w(DecoderLayerPart.SHARED_GATE_PROJ)
            val sdn = w(DecoderLayerPart.SHARED_DOWN_PROJ)
            val (guS, guS2) = fp4Of(gu)!!
            val (dnS, dnS2) = fp4Of(dn)!!
            val (sguS, sguS2) = fp4Of(sgu)!!
            val (sdnS, sdnS2) = fp4Of(sdn)!!
            return@with op(
                OpKind.MOE_EXPERTS,
                listOf(hn, logits, gu, guS, guS2, dn, dnS, dnS2, sgu, sguS, sguS2, sdn, sdnS, sdnS2, sharedWeight) + bias,
                DxirType(F32, listOf(r, d)),
                attrs = routing,
            )
        }
        val (logitsN, sGateN, sUpN, sOut) = if (groups.containsKey(DecoderLayerPart.ROUTER)) {
            val all = proj(hn, w(DecoderLayerPart.ROUTER), e + 2 * si + 1)
            listOf(cols(all, 0, e), cols(all, e, si), cols(all, e + si, si), cols(all, e + 2 * si, 1))
        } else if (groups.containsKey(DecoderLayerPart.SHARED_GATE_PROJ)) {
            val gu = proj(hn, w(DecoderLayerPart.SHARED_GATE_PROJ), 2 * si)
            listOf(
                proj(hn, w(DecoderLayerPart.ROUTER), e), cols(gu, 0, si), cols(gu, si, si),
                if (layerSpec.sharedExpertGate) proj(hn, w(DecoderLayerPart.SHARED_EXPERT_GATE), 1) else null,
            )
        } else {
            listOf(
                proj(hn, w(DecoderLayerPart.ROUTER), e),
                proj(hn, w(DecoderLayerPart.SHARED_GATE_PROJ), si),
                proj(hn, w(DecoderLayerPart.SHARED_UP_PROJ), si),
                if (layerSpec.sharedExpertGate) proj(hn, w(DecoderLayerPart.SHARED_EXPERT_GATE), 1) else null,
            )
        }
        val logits = logitsN!!
        val sGate = sGateN!!
        val sUp = sUpN!!
        val tS = DxirType(F32, listOf(r, si))
        val shared = proj(op(OpKind.MUL, listOf(op(OpKind.SILU, listOf(sGate), tS), sUp), tS), w(DecoderLayerPart.SHARED_DOWN_PROJ), d)
        val tH = DxirType(F32, listOf(r, d))
        // The shared expert's output gate, or none (a constant 1).
        val gate = if (sOut != null) {
            op(
                OpKind.BROADCAST, listOf(op(OpKind.SIGMOID, listOf(sOut), sOut.type)), tH,
                attrs = mapOf("broadcast_dimensions" to listOf(0, 1)),
            )
        } else {
            const(1f, tH)
        }
        // A sigmoid router's selection bias, and the routing attributes.
        val routing0: Map<String, Any> = if (m.routing == MoeRouting.SIGMOID_BIAS) {
            mapOf("top_k" to m.topK, "routing" to io.tlaloc.ir.MoeExpertsAttrs.SIGMOID_BIAS, "routed_scale" to m.routedScale)
        } else {
            mapOf("top_k" to m.topK)
        }
        // The top-k as the CUDA kernel tlaloc_moe_route, wherever the CUDA kernels are served
        // (NVFP4 experts always need them).
        val routing = if (cudaKernels || fp4Of(w(DecoderLayerPart.EXPERTS_GATE_UP)) != null) {
            routing0 + (io.tlaloc.ir.MoeExpertsAttrs.ROUTE_KERNEL to true)
        } else {
            routing0
        }
        val bias: List<DxirNode> = if (m.routing == MoeRouting.SIGMOID_BIAS) {
            val b = w(DecoderLayerPart.ROUTER_BIAS)
            listOf(if (b.type.dtype == F32) b else op(OpKind.CAST, listOf(b), DxirType(F32, b.type.dims)))
        } else {
            emptyList()
        }
        val gu = w(DecoderLayerPart.EXPERTS_GATE_UP)
        val dn = w(DecoderLayerPart.EXPERTS_DOWN)
        val guFp4 = fp4Of(gu)
        if (guFp4 != null) {
            // NVFP4 experts: x in f32 (the kernel rounds it to bf16), codes, group scales, row scales.
            val dnFp4 = fp4Of(dn)!!
            val routed = op(
                OpKind.MOE_EXPERTS,
                listOf(hn, logits, gu, guFp4.first, guFp4.second, dn, dnFp4.first, dnFp4.second) + bias,
                tH,
                attrs = if (actFp4) routing + (io.tlaloc.ir.MoeExpertsAttrs.ACT_QUANT to io.tlaloc.ir.MoeExpertsAttrs.NVFP4) else routing,
            )
            return@with op(OpKind.ADD, listOf(routed, op(OpKind.MUL, listOf(shared, gate), tH)), tH)
        }
        // The rows go in the compute dtype: the weights' own, or, for codes, the config's weight dtype.
        val wdt = scaleOf(gu)?.let { config.weightDType } ?: gu.type.dtype
        val xw = if (wdt == F32) hn else op(OpKind.CAST, listOf(hn), DxirType(wdt, hn.type.dims))
        val experts = scaleOf(gu)?.let { listOf(gu, it, dn, scaleOf(dn)!!) } ?: listOf(gu, dn)
        val routed = op(
            OpKind.MOE_EXPERTS, listOf(xw, logits) + experts + bias, tH,
            attrs = routing,
        )
        op(OpKind.ADD, listOf(routed, op(OpKind.MUL, listOf(shared, gate), tH)), tH)
    }

    /**
     * A Gated DeltaNet layer's token mixer over the normalized input [hn]
     * (`[B*T, hidden]`), transformers' `Qwen3_5GatedDeltaNet.forward`:
     *
     * ```
     *   qkv = hn Wqkv; z = hn Wz; b = hn Wb; a = hn Wa
     *   y   = silu(CAUSAL_CONV1D(qkv))            -> q | k | v
     *   q, k = l2norm(q), l2norm(k); q = q / sqrt(Dk)
     *   beta = sigmoid(b); g = -exp(A_log) * softplus(a + dt_bias)
     *   o   = GATED_DELTA_RULE(q, k, v, g, beta)
     *   out = (w * rmsnorm(o) * silu(z)) Wout      per value head
     * ```
     *
     * Returns the mixer's output `[B*T, hidden]` and the two updated pools.
     */
    private fun gatedDeltaNet(
        bld: DxirBuilder,
        config: HfDecoderConfig,
        l: Int,
        hn: DxirNode,
        b: Int,
        t: Int,
        layerWeight: (Int, DecoderLayerPart) -> DxirNode,
        proj: (DxirNode, DxirNode, Int, io.tlaloc.core.DType) -> DxirNode,
        convIn: DxirNode,
        stateIn: DxirNode,
        tokenSlots: DxirNode,
        positions: DxirNode,
        rmsNorm: (DxirNode, DxirNode?, List<Int>) -> DxirNode,
        cudaKernels: Boolean = false,
        bf16Prefill: Boolean = false,
        // A packed entry: [hn]'s rows are packed; the conv and the recurrence run on B x T rows.
        unpack: (DxirNode) -> DxirNode = { it },
        pack: (DxirNode) -> DxirNode = { it },
        // A speculative entry: the delta rule and the conv committed through these (no per-token state writes).
        commit: StateCommit? = null,
        convCommit: StateCommit? = null,
        projRawFp8: ((DxirNode, DxirNode, Int) -> Triple<DxirNode, DxirNode, DxirNode>?)? = null,
        fp8ScaleOf: ((DxirNode) -> DxirNode?)? = null,
        allowRawOutProj: Boolean = false,
    ): DeltaNetOut = with(bld) {
        val la = config.linearAttention!!
        val r = hn.type.dims[0]
        val c = la.convChannels
        val hk = la.numKeyHeads; val hv = la.numValueHeads
        val dk = la.keyHeadDim; val dv = la.valueHeadDim
        fun w(part: DecoderLayerPart) = layerWeight(l, part)
        fun f32(x: DxirNode): DxirNode =
            if (x.type.dtype == F32) x else op(OpKind.CAST, listOf(x), DxirType(F32, x.type.dims))
        fun t3(vararg dims: Int) = DxirType(F32, listOf(b, t) + dims.toList())
        val fusedSiluConv = cudaKernels && la.convKernel <= 16
        val bf16Conv = fusedSiluConv && bf16Prefill && t >= 16 && convCommit?.mode != io.tlaloc.ir.GatedDeltaRuleAttrs.Commit.RECORDS
        val qkvDt = if (bf16Conv) BF16 else F32

        val group = fusedGroups(config)[DecoderLayerPart.IN_PROJ_QKV].orEmpty()
        val canFuseGdnPrep = bf16Conv && t >= 16 && r == b * t &&
            la.convKernel == 4 && dk == 128 && dv % 64 == 0 && hv % hk == 0 && (hv * dv) % 4 == 0 &&
            group == listOf(DecoderLayerPart.IN_PROJ_Z) &&
            commit?.mode != io.tlaloc.ir.GatedDeltaRuleAttrs.Commit.RECORDS &&
            convCommit?.mode != io.tlaloc.ir.GatedDeltaRuleAttrs.Commit.RECORDS &&
            projRawFp8 != null

        val rawQkvzTriple = if (canFuseGdnPrep) projRawFp8!!(hn, w(DecoderLayerPart.IN_PROJ_QKV), c + la.valueWidth) else null
        val (qn, kn, v4, z, convPoolOut, convRecOut, bLogit, aIn) = if (rawQkvzTriple != null) {
            val (rawQkvz, sA, sB) = rawQkvzTriple
            val qnT = DxirType(BF16, listOf(b, t, hk, dk))
            val vT = DxirType(BF16, listOf(b, t, hv, dv))
            val zT = DxirType(BF16, listOf(r, la.valueWidth))
            val prepOps = buildList {
                add(rawQkvz); add(sA); add(sB); add(f32(w(DecoderLayerPart.CONV1D)))
                add(convIn); add(tokenSlots); add(positions)
                if (convCommit != null) { add(convCommit.rows); add(convCommit.records) }
            }
            val prepTypes = buildList {
                add(qnT); add(qnT); add(vT); add(zT); add(convIn.type)
                if (convCommit != null) add(convCommit.records.type)
            }
            val prep = opMulti(OpKind.GDN_PREP, prepOps, prepTypes)
            val bProj = proj(hn, w(DecoderLayerPart.IN_PROJ_B), hv, F32)
            val aProj = proj(hn, w(DecoderLayerPart.IN_PROJ_A), hv, F32)
            GdnPrepared(
                prep.result(0), prep.result(1), prep.result(2), prep.result(3),
                prep.result(4), if (convCommit != null) prep.result(5) else null,
                bProj, aProj,
            )
        } else {
            val (qkv, zNode, bNode, aNode) = if (group.isNotEmpty()) {
                // One matmul against [qkv | z (| b | a)], then the column ranges.
                val widths = listOf(c, la.valueWidth, hv, hv).take(1 + group.size)
                val all = proj(hn, w(DecoderLayerPart.IN_PROJ_QKV), widths.sum(), qkvDt)
                var from = 0
                widths.map { width ->
                    op(
                        OpKind.SLICE, listOf(all), DxirType(qkvDt, listOf(r, width)),
                        attrs = mapOf(
                            "start_indices" to listOf(0, from),
                            "limit_indices" to listOf(r, from + width),
                            "strides" to listOf(1, 1),
                        ),
                    ).also { from += width }
                } + listOf(DecoderLayerPart.IN_PROJ_B to hv, DecoderLayerPart.IN_PROJ_A to hv).drop(group.size - 1).map { (p, n) -> proj(hn, w(p), n, F32) }
            } else {
                listOf(
                    proj(hn, w(DecoderLayerPart.IN_PROJ_QKV), c, qkvDt),
                    proj(hn, w(DecoderLayerPart.IN_PROJ_Z), la.valueWidth, qkvDt),
                    proj(hn, w(DecoderLayerPart.IN_PROJ_B), hv, F32),
                    proj(hn, w(DecoderLayerPart.IN_PROJ_A), hv, F32),
                )
            }
            val x3 = op(OpKind.RESHAPE, listOf(unpack(qkv)), DxirType(qkvDt, listOf(b, t, c)))
            val conv = causalConv(bld, x3, f32(w(DecoderLayerPart.CONV1D)), convIn, tokenSlots, positions, convCommit, cudaKernels, silu = fusedSiluConv)
            val act = if (fusedSiluConv) conv.result(0) else op(OpKind.SILU, listOf(conv.result(0)), x3.type)
            fun channels(from: Int, width: Int) = f32(
                op(
                    OpKind.SLICE, listOf(act), DxirType(act.type.dtype, listOf(b, t, width)),
                    attrs = mapOf(
                        "start_indices" to listOf(0, 0, from),
                        "limit_indices" to listOf(b, t, from + width),
                        "strides" to listOf(1, 1, 1),
                    ),
                ),
            )
            val kw = la.keyWidth
            val q4 = op(OpKind.RESHAPE, listOf(channels(0, kw)), t3(hk, dk))
            val k4 = op(OpKind.RESHAPE, listOf(channels(kw, kw)), t3(hk, dk))
            val vNode = op(OpKind.RESHAPE, listOf(channels(2 * kw, la.valueWidth)), t3(hv, dv))

            // transformers' l2norm: x * rsqrt(sum(x^2) + 1e-6), over each head.
            fun l2norm(x: DxirNode): DxirNode {
                val rowT = t3(hk, 1)
                val ss = op(
                    OpKind.SUM, listOf(op(OpKind.MUL, listOf(x, x), x.type)), rowT,
                    attrs = mapOf("reduction_dims" to listOf(3)),
                )
                val inv = op(OpKind.RSQRT, listOf(op(OpKind.ADD, listOf(ss, const(1e-6f, rowT)), rowT)), rowT)
                val invB = op(OpKind.BROADCAST, listOf(inv), x.type, attrs = mapOf("broadcast_dimensions" to listOf(0, 1, 2, 3)))
                return op(OpKind.MUL, listOf(x, invB), x.type)
            }
            val qnNode = op(OpKind.MUL, listOf(l2norm(q4), const((1.0 / sqrt(dk.toDouble())).toFloat(), q4.type)), q4.type)
            val knNode = l2norm(k4)
            GdnPrepared(
                qnNode, knNode, vNode, zNode,
                conv.result(1), if (convCommit != null) conv.result(2) else null,
                bNode, aNode,
            )
        }

        val tH = t3(hv)
        val beta = op(OpKind.SIGMOID, listOf(op(OpKind.RESHAPE, listOf(unpack(f32(bLogit))), tH)), tH)
        // g = -exp(A_log) * softplus(a + dt_bias), softplus(x) = relu(x) + log(1 + exp(-|x|)).
        fun headRow(x: DxirNode): DxirNode = op(
            OpKind.BROADCAST, listOf(op(OpKind.RESHAPE, listOf(f32(x)), DxirType(F32, listOf(1, 1, hv)))), tH,
            attrs = mapOf("broadcast_dimensions" to listOf(0, 1, 2)),
        )
        val pre = op(OpKind.ADD, listOf(op(OpKind.RESHAPE, listOf(unpack(f32(aIn))), tH), headRow(w(DecoderLayerPart.DT_BIAS))), tH)
        val softplus = op(
            OpKind.ADD,
            listOf(
                op(OpKind.RELU, listOf(pre), tH),
                op(
                    OpKind.LOG,
                    listOf(
                        op(
                            OpKind.ADD,
                            listOf(const(1f, tH), op(OpKind.EXP, listOf(op(OpKind.NEG, listOf(op(OpKind.ABS, listOf(pre), tH)), tH)), tH)),
                            tH,
                        ),
                    ),
                    tH,
                ),
            ),
            tH,
        )
        val rate = op(OpKind.EXP, listOf(headRow(w(DecoderLayerPart.A_LOG))), tH)
        val g = op(OpKind.NEG, listOf(op(OpKind.MUL, listOf(rate, softplus), tH)), tH)

        val outProjW = w(DecoderLayerPart.OUT_PROJ)
        val outProjScaleB = fp8ScaleOf?.invoke(outProjW)
        val canFuseOutNormFp8 = rawQkvzTriple != null && outProjScaleB != null &&
            outProjW.type.dtype == F8E4M3FN && r >= 128 && r % 16 == 0 &&
            la.valueWidth % 16 == 0 && config.hiddenSize % 16 == 0 && hv <= 64
        val ruleOutT = if (canFuseOutNormFp8) DxirType(BF16, v4.type.dims) else DxirType(F32, v4.type.dims)

        val kernelAttrs: Map<String, Any> = if (cudaKernels) mapOf(io.tlaloc.ir.GatedDeltaRuleAttrs.FUSED_KERNEL to true) else emptyMap()
        val rule = if (commit != null) {
            opMulti(
                OpKind.GATED_DELTA_RULE,
                listOf(qn, kn, v4, g, beta, stateIn, tokenSlots, positions, commit.rows, commit.records),
                listOf(ruleOutT, stateIn.type, commit.records.type),
                kernelAttrs + (io.tlaloc.ir.GatedDeltaRuleAttrs.COMMIT to commit.mode.attr),
            )
        } else {
            opMulti(
                OpKind.GATED_DELTA_RULE,
                listOf(qn, kn, v4, g, beta, stateIn, tokenSlots, positions),
                listOf(ruleOutT, stateIn.type),
                kernelAttrs,
            )
        }
        if (canFuseOutNormFp8) {
            val oFlat = op(OpKind.RESHAPE, listOf(rule.result(0)), DxirType(ruleOutT.dtype, listOf(r, la.valueWidth)))
            val normFp8 = opMulti(
                OpKind.GDN_OUT_NORM_FP8,
                listOf(oFlat, z, w(DecoderLayerPart.LINEAR_NORM)),
                listOf(DxirType(F8E4M3FN, listOf(r, la.valueWidth)), DxirType(F32, listOf(r))),
                mapOf(
                    io.tlaloc.ir.GdnOutNormFp8Attrs.HV to hv,
                    io.tlaloc.ir.GdnOutNormFp8Attrs.DV to dv,
                    io.tlaloc.ir.GdnOutNormFp8Attrs.EPS to config.rmsNormEps,
                    io.tlaloc.ir.GdnOutNormFp8Attrs.SIGMOID_GATE to config.linearGateSigmoid,
                ),
            )
            val gatedFp8 = normFp8.result(0)
            val gatedScaleA = normFp8.result(1)
            if (allowRawOutProj) {
                val rawOut = op(OpKind.MATMUL, listOf(gatedFp8, outProjW), DxirType(BF16, listOf(r, config.hiddenSize)))
                return@with DeltaNetOut(
                    rawOut, convPoolOut, rule.result(1), if (commit != null) rule.result(2) else null,
                    convRecOut, outScaleA = gatedScaleA, outScaleB = outProjScaleB,
                )
            }
            val out = op(
                OpKind.FP8_MATMUL,
                listOf(gatedFp8, outProjW, gatedScaleA, outProjScaleB!!),
                DxirType(F32, listOf(r, config.hiddenSize)),
            )
            return@with DeltaNetOut(
                out, convPoolOut, rule.result(1), if (commit != null) rule.result(2) else null,
                convRecOut,
            )
        }
        // The gated RMSNorm per value head: w * norm(o) * silu(z).
        val o2 = op(
            OpKind.RESHAPE, listOf(pack(op(OpKind.RESHAPE, listOf(f32(rule.result(0))), DxirType(F32, listOf(b * t, hv * dv))))),
            DxirType(F32, listOf(r * hv, dv)),
        )
        val normed = rmsNorm(o2, w(DecoderLayerPart.LINEAR_NORM), listOf(r * hv, dv))
        val zRows = op(OpKind.RESHAPE, listOf(f32(z)), DxirType(F32, listOf(r * hv, dv)))
        val gateAct = if (config.linearGateSigmoid) OpKind.SIGMOID else OpKind.SILU
        val gated = op(OpKind.MUL, listOf(normed, op(gateAct, listOf(zRows), zRows.type)), zRows.type)
        val out = proj(op(OpKind.RESHAPE, listOf(gated), DxirType(F32, listOf(r, la.valueWidth))), outProjW, config.hiddenSize, F32)
        DeltaNetOut(
            out, convPoolOut, rule.result(1), if (commit != null) rule.result(2) else null,
            convRecOut,
        )
    }

    /**
     * NemoChonk's Gated DeltaProduct mixer: separate q/k/v projections, each its own causal
     * conv (silu), then [gatedDeltaProduct]'s [LinearAttentionConfig.numHouseholder] delta-rule
     * sub-steps per token, then the gated RMSNorm (`o_norm`, silu gate from `wo_gate`) and
     * `out_proj`. q is read once per token; k/v/beta carry the sub-step factor. The plain
     * (non-speculative) path; the commit/records path follows with the build integration.
     */
    internal fun gatedDeltaProductMixer(
        bld: DxirBuilder,
        config: HfDecoderConfig,
        l: Int,
        hn: DxirNode,
        b: Int,
        t: Int,
        layerWeight: (Int, DecoderLayerPart) -> DxirNode,
        proj: (DxirNode, DxirNode, Int, io.tlaloc.core.DType) -> DxirNode,
        qConvIn: DxirNode,
        kConvIn: DxirNode,
        vConvIn: DxirNode,
        stateIn: DxirNode,
        tokenSlots: DxirNode,
        positions: DxirNode,
        rmsNorm: (DxirNode, DxirNode?, List<Int>) -> DxirNode,
        cudaKernels: Boolean = false,
        unpack: (DxirNode) -> DxirNode = { it },
        commit: StateCommit? = null,
        convCommit: StateCommit? = null,
    ): GdpMixerOut = with(bld) {
        val la = config.linearAttention!!
        val nhh = la.numHouseholder
        val r = hn.type.dims[0]
        val hk = la.numKeyHeads; val hv = la.numValueHeads
        val dk = la.keyHeadDim; val dv = la.valueHeadDim
        fun w(part: DecoderLayerPart) = layerWeight(l, part)
        fun f32(x: DxirNode): DxirNode =
            if (x.type.dtype == F32) x else op(OpKind.CAST, listOf(x), DxirType(F32, x.type.dims))
        fun rs(x: DxirNode, dims: List<Int>): DxirNode = op(OpKind.RESHAPE, listOf(x), DxirType(F32, dims))
        // l2norm over the last dim: x * rsqrt(sum(x^2) + 1e-6).
        fun l2normLast(x: DxirNode): DxirNode {
            val dims = x.type.dims
            val rowT = DxirType(F32, dims.dropLast(1) + listOf(1))
            val ss = op(
                OpKind.SUM, listOf(op(OpKind.MUL, listOf(x, x), x.type)), rowT,
                attrs = mapOf("reduction_dims" to listOf(dims.size - 1)),
            )
            val inv = op(OpKind.RSQRT, listOf(op(OpKind.ADD, listOf(ss, const(1e-6f, rowT)), rowT)), rowT)
            val invB = op(OpKind.BROADCAST, listOf(inv), x.type, attrs = mapOf("broadcast_dimensions" to dims.indices.toList()))
            return op(OpKind.MUL, listOf(x, invB), x.type)
        }
        fun convProj(part: DecoderLayerPart, convPart: DecoderLayerPart, width: Int, convIn: DxirNode): Triple<DxirNode, DxirNode, DxirNode?> {
            val p = proj(hn, w(part), width, F32)
            val x3 = rs(unpack(p), listOf(b, t, width))
            val c = causalConv(bld, x3, f32(w(convPart)), convIn, tokenSlots, positions, convCommit, cudaKernels, silu = true)
            return Triple(c.result(0), c.result(1), if (convCommit != null) c.result(2) else null)
        }

        // q [b,t,hk,dk]: l2norm + 1/sqrt(dk) scale.
        val (qConvolved, qPool, qConvRec) = convProj(DecoderLayerPart.GDP_Q_PROJ, DecoderLayerPart.GDP_Q_CONV1D, hk * dk, qConvIn)
        val q4 = rs(qConvolved, listOf(b, t, hk, dk))
        val qn = op(OpKind.MUL, listOf(l2normLast(q4), const((1.0 / sqrt(dk.toDouble())).toFloat(), q4.type)), q4.type)
        // k [b,t,nhh,hk,dk]: l2norm per head.
        val (kConvolved, kPool, kConvRec) = convProj(DecoderLayerPart.GDP_K_PROJ, DecoderLayerPart.GDP_K_CONV1D, hk * nhh * dk, kConvIn)
        val kn = l2normLast(rs(kConvolved, listOf(b, t, nhh, hk, dk)))
        // v [b,t,nhh,hv,dv].
        val (vConvolved, vPool, vConvRec) = convProj(DecoderLayerPart.GDP_V_PROJ, DecoderLayerPart.GDP_V_CONV1D, hv * nhh * dv, vConvIn)
        val v5 = rs(vConvolved, listOf(b, t, nhh, hv, dv))
        // beta [b,t,nhh,hv] = sigmoid(w_beta x).
        val bProj = proj(hn, w(DecoderLayerPart.GDP_W_BETA), hv * nhh, F32)
        val beta = op(OpKind.SIGMOID, listOf(rs(unpack(f32(bProj)), listOf(b, t, nhh, hv))), DxirType(F32, listOf(b, t, nhh, hv)))
        // g [b,t,hv] = -exp(A_log) * softplus(w_decay x + dt_bias).
        val tH = DxirType(F32, listOf(b, t, hv))
        fun headRow(x: DxirNode): DxirNode = op(
            OpKind.BROADCAST, listOf(rs(f32(x), listOf(1, 1, hv))), tH,
            attrs = mapOf("broadcast_dimensions" to listOf(0, 1, 2)),
        )
        val aProj = proj(hn, w(DecoderLayerPart.GDP_W_DECAY), hv, F32)
        val pre = op(OpKind.ADD, listOf(rs(unpack(f32(aProj)), listOf(b, t, hv)), headRow(w(DecoderLayerPart.GDP_DT_BIAS))), tH)
        val softplus = op(
            OpKind.ADD,
            listOf(
                op(OpKind.RELU, listOf(pre), tH),
                op(OpKind.LOG, listOf(op(OpKind.ADD, listOf(const(1f, tH), op(OpKind.EXP, listOf(op(OpKind.NEG, listOf(op(OpKind.ABS, listOf(pre), tH)), tH)), tH)), tH)), tH),
            ),
            tH,
        )
        val rate = op(OpKind.EXP, listOf(headRow(w(DecoderLayerPart.GDP_A_LOG))), tH)
        val g = op(OpKind.NEG, listOf(op(OpKind.MUL, listOf(rate, softplus), tH)), tH)

        // The DeltaProduct recurrence: nhh sub-steps per token over the existing delta rule.
        // With a commit, the records span the sub-steps (nhh rows per verified token).
        val (ruleOut, newState, stateRec) = if (commit != null) {
            gatedDeltaProductCommitted(qn, kn, v5, g, beta, stateIn, tokenSlots, positions, nhh, commit.rows, commit.records, commit.mode)
        } else {
            val (o, s) = gatedDeltaProduct(qn, kn, v5, g, beta, stateIn, tokenSlots, positions, nhh)
            Triple(o, s, null)
        }

        // Gated RMSNorm per value head, GATE BEFORE NORM (the fork's RMSNormGated with
        // norm_before_gate=False): rmsnorm(out * silu(wo_gate x)), the gain [Hv*Dv] one
        // value per head-channel, the reduction per head over Dv. Then out_proj.
        val o2 = rs(ruleOut, listOf(r * hv, dv))
        val gateProj = proj(hn, w(DecoderLayerPart.GDP_WO_GATE), hv * dv, F32)
        val gateRows = rs(f32(gateProj), listOf(r * hv, dv))
        val gated = op(OpKind.MUL, listOf(o2, op(OpKind.SILU, listOf(gateRows), gateRows.type)), gateRows.type)
        val tHead = DxirType(F32, listOf(r * hv, dv))
        val tRow1 = DxirType(F32, listOf(r * hv, 1))
        val sq = op(OpKind.MUL, listOf(gated, gated), tHead)
        val mean = op(OpKind.MEAN, listOf(sq), tRow1, attrs = mapOf("reduction_dims" to listOf(1)))
        val rsq = op(
            OpKind.RSQRT,
            listOf(op(OpKind.ADD, listOf(mean, const(config.rmsNormEps.toFloat(), tRow1)), tRow1)),
            tRow1,
        )
        val scaled = op(OpKind.MUL, listOf(gated, rsq), tHead)
        val gain3 = rs(f32(w(DecoderLayerPart.GDP_O_NORM)), listOf(1, hv, dv))
        val gainB = op(
            OpKind.BROADCAST, listOf(gain3), DxirType(F32, listOf(r, hv, dv)),
            attrs = mapOf("broadcast_dimensions" to listOf(0, 1, 2)),
        )
        val normed = op(OpKind.MUL, listOf(scaled, rs(gainB, listOf(r * hv, dv))), tHead)
        val out = proj(rs(normed, listOf(r, hv * dv)), w(DecoderLayerPart.GDP_OUT_PROJ), config.hiddenSize, F32)
        GdpMixerOut(out, qPool, kPool, vPool, newState, qConvRec, kConvRec, vConvRec, stateRec)
    }

    /**
     * The logits of a tied head: `h @ E^T` for the final hidden state `h`
     * (`[rows, hidden]`, f32) and the embedding table `E` (`[vocab, hidden]`),
     * as one [OpKind.MATMUL] that contracts the hidden axis of both
     * (`lhs_contracting_dims = [1]`, `rhs_contracting_dims = [1]`, a
     * `stablehlo.dot_general` with no transpose and no second copy of the
     * table). With BF16 weights `h` is rounded to bf16 first and the product
     * is taken into f32, as every other projection is.
     */
    private fun tiedHead(b: DxirBuilder, h: DxirNode, table: DxirNode): DxirNode = with(b) {
        val rows = h.type.dims[0]
        val vocab = table.type.dims[0]
        val lhs = if (table.type.dtype == F32) h else op(OpKind.CAST, listOf(h), DxirType(table.type.dtype, h.type.dims))
        op(
            OpKind.MATMUL, listOf(lhs, table), DxirType(F32, listOf(rows, vocab)),
            attrs = mapOf("lhs_contracting_dims" to listOf(1), "rhs_contracting_dims" to listOf(1)),
        )
    }
}

/** A speculative entry's state commit ([io.tlaloc.ir.GatedDeltaRuleAttrs.Commit]): the `stateCommit` rows and a state's records pool. */
internal class StateCommit(val rows: DxirNode, val records: DxirNode, val mode: io.tlaloc.ir.GatedDeltaRuleAttrs.Commit)

/** A Gated DeltaNet layer's output and updated pools (its records with a [StateCommit]). */
private class DeltaNetOut(
    val out: DxirNode,
    val conv: DxirNode,
    val state: DxirNode,
    val records: DxirNode?,
    val convRecords: DxirNode?,
    val outScaleA: DxirNode? = null,
    val outScaleB: DxirNode? = null,
)

/**
 * A NemoChonk GDP mixer's output and updated pools: three conv pools (q/k/v) + the
 * recurrent state; with a commit, the conv records (per token) and the recurrent
 * records (per sub-step, [gatedDeltaProductCommitted]).
 */
internal class GdpMixerOut(
    val out: DxirNode,
    val qConv: DxirNode,
    val kConv: DxirNode,
    val vConv: DxirNode,
    val state: DxirNode,
    val qConvRecords: DxirNode? = null,
    val kConvRecords: DxirNode? = null,
    val vConvRecords: DxirNode? = null,
    val stateRecords: DxirNode? = null,
)

private data class PendingInject(
    val subOut: DxirNode,
    val wts: DxirNode,
    val scaleA: DxirNode? = null,
    val scaleB: DxirNode? = null,
)

private data class GdnPrepared(
    val qn: DxirNode,
    val kn: DxirNode,
    val v: DxirNode,
    val z: DxirNode,
    val convPool: DxirNode,
    val convRecords: DxirNode?,
    val bLogit: DxirNode,
    val aIn: DxirNode,
)

/** [OpKind.CAUSAL_CONV1D] of [x] by [w] on the pool [stateIn]: in place, or committed through [commit] (then with its records as result 2). */
private fun causalConv(
    bld: DxirBuilder,
    x: DxirNode,
    w: DxirNode,
    stateIn: DxirNode,
    tokenSlots: DxirNode,
    positions: DxirNode,
    commit: StateCommit?,
    cudaKernels: Boolean = false,
    silu: Boolean = false,
) = if (commit == null) {
    val attrs: Map<String, Any> = buildMap {
        if (cudaKernels) put(io.tlaloc.ir.GatedDeltaRuleAttrs.FUSED_KERNEL, true)
        if (silu) put(io.tlaloc.ir.CausalConv1dAttrs.SILU, true)
    }
    bld.opMulti(OpKind.CAUSAL_CONV1D, listOf(x, w, stateIn, tokenSlots, positions), listOf(x.type, stateIn.type), attrs)
} else {
    val attrs: Map<String, Any> = buildMap {
        if (cudaKernels) put(io.tlaloc.ir.GatedDeltaRuleAttrs.FUSED_KERNEL, true)
        if (silu) put(io.tlaloc.ir.CausalConv1dAttrs.SILU, true)
        put(io.tlaloc.ir.CausalConv1dAttrs.COMMIT, commit.mode.attr)
    }
    bld.opMulti(
        OpKind.CAUSAL_CONV1D, listOf(x, w, stateIn, tokenSlots, positions, commit.rows, commit.records),
        listOf(x.type, stateIn.type, commit.records.type), attrs,
    )
}
