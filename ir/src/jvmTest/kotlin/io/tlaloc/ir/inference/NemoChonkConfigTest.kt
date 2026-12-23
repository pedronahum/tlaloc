package io.tlaloc.ir.inference

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * [NemoChonkConfig] parses the real `mistralai/NemoChonk-Nano-95B-A7B-Preview`
 * `params.json` (saved as a resource) into the architecture parameters, and decodes the
 * `hybrid_layer_pattern` into the 44 physical layers verified against the tensor index.
 */
class NemoChonkConfigTest {
    private fun load(): NemoChonkConfig = NemoChonkConfig.parse(
        NemoChonkConfigTest::class.java.getResource("/io/tlaloc/ir/inference/nemochonk_params.json")!!.readText(),
    )

    @Test
    fun parsesTheTrunkAndTheNovelBlocks() {
        val c = load()
        assertEquals(3072, c.dim)
        assertEquals(72, c.nLayers)
        assertEquals(262144, c.vocabSize)
        assertEquals(1048576, c.maxPositionEmbeddings)
        assertEquals("squared_relu", c.ffnType)
        assertEquals(16.0, c.squaredReluTanhClampScale)
        // GDP: the Householder-augmented delta rule (3 sub-steps per token), 128/64 heads.
        assertEquals(3, c.gdp.numHouseholder)
        assertEquals(24, c.gdp.nQkHeads)
        assertEquals(128, c.gdp.qkHeadDim)
        assertEquals(64, c.gdp.vHeadDim)
        assertEquals(4, c.gdp.convKernelSize)
        assertEquals("mamba2", c.gdp.outputGate)
        assertEquals("softplus", c.gdp.decayActivation)
        // DSA: top-2048 indexer, no RoPE, fp8 indexer/kv.
        assertEquals(2048, c.dsa.topk)
        assertEquals(0, c.dsa.ropeHeadDim)
        assertTrue(c.dsa.matchNope)
        assertTrue(c.dsa.fp8Indexer && c.dsa.fp8KvCache)
        // Latent MoE: 512 experts top-10 in a 768 bottleneck, MXFP4 experts.
        assertEquals(512, c.moe.numExperts)
        assertEquals(10, c.moe.numExpertsPerTok)
        assertEquals(768, c.moe.expertLatentDim)
        assertEquals(4096, c.moe.expertHiddenDim)
        assertEquals("mxfp4", c.moe.expertsFakeQuant)
        assertEquals("NORMALIZED_SIGMOID", c.moe.renormStrategy)
        assertTrue(c.moe.useLoadBalancingBias)
        // Wide residual: 3 streams with retention.
        assertEquals(3, c.wideResidual.numResiduals)
        assertEquals(0.999, c.wideResidual.retentionInit)
        // MTP: depth 3, MoE.
        assertEquals(3, c.mtp.depth)
        assertTrue(c.mtp.isMoe)
        // Quant: MXFP8 trunk, ue8m0 per-32.
        assertEquals("fp8_e4m3", c.quant.qformatWeight)
        assertTrue(c.quant.useUe8m0ForQscales)
        assertEquals(32, c.quant.blockSizeIn)
    }

    @Test
    fun decodesTheHybridLayerPatternInto44PhysicalLayers() {
        val layers = load().layers()
        assertEquals(44, layers.size)
        assertEquals(12, layers.count { it == NemoChonkConfig.LayerKind.GDP_ONLY })
        assertEquals(20, layers.count { it == NemoChonkConfig.LayerKind.GDP_MOE })
        assertEquals(8, layers.count { it == NemoChonkConfig.LayerKind.DSA_MOE })
        assertEquals(4, layers.count { it == NemoChonkConfig.LayerKind.DENSE })
        // The first layers, per the tensor index: GDP, dense, GDP, dense, GDP, DSA+MoE, ...
        assertEquals(
            listOf(
                NemoChonkConfig.LayerKind.GDP_ONLY, NemoChonkConfig.LayerKind.DENSE,
                NemoChonkConfig.LayerKind.GDP_ONLY, NemoChonkConfig.LayerKind.DENSE,
                NemoChonkConfig.LayerKind.GDP_ONLY, NemoChonkConfig.LayerKind.DSA_MOE,
            ),
            layers.take(6),
        )
    }

    @Test
    fun theCheckpointLayerIndicesAreThePatternPositions() {
        val c = load()
        val indices = c.checkpointLayerIndices()
        assertEquals(44, indices.size)
        // The checkpoint's layers.N sit at the M/*/- character positions (the E sublayer
        // shares its mixer's index): verified against the real tensor index 2026-12-23.
        val positions = c.hybridLayerPattern.withIndex().filter { it.value in "M*-" }.map { it.index }
        assertContentEquals(positions, indices)
        assertEquals(listOf(0, 1, 2, 3, 4, 5, 7, 9, 11, 12), indices.take(10))
        // DSA layers land on the '*' positions, as in the checkpoint (5, 12, 21, ...).
        val dsaIndices = c.layers().withIndex().filter { it.value == NemoChonkConfig.LayerKind.DSA_MOE }.map { indices[it.index] }
        assertEquals(listOf(5, 12, 21, 30, 39, 48, 57, 64), dsaIndices)
    }

    @Test
    fun convertsToHfDecoderConfig() {
        val cfg = load().toHfDecoderConfig()
        assertEquals(HfModelFamily.NemoChonk, cfg.family)
        assertEquals("NemoChonkForCausalLM", cfg.architecture)
        assertEquals(3072, cfg.hiddenSize)
        assertEquals(44, cfg.numLayers)
        assertEquals(262144, cfg.vocabSize)
        assertEquals("squared_relu", cfg.hiddenAct)
        // GDP mixer with the Householder expansion.
        assertEquals(3, cfg.linearAttention!!.numHouseholder)
        assertEquals(128, cfg.linearAttention!!.keyHeadDim)
        assertEquals(64, cfg.linearAttention!!.valueHeadDim)
        // Latent squared-ReLU MoE with logit-bias routing.
        assertEquals(768, cfg.moe!!.expertLatentDim)
        assertEquals(MoeActivation.SQUARED_RELU_CLAMPED, cfg.moe!!.activation)
        assertEquals(MoeRouting.LOGIT_BIAS, cfg.moe!!.routing)
        assertEquals(3.16, cfg.moe!!.routedScale)
        assertTrue(cfg.moe!!.shortcutMoe)
        // DSA: top-2048, no RoPE.
        assertEquals(2048, cfg.dsa!!.topk)
        assertEquals(0, cfg.dsa!!.ropeDim)
        // Wide residual with retention.
        assertEquals(3, cfg.gatedResidual!!.streams)
        assertTrue(cfg.gatedResidual!!.hasRetention)
        assertEquals(0.999, cfg.gatedResidual!!.retentionInit)
        // Heterogeneous layer specs.
        val specs = cfg.layers!!
        assertEquals(44, specs.size)
        assertEquals(12, specs.count { it.mixer == TokenMixer.GATED_DELTA_NET && it.mlp == MlpKind.NONE })
        assertEquals(20, specs.count { it.mixer == TokenMixer.GATED_DELTA_NET && it.mlp == MlpKind.MOE })
        assertEquals(8, specs.count { it.mixer == TokenMixer.DSA && it.mlp == MlpKind.MOE })
        assertEquals(4, specs.count { it.mixer == TokenMixer.NONE && it.mlp == MlpKind.DENSE })
        assertTrue(specs.all { it.gatedResidual })
        assertTrue(specs.all { it.wideResidual })
    }

    @Test
    fun generatesHeterogeneousWeightRolesAndDims() {
        val cfg = load().toHfDecoderConfig()
        // Layer 0 is GDP-only: GDP mixer parts + wide-residual attn, no MLP parts.
        val p0 = cfg.layer(0).parts
        assertTrue(DecoderLayerPart.GDP_Q_PROJ in p0 && DecoderLayerPart.GDP_OUT_PROJ in p0)
        assertTrue(DecoderLayerPart.WIDE_RES_ATTN_READ in p0 && DecoderLayerPart.WIDE_RES_ATTN_RETENTION in p0)
        assertTrue(DecoderLayerPart.ROUTER !in p0 && DecoderLayerPart.UP_PROJ !in p0)
        // Layer 5 is DSA+MoE: DSA indexer + MoE + wide-residual ffn.
        val p5 = cfg.layer(5).parts
        assertTrue(DecoderLayerPart.DSA_WQ_B in p5 && DecoderLayerPart.DSA_WEIGHTS_PROJ in p5)
        assertTrue(DecoderLayerPart.ROUTER in p5 && DecoderLayerPart.ROUTED_EXPERT_DOWN_PROJ in p5)
        assertTrue(DecoderLayerPart.WIDE_RES_FFN_WRITE in p5)
        // A dense layer is mlp-only: up/down, no mixer parts.
        val pDense = cfg.layers!!.withIndex().first { it.value.mixer == TokenMixer.NONE }.value.parts
        assertTrue(DecoderLayerPart.UP_PROJ in pDense && DecoderLayerPart.DOWN_PROJ in pDense)
        assertTrue(DecoderLayerPart.GDP_Q_PROJ !in pDense && DecoderLayerPart.DSA_WQ_B !in pDense)
        // The roles list carries the parts plus the trunk tensors.
        val roles = HfDecoderNames.roles(cfg)
        assertTrue(DecoderWeightRole.EmbedTokens in roles && DecoderWeightRole.LmHead in roles)
        assertTrue(DecoderWeightRole.Layer(0, DecoderLayerPart.GDP_Q_PROJ) in roles)
        assertTrue(DecoderWeightRole.Layer(5, DecoderLayerPart.DSA_WQ_B) in roles)
        // Dims: GDP q read once per token [keyHeads*keyHeadDim, hidden]; k/beta carry the
        // numHouseholder=3 sub-step factor; wide-residual read [streams].
        assertContentEquals(intArrayOf(24 * 128, 3072), HfDecoderNames.expectedDims(DecoderWeightRole.Layer(0, DecoderLayerPart.GDP_Q_PROJ), cfg))
        assertContentEquals(intArrayOf(24 * 3 * 128, 3072), HfDecoderNames.expectedDims(DecoderWeightRole.Layer(0, DecoderLayerPart.GDP_K_PROJ), cfg))
        assertContentEquals(intArrayOf(24 * 3 * 64, 3072), HfDecoderNames.expectedDims(DecoderWeightRole.Layer(0, DecoderLayerPart.GDP_V_PROJ), cfg))
        assertContentEquals(intArrayOf(24 * 3, 3072), HfDecoderNames.expectedDims(DecoderWeightRole.Layer(0, DecoderLayerPart.GDP_W_BETA), cfg))
        assertContentEquals(intArrayOf(24, 3072), HfDecoderNames.expectedDims(DecoderWeightRole.Layer(0, DecoderLayerPart.GDP_W_DECAY), cfg))
        assertContentEquals(intArrayOf(24), HfDecoderNames.expectedDims(DecoderWeightRole.Layer(0, DecoderLayerPart.GDP_A_LOG), cfg))
        // Conv kernels [C, K] and the gated-norm gain [Hv*Dv], as the checkpoint stores
        // them (verified against the real shards 2026-12-23).
        assertContentEquals(intArrayOf(24 * 128, 4), HfDecoderNames.expectedDims(DecoderWeightRole.Layer(0, DecoderLayerPart.GDP_Q_CONV1D), cfg))
        assertContentEquals(intArrayOf(24 * 3 * 128, 4), HfDecoderNames.expectedDims(DecoderWeightRole.Layer(0, DecoderLayerPart.GDP_K_CONV1D), cfg))
        assertContentEquals(intArrayOf(24 * 3 * 64, 4), HfDecoderNames.expectedDims(DecoderWeightRole.Layer(0, DecoderLayerPart.GDP_V_CONV1D), cfg))
        assertContentEquals(intArrayOf(24 * 64), HfDecoderNames.expectedDims(DecoderWeightRole.Layer(0, DecoderLayerPart.GDP_O_NORM), cfg))
        assertContentEquals(intArrayOf(3), HfDecoderNames.expectedDims(DecoderWeightRole.Layer(0, DecoderLayerPart.WIDE_RES_ATTN_READ), cfg))
        assertContentEquals(intArrayOf(768, 3072), HfDecoderNames.expectedDims(DecoderWeightRole.Layer(5, DecoderLayerPart.ROUTED_EXPERT_DOWN_PROJ), cfg))
    }
}