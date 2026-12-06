package io.tlaloc.ir.inference

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Qwen4-35B-A3B's released `config.json` (the FP8 repo's, verbatim in
 * `qwen4_35b_a3b_config.json`, block-FP8 `quantization_config` included) read
 * as the qwen4_exp family: the same architecture as Qwen3.8-Flash-Next at
 * other sizes. No checkpoint needed.
 */
class HfQwen4MoeConfigTest {

    private fun config(): HfDecoderConfig =
        HfDecoderConfig.parse(javaClass.getResource("qwen4_35b_a3b_config.json")!!.readText())

    @Test
    fun qwen4ReadsAsQwen4Exp() {
        val c = config()
        assertEquals(HfModelFamily.Qwen4Exp, c.family)
        assertEquals("Qwen4MoeForConditionalGeneration", c.architecture)
        assertEquals("qwen4_moe", c.modelType)
        assertEquals(40, c.numLayers)
        assertEquals(2048, c.hiddenSize)
        assertEquals(248320, c.vocabSize)
        assertEquals(16, c.numHeads)
        assertEquals(2, c.numKvHeads)
        assertEquals(256, c.headDim)
        assertEquals(1048576, c.maxPositionEmbeddings)
        assertEquals(GatedResidualConfig(streams = 4, lowRank = 256), c.gatedResidual)
        assertEquals(IndexerConfig(heads = 4, headDim = 128, budget = 2048, chunk = 4), c.indexer)
        assertEquals(MoeConfig(numExperts = 256, topK = 8, expertIntermediate = 512, sharedIntermediate = 512), c.moe)
        assertEquals(listOf(1), c.ple!!.layers)
        assertEquals(30, c.linearLayers.size)
        assertEquals(10, (0 until 40).count { c.layer(it).indexer })
        assertTrue(c.linearGateSigmoid && c.rotaryDim == 64)
        assertTrue(c.layerNormGainPlusOne && c.qkNormGainPlusOne && c.finalNormGainPlusOne)
        assertEquals(1, c.mtpLayers)
        assertTrue(c.mtpLayerSpec.gatedResidual && c.mtpLayerSpec.indexer)
        assertEquals(false, c.tieWordEmbeddings)
        assertEquals(mapOf(248056 to "image_token_id", 248057 to "video_token_id"), c.refusedTokenIds)
    }

    @Test
    fun theOmittedKeysTakeTransformersDefaults() {
        val c = config()
        val p = c.ple!!
        // The config states no seed; transformers' Qwen4MoeTextConfig defaults it
        // to 1234, and the seed drives the n-gram hash.
        assertEquals(1234L, p.seed)
        assertEquals(10_000_000L, p.vocabBase)
        assertEquals(512, p.vocabDivisor)
        assertEquals(3, p.ngramSize)
        assertEquals(8, p.headsPerNgram)
        assertEquals(16, p.heads)
        assertEquals(128, p.headDim)
        assertEquals(2048, p.embedDim)
        assertEquals(4, p.convKernel)
        assertEquals(248044, p.eosTokenId)
        assertEquals(248320, p.unigramVocab)
        assertEquals(0, p.tableRows(0) % 512)
        assertTrue(p.tableRows(0) in 160_000_000..160_010_000, "table rows ${p.tableRows(0)}")
        // norm_topk_prob is absent too; the family only refuses an explicit false.
        assertEquals(MoeRouting.SOFTMAX, c.moe!!.routing)
    }
}
