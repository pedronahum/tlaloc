package io.tlaloc.ir.inference

import io.tlaloc.core.io.JsonException
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * The Qwen4 drafter's config (RadixArk/Qwen4-35B-A3B-Dflash2, verbatim in
 * `qwen4_dflash2_config.json`) against the released Qwen4 target config.
 *
 * The real config is `is_causal: true` with five sliding_attention layers
 * (window 2048): a causal draft block — each query row attends up to its own
 * position, where Ripple's non-causal block attends to the block's end. Both
 * spellings read; the draft's own intermediate (6144) and head_dim (128 =
 * hidden/heads, not the target's 256), the optional num_target_layers, and the
 * Qwen4 extras inert at SGLang's defaults, value-checked.
 */
class HfQwen4DFlash2ConfigTest {

    private fun resource(name: String): String =
        Files.readString(Path.of(javaClass.getResource(name)!!.toURI()))

    private val target = HfDecoderConfig.parse(resource("qwen4_35b_a3b_config.json"))
    private val draftJson = resource("qwen4_dflash2_config.json")
    private val nonCausal = draftJson.replace("\"is_causal\": true", "\"is_causal\": false")

    @Test
    fun theCausalDraftReads() {
        assertTrue("\"is_causal\": true" in draftJson)
        val d = DFlash2Config.parse(draftJson, target)
        assertTrue(d.causal)
        assertTrue(!d.useGemmaNorm)
        assertTrue(DFlash2Config.parse(draftJson.replace("\"use_gemma_norm\": false", "\"use_gemma_norm\": true"), target).useGemmaNorm)
        assertEquals(5, d.layers.size)
        for (l in d.layers) assertEquals(2048, l.slidingWindow)
    }

    @Test
    fun theQwen4SpellingReads() {
        val d = DFlash2Config.parse(nonCausal, target)
        assertTrue(!d.causal)
        assertEquals(listOf(19, 23, 27, 31, 35), d.targetLayers)
        assertEquals(2, d.convTaps)
        assertEquals(16, d.convGroupSize)
        assertEquals(248077, d.maskTokenId)
        assertEquals(256, d.selectorRank)
        assertEquals(16, d.selectorTopK)
        assertEquals(5, d.layers.size)
        for (l in d.layers) {
            assertEquals(AttentionKind.SLIDING, l.attention)
            assertEquals(2048, l.slidingWindow)
            assertTrue(l.rope && l.qkNorm && l.draftConv)
        }
    }

    private fun withDraftSetting(key: String, value: String): String {
        val needle = "\"attention_mode\": \"gqa\""
        assertTrue(needle in nonCausal)
        return nonCausal.replace(needle, "$needle, \"$key\": $value")
    }

    @Test
    fun nonDefaultInertKeysAreRefusedByName() {
        for ((k, v) in listOf(
            "attention_mode" to "\"mla\"",
            "output_multiplier" to "2.0",
            "attention_sink_bias" to "true",
            "attention_value_scale" to "1.5",
            "final_logit_softcapping" to "30.0",
            "projector_type" to "\"domino\"",
            "num_target_layers" to "41",
            "unread_key" to "1",
        )) {
            val e = assertFailsWith<JsonException> { DFlash2Config.parse(withDraftSetting(k, v), target) }
            assertTrue(k in e.message!!, "the refusal names $k: ${e.message}")
        }
    }
}
