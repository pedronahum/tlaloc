package io.tlaloc.ir.inference

import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test

/**
 * The Qwen4 target with the Qwen4 DFlash2 drafter builds a decode and a prefill
 * graph whose returns match the contract: a GDN target chains six next-step
 * inputs, the draft's five sliding layers keep their own pools, and the verify
 * width is the drafter's block (anchor + 7). The contract check is the export's
 * own, run here without a checkpoint.
 */
class HfQwen4DFlash2GraphTest {

    private fun resource(name: String): String =
        Files.readString(Path.of(javaClass.getResource(name)!!.toURI()))

    @Test
    fun theDraftedGraphsBuild() {
        val target = HfDecoderConfig.parse(resource("qwen4_35b_a3b_config.json"))
        val draft = DFlash2Config.parse(resource("qwen4_dflash2_config.json"), target)
        val config = target.copy(dflash = draft, mtpDraftTokens = 7)
        val model = config.toDecodeModelShape(numBlocks = 16, blockSize = 16, stateSlots = 9)
        for (kind in listOf(DecodeGraphKind.DECODE, DecodeGraphKind.PREFILL)) {
            val spec = HfDecoderGraph.spec(config, model, DecodeBucket(1, 256), kind, prefillChunk = 128.takeIf { kind == DecodeGraphKind.PREFILL })
            HfDecoderGraph.build(spec, config)
        }
    }
}
