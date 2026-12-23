package io.tlaloc.ir.inference

import io.tlaloc.core.F32
import io.tlaloc.ir.passes.DxirInterpreter
import org.junit.jupiter.api.Assumptions.assumeTrue
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test

/**
 * Diagnostic: the reduced 6-layer real-weight model's prefill last-token logits via
 * the trusted host interpreter, to compare against serving (which generates
 * gibberish). Prints the argmax + top-6 so a binding/graph bug can be localized.
 */
class HfNemoChonkReducedLogitsTest {

    private fun checkpointDir(): Path? {
        val override = System.getProperty("nemochonk.checkpoint")
        val candidates = listOfNotNull(
            override?.let { Path.of(it) },
            Path.of(System.getProperty("user.home"), ".cache", "tlaloc-checkpoints", "nemochonk"),
        )
        return candidates.firstOrNull { Files.isRegularFile(it.resolve("params.json")) }
    }

    @Test
    fun reducedPrefillLogits() {
        val dir = checkpointDir()
        assumeTrue(dir != null, "no NemoChonk checkpoint")
        dir!!
        val ckpt = HfCheckpoint.open(dir)
        val config = ckpt.config.copy(numLayers = 6, weightDType = F32)
        val bs = 16
        val context = 64
        val width = context / bs
        val model = config.toDecodeModelShape(numBlocks = 16, blockSize = bs, stateSlots = 4)
        val spec = HfDecoderGraph.spec(config, model, DecodeBucket(1, context), DecodeGraphKind.PREFILL)
        val fn = HfDecoderGraph.build(spec, config)
        val weights = HfStagedWeights.stage(ckpt, config)

        // prompt 0: {"reasoning_effort": "low"}The capital of France is
        val prompt = intArrayOf(1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 2599, 9056, 1398, 10188, 1460, 4)
        val n = prompt.size
        val table = intArrayOf(1, 2, 3, 4)
        fun rowsI(f: (Int) -> Int, pad: Int) = FloatArray(context) { j ->
            val off = j - (context - n)
            if (off < 0) pad.toFloat() else f(off).toFloat()
        }
        val tokenIds = rowsI({ prompt[it] }, 0)
        val positions = rowsI({ it }, 0)
        val blockTables = FloatArray(width) { table[it].toFloat() }
        val seqLens = floatArrayOf(n.toFloat())
        val slotMapping = rowsI({ table[it / bs] * bs + it % bs }, -1)
        val stateSlots = floatArrayOf(1f)
        val pools = spec.inputs.drop(spec.kvPoolInputBase).take(spec.numPools).map { p ->
            FloatArray(p.type.dims.fold(1) { a, b -> a * b })
        }
        val ins = listOf(tokenIds, positions, blockTables, seqLens, slotMapping, stateSlots) + pools + weights
        val out = DxirInterpreter.evalFunction(fn, ins)
        // The prefill entry returns the last token's logits per batch row: [batch, vocab].
        val last = out[0]
        val v = config.vocabSize
        val top = (0 until v).sortedByDescending { last[it] }.take(6)
        println("HOST reduced prefill last-token top6: " + top.map { "$it=${"%.3f".format(last[it])}" })
        println("HOST argmax: ${top[0]} logit ${"%.3f".format(last[top[0]])}")
    }
}
