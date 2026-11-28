package io.tlaloc.runtime.pjrt

import io.tlaloc.core.DTensor
import io.tlaloc.core.F32
import io.tlaloc.core.HostI32Storage
import io.tlaloc.core.I32
import io.tlaloc.core.RandomKey
import io.tlaloc.core.Shape
import io.tlaloc.core.hostF32
import io.tlaloc.nn.AdamW
import io.tlaloc.nn.CausalLM
import io.tlaloc.nn.CausalLmConfig
import io.tlaloc.nn.Lora
import io.tlaloc.nn.LoraConfig
import io.tlaloc.nn.capture
import io.tlaloc.nn.crossEntropy
import io.tlaloc.nn.oneHot
import io.tlaloc.nn.withDeviceAdamW
import org.junit.jupiter.api.Assumptions.assumeTrue
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * [DeviceTrainer] over LoRA adapters (frozen base weights uploaded once): the losses of the
 * program run with its state threaded through the host, a dropped update that leaves the
 * parameters as they were, and the refusal to drop an update whose parameters were donated.
 */
class DeviceTrainerTest {
    private val config = CausalLmConfig(vocabSize = 64, dModel = 128, numLayers = 2, numHeads = 4, numKvHeads = 2, ffHidden = 256, initStd = 0.05f)

    private fun batch(k: Int): Pair<DTensor<*, I32>, DTensor<*, F32>> {
        val (rows, seq) = 4 to 16
        val ids = IntArray(rows * seq)
        val next = IntArray(rows * seq)
        for (r in 0 until rows) {
            var t = (r * 5 + k) % config.vocabSize
            for (s in 0 until seq) {
                ids[r * seq + s] = t
                t = (3 * t + 1 + r) % config.vocabSize
                next[r * seq + s] = t
            }
        }
        return DTensor<Shape, I32>(HostI32Storage(ids), intArrayOf(rows, seq), I32) to oneHot(next, config.vocabSize, intArrayOf(rows, seq))
    }

    @Test
    fun trainsLoraAdaptersOnTheDeviceAsTheProgramDoesAndDropsAnUpdateOnRequest() {
        assumeTrue(TestBackend.pluginResolved, TestBackend.noPlugin)
        assumeTrue(TestBackend.deviceAvailable, TestBackend.noDevice)
        val start = Lora.apply(CausalLM.llama(config, RandomKey.fromSeed(5)), LoraConfig(8, 16f, LoraConfig.ALL_LINEAR), RandomKey.fromSeed(1))
        val data = (0 until 4).map { batch(it) }
        val step = capture(start, listOf(data[0].first), listOf(data[0].second), Lora.frozen) { logits, t -> crossEntropy(logits, t[0]) }
        val device = step.withDeviceAdamW(AdamW(learningRate = 1e-2f, weightDecay = 0f))
        TestBackend.session().use { s ->
            // The reference: the same program, its parameters and state threaded through the host.
            var params = step.parameterTensors(start).map { it.hostF32() }
            val nP = step.parameterKeys.size
            var trained = params.take(nP)
            val frozenHost = params.drop(nP)
            var state = device.initialState()
            val want = (0 until 8).map { i ->
                val (ids, tgt) = data[i % 4]
                val idv = (ids.storage as HostI32Storage).data
                val outs = s.runOn(device.function, listOf(FloatArray(idv.size) { idv[it].toFloat() }, tgt.hostF32()) + trained + frozenHost + state + device.scalars(i + 1).map { floatArrayOf(it) })
                trained = outs.subList(1, 1 + nP)
                state = outs.subList(1 + nP, outs.size)
                outs[0][0]
            }

            for (donate in listOf(true, false)) {
                DeviceTrainer.of(s, device, start, donateParameters = donate).use { tr ->
                    try {
                        val got = (0 until 8).map { i ->
                            val (ids, tgt) = data[i % 4]
                            val idB = s.bufferFromHostI32((ids.storage as HostI32Storage).data, ids.dims.toList())
                            val tB = s.bufferFromHostF32(tgt.hostF32(), tgt.dims.toList())
                            try { tr.step(listOf(idB, tB)) } finally { idB.close(); tB.close() }
                        }
                        println("[device-trainer] donate=$donate losses $got (program $want)")
                        for (i in want.indices) assertTrue(abs(want[i] - got[i]) <= 1e-3f * want[i], "step $i: ${got[i]} vs ${want[i]}")
                        assertTrue(got.last() < got.first(), "did not train: $got")
                        assertTrue(tr.steps == 8)

                        val (ids, tgt) = data[0]
                        val idB = s.bufferFromHostI32((ids.storage as HostI32Storage).data, ids.dims.toList())
                        val tB = s.bufferFromHostF32(tgt.hostF32(), tgt.dims.toList())
                        try {
                            if (donate) {
                                assertFailsWith<IllegalStateException> { tr.step(listOf(idB, tB), keep = { false }) }
                            } else {
                                val before = tr.parameterTensors().mapValues { it.value.hostF32() }
                                tr.step(listOf(idB, tB), keep = { false })
                                val after = tr.parameterTensors().mapValues { it.value.hostF32() }
                                for (k in before.keys) assertContentEquals(before.getValue(k), after.getValue(k), k)
                                assertTrue(tr.steps == 8)
                            }
                        } finally { idB.close(); tB.close() }
                    } finally {
                        tr.frozen.forEach { it.close() }
                    }
                }
            }
        }
    }
}
