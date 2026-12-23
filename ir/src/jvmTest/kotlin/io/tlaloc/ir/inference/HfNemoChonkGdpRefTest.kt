package io.tlaloc.ir.inference

import io.tlaloc.core.F32
import io.tlaloc.ir.DxirBuilder
import io.tlaloc.ir.DxirNode
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.OpKind
import io.tlaloc.ir.passes.DxirInterpreter
import org.junit.jupiter.api.Assumptions.assumeTrue
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test

/**
 * Diagnostic: run the GDP mixer on the REAL layer-0 weights for the SAME input as
 * the standalone PyTorch reference (/tmp/gdp_ref_in.f32, produced from the fork),
 * save the output (/tmp/gdp_kotlin_out.f32) to diff against /tmp/gdp_ref_out.f32.
 * Localizes a GDP assembly bug vs the fork.
 */
class HfNemoChonkGdpRefTest {

    private fun checkpointDir(): Path? {
        val override = System.getProperty("nemochonk.checkpoint")
        val candidates = listOfNotNull(
            override?.let { Path.of(it) },
            Path.of(System.getProperty("user.home"), ".cache", "tlaloc-checkpoints", "nemochonk"),
        )
        return candidates.firstOrNull { Files.isRegularFile(it.resolve("params.json")) }
    }

    private fun readF32(p: Path): FloatArray {
        val b = Files.readAllBytes(p)
        val bb = java.nio.ByteBuffer.wrap(b).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        return FloatArray(b.size / 4) { bb.getFloat(it * 4) }
    }

    private fun writeF32(p: Path, a: FloatArray) {
        val bb = java.nio.ByteBuffer.allocate(a.size * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        a.forEach { bb.putFloat(it) }
        Files.write(p, bb.array())
    }

    @Test
    fun gdpMixerMatchesThePyTorchReference() {
        val dir = checkpointDir()
        val inFile = Path.of("/tmp/gdp_ref_in.f32")
        assumeTrue(dir != null && Files.isRegularFile(inFile), "no checkpoint or PyTorch reference input")
        dir!!
        val ckpt = HfCheckpoint.open(dir)
        val config = ckpt.config.copy(numLayers = 1, weightDType = F32)
        val la = config.linearAttention!!
        val slots = HfDecoderGraph.weightSlots(config)
        fun staged(part: DecoderLayerPart): FloatArray {
            val role = DecoderWeightRole.Layer(0, part)
            val i = slots.indexOfFirst { it.name == HfDecoderGraph.slotName(role) }
            check(i >= 0) { "no slot for $part" }
            return HfStagedWeights.stageAt(ckpt, config, i)
        }
        val parts = listOf(
            DecoderLayerPart.GDP_Q_PROJ, DecoderLayerPart.GDP_K_PROJ, DecoderLayerPart.GDP_V_PROJ,
            DecoderLayerPart.GDP_Q_CONV1D, DecoderLayerPart.GDP_K_CONV1D, DecoderLayerPart.GDP_V_CONV1D,
            DecoderLayerPart.GDP_W_BETA, DecoderLayerPart.GDP_W_DECAY, DecoderLayerPart.GDP_A_LOG,
            DecoderLayerPart.GDP_DT_BIAS, DecoderLayerPart.GDP_WO_GATE, DecoderLayerPart.GDP_O_NORM,
            DecoderLayerPart.GDP_OUT_PROJ,
        )
        val weights = parts.associateWith { staged(it) }

        val t = 4
        val hnData = readF32(inFile)
        assumeTrue(hnData.size == t * config.hiddenSize, "reference input shape mismatch: ${hnData.size}")

        val fn = DxirBuilder.function("gdpRef") {
            val hn = param("hn", DxirType(F32, listOf(t, config.hiddenSize)))
            val wNodes = parts.associateWith { param(it.name, DxirType(F32, listOf(weights[it]!!.size))) }
            // Reshape each flat weight param to its staged shape.
            val slotByName = slots.associateBy { it.name }
            val wShaped = parts.associateWith { part ->
                val name = HfDecoderGraph.slotName(DecoderWeightRole.Layer(0, part))
                op(OpKind.RESHAPE, listOf(wNodes[part]!!), slotByName.getValue(name).type)
            }
            val qConvIn = param("qConvIn", DxirType(F32, listOf(1, la.convKernel - 1, la.numKeyHeads * la.keyHeadDim)))
            val kConvIn = param("kConvIn", DxirType(F32, listOf(1, la.convKernel - 1, la.numKeyHeads * la.numHouseholder * la.keyHeadDim)))
            val vConvIn = param("vConvIn", DxirType(F32, listOf(1, la.convKernel - 1, la.numValueHeads * la.numHouseholder * la.valueHeadDim)))
            val stateIn = param("stateIn", DxirType(F32, listOf(1, la.numValueHeads, la.keyHeadDim, la.valueHeadDim)))
            val tokenSlots = param("tokenSlots", DxirType(io.tlaloc.core.I32, listOf(1, t)))
            val positions = param("positions", DxirType(io.tlaloc.core.I32, listOf(1, t)))
            fun proj(x: DxirNode, wt: DxirNode, out: Int, dt: io.tlaloc.core.DType): DxirNode =
                op(OpKind.MATMUL, listOf(x, wt), DxirType(F32, listOf(x.type.dims[0], out)))
            fun rmsNorm(x: DxirNode, gain: DxirNode?, dims: List<Int>): DxirNode {
                val tX = DxirType(F32, dims)
                val rowDims = dims.dropLast(1) + 1
                val tRow = DxirType(F32, rowDims)
                val sq = op(OpKind.MUL, listOf(x, x), tX)
                val mean = op(OpKind.MEAN, listOf(sq), tRow, attrs = mapOf("reduction_dims" to listOf(dims.size - 1)))
                val rsq = op(OpKind.RSQRT, listOf(op(OpKind.ADD, listOf(mean, const(config.rmsNormEps.toFloat(), tRow)), tRow)), tRow)
                val scaled = op(OpKind.MUL, listOf(x, rsq), tX)
                if (gain == null) return scaled
                val n = dims.last()
                val g = op(OpKind.RESHAPE, listOf(gain), DxirType(F32, List(dims.size - 1) { 1 } + n))
                val gB = op(OpKind.BROADCAST, listOf(g), tX, attrs = mapOf("broadcast_dimensions" to dims.indices.toList()))
                return op(OpKind.MUL, listOf(scaled, gB), tX)
            }
            val out = HfDecoderGraph.gatedDeltaProductMixer(
                this, config, 0, hn, 1, t,
                { _, part -> wShaped[part]!! },
                { x, wt, o, dt -> proj(x, wt, o, dt) },
                qConvIn, kConvIn, vConvIn, stateIn, tokenSlots, positions,
                { x, g, d -> rmsNorm(x, g, d) },
            )
            listOf(out.out)
        }
        val ins = buildList {
            add(hnData)
            parts.forEach { add(weights[it]!!) }
            add(FloatArray((la.convKernel - 1) * la.numKeyHeads * la.keyHeadDim))
            add(FloatArray((la.convKernel - 1) * la.numKeyHeads * la.numHouseholder * la.keyHeadDim))
            add(FloatArray((la.convKernel - 1) * la.numValueHeads * la.numHouseholder * la.valueHeadDim))
            add(FloatArray(la.numValueHeads * la.keyHeadDim * la.valueHeadDim))
            add(FloatArray(t) { 0f })
            add(FloatArray(t) { it.toFloat() })
        }
        val out = DxirInterpreter.evalFunction(fn, ins)[0]
        writeF32(Path.of("/tmp/gdp_kotlin_out.f32"), out)
        println("KOTLIN GDP out stats: mean=${out.average()} min=${out.min()} max=${out.max()}")
        println("KOTLIN GDP first8: ${out.take(8)}")
    }
}
