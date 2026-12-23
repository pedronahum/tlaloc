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
import kotlin.math.sqrt
import kotlin.test.Test

/**
 * Diagnostic: replicate the DSA mixer emission on REAL layer-5 weights for the same
 * input as the PyTorch reference (/tmp/dsa_ref_in.f32), save /tmp/dsa_kotlin_out.f32
 * to diff against /tmp/dsa_ref_out.f32. Localizes a DSA assembly bug vs the fork.
 */
class HfNemoChonkDsaRefTest {
    private fun dir(): Path? {
        val o = System.getProperty("nemochonk.checkpoint")
        return listOfNotNull(o?.let { Path.of(it) }, Path.of(System.getProperty("user.home"), ".cache", "tlaloc-checkpoints", "nemochonk"))
            .firstOrNull { Files.isRegularFile(it.resolve("params.json")) }
    }
    private fun readF32(p: Path): FloatArray {
        val b = Files.readAllBytes(p); val bb = java.nio.ByteBuffer.wrap(b).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        return FloatArray(b.size / 4) { bb.getFloat(it * 4) }
    }
    private fun writeF32(p: Path, a: FloatArray) {
        val bb = java.nio.ByteBuffer.allocate(a.size * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        a.forEach { bb.putFloat(it) }; Files.write(p, bb.array())
    }

    @Test
    fun dsaMixerMatchesThePyTorchReference() {
        val d = dir(); val inFile = Path.of("/tmp/dsa_ref_in.f32")
        assumeTrue(d != null && Files.isRegularFile(inFile), "no checkpoint or DSA reference input")
        d!!
        val ckpt = HfCheckpoint.open(d)
        val config = ckpt.config.copy(weightDType = F32)
        val dsa = config.dsa!!
        val nh = config.numHeads; val nkv = config.numKvHeads; val hd = config.headDim
        val T = 8; val dim = config.hiddenSize
        val slots = HfDecoderGraph.weightSlots(config)
        // layer 5 is physical index 5 in the full pattern; find its checkpoint index.
        val ci = config.checkpointLayerIndices[5]
        fun staged(part: DecoderLayerPart): FloatArray {
            val role = DecoderWeightRole.Layer(5, part)
            val i = slots.indexOfFirst { it.name == HfDecoderGraph.slotName(role) }
            check(i >= 0) { "no slot $part" }
            return HfStagedWeights.stageAt(ckpt, config, i)
        }
        val parts = listOf(
            DecoderLayerPart.DSA_Q_PROJ, DecoderLayerPart.DSA_K_PROJ, DecoderLayerPart.DSA_V_PROJ, DecoderLayerPart.DSA_O_PROJ,
            DecoderLayerPart.DSA_Q_INPUT_NORM, DecoderLayerPart.DSA_Q_INPUT_NORM_BIAS, DecoderLayerPart.DSA_WQ_B,
            DecoderLayerPart.DSA_WK, DecoderLayerPart.DSA_WEIGHTS_PROJ, DecoderLayerPart.DSA_K_NORM, DecoderLayerPart.DSA_K_NORM_BIAS,
        )
        val w = parts.associateWith { staged(it) }
        val xnData = readF32(inFile)
        assumeTrue(xnData.size == T * dim, "input shape ${xnData.size}")
        val bs = 16; val numBlocks = 1
        val fn = DxirBuilder.function("dsaRef") {
            val xn = param("xn", DxirType(F32, listOf(T, dim)))
            val slotByName = slots.associateBy { it.name }
            val wn = parts.associateWith { part ->
                val name = HfDecoderGraph.slotName(DecoderWeightRole.Layer(5, part))
                val flat = param(name, DxirType(F32, listOf(w[part]!!.size)))
                op(OpKind.RESHAPE, listOf(flat), slotByName.getValue(name).type)
            }
            fun proj(x: DxirNode, part: DecoderLayerPart, out: Int): DxirNode =
                op(OpKind.MATMUL, listOf(x, wn[part]!!), DxirType(F32, listOf(x.type.dims[0], out)))
            fun layerNorm(x: DxirNode, gain: DecoderLayerPart, bias: DecoderLayerPart, eps: Float): DxirNode {
                val rows = x.type.dims[0]; val n = x.type.dims[1]
                val tX = DxirType(F32, listOf(rows, n)); val tRow = DxirType(F32, listOf(rows, 1))
                val mean = op(OpKind.MEAN, listOf(x), tRow, attrs = mapOf("reduction_dims" to listOf(1)))
                val xc = op(OpKind.SUB, listOf(x, mean), tX)
                val varr = op(OpKind.MEAN, listOf(op(OpKind.MUL, listOf(xc, xc), tX)), tRow, attrs = mapOf("reduction_dims" to listOf(1)))
                val rsq = op(OpKind.RSQRT, listOf(op(OpKind.ADD, listOf(varr, const(eps, tRow)), tRow)), tRow)
                val normed = op(OpKind.MUL, listOf(xc, rsq), tX)
                val g = op(OpKind.RESHAPE, listOf(wn[gain]!!), DxirType(F32, listOf(1, n)))
                val b = op(OpKind.RESHAPE, listOf(wn[bias]!!), DxirType(F32, listOf(1, n)))
                return op(OpKind.ADD, listOf(op(OpKind.MUL, listOf(normed, g), tX), b), tX)
            }
            val q3 = op(OpKind.RESHAPE, listOf(proj(xn, DecoderLayerPart.DSA_Q_PROJ, nh * hd)), DxirType(F32, listOf(T, nh, hd)))
            val k3 = op(OpKind.RESHAPE, listOf(proj(xn, DecoderLayerPart.DSA_K_PROJ, nkv * hd)), DxirType(F32, listOf(T, nkv, hd)))
            val v3 = op(OpKind.RESHAPE, listOf(proj(xn, DecoderLayerPart.DSA_V_PROJ, nkv * hd)), DxirType(F32, listOf(T, nkv, hd)))
            val keyIn = param("keyIn", DxirType(F32, listOf(numBlocks, bs, nkv, hd)))
            val valIn = param("valIn", DxirType(F32, listOf(numBlocks, bs, nkv, hd)))
            val slotMapping = param("slotMapping", DxirType(io.tlaloc.core.I32, listOf(T)))
            val kc = op(OpKind.KV_CACHE_WRITE, listOf(keyIn, k3, slotMapping), keyIn.type)
            val vc = op(OpKind.KV_CACHE_WRITE, listOf(valIn, v3, slotMapping), valIn.type)
            val eps = dsa.normEps.toFloat()
            val xLn = layerNorm(xn, DecoderLayerPart.DSA_Q_INPUT_NORM, DecoderLayerPart.DSA_Q_INPUT_NORM_BIAS, eps)
            val qIdx = op(OpKind.RESHAPE, listOf(proj(xLn, DecoderLayerPart.DSA_WQ_B, dsa.heads * dsa.headDim)), DxirType(F32, listOf(T, dsa.heads, dsa.headDim)))
            val kIdx = layerNorm(proj(xn, DecoderLayerPart.DSA_WK, dsa.headDim), DecoderLayerPart.DSA_K_NORM, DecoderLayerPart.DSA_K_NORM_BIAS, eps)
            val weights = proj(xn, DecoderLayerPart.DSA_WEIGHTS_PROJ, dsa.heads)
            val indexKeysIn = param("indexKeysIn", DxirType(F32, listOf(numBlocks, bs, 1, dsa.headDim)))
            val kIdx3 = op(OpKind.RESHAPE, listOf(kIdx), DxirType(F32, listOf(T, 1, dsa.headDim)))
            val ik = op(OpKind.KV_CACHE_WRITE, listOf(indexKeysIn, kIdx3, slotMapping), indexKeysIn.type)
            val rowTables = param("rowTables", DxirType(io.tlaloc.core.I32, listOf(1, 1)))
            val rowLens = param("rowLens", DxirType(io.tlaloc.core.I32, listOf(T)))
            // T <= topk -> dense (keep null)
            val att = op(OpKind.PAGED_ATTENTION, listOf(q3, kc, vc, rowTables, rowLens), DxirType(F32, listOf(T, nh, hd)), attrs = mapOf("scale" to 1.0 / sqrt(hd.toDouble())))
            val out = proj(op(OpKind.RESHAPE, listOf(att), DxirType(F32, listOf(T, nh * hd))), DecoderLayerPart.DSA_O_PROJ, dim)
            listOf(out)
        }
        val ins = buildList {
            add(xnData)
            parts.forEach { add(w[it]!!) }
            add(FloatArray(numBlocks * bs * nkv * hd))
            add(FloatArray(numBlocks * bs * nkv * hd))
            add(FloatArray(T) { it.toFloat() })
            add(FloatArray(numBlocks * bs * 1 * dsa.headDim))
            add(floatArrayOf(0f))
            add(FloatArray(T) { (it + 1).toFloat() })
        }
        val out = DxirInterpreter.evalFunction(fn, ins)[0]
        writeF32(Path.of("/tmp/dsa_kotlin_out.f32"), out)
        println("KOTLIN DSA out stats: mean=${out.average()} std=${ kotlin.math.sqrt(out.map { (it-out.average())*(it-out.average()) }.average()) } min=${out.min()} max=${out.max()}")
        println("KOTLIN DSA first8: ${out.take(8)}")
    }
}
