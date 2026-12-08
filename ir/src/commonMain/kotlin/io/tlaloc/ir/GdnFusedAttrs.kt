package io.tlaloc.ir

import io.tlaloc.core.BF16
import io.tlaloc.core.F32
import io.tlaloc.core.F8E4M3FN
import io.tlaloc.core.I32
import io.tlaloc.core.bf16BitsToFloat
import io.tlaloc.core.floatToBf16Bits
import io.tlaloc.core.saturateToF8e4m3fn
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.sqrt

/**
 * [OpKind.GDN_PREP] (`@tlaloc_gdn_prep`): fused FP8 dequant scale (`scaleA * scaleB`) on raw BF16
 * `[R, C + Vw]` + K=4 depthwise causal conv + SiLU + head-wise L2-norm (`q` scaled by `1/sqrt(Dk)`)
 * + split into BF16 `(qn, kn, v, z)` + in-place `convPool` update.
 * ```
 *   operands (7, or 9 with commit FINAL):
 *     0 rawQkvz   [R, C + Vw]     bf16   (R = B * T, C = 2*Hk*Dk + Hv*Dv, Vw = Hv*Dv)
 *     1 scaleA    [R]             f32
 *     2 scaleB    [C + Vw]        f32
 *     3 convW     [4, C]          f32
 *     4 convPool  [S, 3, C]       f32
 *     5 slots     [B, T]          i32
 *     6 positions [B, T]          i32
 *     7 commit    [B, 3]          i32    (optional, commit FINAL)
 *     8 records   [S, Rrec, C]    f32    (optional, commit FINAL)
 *   results (5, or 6 with commit FINAL):
 *     0 qn        [B, T, Hk, Dk]  bf16
 *     1 kn        [B, T, Hk, Dk]  bf16
 *     2 v         [B, T, Hv, Dv]  bf16
 *     3 z         [R, Vw]         bf16
 *     4 convPool' [S, 3, C]       f32    (aliases operand 4)
 *     5 records'  [S, Rrec, C]    f32    (aliases operand 8, when committed)
 * ```
 */
object GdnPrepAttrs {

    data class Parsed(
        val batch: Int,
        val tokens: Int,
        val keyHeads: Int,
        val keyDim: Int,
        val valueHeads: Int,
        val valueDim: Int,
        val numSlots: Int,
        val committed: Boolean,
        val recordTokens: Int = 0,
    ) {
        val rows: Int get() = batch * tokens
        val keyWidth: Int get() = keyHeads * keyDim
        val valueWidth: Int get() = valueHeads * valueDim
        val convChannels: Int get() = 2 * keyWidth + valueWidth
        val totalWidth: Int get() = convChannels + valueWidth
    }

    fun parse(op: DxirOp, layer: String): Parsed {
        require(op.op == OpKind.GDN_PREP) { "$layer: GdnPrepAttrs.parse called on ${op.op}" }
        require(op.attrs.isEmpty()) { "$layer: GDN_PREP takes no attrs, got ${op.attrs.keys}" }
        val committed = op.operands.size == 9
        require(committed || op.operands.size == 7) {
            "$layer: GDN_PREP takes 7 or 9 operands, got ${op.operands.size}"
        }
        val rawT = op.operands[0].type
        val saT = op.operands[1].type
        val sbT = op.operands[2].type
        val wT = op.operands[3].type
        val poolT = op.operands[4].type
        val slotsT = op.operands[5].type
        val posT = op.operands[6].type
        require(slotsT.rank == 2 && slotsT.dtype == I32 && posT == slotsT) {
            "$layer: GDN_PREP slots and positions must be i32 [B, T], got $slotsT / $posT"
        }
        val (b, t) = slotsT.dims
        val r = b * t
        val wantResCount = if (committed) 6 else 5
        require(op.types.size == wantResCount) {
            "$layer: GDN_PREP returns $wantResCount results, got ${op.types.size}"
        }
        val qnT = op.types[0]; val knT = op.types[1]; val vT = op.types[2]; val zT = op.types[3]
        require(qnT.rank == 4 && qnT.dtype == BF16 && qnT.dims[0] == b && qnT.dims[1] == t) {
            "$layer: GDN_PREP qn must be bf16 [$b, $t, Hk, Dk], got $qnT"
        }
        require(knT == qnT) { "$layer: GDN_PREP kn must match qn $qnT, got $knT" }
        val hk = qnT.dims[2]; val dk = qnT.dims[3]
        require(vT.rank == 4 && vT.dtype == BF16 && vT.dims[0] == b && vT.dims[1] == t) {
            "$layer: GDN_PREP v must be bf16 [$b, $t, Hv, Dv], got $vT"
        }
        val hv = vT.dims[2]; val dv = vT.dims[3]
        val vw = hv * dv
        val c = 2 * hk * dk + vw
        val wtot = c + vw
        require(rawT == DxirType(BF16, listOf(r, wtot))) {
            "$layer: GDN_PREP rawQkvz must be bf16 [$r, $wtot], got $rawT"
        }
        require(saT == DxirType(F32, listOf(r)) && sbT == DxirType(F32, listOf(wtot))) {
            "$layer: GDN_PREP scales must be f32 [$r] and [$wtot], got $saT / $sbT"
        }
        require(wT == DxirType(F32, listOf(4, c))) {
            "$layer: GDN_PREP convW must be f32 [4, $c], got $wT"
        }
        require(poolT.rank == 3 && poolT.dtype == F32 && poolT.dims[1] == 3 && poolT.dims[2] == c) {
            "$layer: GDN_PREP pool must be f32 [S, 3, $c], got $poolT"
        }
        require(zT == DxirType(BF16, listOf(r, vw))) {
            "$layer: GDN_PREP z must be bf16 [$r, $vw], got $zT"
        }
        require(op.types[4] == poolT) { "$layer: GDN_PREP result 4 must match pool $poolT, got ${op.types[4]}" }
        var rRec = 0
        if (committed) {
            val cmT = op.operands[7].type
            val recT = op.operands[8].type
            require(cmT == DxirType(I32, listOf(b, 3))) { "$layer: GDN_PREP commit must be i32 [$b, 3], got $cmT" }
            require(recT.rank == 3 && recT.dtype == F32 && recT.dims[0] == poolT.dims[0] && recT.dims[2] == c) {
                "$layer: GDN_PREP records must be f32 [${poolT.dims[0]}, Rrec, $c], got $recT"
            }
            require(op.types[5] == recT) { "$layer: GDN_PREP result 5 must match records $recT, got ${op.types[5]}" }
            rRec = recT.dims[1]
        }
        return Parsed(b, t, hk, dk, hv, dv, poolT.dims[0], committed, rRec)
    }

    /** Reference evaluation returning `(qn, kn, v, z, convPoolOut, [recordsOut])` as FloatArrays. */
    fun reference(
        p: Parsed,
        rawQkvz: FloatArray,
        scaleA: FloatArray,
        scaleB: FloatArray,
        convW: FloatArray,
        poolIn: FloatArray,
        slots: IntArray,
        positions: IntArray,
        commitRows: IntArray?,
        convRecords: FloatArray?,
    ): List<FloatArray> {
        val b = p.batch; val t = p.tokens; val hk = p.keyHeads; val dk = p.keyDim
        val kw = p.keyWidth; val vw = p.valueWidth; val c = p.convChannels; val wtot = p.totalWidth
        val qn = FloatArray(b * t * kw)
        val kn = FloatArray(b * t * kw)
        val v = FloatArray(b * t * vw)
        val z = FloatArray(b * t * vw)
        val poolOut = poolIn.copyOf()
        val qFactor = 1.0 / sqrt(dk.toDouble())
        fun snap(x: Float) = bf16BitsToFloat(floatToBf16Bits(x))
        fun silu(x: Double) = x / (1.0 + exp(-x))
        fun loadHist(slot: Int, count: Int, j: Int, ch: Int): Double {
            if (!p.committed || count == 0) return poolIn[(slot * 3 + j) * c + ch].toDouble()
            val srcIdx = count + j
            return if (srcIdx < 3) {
                poolIn[(slot * 3 + srcIdx) * c + ch].toDouble()
            } else {
                convRecords!![(slot * p.recordTokens + (srcIdx - 3)) * c + ch].toDouble()
            }
        }

        // z is scaled rawQkvz[:, C .. C+Vw) for every row.
        for (row in 0 until b * t) {
            val sa = scaleA[row].toDouble()
            val rOff = row * wtot + c
            val zOff = row * vw
            for (j in 0 until vw) {
                z[zOff + j] = snap((snap(rawQkvz[rOff + j]).toDouble() * sa * scaleB[c + j].toDouble()).toFloat())
            }
        }

        for (bi in 0 until b) {
            val baseBT = bi * t
            var first = t
            for (ti in 0 until t) {
                if (slots[baseBT + ti] >= 0) { first = ti; break }
            }
            if (first == t) continue
            val slot = if (p.committed) commitRows!![bi * 3] else slots[baseBT + first]
            val reset = positions[baseBT + first] == 0
            val count = if (p.committed && !reset) commitRows!![bi * 3 + 2] else 0
            val nLive = t - first
            val hist = DoubleArray(3 * c)
            if (!reset) {
                for (j in 0 until 3) {
                    for (ch in 0 until c) hist[j * c + ch] = loadHist(slot, count, j, ch)
                }
            }
            val scaled = DoubleArray(nLive * c)
            for (li in 0 until nLive) {
                val row = baseBT + first + li
                val sa = scaleA[row].toDouble()
                for (ch in 0 until c) {
                    scaled[li * c + ch] = snap(rawQkvz[row * wtot + ch]).toDouble() * sa * scaleB[ch].toDouble()
                }
            }
            fun tap(li: Int, ch: Int): Double = if (li < 0) hist[(li + 3) * c + ch] else scaled[li * c + ch]
            val act = DoubleArray(c)
            for (li in 0 until nLive) {
                val row = baseBT + first + li
                for (ch in 0 until c) {
                    val acc = convW[0 * c + ch].toDouble() * tap(li - 3, ch) +
                        convW[1 * c + ch].toDouble() * tap(li - 2, ch) +
                        convW[2 * c + ch].toDouble() * tap(li - 1, ch) +
                        convW[3 * c + ch].toDouble() * tap(li, ch)
                    act[ch] = silu(acc)
                }
                for (h in 0 until hk) {
                    var sqQ = 0.0; var sqK = 0.0
                    val qOff = h * dk; val kOff = kw + h * dk
                    for (d in 0 until dk) {
                        sqQ += act[qOff + d] * act[qOff + d]
                        sqK += act[kOff + d] * act[kOff + d]
                    }
                    val invQ = (1.0 / sqrt(sqQ + 1e-6)) * qFactor
                    val invK = 1.0 / sqrt(sqK + 1e-6)
                    val dst = (row * hk + h) * dk
                    for (d in 0 until dk) {
                        qn[dst + d] = snap((act[qOff + d] * invQ).toFloat())
                        kn[dst + d] = snap((act[kOff + d] * invK).toFloat())
                    }
                }
                val vDst = row * vw
                for (j in 0 until vw) {
                    v[vDst + j] = snap(act[2 * kw + j].toFloat())
                }
            }
            for (j in 0 until 3) {
                val srcLi = nLive - 3 + j
                for (ch in 0 until c) {
                    poolOut[(slot * 3 + j) * c + ch] = tap(srcLi, ch).toFloat()
                }
            }
        }
        return buildList {
            add(qn); add(kn); add(v); add(z); add(poolOut)
            if (p.committed) add(convRecords!!.copyOf())
        }
    }
}

/**
 * [OpKind.GDN_OUT_NORM_FP8] (`@tlaloc_gdn_out_norm_fp8`): fused optional per-head RMSNorm(o)
 * times gate activation (`silu(z)` or `sigmoid(z)`) + row-absmax FP8 e4m3fn quantization.
 * ```
 *   operands (2 without norm, 3 with norm):
 *     0 o      [R, Hv * Dv]  bf16 | f32
 *     1 z      [R, Hv * Dv]  bf16 | f32
 *     2 w      [Dv]          bf16 | f32  (only when per-head RMSNorm is enabled)
 *   results (2):
 *     0 outFp8 [R, Hv * Dv]  f8e4m3fn
 *     1 aScale [R]           f32
 *   attrs: hv (Int), dv (Int), eps (Double, default 1e-6), sigmoid_gate (Boolean, default false)
 * ```
 */
object GdnOutNormFp8Attrs {

    const val HV = "hv"
    const val DV = "dv"
    const val EPS = "eps"
    const val SIGMOID_GATE = "sigmoid_gate"

    data class Parsed(
        val rows: Int,
        val hv: Int,
        val dv: Int,
        val eps: Double,
        val doNorm: Boolean,
        val sigmoidGate: Boolean,
    ) {
        val width: Int get() = hv * dv
    }

    fun parse(op: DxirOp, layer: String): Parsed {
        require(op.op == OpKind.GDN_OUT_NORM_FP8) { "$layer: GdnOutNormFp8Attrs.parse called on ${op.op}" }
        require(op.attrs.keys.all { it == HV || it == DV || it == EPS || it == SIGMOID_GATE }) {
            "$layer: GDN_OUT_NORM_FP8 unexpected attrs ${op.attrs.keys}"
        }
        val doNorm = op.operands.size == 3
        require(doNorm || op.operands.size == 2) {
            "$layer: GDN_OUT_NORM_FP8 takes 2 or 3 operands, got ${op.operands.size}"
        }
        val oT = op.operands[0].type
        val zT = op.operands[1].type
        require(oT.rank == 2 && (oT.dtype == BF16 || oT.dtype == F32)) {
            "$layer: GDN_OUT_NORM_FP8 o must be bf16/f32 [R, W], got $oT"
        }
        require(zT.dims == oT.dims && (zT.dtype == BF16 || zT.dtype == F32)) {
            "$layer: GDN_OUT_NORM_FP8 z must be bf16/f32 ${oT.dims}, got $zT"
        }
        val (r, width) = oT.dims
        val hv = (op.attrs[HV] as? Number)?.toInt() ?: 1
        val dv = (op.attrs[DV] as? Number)?.toInt() ?: width
        val eps = (op.attrs[EPS] as? Number)?.toDouble() ?: 1e-6
        val sigmoidGate = (op.attrs[SIGMOID_GATE] as? Boolean) ?: false
        require(hv * dv == width) { "$layer: GDN_OUT_NORM_FP8 hv($hv) * dv($dv) != width($width)" }
        if (doNorm) {
            val wT = op.operands[2].type
            require(wT.dims == listOf(dv) && (wT.dtype == BF16 || wT.dtype == F32)) {
                "$layer: GDN_OUT_NORM_FP8 w must be bf16/f32 [$dv], got $wT"
            }
        }
        val wantTypes = listOf(DxirType(F8E4M3FN, listOf(r, width)), DxirType(F32, listOf(r)))
        require(op.types == wantTypes) {
            "$layer: GDN_OUT_NORM_FP8 results must be $wantTypes, got ${op.types}"
        }
        return Parsed(r, hv, dv, eps, doNorm, sigmoidGate)
    }

    /** Reference evaluation returning `(outFp8, aScale)` as FloatArrays. */
    fun reference(
        p: Parsed,
        o: FloatArray,
        z: FloatArray,
        w: FloatArray?,
    ): List<FloatArray> {
        val r = p.rows; val hv = p.hv; val dv = p.dv; val width = p.width
        val fp8 = FloatArray(r * width)
        val aScale = FloatArray(r)
        val rowVals = FloatArray(width)
        for (row in 0 until r) {
            val base = row * width
            var maxAbs = 0.0f
            for (h in 0 until hv) {
                val hOff = base + h * dv
                var invRms = 1.0
                if (p.doNorm) {
                    var sumSq = 0.0
                    for (d in 0 until dv) {
                        val v = o[hOff + d].toDouble()
                        sumSq += v * v
                    }
                    invRms = 1.0 / sqrt(sumSq / dv + p.eps)
                }
                for (d in 0 until dv) {
                    val idx = h * dv + d
                    var v = o[hOff + d].toDouble()
                    if (p.doNorm) v *= invRms * w!![d].toDouble()
                    val zv = z[hOff + d].toDouble()
                    val sig = 1.0 / (1.0 + exp(-zv))
                    val g = if (p.sigmoidGate) sig else zv * sig
                    val res = (v * g).toFloat()
                    rowVals[idx] = res
                    maxAbs = max(maxAbs, abs(res))
                }
            }
            val safeMax = max(maxAbs, 1e-12f)
            aScale[row] = safeMax / 447.5f
            val invScale = 447.5f / safeMax
            for (i in 0 until width) fp8[base + i] = saturateToF8e4m3fn(rowVals[i] * invScale)
        }
        return listOf(fp8, aScale)
    }
}
