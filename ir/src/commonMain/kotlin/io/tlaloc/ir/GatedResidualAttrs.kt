package io.tlaloc.ir

import io.tlaloc.core.BF16
import io.tlaloc.core.F32
import io.tlaloc.core.F8E4M3FN
import io.tlaloc.core.bf16BitsToFloat
import io.tlaloc.core.floatToBf16Bits
import io.tlaloc.core.saturateToF8e4m3fn
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.sqrt

/**
 * [OpKind.GATED_RESIDUAL_PREP] (`@tlaloc_hc_prep`): optional residual inject + per-stream
 * RMSNorm + row-absmax FP8 quantization + inject-weight projection.
 * ```
 *   3 operands (no inject):
 *     0 streams   [R, N, D]   bf16
 *     1 normGain  [N * D]     bf16 | f32
 *     2 injectW   [N * D, N]  bf16 | f32
 *     -> (flatFp8 [R, N*D] f8e4m3fn, aScale [R] f32, invRms [R, N] f32, nextWts [R, N] f32)
 *   5 operands (fused inject):
 *     3 prevOut   [R, D]      f32 | bf16
 *     4 prevWts   [R, N]      f32
 *     -> (streamsOut [R, N, D] bf16, flatFp8, aScale, invRms, nextWts)
 * ```
 * Attrs: optional `eps: Double` (default `1e-6`).
 */
object GatedResidualPrepAttrs {

    const val EPS = "eps"

    data class Parsed(
        val rows: Int,
        val streams: Int,
        val hidden: Int,
        val fuseInject: Boolean,
        val scalePrev: Boolean,
        val eps: Double,
        val outBf16: Boolean = false,
    ) {
        val flatDim: Int get() = streams * hidden
    }

    fun parse(op: DxirOp, layer: String): Parsed {
        require(op.op == OpKind.GATED_RESIDUAL_PREP) { "$layer: GatedResidualPrepAttrs.parse called on ${op.op}" }
        require(op.attrs.keys.all { it == EPS }) {
            "$layer: GATED_RESIDUAL_PREP takes only $EPS, got ${op.attrs.keys}"
        }
        val fuseInject = op.operands.size == 5 || op.operands.size == 7
        val scalePrev = op.operands.size == 7
        require(fuseInject || op.operands.size == 3) {
            "$layer: GATED_RESIDUAL_PREP takes 3, 5, or 7 operands, got ${op.operands.size}"
        }
        val sT = op.operands[0].type
        val gT = op.operands[1].type
        val wT = op.operands[2].type
        require(sT.rank == 3 && sT.dtype == BF16) {
            "$layer: GATED_RESIDUAL_PREP streams must be bf16 [R, N, D], got $sT"
        }
        val (r, n, d) = sT.dims
        val nd = n * d
        require(gT.dims == listOf(nd) && (gT.dtype == BF16 || gT.dtype == F32)) {
            "$layer: GATED_RESIDUAL_PREP normGain must be bf16/f32 [$nd], got $gT"
        }
        require(wT.dims == listOf(nd, n) && (wT.dtype == BF16 || wT.dtype == F32)) {
            "$layer: GATED_RESIDUAL_PREP injectW must be bf16/f32 [$nd, $n], got $wT"
        }
        if (fuseInject) {
            val poT = op.operands[3].type
            val pwT = op.operands[4].type
            require(poT.dims == listOf(r, d) && (poT.dtype == F32 || poT.dtype == BF16)) {
                "$layer: GATED_RESIDUAL_PREP prevOut must be f32/bf16 [$r, $d], got $poT"
            }
            require(pwT.dims == listOf(r, n) && pwT.dtype == F32) {
                "$layer: GATED_RESIDUAL_PREP prevWts must be f32 [$r, $n], got $pwT"
            }
            if (scalePrev) {
                val psaT = op.operands[5].type
                val psbT = op.operands[6].type
                require(psaT.dims == listOf(r) && psaT.dtype == F32) {
                    "$layer: GATED_RESIDUAL_PREP prevScaleA must be f32 [$r], got $psaT"
                }
                require(psbT.dims == listOf(d) && psbT.dtype == F32) {
                    "$layer: GATED_RESIDUAL_PREP prevScaleB must be f32 [$d], got $psbT"
                }
            }
        }
        val eps = (op.attrs[EPS] as? Number)?.toDouble() ?: 1e-6
        val flatIdx = if (fuseInject) 1 else 0
        val outBf16 = op.types.getOrNull(flatIdx)?.dtype == BF16
        val wantTypes = buildList {
            if (fuseInject) add(DxirType(BF16, listOf(r, n, d)))
            if (outBf16) {
                add(DxirType(BF16, listOf(r, nd)))
            } else {
                add(DxirType(F8E4M3FN, listOf(r, nd)))
                add(DxirType(F32, listOf(r)))
            }
            add(DxirType(F32, listOf(r, n)))
            add(DxirType(F32, listOf(r, n)))
        }
        require(op.types == wantTypes) {
            "$layer: GATED_RESIDUAL_PREP results must be $wantTypes, got ${op.types}"
        }
        return Parsed(r, n, d, fuseInject, scalePrev, eps, outBf16)
    }

    /** Reference evaluation returning `(streamsOut?, flatFp8, aScale, invRms, nextWts)` as FloatArrays. */
    fun reference(
        p: Parsed,
        streams: FloatArray,
        normGain: FloatArray,
        injectW: FloatArray,
        prevOut: FloatArray?,
        prevWts: FloatArray?,
        prevScaleA: FloatArray? = null,
        prevScaleB: FloatArray? = null,
    ): List<FloatArray> {
        val r = p.rows; val n = p.streams; val d = p.hidden; val nd = p.flatDim
        val sOut = if (p.fuseInject) FloatArray(r * nd) else null
        val flatFp8 = FloatArray(r * nd)
        val aScale = FloatArray(r)
        val invRms = FloatArray(r * n)
        val nextWts = FloatArray(r * n)
        val snRow = FloatArray(nd)
        for (row in 0 until r) {
            val base = row * nd
            val pSa = if (p.scalePrev) prevScaleA!![row].toDouble() else 1.0
            for (s in 0 until n) {
                val pw = if (p.fuseInject) prevWts!![row * n + s].toDouble() else 0.0
                var sumSq = 0.0
                for (j in 0 until d) {
                    val idx = base + s * d + j
                    var v = bf16BitsToFloat(floatToBf16Bits(streams[idx])).toDouble()
                    if (p.fuseInject) {
                        var pv = prevOut!![row * d + j].toDouble()
                        if (p.scalePrev) pv *= pSa * prevScaleB!![j].toDouble()
                        v = bf16BitsToFloat(floatToBf16Bits((v + pw * pv).toFloat())).toDouble()
                        sOut!![idx] = v.toFloat()
                    }
                    sumSq += v * v
                }
                val ir = (1.0 / sqrt(sumSq / d + p.eps)).toFloat()
                invRms[row * n + s] = ir
                for (j in 0 until d) {
                    val flatIdx = s * d + j
                    val sv = if (p.fuseInject) sOut!![base + flatIdx] else bf16BitsToFloat(floatToBf16Bits(streams[base + flatIdx]))
                    snRow[flatIdx] = sv * ir * (1.0f + normGain[flatIdx])
                }
            }
            var maxAbs = 0.0f
            val dots = DoubleArray(n)
            for (c in 0 until nd) {
                val v = snRow[c]
                maxAbs = max(maxAbs, abs(v))
                val wOff = c * n
                for (j in 0 until n) dots[j] += v.toDouble() * injectW[wOff + j].toDouble()
            }
            if (p.outBf16) {
                for (c in 0 until nd) flatFp8[base + c] = bf16BitsToFloat(floatToBf16Bits(snRow[c]))
            } else {
                val safeMax = max(maxAbs, 1e-12f)
                aScale[row] = safeMax / 447.5f
                val invScale = 447.5f / safeMax
                for (c in 0 until nd) flatFp8[base + c] = saturateToF8e4m3fn(snRow[c] * invScale)
            }
            for (j in 0 until n) {
                nextWts[row * n + j] = (2.0 / (1.0 + exp(-dots[j] / n))).toFloat()
            }
        }
        return buildList {
            if (sOut != null) add(sOut)
            add(flatFp8)
            if (!p.outBf16) add(aScale)
            add(invRms)
            add(nextWts)
        }
    }
}

/**
 * [OpKind.GATED_RESIDUAL_MIX] (`@tlaloc_hc_mix`):
 *
 * Legacy mode (`upScaleA` is `f32 [R]`): fused FP8 up-projection scale epilogue +
 * `mean_s(sigmoid(up) * streams * invRms * (1 + normGain))`.
 * ```
 *   0 streams   [R, N, D]   bf16
 *   1 invRms    [R, N]      f32
 *   2 normGain  [N * D]     bf16 | f32
 *   3 rawUp     [R, N * D]  bf16 | f32
 *   4 upScaleA  [R]         f32
 *   5 upScaleB  [N * D]     f32
 * ```
 *
 * Fused Up+Mix mode (`upW` is `f8e4m3fn [K, N * D]`): fuses `silu(low / N)` + `lowAct @ upW` +
 * `upScaleB` + `mean_s(sigmoid(up) * sn)` without materializing `[R, N * D]` `up` in memory.
 * ```
 *   0 streams   [R, N, D]   bf16
 *   1 invRms    [R, N]      f32
 *   2 normGain  [N * D]     bf16 | f32
 *   3 low       [R, K]      f32
 *   4 upW       [K, N * D]  f8e4m3fn
 *   5 upScaleB  [N * D]     f32
 * ```
 * Results:
 *   - 1 result: `x [R, D] f32`
 *   - 3 results: `(x [R, D] f32, xFp8 [R, D] f8e4m3fn, xScale [R] f32)`
 */
object GatedResidualMixAttrs {

    data class Parsed(
        val rows: Int,
        val streams: Int,
        val hidden: Int,
        val emitFp8: Boolean = false,
        val lowRank: Int = 0,
        val unscaled: Boolean = false,
    ) {
        val flatDim: Int get() = streams * hidden
        val fusedUp: Boolean get() = lowRank > 0
    }

    fun parse(op: DxirOp, layer: String): Parsed {
        require(op.op == OpKind.GATED_RESIDUAL_MIX) { "$layer: GatedResidualMixAttrs.parse called on ${op.op}" }
        require(op.attrs.isEmpty()) { "$layer: GATED_RESIDUAL_MIX takes no attrs, got ${op.attrs.keys}" }
        val unscaled = op.operands.size == 4
        require(unscaled || op.operands.size == 6) {
            "$layer: GATED_RESIDUAL_MIX takes 4 or 6 operands, got ${op.operands.size}"
        }
        val ts = op.operands.map { it.type }
        val sT = ts[0]; val irT = ts[1]; val gT = ts[2]; val t3 = ts[3]
        require(sT.rank == 3 && sT.dtype == BF16) {
            "$layer: GATED_RESIDUAL_MIX streams must be bf16 [R, N, D], got $sT"
        }
        val (r, n, d) = sT.dims
        val nd = n * d
        require(irT.dims == listOf(r, n) && irT.dtype == F32) {
            "$layer: GATED_RESIDUAL_MIX invRms must be f32 [$r, $n], got $irT"
        }
        require(gT.dims == listOf(nd) && (gT.dtype == BF16 || gT.dtype == F32)) {
            "$layer: GATED_RESIDUAL_MIX normGain must be bf16/f32 [$nd], got $gT"
        }
        val lowRank = if (unscaled) {
            require(t3.dims == listOf(r, nd) && (t3.dtype == BF16 || t3.dtype == F32)) {
                "$layer: GATED_RESIDUAL_MIX rawUp must be bf16/f32 [$r, $nd], got $t3"
            }
            0
        } else {
            val t4 = ts[4]; val sbT = ts[5]
            require(sbT.dims == listOf(nd) && sbT.dtype == F32) {
                "$layer: GATED_RESIDUAL_MIX upScaleB must be f32 [$nd], got $sbT"
            }
            if (t4.dtype == F8E4M3FN) {
                require(t3.rank == 2 && t3.dtype == F32 && t3.dims[0] == r && t3.dims[1] > 0) {
                    "$layer: GATED_RESIDUAL_MIX low must be f32 [$r, K], got $t3"
                }
                val k = t3.dims[1]
                require(t4.dims == listOf(k, nd)) {
                    "$layer: GATED_RESIDUAL_MIX upW must be f8e4m3fn [$k, $nd], got $t4"
                }
                k
            } else {
                require(t3.dims == listOf(r, nd) && (t3.dtype == BF16 || t3.dtype == F32)) {
                    "$layer: GATED_RESIDUAL_MIX rawUp must be bf16/f32 [$r, $nd], got $t3"
                }
                require(t4.dims == listOf(r) && t4.dtype == F32) {
                    "$layer: GATED_RESIDUAL_MIX upScaleA must be f32 [$r], got $t4"
                }
                0
            }
        }
        val emitFp8 = op.types.size == 3
        val wantTypes = if (emitFp8) {
            listOf(DxirType(F32, listOf(r, d)), DxirType(F8E4M3FN, listOf(r, d)), DxirType(F32, listOf(r)))
        } else {
            listOf(DxirType(F32, listOf(r, d)))
        }
        require(op.types == wantTypes) {
            "$layer: GATED_RESIDUAL_MIX results must be $wantTypes, got ${op.types}"
        }
        return Parsed(r, n, d, emitFp8, lowRank, unscaled)
    }

    fun referenceMulti(
        p: Parsed,
        streams: FloatArray,
        invRms: FloatArray,
        normGain: FloatArray,
        op3: FloatArray,
        op4: FloatArray? = null,
        upScaleB: FloatArray? = null,
    ): List<FloatArray> {
        val x = reference(p, streams, invRms, normGain, op3, op4, upScaleB)
        if (!p.emitFp8) return listOf(x)
        val r = p.rows; val d = p.hidden
        val fp8 = FloatArray(r * d)
        val aScale = FloatArray(r)
        for (row in 0 until r) {
            val base = row * d
            var maxAbs = 0.0f
            for (j in 0 until d) maxAbs = max(maxAbs, abs(x[base + j]))
            val safeMax = max(maxAbs, 1e-12f)
            aScale[row] = safeMax / 447.5f
            val invScale = 447.5f / safeMax
            for (j in 0 until d) fp8[base + j] = saturateToF8e4m3fn(x[base + j] * invScale)
        }
        return listOf(x, fp8, aScale)
    }

    fun reference(
        p: Parsed,
        streams: FloatArray,
        invRms: FloatArray,
        normGain: FloatArray,
        op3: FloatArray,
        op4: FloatArray? = null,
        upScaleB: FloatArray? = null,
    ): FloatArray {
        val r = p.rows; val n = p.streams; val d = p.hidden; val nd = p.flatDim
        val out = FloatArray(r * d)
        if (p.fusedUp) {
            val k = p.lowRank
            val lowAct = DoubleArray(k)
            val upW = op4!!
            val sb = upScaleB!!
            for (row in 0 until r) {
                val base = row * nd
                val lowBase = row * k
                for (ki in 0 until k) {
                    val z = op3[lowBase + ki].toDouble() / n
                    lowAct[ki] = z / (1.0 + exp(-z))
                }
                for (j in 0 until d) {
                    var acc = 0.0
                    for (s in 0 until n) {
                        val flatIdx = s * d + j
                        var dot = 0.0
                        for (ki in 0 until k) dot += lowAct[ki] * upW[ki * nd + flatIdx].toDouble()
                        val u = dot * sb[flatIdx].toDouble()
                        val g = 1.0 / (1.0 + exp(-u))
                        val sn = bf16BitsToFloat(floatToBf16Bits(streams[base + flatIdx])).toDouble() *
                            invRms[row * n + s].toDouble() * (1.0 + normGain[flatIdx].toDouble())
                        acc += g * sn
                    }
                    out[row * d + j] = (acc / n).toFloat()
                }
            }
            return out
        }
        for (row in 0 until r) {
            val base = row * nd
            val sa = if (p.unscaled) 1.0 else op4!![row].toDouble()
            for (j in 0 until d) {
                var acc = 0.0
                for (s in 0 until n) {
                    val flatIdx = s * d + j
                    val u = if (p.unscaled) op3[base + flatIdx].toDouble() else op3[base + flatIdx].toDouble() * sa * upScaleB!![flatIdx].toDouble()
                    val g = 1.0 / (1.0 + exp(-u))
                    val sn = bf16BitsToFloat(floatToBf16Bits(streams[base + flatIdx])).toDouble() *
                        invRms[row * n + s].toDouble() * (1.0 + normGain[flatIdx].toDouble())
                    acc += g * sn
                }
                out[row * d + j] = (acc / n).toFloat()
            }
        }
        return out
    }
}
