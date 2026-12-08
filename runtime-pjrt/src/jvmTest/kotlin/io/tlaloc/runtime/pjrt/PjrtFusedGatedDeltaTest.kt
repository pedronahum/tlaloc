package io.tlaloc.runtime.pjrt

import io.tlaloc.core.BF16
import io.tlaloc.core.DType
import io.tlaloc.core.F32
import io.tlaloc.core.I32
import io.tlaloc.ir.DxirBuilder
import io.tlaloc.ir.DxirFunction
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.GatedDeltaRuleAttrs
import io.tlaloc.ir.OpKind
import io.tlaloc.ir.passes.DxirInterpreter
import io.tlaloc.runtime.pjrt.ffm.PjrtFfiRegistry
import io.tlaloc.stablehlo.toStablehlo
import org.junit.jupiter.api.Assumptions.assumeTrue
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.abs
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * GATED_DELTA_RULE as the CUDA kernel `tlaloc_gated_delta` (libtlaloc_kernels.so)
 * against the interpreter: a row with padding first, a row starting at position
 * 0, a row continuing its slot; the state written back to the row's slot, and
 * per token at writeSlots; and with a bf16 pool, through the kernel and the
 * XLA forms. The committed form ([GatedDeltaRuleAttrs.Commit]) through both.
 */
class PjrtFusedGatedDeltaTest {

    private val library = Path.of("..", "triton", "backends", "tlaloc", "libtlaloc_kernels.so").toAbsolutePath().normalize()

    private fun registered(): Boolean {
        if (!TestBackend.deviceAvailable || TestBackend.isTpu || !Files.isRegularFile(library)) return false
        PjrtFfiRegistry.registerNativeLibrary(PjrtBinaries.requireCudaPlugin("PjrtFusedGatedDeltaTest"), library)
        return true
    }

    private val b = 3; private val t = 3; private val hk = 2; private val hv = 4; private val dk = 32; private val dv = 64; private val s = 12

    /** The rule on a pool of [poolDtype]; the state param and result are f32 (a bf16 pool is cast in and out). */
    private fun fn(fused: Boolean, writes: Boolean, poolDtype: DType = F32): DxirFunction = DxirBuilder.function("gdr") {
        val qT = DxirType(F32, listOf(b, t, hk, dk))
        val vT = DxirType(F32, listOf(b, t, hv, dv))
        val gT = DxirType(F32, listOf(b, t, hv))
        val sT = DxirType(F32, listOf(s, hv, dk, dv))
        val pT = DxirType(poolDtype, sT.dims)
        val iT = DxirType(I32, listOf(b, t))
        val ps = listOf(param("q", qT), param("k", qT), param("v", vT), param("g", gT), param("beta", gT), param("state", sT),
            param("slots", iT), param("positions", iT)) + if (writes) listOf(param("writes", iT)) else emptyList()
        val ins = ps.mapIndexed { i, x -> if (i == 5 && poolDtype != F32) op(OpKind.CAST, listOf(x), pT) else x }
        val attrs: Map<String, Any> = if (fused) mapOf(GatedDeltaRuleAttrs.FUSED_KERNEL to true) else emptyMap()
        val r = opMulti(OpKind.GATED_DELTA_RULE, ins, listOf(vT, pT), attrs)
        listOf(r.result(0), if (poolDtype == F32) r.result(1) else op(OpKind.CAST, listOf(r.result(1)), sT))
    }

    @Test
    fun theKernelRunsTheRecurrenceAsTheInterpreter() = check(F32)

    /**
     * A bf16 pool: the kernel and the XLA forms widen each row's state, carry
     * it in f32 and round it when written, as the interpreter does. The
     * outputs agree as closely as with an f32 pool; a written state may differ
     * by one bf16 step where the f32 sums before rounding differ.
     */
    @Test
    fun aBf16PoolRunsAsTheInterpreter() = check(BF16)

    private fun check(poolDtype: DType) {
        assumeTrue(registered(), "no CUDA device or no libtlaloc_kernels.so (triton/build_backend.sh)")
        val rnd = Random(12)
        fun f(n: Int, scale: Float, shift: Float = 0f) = FloatArray(n) { shift + scale * (rnd.nextFloat() * 2 - 1) }
        val q = f(b * t * hk * dk, 0.2f)
        val k = f(b * t * hk * dk, 0.2f)
        val v = f(b * t * hv * dv, 1f)
        val g = f(b * t * hv, 0.05f, -0.1f)
        val beta = f(b * t * hv, 0.4f, 0.5f)
        val state = f(s * hv * dk * dv, 0.5f)
        // Row 0: padding, then slot 0 continuing; row 1: slot 4 from position 0; row 2: slot 8 continuing.
        val slots = intArrayOf(-1, 0, 0, 4, 4, 4, 8, 8, 8)
        val positions = intArrayOf(0, 50, 51, 0, 1, 2, 70, 71, 72)
        val writeSlots = intArrayOf(-1, 1, 2, 5, 6, 7, 9, 10, 11)
        // A state bf16 rounds to a step of 2^-8 of its magnitude (|state| < 2 here).
        val stateTol = if (poolDtype == BF16) 2f / 256 else 1e-4f
        val forms = if (poolDtype == F32) listOf(true) else listOf(true, false)
        for (writes in listOf(false, true)) for (kernel in forms) {
            val dev = fn(kernel, writes, poolDtype)
            assertTrue(("tlaloc_gated_delta" in dev.toStablehlo()) == kernel, "the kernel is emitted when asked for")
            val floats = listOf(q, k, v, g, beta, state)
            val ints = listOf(slots, positions) + if (writes) listOf(writeSlots) else emptyList()
            val want = DxirInterpreter.evalFunction(fn(false, writes, poolDtype), floats + ints.map { a -> FloatArray(a.size) { a[it].toFloat() } })
            val got = TestBackend.session().use { sess -> sess.runOnHost(dev, floats + ints) }
            for ((i, what) in listOf("out", "state").withIndex()) {
                val a = got[i] as FloatArray
                var d = 0f
                for (j in a.indices) d = maxOf(d, abs(a[j] - want[i][j]))
                println("[fused-gdr] pool=$poolDtype kernel=$kernel writes=$writes $what: worst |d| against the interpreter $d")
                assertTrue(d <= (if (i == 0) 1e-4f else stateTol), "tlaloc_gated_delta $what differs: $d")
            }
        }
    }

    /** The committed rule; a bf16 pool as in [fn]. */
    private fun committed(fused: Boolean, mode: GatedDeltaRuleAttrs.Commit, poolDtype: DType, recs: Int = t): DxirFunction = DxirBuilder.function("gdr") {
        val qT = DxirType(F32, listOf(b, t, hk, dk))
        val vT = DxirType(F32, listOf(b, t, hv, dv))
        val gT = DxirType(F32, listOf(b, t, hv))
        val sT = DxirType(F32, listOf(s, hv, dk, dv))
        val pT = DxirType(poolDtype, sT.dims)
        val iT = DxirType(I32, listOf(b, t))
        val rT = DxirType(F32, listOf(s, recs, hv, GatedDeltaRuleAttrs.recordWidth(dk, dv)))
        val ps = listOf(param("q", qT), param("k", qT), param("v", vT), param("g", gT), param("beta", gT), param("state", sT),
            param("slots", iT), param("positions", iT), param("commit", DxirType(I32, listOf(b, 3))), param("records", rT))
        val ins = ps.mapIndexed { i, x -> if (i == 5 && poolDtype != F32) op(OpKind.CAST, listOf(x), pT) else x }
        val attrs: Map<String, Any> = (if (fused) mapOf(GatedDeltaRuleAttrs.FUSED_KERNEL to true) else emptyMap<String, Any>()) +
            (GatedDeltaRuleAttrs.COMMIT to mode.attr)
        val r = opMulti(OpKind.GATED_DELTA_RULE, ins, listOf(vT, pT, rT), attrs)
        listOf(r.result(0), if (poolDtype == F32) r.result(1) else op(OpKind.CAST, listOf(r.result(1)), sT), r.result(2))
    }

    /**
     * The committed form: each row's base state with its pending records applied, then FINAL
     * (the last state at the base) or RECORDS (the starting state and a record per token at
     * the target), through the kernel and the XLA forms, against the interpreter; with a records
     * pool of T records per slot and of T + 2 (a wider verify step's pool, whose last records a
     * step of T leaves as they are).
     */
    @Test
    fun theCommittedFormRunsAsTheInterpreter() {
        assumeTrue(registered(), "no CUDA device or no libtlaloc_kernels.so (triton/build_backend.sh)")
        val rnd = Random(13)
        fun f(n: Int, scale: Float, shift: Float = 0f) = FloatArray(n) { shift + scale * (rnd.nextFloat() * 2 - 1) }
        val q = f(b * t * hk * dk, 0.2f)
        val k = f(b * t * hk * dk, 0.2f)
        val v = f(b * t * hv * dv, 1f)
        val g = f(b * t * hv, 0.05f, -0.1f)
        val beta = f(b * t * hv, 0.4f, 0.5f)
        val state = f(s * hv * dk * dv, 0.5f)
        val w = GatedDeltaRuleAttrs.recordWidth(dk, dv)
        // Records: a key, kv and a log decay per token and value head.
        for (recs in listOf(t, t + 2)) {
            val records = FloatArray(s * recs * hv * w).also { r ->
                for (i in r.indices) {
                    val c = i % w
                    r[i] = when {
                        c < dk -> 0.2f * (rnd.nextFloat() * 2 - 1)
                        c < dk + dv -> 0.5f * (rnd.nextFloat() * 2 - 1)
                        c == dk + dv -> -0.1f + 0.05f * (rnd.nextFloat() * 2 - 1)
                        else -> 0f
                    }
                }
            }
            // Row 0: padding, then continuing from slot 0 with 2 records; row 1 from position 0
            // (its base and count unread); row 2 continuing from slot 8 with all 3.
            val slots = intArrayOf(-1, 3, 3, 4, 4, 4, 7, 7, 7)
            val positions = intArrayOf(0, 50, 51, 0, 1, 2, 70, 71, 72)
            val commit = intArrayOf(0, 1, 2, 4, 5, 3, 8, 9, 3)
            for (poolDtype in listOf(F32, BF16)) for (mode in GatedDeltaRuleAttrs.Commit.entries) for (kernel in listOf(true, false)) {
                val dev = committed(kernel, mode, poolDtype, recs)
                assertTrue(("tlaloc_gated_delta" in dev.toStablehlo()) == kernel, "the kernel is emitted when asked for")
                val floats = listOf(q, k, v, g, beta, state)
                val want = DxirInterpreter.evalFunction(
                    committed(false, mode, poolDtype, recs),
                    floats + listOf(slots, positions, commit).map { a -> FloatArray(a.size) { a[it].toFloat() } } + listOf(records),
                )
                val got = TestBackend.session().use { sess -> sess.runOnHost(dev, floats + listOf(slots, positions, commit) + listOf(records)) }
                val stateTol = if (poolDtype == BF16) 2f / 256 else 1e-4f
                for ((i, what) in listOf("out", "state", "records").withIndex()) {
                    val a = got[i] as FloatArray
                    var d = 0f
                    for (j in a.indices) d = maxOf(d, abs(a[j] - want[i][j]))
                    println("[fused-gdr] committed ${mode.attr} pool=$poolDtype kernel=$kernel R=$recs $what: worst |d| against the interpreter $d")
                    assertTrue(d <= (if (i == 1) stateTol else 1e-4f), "committed ${mode.attr} R=$recs $what differs: $d")
                }
            }
        }
    }

    @Test
    fun theChunkedKernelRunsPrefillAsTheInterpreter() {
        assumeTrue(registered(), "no CUDA device or no libtlaloc_kernels.so (triton/build_backend.sh)")
        val cb = 2; val ct = 130; val chk = 2; val chv = 4; val cdk = 128; val cdv = 128; val cs = 4
        val rnd = Random(42)
        fun f(n: Int, scale: Float, shift: Float = 0f) = FloatArray(n) { shift + scale * (rnd.nextFloat() * 2 - 1) }
        val q = f(cb * ct * chk * cdk, 0.12f)
        val k = f(cb * ct * chk * cdk, 0.12f)
        val v = f(cb * ct * chv * cdv, 0.5f)
        val g = f(cb * ct * chv, 0.04f, -0.08f)
        val beta = f(cb * ct * chv, 0.35f, 0.45f)
        val state = f(cs * chv * cdk * cdv, 0.25f)
        val slots = IntArray(cb * ct) { i ->
            val row = i / ct; val tok = i % ct
            if (row == 0) (if (tok < 5) -1 else 1) else 2
        }
        val positions = IntArray(cb * ct) { i ->
            val row = i / ct; val tok = i % ct
            if (row == 0) (if (tok < 5) 0 else 40 + tok - 5) else tok
        }
        for (poolDtype in listOf(F32, BF16)) {
            fun mk(fused: Boolean) = DxirBuilder.function("gdr_chunked") {
                val qT = DxirType(F32, listOf(cb, ct, chk, cdk))
                val vT = DxirType(F32, listOf(cb, ct, chv, cdv))
                val gT = DxirType(F32, listOf(cb, ct, chv))
                val sT = DxirType(F32, listOf(cs, chv, cdk, cdv))
                val pT = DxirType(poolDtype, sT.dims)
                val iT = DxirType(I32, listOf(cb, ct))
                val ps = listOf(param("q", qT), param("k", qT), param("v", vT), param("g", gT), param("beta", gT), param("state", sT),
                    param("slots", iT), param("positions", iT))
                val ins = ps.mapIndexed { idx, x -> if (idx == 5 && poolDtype != F32) op(OpKind.CAST, listOf(x), pT) else x }
                val attrs: Map<String, Any> = if (fused) mapOf(GatedDeltaRuleAttrs.FUSED_KERNEL to true) else emptyMap()
                val r = opMulti(OpKind.GATED_DELTA_RULE, ins, listOf(vT, pT), attrs)
                listOf(r.result(0), if (poolDtype == F32) r.result(1) else op(OpKind.CAST, listOf(r.result(1)), sT))
            }
            val dev = mk(true)
            assertTrue("tlaloc_gated_delta_chunked" in dev.toStablehlo(), "chunked CUDA kernel is emitted for T=$ct")
            val floats = listOf(q, k, v, g, beta, state)
            val ints = listOf(slots, positions)
            val want = DxirInterpreter.evalFunction(mk(false), floats + ints.map { a -> FloatArray(a.size) { a[it].toFloat() } })
            val got = TestBackend.session().use { sess -> sess.runOnHost(dev, floats + ints) }
            val outTol = 3e-3f
            val stateTol = if (poolDtype == BF16) 2f / 128 else 3e-3f
            for ((i, what) in listOf("out", "state").withIndex()) {
                val a = got[i] as FloatArray
                var d = 0f
                for (j in a.indices) d = maxOf(d, abs(a[j] - want[i][j]))
                println("[fused-gdr-chunked] pool=$poolDtype T=$ct $what: worst |d| against the interpreter $d")
                assertTrue(d <= (if (i == 0) outTol else stateTol), "tlaloc_gated_delta_chunked $what differs: $d")
            }
        }
    }

    @Test
    fun theCausalConvKernelRunsPrefillAsTheInterpreter() {
        assumeTrue(registered(), "no CUDA device or no libtlaloc_kernels.so (triton/build_backend.sh)")
        val cb = 2; val ct = 96; val cc = 512; val ck = 4; val cs = 4; val cr = 5
        val rnd = Random(77)
        fun f(n: Int, scale: Float) = FloatArray(n) { scale * (rnd.nextFloat() * 2 - 1) }
        val x = f(cb * ct * cc, 1f)
        val w = f(ck * cc, 0.5f)
        val pool = f(cs * (ck - 1) * cc, 0.5f)
        val records = f(cs * cr * cc, 0.5f)
        val slots = IntArray(cb * ct) { i ->
            val row = i / ct; val tok = i % ct
            if (row == 0) (if (tok < 7) -1 else 1) else 2
        }
        val positions = IntArray(cb * ct) { i ->
            val row = i / ct; val tok = i % ct
            if (row == 0) (if (tok < 7) 0 else 20 + tok - 7) else tok
        }
        val commit = intArrayOf(1, 0, 2, 2, 3, 4)
        for (xBf16 in listOf(false, true)) {
            for (silu in listOf(false, true)) {
                for (isCommitted in listOf(false, true)) {
                    val xDt = if (xBf16) BF16 else F32
                    val xDataF = if (xBf16) io.tlaloc.core.bf16BitsToFloatArray(io.tlaloc.core.floatArrayToBf16Bits(x)) else x
                    fun mk(fused: Boolean) = DxirBuilder.function("cconv_fused") {
                        val xF32T = DxirType(F32, listOf(cb, ct, cc))
                        val xT = DxirType(xDt, listOf(cb, ct, cc))
                        val wT = DxirType(F32, listOf(ck, cc))
                        val pT = DxirType(F32, listOf(cs, ck - 1, cc))
                        val iT = DxirType(I32, listOf(cb, ct))
                        val pxRaw = param("x", xF32T)
                        val px = if (xBf16) op(OpKind.CAST, listOf(pxRaw), xT) else pxRaw
                        val base = listOf(px, param("w", wT), param("pool", pT), param("slots", iT), param("positions", iT))
                        if (!isCommitted) {
                            val attrs: Map<String, Any> = buildMap {
                                if (fused) put(GatedDeltaRuleAttrs.FUSED_KERNEL, true)
                                if (silu) put(io.tlaloc.ir.CausalConv1dAttrs.SILU, true)
                            }
                            val r = opMulti(OpKind.CAUSAL_CONV1D, base, listOf(xT, pT), attrs)
                            val yOut = if (xBf16) op(OpKind.CAST, listOf(r.result(0)), xF32T) else r.result(0)
                            listOf(yOut, r.result(1))
                        } else {
                            val rT = DxirType(F32, listOf(cs, cr, cc))
                            val ins = base + listOf(param("commit", DxirType(I32, listOf(cb, 3))), param("records", rT))
                            val attrs: Map<String, Any> = buildMap {
                                if (fused) put(GatedDeltaRuleAttrs.FUSED_KERNEL, true)
                                if (silu) put(io.tlaloc.ir.CausalConv1dAttrs.SILU, true)
                                put(io.tlaloc.ir.CausalConv1dAttrs.COMMIT, GatedDeltaRuleAttrs.Commit.FINAL.attr)
                            }
                            val r = opMulti(OpKind.CAUSAL_CONV1D, ins, listOf(xT, pT, rT), attrs)
                            val yOut = if (xBf16) op(OpKind.CAST, listOf(r.result(0)), xF32T) else r.result(0)
                            listOf(yOut, r.result(1), r.result(2))
                        }
                    }
                    val dev = mk(true)
                    assertTrue("tlaloc_causal_conv1d" in dev.toStablehlo(), "tlaloc_causal_conv1d emitted for T=$ct")
                    val want = if (!isCommitted) {
                        DxirInterpreter.evalFunction(mk(false), listOf(xDataF, w, pool, FloatArray(slots.size) { slots[it].toFloat() }, FloatArray(positions.size) { positions[it].toFloat() }))
                    } else {
                        DxirInterpreter.evalFunction(mk(false), listOf(xDataF, w, pool, FloatArray(slots.size) { slots[it].toFloat() }, FloatArray(positions.size) { positions[it].toFloat() }, FloatArray(commit.size) { commit[it].toFloat() }, records))
                    }
                    val got = TestBackend.session().use { sess ->
                        if (!isCommitted) sess.runOnHost(dev, listOf(xDataF, w, pool, slots, positions))
                        else sess.runOnHost(dev, listOf(xDataF, w, pool, slots, positions, commit, records))
                    }
                    val tol = if (xBf16) 1.5e-2f else 1e-5f
                    for (i in want.indices) {
                        val a = got[i] as FloatArray
                        var d = 0f
                        for (j in a.indices) d = maxOf(d, abs(a[j] - want[i][j]))
                        println("[fused-cconv] bf16=$xBf16 silu=$silu committed=$isCommitted out#$i: worst |d| $d")
                        assertTrue(d <= tol, "tlaloc_causal_conv1d bf16=$xBf16 silu=$silu committed=$isCommitted out#$i differs: $d")
                    }
                }
            }
        }
    }
}
