package io.tlaloc.runtime.pjrt

import io.tlaloc.autograd.Tracer
import io.tlaloc.autograd.bmm
import io.tlaloc.autograd.broadcastTo
import io.tlaloc.autograd.captureMulti
import io.tlaloc.autograd.cast
import io.tlaloc.autograd.constant
import io.tlaloc.autograd.minus
import io.tlaloc.autograd.neg
import io.tlaloc.autograd.plus
import io.tlaloc.autograd.raggedDot
import io.tlaloc.autograd.reshape
import io.tlaloc.autograd.sigmoid
import io.tlaloc.autograd.slice
import io.tlaloc.autograd.step
import io.tlaloc.autograd.sum
import io.tlaloc.autograd.takeAlong
import io.tlaloc.autograd.tanh
import io.tlaloc.autograd.times
import io.tlaloc.autograd.div
import io.tlaloc.autograd.topK
import io.tlaloc.autograd.matmul
import io.tlaloc.autograd.transpose
import io.tlaloc.core.BF16
import io.tlaloc.core.DTensor
import io.tlaloc.core.DType
import io.tlaloc.core.F32
import io.tlaloc.core.F8E4M3FN
import io.tlaloc.core.HostBf16Storage
import io.tlaloc.core.HostBytesStorage
import io.tlaloc.core.HostF32Storage
import io.tlaloc.core.HostI32Storage
import io.tlaloc.core.I32
import io.tlaloc.core.Rank2
import io.tlaloc.core.Rank3
import io.tlaloc.core.Shape
import io.tlaloc.core.Sym
import io.tlaloc.core.floatToBf16Bits
import io.tlaloc.core.floatToF8e4m3fn
import io.tlaloc.nn.InklingLoop
import io.tlaloc.runtime.pjrt.ffm.PjrtBuffer
import io.tlaloc.stablehlo.toStablehlo
import org.junit.jupiter.api.Assumptions.assumeTrue
import kotlin.random.Random
import kotlin.test.Test

/**
 * One Inkling-2-Mini MoE application at its real sizes (128 experts of 2,304 x 1,152, top 8) on a
 * 256-token chunk, timed in variants, to find where a large prefill chunk spends its time.
 * TLALOC_INKLING_MOE_BENCH=1 runs it (about 6 GiB of host memory, TLALOC_TEST_HEAP=24g).
 */
class InklingMoeBench {
    private val e = 128
    private val hd = 2304
    private val inter = 1152
    private val k = 8
    private val t = (System.getenv("TLALOC_INKLING_MOE_T") ?: "256").toInt()
    private val block = 16

    @Suppress("UNCHECKED_CAST")
    private fun bmm(a: Tracer<*>, b: Tracer<*>): Tracer<Shape> =
        ((a as Tracer<Rank3<Sym, Sym, Sym>>) bmm (b as Tracer<Rank3<Sym, Sym, Sym>>)) as Tracer<Shape>

    @Suppress("UNCHECKED_CAST")
    private fun mm(a: Tracer<*>, b: Tracer<*>): Tracer<Shape> =
        ((a as Tracer<Rank2<Sym, Sym>>) matmul (b as Tracer<Rank2<Sym, Sym>>)) as Tracer<Shape>

    private fun const(anchor: Tracer<*>, v: Float, dims: IntArray): Tracer<Shape> =
        anchor.constant<Shape>(floatArrayOf(v), IntArray(dims.size) { 1 }).broadcastTo(dims)

    private fun softcap(x: Tracer<Shape>, cap: Float): Tracer<Shape> = (x / cap).tanh() * cap

    private fun swiglu(gu: Tracer<Shape>, axis: Int): Tracer<Shape> {
        val gate = gu.slice<Shape>(0, inter, axis)
        val up = gu.slice<Shape>(inter, 2 * inter, axis)
        return softcap(gate, 4f) * gate.sigmoid() * softcap(up, 25f)
    }

    /** InklingLoop's ragged path: pairs sorted by expert, two ragged dots, back in pair order. */
    private fun ragged(x: Tracer<Shape>, idx: Tracer<Shape>, sel: Tracer<Shape>, gu: Tracer<Shape>, dn: Tracer<Shape>): Tracer<Shape> {
        val pairs = t * k
        val ids = idx.cast(F32).reshape<Shape>(intArrayOf(pairs, 1))
        val key = ids * pairs.toFloat() + x.constant<Shape>(FloatArray(pairs) { it.toFloat() }, intArrayOf(pairs, 1))
        val order = key.neg().reshape<Shape>(intArrayOf(1, pairs)).topK(pairs)
        val back = order.cast(F32).neg().topK(pairs)
        val d = ids.broadcastTo<Shape>(intArrayOf(pairs, e)) - x.constant<Shape>(FloatArray(e) { it.toFloat() }, intArrayOf(1, e)).broadcastTo(intArrayOf(pairs, e))
        val isExpert = const(x, 1f, intArrayOf(pairs, e)) - (d * d - 0.25f).step()
        val sizes = mm(const(x, 1f, intArrayOf(1, pairs)), isExpert).reshape<Shape>(intArrayOf(e)).cast(I32)
        val xs = x.reshape<Shape>(intArrayOf(t, 1, hd)).broadcastTo<Shape>(intArrayOf(t, k, hd)).reshape<Shape>(intArrayOf(1, pairs, hd))
            .takeAlong(order).reshape<Shape>(intArrayOf(pairs, hd))
        val g = xs.cast(BF16).raggedDot(gu, sizes).cast(F32)
        val y = swiglu(g, 1).cast(BF16).raggedDot(dn, sizes).cast(F32)
        val yPairs = y.reshape<Shape>(intArrayOf(1, pairs, hd)).takeAlong(back).reshape<Shape>(intArrayOf(t, k, hd))
        return bmm(sel.reshape<Shape>(intArrayOf(t, 1, k)), yPairs).reshape(intArrayOf(t, hd))
    }

    /** Every expert on every token (bf16 products), weighted by the dense routing weights `[T, E]`. */
    private fun dense(x: Tracer<Shape>, wts: Tracer<Shape>, gu: Tracer<Shape>, dn: Tracer<Shape>): Tracer<Shape> {
        val xb = x.cast(BF16).reshape<Shape>(intArrayOf(1, t, hd)).broadcastTo<Shape>(intArrayOf(e, t, hd))
        val g = bmm(xb, gu).cast(F32)
        val y = bmm(swiglu(g, 2).cast(BF16), dn).cast(F32)
        val weighted = y * wts.transpose<Shape>(1, 0).reshape<Shape>(intArrayOf(e, t, 1)).broadcastTo(intArrayOf(e, t, hd))
        return weighted.sum(intArrayOf(0))
    }

    private fun bytes(n: Int, r: Random, values: ByteArray) = ByteArray(n) { values[r.nextInt(values.size)] }

    @Test
    fun moeVariants() {
        assumeTrue(System.getenv("TLALOC_INKLING_MOE_BENCH") == "1", "TLALOC_INKLING_MOE_BENCH not set")
        assumeTrue(TestBackend.pluginResolved, TestBackend.noPlugin)
        assumeTrue(TestBackend.deviceAvailable, TestBackend.noDevice)
        val r = Random(7)
        val codeVals = floatArrayOf(0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f).flatMap { listOf(it, -it) }.map { floatToF8e4m3fn(it) }.toByteArray()
        val scaleVals = (1..60).map { floatToF8e4m3fn(it / 512f) }.toByteArray()
        val x = FloatArray(t * hd) { r.nextFloat() - 0.5f }
        val idx = IntArray(t * k)
        val sel = FloatArray(t * k)
        val wts = FloatArray(t * e)
        for (row in 0 until t) {
            val chosen = (0 until e).shuffled(r).take(k)
            chosen.forEachIndexed { j, ex -> idx[row * k + j] = ex; sel[row * k + j] = 1f / k; wts[row * e + ex] = 1f / k }
        }
        val guCodes = bytes(e * hd * 2 * inter, r, codeVals)
        val guScales = bytes(e * hd / block * 2 * inter, r, scaleVals)
        val dnCodes = bytes(e * inter * hd, r, codeVals)
        val dnScales = bytes(e * inter / block * hd, r, scaleVals)
        val factor = FloatArray(e) { 0.01f + r.nextFloat() * 0.01f }

        fun f32(d: IntArray) = DTensor<Shape, DType>(HostF32Storage(FloatArray(0)), d, F32)
        fun i32(d: IntArray) = DTensor<Shape, DType>(HostI32Storage(IntArray(0)), d, I32)
        fun f8(d: IntArray) = DTensor<Shape, DType>(HostBytesStorage(ByteArray(0)), d, F8E4M3FN)
        fun bf(d: IntArray) = DTensor<Shape, DType>(HostBf16Storage(ShortArray(0)), d, BF16)
        val guD = intArrayOf(e, hd, 2 * inter)
        val guSD = intArrayOf(e, hd / block, 2 * inter)
        val dnD = intArrayOf(e, inter, hd)
        val dnSD = intArrayOf(e, inter / block, hd)

        PjrtSession(target = PjrtTarget.Cuda).use { s ->
            val xB = s.bufferFromHostF32(x, listOf(t, hd))
            val idxB = s.bufferFromHostI32(idx, listOf(t, k))
            val selB = s.bufferFromHostF32(sel, listOf(t, k))
            val wtsB = s.bufferFromHostF32(wts, listOf(t, e))
            val q = listOf(
                s.bufferFromHostBytes(guCodes, guD.toList(), F8E4M3FN), s.bufferFromHostBytes(guScales, guSD.toList(), F8E4M3FN),
                s.bufferFromHostF32(factor, listOf(e)),
                s.bufferFromHostBytes(dnCodes, dnD.toList(), F8E4M3FN), s.bufferFromHostBytes(dnScales, dnSD.toList(), F8E4M3FN),
                s.bufferFromHostF32(factor, listOf(e)),
            )
            val qSpecs = listOf(f8(guD), f8(guSD), f32(intArrayOf(e)), f8(dnD), f8(dnSD), f32(intArrayOf(e)))
            fun stacks(l: List<Tracer<Shape>>, at: Int) = InklingLoop.dequantize(InklingLoop.QuantizedExperts(l[at], l[at + 1], l[at + 2], block, BF16)) to
                InklingLoop.dequantize(InklingLoop.QuantizedExperts(l[at + 3], l[at + 4], l[at + 5], block, BF16))

            // The bf16 stacks, dequantized once (they are the inputs of the variants without dequantization).
            val deq = captureMulti(qSpecs, "deq", symbolic = true) { l -> stacks(l, 0).toList() }.toStablehlo()
            val (guB, dnB) = s.executeStablehlo(deq, q).let { it[0] to it[1] }

            fun time(name: String, mlir: String, inputs: List<PjrtBuffer>) {
                s.prepareStablehlo(mlir)
                s.executeStablehlo(mlir, inputs).forEach { it.close() }
                val ms = (0 until 5).map {
                    val t0 = System.nanoTime()
                    s.executeStablehlo(mlir, inputs).forEach { it.close() }
                    (System.nanoTime() - t0) / 1e6
                }.sorted()
                println("moe-bench t=$t $name: median ${"%.1f".format(ms[2])} ms (min ${"%.1f".format(ms[0])})")
            }
            val base = listOf(f32(intArrayOf(t, hd)), i32(intArrayOf(t, k)), f32(intArrayOf(t, k)))
            time("dequantize both stacks to bf16", deq, q)
            time("current: dequantize + ragged dots", captureMulti(base + qSpecs, "cur", symbolic = true) { l ->
                val (gu, dn) = stacks(l, 3)
                listOf(ragged(l[0], l[1], l[2], gu, dn))
            }.toStablehlo(), listOf(xB, idxB, selB) + q)
            time("ragged dots on bf16 stacks", captureMulti(base + listOf(bf(guD), bf(dnD)), "rag", symbolic = true) { l ->
                listOf(ragged(l[0], l[1], l[2], l[3], l[4]))
            }.toStablehlo(), listOf(xB, idxB, selB, guB, dnB))
            time("dense bf16 (every expert on every token)", captureMulti(listOf(f32(intArrayOf(t, hd)), f32(intArrayOf(t, e)), bf(guD), bf(dnD)), "dense", symbolic = true) { l ->
                listOf(dense(l[0], l[1], l[2], l[3]))
            }.toStablehlo(), listOf(xB, wtsB, guB, dnB))
            time("dequantize + dense in one program", captureMulti(listOf(f32(intArrayOf(t, hd)), f32(intArrayOf(t, e))) + qSpecs, "deqdense", symbolic = true) { l ->
                val (gu, dn) = stacks(l, 2)
                listOf(dense(l[0], l[1], gu, dn))
            }.toStablehlo(), listOf(xB, wtsB) + q)
            (listOf(xB, idxB, selB, wtsB, guB, dnB) + q).forEach { it.close() }
        }
    }

    /**
     * The gathered-experts product of a decode step (8 pairs) and a speculative block (64 pairs) on
     * the gate/up stack: InklingLoop's blockProduct (a partial product per block of 16, then the
     * scales) against one multiply-and-reduce over K (the codes read once, nothing in between).
     */
    @Test
    fun gatheredProducts() {
        assumeTrue(System.getenv("TLALOC_INKLING_MOE_BENCH") == "1", "TLALOC_INKLING_MOE_BENCH not set")
        assumeTrue(TestBackend.pluginResolved, TestBackend.noPlugin)
        assumeTrue(TestBackend.deviceAvailable, TestBackend.noDevice)
        val r = Random(5)
        val codeVals = floatArrayOf(0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f).flatMap { listOf(it, -it) }.map { floatToF8e4m3fn(it) }.toByteArray()
        val scaleVals = (1..60).map { floatToF8e4m3fn(it / 512f) }.toByteArray()
        val n = 2 * inter
        val codes = bytes(e * hd * n, r, codeVals)
        val scales = bytes(e * hd / block * n, r, scaleVals)
        val factor = FloatArray(e) { 0.01f + r.nextFloat() * 0.01f }
        fun f32(d: IntArray) = DTensor<Shape, DType>(HostF32Storage(FloatArray(0)), d, F32)
        fun i32(d: IntArray) = DTensor<Shape, DType>(HostI32Storage(IntArray(0)), d, I32)
        fun f8(d: IntArray) = DTensor<Shape, DType>(HostBytesStorage(ByteArray(0)), d, F8E4M3FN)
        PjrtSession(target = PjrtTarget.Cuda).use { s ->
            val cB = s.bufferFromHostBytes(codes, listOf(e, hd, n), F8E4M3FN)
            val sB = s.bufferFromHostBytes(scales, listOf(e, hd / block, n), F8E4M3FN)
            val fB = s.bufferFromHostF32(factor, listOf(e))
            for (pairs in listOf(8, 64)) {
                val x = FloatArray(pairs * hd) { r.nextFloat() - 0.5f }
                val idx = IntArray(pairs) { r.nextInt(e) }
                val xB = s.bufferFromHostF32(x, listOf(pairs, 1, hd))
                val iB = s.bufferFromHostI32(idx, listOf(1, pairs))
                val specs = listOf(f32(intArrayOf(pairs, 1, hd)), i32(intArrayOf(1, pairs)), f8(intArrayOf(e, hd, n)), f8(intArrayOf(e, hd / block, n)), f32(intArrayOf(e)))
                fun pick(t: Tracer<Shape>, i: Tracer<Shape>): Tracer<Shape> {
                    val d = t.dims
                    val rest = d.drop(1).fold(1) { a, b -> a * b }
                    return t.reshape<Shape>(intArrayOf(1, e, rest)).takeAlong(i).reshape(intArrayOf(pairs) + d.drop(1))
                }
                val partial = captureMulti(specs, "partial", symbolic = true) { l ->
                    val c = pick(l[2], l[1]); val sc = pick(l[3], l[1]); val f = pick(l[4].reshape(intArrayOf(e, 1)), l[1]).reshape<Shape>(intArrayOf(pairs))
                    val nb = hd / block
                    val xr = l[0].cast(BF16).cast(F32).reshape<Shape>(intArrayOf(pairs * nb, 1, block))
                    val part = bmm(xr, c.cast(F32).reshape<Shape>(intArrayOf(pairs * nb, block, n))).reshape<Shape>(intArrayOf(pairs, nb, n))
                    listOf((part * sc.cast(F32)).sum<Shape>(intArrayOf(1)) * f.reshape<Shape>(intArrayOf(pairs, 1)).broadcastTo(intArrayOf(pairs, n)))
                }.toStablehlo()
                val reduce = captureMulti(specs, "reduce", symbolic = true) { l ->
                    val c = pick(l[2], l[1]); val sc = pick(l[3], l[1]); val f = pick(l[4].reshape(intArrayOf(e, 1)), l[1]).reshape<Shape>(intArrayOf(pairs))
                    val nb = hd / block
                    val dims = intArrayOf(pairs, nb, block, n)
                    val xs = l[0].cast(BF16).cast(F32).reshape<Shape>(intArrayOf(pairs, nb, block, 1)).broadcastTo<Shape>(dims)
                    val ss = sc.cast(F32).reshape<Shape>(intArrayOf(pairs, nb, 1, n)).broadcastTo<Shape>(dims)
                    val prod = xs * c.cast(F32).reshape<Shape>(dims) * ss
                    listOf(prod.sum<Shape>(intArrayOf(1, 2)) * f.reshape<Shape>(intArrayOf(pairs, 1)).broadcastTo(intArrayOf(pairs, n)))
                }.toStablehlo()
                val ins = listOf(xB, iB, cB, sB, fB)
                val a = s.executeStablehlo(partial, ins).single().use { it.toFloatArray(pairs * n) }
                val b = s.executeStablehlo(reduce, ins).single().use { it.toFloatArray(pairs * n) }
                var worst = 0f; var big = 0f
                for (i in a.indices) { worst = maxOf(worst, kotlin.math.abs(a[i] - b[i])); big = maxOf(big, kotlin.math.abs(a[i])) }
                for ((name, prog) in listOf("blockProduct" to partial, "multiply-reduce" to reduce)) {
                    s.executeStablehlo(prog, ins).forEach { it.close() }
                    val ms = (0 until 7).map { val t0 = System.nanoTime(); s.executeStablehlo(prog, ins).forEach { it.close() }; (System.nanoTime() - t0) / 1e6 }.sorted()
                    println("moe-bench gathered $pairs pairs $name: median ${"%.2f".format(ms[3])} ms")
                }
                println("moe-bench gathered $pairs pairs: worst difference $worst of values up to $big")
                xB.close(); iB.close()
            }
            listOf(cB, sB, fB).forEach { it.close() }
        }
    }
}
