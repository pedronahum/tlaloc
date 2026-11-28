package io.tlaloc.nn

import io.tlaloc.autograd.Tracer
import io.tlaloc.autograd.argmax
import io.tlaloc.autograd.bmm
import io.tlaloc.autograd.broadcastTo
import io.tlaloc.autograd.cast
import io.tlaloc.autograd.concat
import io.tlaloc.autograd.constant
import io.tlaloc.autograd.div
import io.tlaloc.autograd.embedding
import io.tlaloc.autograd.matmul
import io.tlaloc.autograd.mean
import io.tlaloc.autograd.minus
import io.tlaloc.autograd.plus
import io.tlaloc.autograd.reshape
import io.tlaloc.autograd.sigmoid
import io.tlaloc.autograd.slice
import io.tlaloc.autograd.softmax
import io.tlaloc.autograd.sqrt
import io.tlaloc.autograd.step
import io.tlaloc.autograd.sum
import io.tlaloc.autograd.takeAlong
import io.tlaloc.autograd.tanh
import io.tlaloc.autograd.times
import io.tlaloc.autograd.transpose
import io.tlaloc.core.BF16
import io.tlaloc.core.F32
import io.tlaloc.core.I32
import io.tlaloc.core.Rank2
import io.tlaloc.core.Rank3
import io.tlaloc.core.Shape
import io.tlaloc.core.Sym
import kotlin.math.pow

/**
 * Inkling-2-Mini's draft model (`mtp.safetensors`, `mtp_config`): a DSpark block drafter. Its
 * context is four hidden states of the target per token ([taps]: the state entering layer
 * applications 5, 23 and 41 and the output of the final norm), mixed per layer; it drafts
 * [block] − 1 tokens at once from a block of the last accepted token and [block] − 1 mask
 * embeddings, through [layers] dense layers that attend the context and the whole block, then a
 * recurrent Markov head (`rnn_hidden`) that chains the drafts greedily.
 */
class InklingDSparkConfig(
    val layers: Int,
    val heads: Int,
    val kvHeads: Int,
    val headDim: Int,
    val hidden: Int,
    val intermediate: Int,
    val eps: Double,
    val local: Set<Int>,
    val window: Int,
    val block: Int,
    val markovRank: Int,
    val taps: List<Int>,
    val ropeTheta: Double,
) {
    init {
        require(taps.size == 4) { "inkling dspark: ${taps.size} target layers (fuse_weight mixes 4)" }
    }

    val kvDim: Int get() = kvHeads * headDim

    companion object {
        /** From `config.json`'s `mtp_config` (as a map). */
        fun fromJson(m: Map<String, Any?>): InklingDSparkConfig {
            fun int(k: String) = (m[k] as? Number)?.toInt() ?: error("mtp_config: no $k")
            require(m["markov_head_type"] == "rnn_hidden") { "mtp_config: markov_head_type ${m["markov_head_type"]} (rnn_hidden only)" }
            return InklingDSparkConfig(
                layers = int("num_hidden_layers"), heads = int("num_attention_heads"), kvHeads = int("num_key_value_heads"),
                headDim = int("head_dim"), hidden = int("hidden_size"), intermediate = int("intermediate_size"),
                eps = (m["rms_norm_eps"] as? Number)?.toDouble() ?: 1e-6,
                local = ((m["local_layer_ids"] as? List<*>) ?: emptyList<Any>()).map { (it as Number).toInt() }.toSet(),
                window = int("sliding_window_size"), block = int("block_size"), markovRank = int("markov_rank"),
                taps = (m["target_layer_ids"] as List<*>).map { (it as Number).toInt() },
                ropeTheta = (m["rope_theta"] as? Number)?.toDouble() ?: 1e6,
            )
        }
    }
}

object InklingDSpark {

    /**
     * The drafter's weights by checkpoint name (`layers.0.self_attn.q_proj.weight`, `mask_embed`,
     * ...); [linear] gives an `nn.Linear` weight as `[in, out]`. [FOLDED_HEAD] and [FOLDED_BIAS] are
     * the Markov head's output through the target's unembedding ([foldHead]).
     */
    interface Weights {
        fun tensor(name: String): Tracer<Shape>
        fun linear(name: String): Tracer<Shape>
    }

    /** `unembed · hidden_out` transposed, `[rank, V]` f32. */
    const val FOLDED_HEAD = "markov_head.folded_w"

    /** `unembed · hidden_out.bias`, `[V]` f32. */
    const val FOLDED_BIAS = "markov_head.folded_b"

    /** The `nn.Linear` weights (transposed to `[in, out]` when read). */
    fun isLinear(name: String): Boolean =
        name.endsWith("_proj.weight") || name.endsWith("_proj_ctx.weight") || name == "markov_head.hidden_out.weight"

    /**
     * The Markov head's output through the target's LM head: [FOLDED_HEAD] `(unembed · W)ᵀ` `[rank, V]`
     * and [FOLDED_BIAS] `unembed · b` `[V]`, for [unembed] `[V, H]` and `hidden_out` [w] `[H, rank]`
     * (as `[in, out]`: `[rank, H]`) and [b] `[H]`. Since the head is linear, `LM(h + W·l + b)` is
     * `LM(h) + Wᵀ-folded · l + folded b`: each chained draft reads `[rank, V]` instead of `[H, V]`.
     */
    fun foldHead(unembed: Tracer<Shape>, w: Tracer<Shape>, b: Tracer<Shape>): List<Tracer<Shape>> {
        val u = f32(unembed) // [V, H]
        val folded = mm(f32(w), u.transpose<Shape>(1, 0)) // [rank, H] · [H, V]
        val bias = mm(f32(b).reshape<Shape>(intArrayOf(1, u.dims[1])), u.transpose<Shape>(1, 0)).reshape<Shape>(intArrayOf(u.dims[0]))
        return listOf(folded, bias)
    }

    /**
     * RoPE tables for [rows] positions: cos and sin `[rows, headDim / 2]` (angles in f64, as
     * transformers computes `inv_freq` and the product before rounding).
     */
    fun ropeTables(c: InklingDSparkConfig, rows: Int): Pair<FloatArray, FloatArray> {
        val half = c.headDim / 2
        val cos = FloatArray(rows * half)
        val sin = FloatArray(rows * half)
        for (p in 0 until rows) for (i in 0 until half) {
            val a = p * (1.0 / c.ropeTheta.pow(2.0 * i / c.headDim))
            cos[p * half + i] = kotlin.math.cos(a).toFloat()
            sin[p * half + i] = kotlin.math.sin(a).toFloat()
        }
        return cos to sin
    }

    /**
     * The context keys and values of tokens with taps [taps] `[T, 4, H]` (in [InklingDSparkConfig.taps]
     * order) at positions [positions] (`[T]` f32): per drafter layer, K (normed per head and rotated)
     * and V, each `[T, kvHeads · headDim]` f32, in layer order (K₀, V₀, K₁, ...). [cos] and [sin] are
     * [ropeTables] as tracers.
     */
    fun contextKv(c: InklingDSparkConfig, taps: Tracer<Shape>, positions: Tracer<Shape>, cos: Tracer<Shape>, sin: Tracer<Shape>, w: Weights): List<Tracer<Shape>> {
        val t = taps.dims[0]
        val (rc, rs) = rows(cos, positions) to rows(sin, positions)
        val alpha = f32(w.tensor("fuse_weight")).softmax(1) // [rows, taps]
        val out = ArrayList<Tracer<Shape>>()
        for (l in 0 until c.layers) {
            val x = rms(c, mix(taps, alpha, l), f32(w.tensor("layers.$l.dflare_norm.weight")))
            val k = rms(c, mmW(x, w.linear("layers.$l.self_attn.k_proj_ctx.weight")).reshape(intArrayOf(t, c.kvHeads, c.headDim)), f32(w.tensor("layers.$l.self_attn.k_norm_ctx.weight")))
            out += rope(k, rc, rs).reshape(intArrayOf(t, c.kvDim))
            out += mmW(x, w.linear("layers.$l.self_attn.v_proj_ctx.weight"))
        }
        return out
    }

    /**
     * [InklingDSparkConfig.block] − 1 greedy drafts (`[block − 1]` I32) after the anchor [anchor]
     * (`[1]` I32, the last accepted token, at [anchorPos] `[1]` f32), whose target embedding
     * (normed as the target's input) is [anchorEmbedding] `[1, H]`. The context is [caches]
     * (per drafter layer K and V `[span, kvHeads · headDim]`, rows at their positions, read below
     * [anchorPos] only: rows from it on may be stale) and [prevTaps] `[1, 4, H]`, the taps of the
     * token before the anchor. [unembed] is the target's `[V, H]` (V unpadded).
     */
    fun draft(
        c: InklingDSparkConfig,
        anchor: Tracer<Shape>,
        anchorPos: Tracer<Shape>,
        anchorEmbedding: Tracer<Shape>,
        prevTaps: Tracer<Shape>,
        caches: List<Tracer<Shape>>,
        cos: Tracer<Shape>,
        sin: Tracer<Shape>,
        unembed: Tracer<Shape>,
        w: Weights,
    ): Tracer<Shape> {
        val b = c.block
        val hd = c.hidden
        val span = caches[0].dims[0]
        val g = c.heads / c.kvHeads
        val pos = bc(anchorPos.reshape<Shape>(intArrayOf(1)), intArrayOf(b)) + anchorPos.constant<Shape>(FloatArray(b) { it.toFloat() }, intArrayOf(b))
        val (rc, rs) = rows(cos, pos) to rows(sin, pos)
        // Key validity over the cache rows: below the anchor, and within the window before it in a local layer.
        val iota = anchorPos.constant<Shape>(FloatArray(span) { it.toFloat() }, intArrayOf(span))
        val p = bc(anchorPos.reshape<Shape>(intArrayOf(1)), intArrayOf(span))
        val below = (p - iota - const(anchorPos, 0.5f, intArrayOf(span))).step()
        val inWindow = (iota - p + const(anchorPos, c.window + 0.5f, intArrayOf(span))).step()
        fun maskOf(valid: Tracer<Shape>): Tracer<Shape> {
            val full = concat<Shape>(listOf(valid, const(anchorPos, 1f, intArrayOf(b))), 0) // the block: every slot
            return (const(anchorPos, 1f, intArrayOf(span + b)) - full) * const(anchorPos, -1e30f, intArrayOf(span + b))
        }
        val masks = mapOf(false to maskOf(below), true to maskOf(below * inWindow))

        var x = concat<Shape>(listOf(f32(anchorEmbedding), bc(f32(w.tensor("mask_embed")).reshape<Shape>(intArrayOf(1, hd)), intArrayOf(b - 1, hd))), 0) // [B, H]
        for (l in 0 until c.layers) {
            fun n(rest: String) = f32(w.tensor("layers.$l.$rest"))
            fun lin(v: Tracer<Shape>, rest: String) = mmW(v, w.linear("layers.$l.$rest"))
            val a = rms(c, x, n("input_layernorm.weight"))
            val q = rope(rms(c, lin(a, "self_attn.q_proj.weight").reshape(intArrayOf(b, c.heads, c.headDim)), n("self_attn.q_norm.weight")), rc, rs)
            val k = rope(rms(c, lin(a, "self_attn.k_proj.weight").reshape(intArrayOf(b, c.kvHeads, c.headDim)), n("self_attn.k_norm.weight")), rc, rs)
            val v = lin(a, "self_attn.v_proj.weight").reshape<Shape>(intArrayOf(b, c.kvHeads, c.headDim))
            val keys = concat<Shape>(listOf(f32(caches[2 * l]).reshape(intArrayOf(span, c.kvHeads, c.headDim)), k), 0).transpose<Shape>(1, 0, 2) // [kv, n, d]
            val vals = concat<Shape>(listOf(f32(caches[2 * l + 1]).reshape(intArrayOf(span, c.kvHeads, c.headDim)), v), 0).transpose<Shape>(1, 0, 2)
            // Query head h reads key head h / g: [B, kv, g, d] -> [kv, g·B, d].
            val qg = q.reshape<Shape>(intArrayOf(b, c.kvHeads, g, c.headDim)).transpose<Shape>(1, 2, 0, 3).reshape<Shape>(intArrayOf(c.kvHeads, g * b, c.headDim))
            val nk = span + b
            val s = bmm(qg, keys.transpose<Shape>(0, 2, 1)) * const(anchorPos, (1.0 / kotlin.math.sqrt(c.headDim.toDouble())).toFloat(), intArrayOf(c.kvHeads, g * b, nk)) +
                bc(masks.getValue(l in c.local).reshape<Shape>(intArrayOf(1, 1, nk)), intArrayOf(c.kvHeads, g * b, nk))
            val o = bmm(s.softmax(2), vals) // [kv, g·B, d]
                .reshape<Shape>(intArrayOf(c.kvHeads, g, b, c.headDim)).transpose<Shape>(2, 0, 1, 3).reshape<Shape>(intArrayOf(b, c.heads * c.headDim))
            x = x + lin(o, "self_attn.o_proj.weight")
            val m = rms(c, x, n("post_attention_layernorm.weight"))
            val gate = lin(m, "mlp.gate_proj.weight")
            x = x + mmW(gate * gate.sigmoid() * lin(m, "mlp.up_proj.weight"), w.linear("layers.$l.mlp.down_proj.weight"))
        }
        val h = rms(c, x, f32(w.tensor("norm.weight"))) // [B, H]
        val hs = h.slice<Shape>(1, b, 0) // the drafts' slots
        val base = mmW(hs, unembed.transpose<Shape>(1, 0)) // [B − 1, V]
        val alpha = f32(w.tensor("fuse_weight")).softmax(1)
        val f = rms(c, mix(prevTaps, alpha, 3), f32(w.tensor("markov_head.dflare_norm.weight"))) // [1, H]
        val r = c.markovRank
        val w1 = w.tensor("markov_head.markov_w1.weight")
        val rnn = w.linear("markov_head.rnn_proj.weight") // [2r + 2H, 3r]
        val rnnB = f32(w.tensor("markov_head.rnn_proj.bias")).reshape<Shape>(intArrayOf(1, 3 * r))
        val folded = f32(w.tensor(FOLDED_HEAD))
        val foldedB = f32(w.tensor(FOLDED_BIAS)).reshape<Shape>(intArrayOf(1, folded.dims[1]))
        var state = const(anchorPos, 0f, intArrayOf(1, r))
        var prev = anchor.reshape<Shape>(intArrayOf(1))
        val drafts = ArrayList<Tracer<Shape>>()
        for (i in 0 until b - 1) {
            val inp = concat<Shape>(listOf(state, f32(w1.embedding<Shape>(prev)).reshape(intArrayOf(1, r)), hs.slice(i, i + 1, 0), f), 1)
            val gg = mmW(inp, rnn) + rnnB
            val z = gg.slice<Shape>(0, r, 1).sigmoid()
            val cand = gg.slice<Shape>(r, 2 * r, 1).tanh()
            state = cand + z * (state - cand)
            val latent = gg.slice<Shape>(2 * r, 3 * r, 1).tanh()
            val logits = base.slice<Shape>(i, i + 1, 0) + mm(latent, folded) + foldedB
            prev = logits.argmax(1) // [1] I32
            drafts += prev.cast(F32)
        }
        return concat<Shape>(drafts, 0).cast(I32)
    }

    /** Row [l] of softmax(fuse_weight) over the taps of [taps] `[T, 4, H]`: `[T, H]`. */
    private fun mix(taps: Tracer<Shape>, alpha: Tracer<Shape>, l: Int): Tracer<Shape> {
        val (t, n, hd) = Triple(taps.dims[0], taps.dims[1], taps.dims[2])
        val a = alpha.slice<Shape>(l, l + 1, 0).reshape<Shape>(intArrayOf(1, n, 1))
        return (f32(taps) * bc(a, intArrayOf(t, n, hd))).sum(intArrayOf(1))
    }

    /** Rows of a `[R, D]` table at [positions] (`[T]` f32): `[T, D]`. */
    private fun rows(table: Tracer<Shape>, positions: Tracer<Shape>): Tracer<Shape> {
        val t = positions.dims[0]
        return table.reshape<Shape>(intArrayOf(1, table.dims[0], table.dims[1])).takeAlong(positions.cast(I32).reshape<Shape>(intArrayOf(1, t)))
            .reshape(intArrayOf(t, table.dims[1]))
    }

    /** NeoX RoPE (rotate the two halves) of [x] `[T, heads, d]` with [cos], [sin] `[T, d / 2]`. */
    private fun rope(x: Tracer<Shape>, cos: Tracer<Shape>, sin: Tracer<Shape>): Tracer<Shape> {
        val (t, nh, d) = Triple(x.dims[0], x.dims[1], x.dims[2])
        val half = d / 2
        val dims = intArrayOf(t, nh, half)
        val c = bc(cos.reshape<Shape>(intArrayOf(t, 1, half)), dims)
        val s = bc(sin.reshape<Shape>(intArrayOf(t, 1, half)), dims)
        val a = x.slice<Shape>(0, half, 2)
        val bb = x.slice<Shape>(half, d, 2)
        return concat(listOf(a * c - bb * s, a * s + bb * c), 2)
    }

    /** RMS over the last axis times [gain] (`[D]`), as transformers' RMSNorm in f32. */
    private fun rms(c: InklingDSparkConfig, x: Tracer<Shape>, gain: Tracer<Shape>): Tracer<Shape> {
        val last = x.rank - 1
        val keep = x.dims.copyOf().also { it[last] = 1 }
        val ms = (x * x).mean<Shape>(intArrayOf(last)).reshape<Shape>(keep)
        val inv = bc((ms + const(x, c.eps.toFloat(), keep)).sqrt(), x.dims)
        return x / inv * bc(gain, x.dims)
    }

    private fun f32(x: Tracer<Shape>): Tracer<Shape> = if (x.dtype == BF16) x.cast(F32) else x

    private fun bc(x: Tracer<*>, dims: IntArray): Tracer<Shape> = x.broadcastTo(dims)

    private fun const(anchor: Tracer<*>, v: Float, dims: IntArray): Tracer<Shape> =
        anchor.constant<Shape>(floatArrayOf(v), IntArray(dims.size) { 1 }).broadcastTo(dims)

    @Suppress("UNCHECKED_CAST")
    private fun mm(a: Tracer<*>, b: Tracer<*>): Tracer<Shape> =
        ((a as Tracer<Rank2<Sym, Sym>>) matmul (b as Tracer<Rank2<Sym, Sym>>)) as Tracer<Shape>

    @Suppress("UNCHECKED_CAST")
    private fun bmm(a: Tracer<*>, b: Tracer<*>): Tracer<Shape> =
        ((a as Tracer<Rank3<Sym, Sym, Sym>>) bmm (b as Tracer<Rank3<Sym, Sym, Sym>>)) as Tracer<Shape>

    /** `x @ W`, in bf16 when W is (x rounded to bf16, the product widened), as InklingLoop's. */
    private fun mmW(x: Tracer<Shape>, wt: Tracer<Shape>): Tracer<Shape> =
        if (wt.dtype == BF16) f32(mm(x.cast(BF16), wt)) else mm(x, wt)
}

/**
 * The draft model's side of a chunk or a speculative round ([InklingLoop.batchChunk],
 * [InklingLoop.speculativeRound]): its context pools (per drafter layer K and V, each
 * `[numSlots, ctx, kvHeads · headDim]`, laid out as the target's caches), [InklingDSpark.ropeTables]
 * rows for every position plus a block, and its weights.
 */
class InklingDraftInputs(
    val config: InklingDSparkConfig,
    val pools: List<Tracer<Shape>>,
    val cos: Tracer<Shape>,
    val sin: Tracer<Shape>,
    val weights: InklingDSpark.Weights,
) {
    init {
        require(pools.size == 2 * config.layers) { "InklingDraftInputs: ${pools.size} pools for ${config.layers} layers (K and V each)" }
    }

    companion object {
        /** The dims of the draft model's pools for [numSlots] slots of [ctx] rows. */
        fun poolDims(c: InklingDSparkConfig, ctx: Int, numSlots: Int): List<IntArray> = List(2 * c.layers) { intArrayOf(numSlots, ctx, c.kvDim) }
    }
}
