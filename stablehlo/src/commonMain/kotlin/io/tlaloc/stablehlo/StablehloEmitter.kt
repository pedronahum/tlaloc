package io.tlaloc.stablehlo

import io.tlaloc.core.BF16
import io.tlaloc.core.Bool
import io.tlaloc.core.F8E4M3FN
import io.tlaloc.core.F8E4M3FN_MAX
import io.tlaloc.core.F32
import io.tlaloc.core.F64
import io.tlaloc.core.I32
import io.tlaloc.core.I64
import io.tlaloc.core.I8
import io.tlaloc.ir.AllReduceAttrs
import io.tlaloc.ir.DxirBlock
import io.tlaloc.ir.DxirBlockArg
import io.tlaloc.ir.DxirCall
import io.tlaloc.ir.DxirConst
import io.tlaloc.ir.DxirFunction
import io.tlaloc.ir.DxirModule
import io.tlaloc.ir.DxirNode
import io.tlaloc.ir.DxirOp
import io.tlaloc.ir.DxirOpResult
import io.tlaloc.ir.DxirParam
import io.tlaloc.ir.DxirRegion
import io.tlaloc.ir.DxirSharding
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.OpKind
import io.tlaloc.ir.DequantizeKvAttrs
import io.tlaloc.ir.KvCacheWriteAttrs
import io.tlaloc.ir.CausalConv1dAttrs
import io.tlaloc.ir.GatedDeltaRuleAttrs
import io.tlaloc.ir.IndexerTopkAttrs
import io.tlaloc.ir.NgramHashAttrs
import io.tlaloc.ir.SampleTokensAttrs
import io.tlaloc.ir.MoeExpertsAttrs
import io.tlaloc.ir.Nvfp4MatmulAttrs
import io.tlaloc.ir.Nvfp4EmbeddingAttrs
import io.tlaloc.ir.PagedAttentionAttrs
import io.tlaloc.ir.recognizer.kernel.KernelDescriptor
import io.tlaloc.ir.MosaicKernelAttrs

/**
 * The module as StableHLO text.
 *
 * [outputAliases] maps a function name to the parameters its results are
 * written over: parameter index to result index. Each pair is emitted as the
 * parameter's `tf.aliasing_output` attribute, which XLA reads as an
 * input-output alias. A runtime that donates such a parameter's buffer gets
 * the result in the same device memory, so state carried from one execution
 * to the next (a KV pool) is updated in place instead of copied. A runtime
 * that does not donate it gets a copy, and the same values.
 *
 * `@JvmOverloads` keeps the one-argument JVM signature that alpha02 callers
 * were compiled against.
 */
@kotlin.jvm.JvmOverloads
fun DxirModule.toStablehlo(outputAliases: Map<String, Map<Int, Int>> = emptyMap()): String = buildString {
    val unknown = outputAliases.keys - functions.map { it.name }.toSet()
    require(unknown.isEmpty()) {
        "toStablehlo: output aliases name ${unknown.sorted()}, which the module does not define"
    }
    appendLine("module {")
    // Aggregate meshes: module-level + any declared per-function. SDY requires them
    // at module scope; our DxirBuilder places them per-function by default.
    val allMeshes = (meshes + functions.flatMap { it.meshes }).distinctBy { it.name }
    allMeshes.forEach { mesh -> appendLine("  " + mesh.toSdyDecl()) }
    if (allMeshes.isNotEmpty() && functions.isNotEmpty()) appendLine()
    functions.forEachIndexed { i, fn ->
        if (i > 0) appendLine()
        append(fn.toStablehlo(indent = "  ", outputAliases = outputAliases[fn.name].orEmpty()))
    }
    append("}")
    appendLine()
}

/**
 * The function as StableHLO text. [outputAliases] maps a parameter index to
 * the index of the result written over it (see [DxirModule.toStablehlo]);
 * each result is written over at most one parameter, of the same type.
 * `@JvmOverloads` keeps the `(function, indent)` JVM signature of alpha02.
 */
@kotlin.jvm.JvmOverloads
fun DxirFunction.toStablehlo(indent: String = "", outputAliases: Map<Int, Int> = emptyMap()): String =
    StablehloEmitter(this, indent, outputAliases).emit()

/**
 * The widest key block, in positions, of the blockwise PAGED_ATTENTION form
 * (see StablehloEmitter.emitBlockwisePagedAttention).
 */
internal const val BLOCKWISE_KEY_POSITIONS: Int = 2048

/** Below this many positions per key block the one-pass form is kept. */
internal const val BLOCKWISE_MIN_KEY_POSITIONS: Int = 256

/**
 * The fewest rows sharing a table for which the blockwise form is used: it
 * bounds the memory of a prefill chunk's scores, and its loop over key blocks
 * pays a host round trip per block. A speculative verify step (the pending
 * token and a few drafts per sequence, and the MTP head's pass over them)
 * keeps the one-pass form.
 */
internal const val BLOCKWISE_MIN_ROWS: Int = 8

/** Positions per context slice of the fused paged-attention kernel (one block of threads each). */
internal const val FUSED_PAGED_SLICE: Int = 256

/** The most query vectors per table and KV head (rows per table x group) the fused kernel holds (its kMaxQueries). */
internal const val FUSED_PAGED_MAX_QUERIES: Int = 64

/** The head dim of the kernel's prefill form, for more query vectors than [FUSED_PAGED_MAX_QUERIES] (e4m3fn pools). */
internal const val FUSED_PREFILL_HEAD_DIM: Int = 256

/**
 * The dot algorithm of the paged attention dots: f32 operands, f32 products
 * and f32 sums, the arithmetic `precision = HIGHEST` asks for. Spelled as an
 * algorithm, XLA may run it as its own f32 GEMM instead of a cuBLAS SIMT
 * kernel, which on the GB10 is about 1.3 times faster for prefill shapes and
 * 2.5 times for decode; neither form rounds an operand to TF32 or bf16.
 */
/**
 * The most (row, expert) pairs MOE_EXPERTS runs in its gathered, loop-free
 * form (decode, and speculative verify steps). One Qwen3.6-35B-A3B layer on
 * the GB10, gathered against the tiled loop: 1.3 against 1.4 ms at 4 rows (32
 * pairs), 4.6 against 6.5 ms at 16 rows (128 pairs, four sequences verifying 3
 * drafts), 5.4 against 7.9 ms at 20 rows (the MTP head's pass over them).
 */
internal const val MOE_GATHER_PAIRS: Int = 160

/** The K per block of tlaloc_fp4_gemm for M rows (fp4::Chunk): its partial sums are `[ceil(K / chunk), M, N]`. */
internal fun fp4GemmChunk(m: Int): Int = if (m <= 8) 2048 else 1024

/** The most tokens per row GATED_DELTA_RULE runs as tlaloc_gated_delta (decode and verify steps). */
internal const val FUSED_GDR_MAX_TOKENS: Int = 8

/** Tokens per chunk of the chunked GATED_DELTA_RULE form (FLA's and transformers' 64). */
internal const val GDN_CHUNK: Int = 64

internal const val F32_DOT_ALGORITHM: String =
    ", algorithm = <lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, " +
        "lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, " +
        "allow_imprecise_accumulation = false>"

/** Tensor-core TF32 dot algorithm for long-chunk GDN prefill (t >= 128): 10-bit mantissa, f32 accumulation. */
internal const val TF32_DOT_ALGORITHM: String =
    ", algorithm = <lhs_precision_type = tf32, rhs_precision_type = tf32, accumulation_type = f32, " +
        "lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, " +
        "allow_imprecise_accumulation = false>"

internal class StablehloEmitter(
    private val fn: DxirFunction,
    private val indent: String,
    private val outputAliases: Map<Int, Int> = emptyMap(),
) {

    init {
        for ((p, r) in outputAliases) {
            require(p in fn.params.indices) {
                "toStablehlo: @${fn.name} has ${fn.params.size} parameters; an output alias names parameter $p"
            }
            require(r in fn.returns.indices) {
                "toStablehlo: @${fn.name} has ${fn.returns.size} results; parameter $p is aliased to result $r"
            }
            require(fn.params[p].type == fn.returns[r].type) {
                "toStablehlo: @${fn.name} aliases parameter $p (${fn.params[p].type.toMlir()}) to result " +
                    "$r (${fn.returns[r].type.toMlir()}); a result can only be written over a parameter " +
                    "of its own type"
            }
        }
        val twice = outputAliases.values.groupBy { it }.filterValues { it.size > 1 }.keys
        require(twice.isEmpty()) {
            "toStablehlo: @${fn.name} writes result(s) ${twice.sorted()} over more than one parameter"
        }
    }

    private val out = StringBuilder()
    /**
     * SSA names per dxir id. Single-result ops store `listOf(name)`; multi-result ops
     * store one entry per result (indexed by [DxirOpResult.index]).
     */
    private val ssa = HashMap<Int, List<String>>()
    private var nextSynth: Int = run {
        val maxDxirId = (fn.params + fn.body).maxOfOrNull { it.id } ?: -1
        maxDxirId + 1
    }

    /** Resolve an operand reference to its emitted SSA name. Handles DxirOpResult. */
    private fun ref(node: DxirNode): String = when (node) {
        is DxirOpResult -> ssa[node.source.id]?.getOrNull(node.index)
            ?: error("no SSA for result ${node.source.id}#${node.index}")
        else -> ssa[node.id]?.singleOrNull()
            ?: error("no single-result SSA for dxir id ${node.id}")
    }

    fun emit(): String {
        // A parameter's sharding is an argument attribute (`#sdy.sharding`, as JAX writes
        // in_shardings); its mesh is declared at module scope. A function emitted on its own
        // (no indent: not inside DxirModule.toStablehlo, which declares the meshes itself)
        // declares its meshes before it, in the implicit module.
        if (indent.isEmpty()) fn.meshes.forEach { out.appendLine(it.toSdyDecl()) }
        val paramList = fn.params.withIndex().joinToString(", ") { (i, p) ->
            ssa[p.id] = listOf("%${p.id}")
            val attrs = listOfNotNull(
                p.sharding?.let { "sdy.sharding = #sdy.sharding${it.toSdyAttr()}" },
                outputAliases[i]?.let { "tf.aliasing_output = $it : i32" },
            )
            val dict = if (attrs.isEmpty()) "" else attrs.joinToString(", ", " {", "}")
            "%${p.id}: ${p.type.toMlir()}$dict"
        }
        // A result returned through a SHARD_CONSTRAINT carries its sharding as a result
        // attribute, as JAX writes out_shardings. Without it XLA:TPU lays a donated
        // parameter's shard out differently from the result it aliases, and refuses the alias.
        val retShardings = fn.returns.map { r -> (r as? DxirOp)?.takeIf { it.op == OpKind.SHARD_CONSTRAINT }?.sharding }
        val retTypeList = fn.returns.withIndex().joinToString(", ") { (i, r) ->
            r.type.toMlir() + (retShardings[i]?.let { " {sdy.sharding = #sdy.sharding${it.toSdyAttr()}}" } ?: "")
        }
        // MLIR requires parens around multi-result or attributed func return types; a single plain one is bare.
        val funcRetTypes = if (fn.returns.size == 1 && retShardings.single() == null) retTypeList else "($retTypeList)"
        out.appendLine("${indent}func.func @${fn.name}($paramList) -> $funcRetTypes {")
        val step = "$indent  "

        for (node in fn.body) {
            when (node) {
                is DxirParam -> error("DxirParam should not appear in function body")
                is DxirConst -> emitConst(step, node)
                is DxirOp -> emitOp(step, node)
                is DxirCall -> error("DxirCall lowering not yet supported")
                is DxirOpResult -> error("DxirOpResult should not appear in function body")
                is DxirBlockArg -> error("DxirBlockArg should not appear in function body")
            }
        }

        val returnIds = fn.returns.joinToString(", ") { ref(it) }
        // `return` statement uses bare type list regardless of count.
        out.appendLine("${step}return $returnIds : ${fn.returns.joinToString(", ") { it.type.toMlir() }}")
        out.appendLine("${indent}}")
        val text = out.toString()
        text.lineSequence().firstOrNull { "stablehlo.custom_call" in it && "operand_layouts" !in it }?.let {
            error("custom_call without operand_layouts / result_layouts (XLA may hand it a column-major operand): ${it.trim()}")
        }
        return text
    }

    private fun emitConst(step: String, node: DxirConst) {
        val name = "%${node.id}"
        ssa[node.id] = listOf(name)
        val literal = when (val v = node.value) {
            // A non-finite scalar as its bit pattern: MLIR takes no `-Infinity` or `NaN` literal.
            is Float -> if (v.isFinite()) v.toString() else nonFiniteLiteral(v.toDouble(), node.type.dtype)
            is Double -> if (v.isFinite()) v.toString() else nonFiniteLiteral(v, node.type.dtype)
            is Int -> v.toString()
            is Long -> v.toString()
            // §0.4.73 — rank-N const carries a FloatArray (§0.4.71 Capture fix,
            // §0.4.72 DxirInterpreter fix). Format as a nested dense literal
            // matching the declared type's dims. Rank-0 literal goes through
            // the Float/Double arms above because the scalar capture path uses
            // `e.value[0]` directly; FloatArray here is strictly rank ≥ 1.
            // §0.4.400 — integer-typed rank-N consts (embedding index vectors in
            // gradient graphs) format as integer literals; the FloatArray is just
            // the dxir const carrier.
            is FloatArray ->
                if (node.type.dtype is I32 || node.type.dtype is I64) {
                    denseIntFromArray(v, node.type.dims)
                } else {
                    denseFromArray(v, node.type.dims, node.type.dtype)
                }
            // An F64 rank-N constant: every digit of each Double is printed.
            is DoubleArray -> denseFromDoubleArray(v, node.type.dims)
            else -> error("non-numeric DxirConst value: $v (${v::class.simpleName})")
        }
        out.appendLine("$step$name = stablehlo.constant dense<$literal> : ${node.type.toMlir()}")
    }

    /** [v] (an infinity or NaN) as the hex bit pattern of [dtype]. */
    private fun nonFiniteLiteral(v: Double, dtype: io.tlaloc.core.DType): String = when (dtype) {
        is F64 -> "0x%016X".format(v.toRawBits())
        is F32 -> "0x%08X".format(v.toFloat().toRawBits())
        is io.tlaloc.core.BF16 -> "0x%04X".format(v.toFloat().toRawBits() ushr 16)
        else -> error("StablehloEmitter: a non-finite constant $v of ${dtype.name} has no literal here")
    }

    private fun emitOp(step: String, node: DxirOp) {
        val name = "%${node.id}"
        val outType = node.type.toMlir()
        val ops = node.operands.map { ref(it) }

        when (node.op) {
            // Elementwise unary — output type matches input type
            OpKind.NEG -> unary(step, name, "stablehlo.negate", ops[0], outType)
            OpKind.ABS -> unary(step, name, "stablehlo.abs", ops[0], outType)
            OpKind.EXP -> unary(step, name, "stablehlo.exponential", ops[0], outType)
            OpKind.LOG -> unary(step, name, "stablehlo.log", ops[0], outType)
            OpKind.SIN -> unary(step, name, "stablehlo.sine", ops[0], outType)
            OpKind.COS -> unary(step, name, "stablehlo.cosine", ops[0], outType)
            // §0.4.395 — Phase C2 trig tails. `stablehlo.tan` is a first-class op
            // (StableHLO ≥ 1.7 moved it in from CHLO; certified against the
            // GB10's XLA in PjrtTanAtanSmokeTest). StableHLO has no unary atan,
            // so ATAN emits as `atan2(x, splat 1.0)` — exact on the whole real
            // line since atan2(y, 1) ≡ atan(y).
            OpKind.TAN -> unary(step, name, "stablehlo.tan", ops[0], outType)
            OpKind.ATAN -> emitAtan(step, name, ops[0], node.type)
            OpKind.EXPM1 -> unary(step, name, "stablehlo.exponential_minus_one", ops[0], outType)
            OpKind.LOG1P -> unary(step, name, "stablehlo.log_plus_one", ops[0], outType)
            // §0.4.402 — Phase C1 special functions, through the CHLO dialect:
            // StableHLO has no lgamma/digamma but its sibling CHLO does, and the
            // XLA PJRT compile path parses + legalizes CHLO (the same route JAX
            // uses; certified against the GB10 in PjrtLgammaDigammaSmokeTest).
            // CHLO unary elementwise assembly is `chlo.op %x : t -> t`. TRIGAMMA
            // has no dedicated CHLO op and emits as `chlo.polygamma(splat 1.0, x)`
            // — generic MLIR form, since only that spelling is smoke-certified.
            OpKind.LGAMMA -> chloUnary(step, name, "chlo.lgamma", ops[0], outType)
            OpKind.DIGAMMA -> chloUnary(step, name, "chlo.digamma", ops[0], outType)
            OpKind.TRIGAMMA -> emitPolygamma(step, name, ops[0], node.type, order = 1)
            // §0.4.405 — general polygamma: same generic-form spelling with the
            // literal `order` attr splatted as the float order operand.
            OpKind.POLYGAMMA -> emitPolygamma(
                step, name, ops[0], node.type,
                order = (node.attrs["order"] as? Number)?.toInt()
                    ?: error("POLYGAMMA is missing its integer 'order' attr"),
            )
            OpKind.SQRT -> unary(step, name, "stablehlo.sqrt", ops[0], outType)
            OpKind.RSQRT -> unary(step, name, "stablehlo.rsqrt", ops[0], outType)
            OpKind.TANH -> unary(step, name, "stablehlo.tanh", ops[0], outType)
            OpKind.SIGMOID -> unary(step, name, "stablehlo.logistic", ops[0], outType)
            // §0.4.393 — SIGN was the one user-reachable kind with no emitter arm:
            // `ops.sign` is in the FIR unary map, and the MAX/MIN reduction rule
            // builds its extremum indicator as `1 - sign(y − x)`, so `grad { x.max(0)
            // .sum() }` could not be emitted. StableHLO's `sign` matches the
            // interpreter's ±1/0 convention; the only divergence is the sign bit of
            // zero for a −0.0 input (spec: −0.0, interpreter: 0.0), which is
            // unobservable here since every consumer compares or subtracts it.
            OpKind.SIGN -> unary(step, name, "stablehlo.sign", ops[0], outType)

            // Elementwise binary. §0.4.277 — operand shapes may differ from
            // the result type (NumPy-style broadcast). StableHLO requires
            // both operands to match the result type, so we inject an
            // explicit `broadcast_in_dim` whenever an operand needs widening.
            OpKind.ADD -> binary(step, name, "stablehlo.add", ops[0], ops[1], node.operands[0].type, node.operands[1].type, node.type)
            OpKind.SUB -> binary(step, name, "stablehlo.subtract", ops[0], ops[1], node.operands[0].type, node.operands[1].type, node.type)
            OpKind.MUL -> binary(step, name, "stablehlo.multiply", ops[0], ops[1], node.operands[0].type, node.operands[1].type, node.type)
            OpKind.DIV -> binary(step, name, "stablehlo.divide", ops[0], ops[1], node.operands[0].type, node.operands[1].type, node.type)
            OpKind.POW -> binary(step, name, "stablehlo.power", ops[0], ops[1], node.operands[0].type, node.operands[1].type, node.type)

            // Type conversion
            OpKind.CAST -> emitCast(step, name, ops[0], node.operands[0].type, node.type)

            // Shape ops
            OpKind.RESHAPE -> emitReshape(step, name, ops[0], node.operands[0].type, node.type)
            OpKind.TRANSPOSE -> emitTranspose(step, name, ops[0], node, node.operands[0].type)
            // Dense linear algebra (rank 2).
            OpKind.CHOLESKY -> emitCholesky(step, name, ops[0], node)
            OpKind.TRIANGULAR_SOLVE -> emitTriangularSolve(step, name, ops[0], ops[1], node)
            OpKind.SOLVE -> emitSolve(step, name, ops[0], ops[1], node)
            OpKind.DET -> emitDet(step, name, ops[0], node)
            OpKind.QR_Q, OpKind.QR_R -> emitQr(step, name, ops[0], node)
            OpKind.EIGH_W, OpKind.EIGH_V -> emitEigh(step, name, ops[0], node)
            OpKind.TRIANGLE -> emitTriangle(
                step, name, ops[0], node.type,
                linalgScale(node, "lower"), linalgScale(node, "diagonal"), linalgScale(node, "upper"),
            )
            // §0.4.396 — REVERSE (flip along literal axes, Phase C3).
            OpKind.REVERSE -> emitReverse(step, name, ops[0], node, node.operands[0].type)
            OpKind.BROADCAST -> emitBroadcast(step, name, ops[0], node, node.operands[0].type)
            OpKind.CONCAT -> emitConcat(step, name, ops, node)
            OpKind.SLICE -> emitSlice(step, name, ops[0], node, node.operands[0].type)
            // §0.4.360 — shape-plumbing activation.
            OpKind.WHERE -> emitWhere(step, name, ops, node)
            OpKind.COMPARE -> emitCompare(step, name, ops, node)
            OpKind.PAD -> emitPad(step, name, ops[0], node, node.operands[0].type)

            // Composite lowerings
            OpKind.RELU -> emitRelu(step, name, ops[0], node.type)
            OpKind.STEP -> emitStep(step, name, ops[0], node.type)
            OpKind.SILU -> emitSilu(step, name, ops[0], node.type)
            OpKind.GELU -> emitGelu(step, name, ops[0], node.type)
            OpKind.SOFTMAX -> emitSoftmax(step, name, ops[0], node, node.operands[0].type)
            OpKind.LOG_SOFTMAX -> emitLogSoftmax(step, name, ops[0], node, node.operands[0].type)
            OpKind.SOFT_CROSS_ENTROPY -> emitSoftCrossEntropy(step, name, ops[0], ops[1], node)
            OpKind.TOP_K -> {
                val k = (node.attrs["k"] as? Number)?.toInt() ?: error("TOP_K is missing its 'k' attr")
                val inT = node.operands[0].type
                val valuesT = DxirType(inT.dtype, inT.dims.dropLast(1) + k).toMlir()
                out.appendLine("$step$name:2 = chlo.top_k(${ops[0]}, k = $k) : ${inT.toMlir()} -> ($valuesT, ${node.type.toMlir()})")
                ssa[node.id] = listOf("$name#1")
            }
            OpKind.TAKE_ALONG -> emitTakeAlong(step, name, ops[0], ops[1], node)
            OpKind.TAKE_ALONG_GRAD -> emitTakeAlongGrad(step, name, ops[0], ops[1], node)
            OpKind.LOGSUMEXP -> emitLogsumexp(step, name, ops[0], node, node.operands[0].type, node.type)
            OpKind.LAYERNORM -> emitLayerNorm(step, name, ops[0], node, node.operands[0].type)
            OpKind.RMSNORM -> emitRmsNorm(step, name, ops[0], node, node.operands[0].type)
            OpKind.SUM -> emitReduce(
                step, name, ops[0], node.operands[0].type, node.type,
                reducer = "stablehlo.add", initLiteral = "0.0",
                dims = readReductionDims(node, node.operands[0].type),
            )
            OpKind.MEAN -> emitReduceMean(
                step, name, ops[0], node.operands[0].type, node.type,
                dims = readReductionDims(node, node.operands[0].type),
            )
            // §0.4.373 — SUM_TO (numpy unbroadcast): reduce operand[0] to the
            // template (operand[1]) shape. Reduce axes derived from the concrete
            // operand dims (at emit time dims are concrete, never sentinels).
            OpKind.SUM_TO -> emitSumTo(
                step, name, ops[0], node.operands[0].type, node.operands[1].type,
            )
            // §0.4.399 — BROADCAST_LIKE (broadcast-to-template): SUM_TO's forward
            // twin and VJP. Emit-time dims are concrete, so it folds to a static
            // broadcast_in_dim; the template's SSA value goes unreferenced.
            OpKind.BROADCAST_LIKE -> emitBroadcastLike(step, name, ops[0], node)
            // §0.4.419 — ZEROS_LIKE (param-addressed structural zero): emit-time
            // dims are always concrete, so it folds to a static splat-zero
            // constant of the template's type; the template's SSA value goes
            // unreferenced (it exists for the host path's runtime extents),
            // MLIR-legal and DCE'd downstream — the BROADCAST_LIKE precedent.
            OpKind.ZEROS_LIKE -> {
                val zeroLit = if (node.type.dtype is I32 || node.type.dtype is I64) "0" else "0.0"
                out.appendLine("$step$name = stablehlo.constant dense<$zeroLit> : $outType")
            }
            // §0.4.374 — PAD_TO (zero-pad to template): the SLICE adjoint. `high`
            // derived from the concrete template (operand[1] == node.type) dims.
            OpKind.PAD_TO -> emitPadTo(
                step, name, ops[0], node, node.operands[0].type,
            )
            // §0.4.399 — SLICE_AT (window at a literal offset): PAD_TO's reverse
            // mirror and VJP. The bounds fold to literals at emit time; the
            // template's SSA value goes unreferenced.
            OpKind.SLICE_AT -> emitSliceAt(step, name, ops[0], node)
            // Phase A2b — SLICE_LIKE (CONCAT's adjoint): extract the window whose
            // start is the sum of the prior templates' axis extents and whose length
            // is `thisTemplate`'s. At emit time every dim is concrete, so the bounds
            // fold to literals and this is an ordinary static `stablehlo.slice`. The
            // template operands' SSA values go unreferenced here (they exist for the
            // host path's runtime extents) — MLIR-legal, and DCE'd by XLA when
            // nothing else uses them.
            OpKind.SLICE_LIKE -> emitSliceLike(step, name, ops[0], node)
            // §0.4.404 — PAD_LIKE (SLICE_LIKE's transpose and VJP): place the
            // value into the outTemplate's shape at the window after the prior
            // templates. At emit time every dim is concrete, so both the offset
            // and the trailing pad fold to literals and this is an ordinary
            // static `stablehlo.pad` — the template operands' SSA values go
            // unreferenced (the SLICE_LIKE precedent), MLIR-legal and DCE'd.
            OpKind.PAD_LIKE -> emitPadLike(step, name, ops[0], node)
            OpKind.MAX -> emitReduce(
                step, name, ops[0], node.operands[0].type, node.type,
                reducer = "stablehlo.maximum", initLiteral = negInfLiteral(node.operands[0].type.dtype),
                dims = readReductionDims(node, node.operands[0].type),
            )
            OpKind.MIN -> emitReduce(
                step, name, ops[0], node.operands[0].type, node.type,
                reducer = "stablehlo.minimum", initLiteral = posInfLiteral(node.operands[0].type.dtype),
                dims = readReductionDims(node, node.operands[0].type),
            )

            OpKind.MATMUL -> emitMatmul(
                step,
                name,
                a = ops[0],
                b = ops[1],
                aType = node.operands[0].type,
                bType = node.operands[1].type,
                outType = node.type,
                node = node,
            )
            OpKind.CONV2D -> emitConv2d(
                step, name,
                lhs = ops[0], rhs = ops[1],
                node = node,
                lhsType = node.operands[0].type,
                rhsType = node.operands[1].type,
                kernelLayout = "[o, i, 0, 1]",
            )
            OpKind.CONV_TRANSPOSE2D -> emitConv2d(
                step, name,
                lhs = ops[0], rhs = ops[1],
                node = node,
                lhsType = node.operands[0].type,
                rhsType = node.operands[1].type,
                kernelLayout = "[i, o, 0, 1]",
            )
            // §0.4.385 — the fused conv adjoints (padding solved at emit time).
            OpKind.CONV2D_DATA_ADJOINT, OpKind.CONV2D_KERNEL_ADJOINT ->
                emitConvAdjoint(step, name, ops, node)
            // §0.4.393 — the fused transposed-conv adjoints, via the
            // conv-of-the-dilated-input identity.
            OpKind.CONV_TRANSPOSE2D_DATA_ADJOINT, OpKind.CONV_TRANSPOSE2D_KERNEL_ADJOINT ->
                emitConvTransposeAdjoint(step, name, ops, node)
            // §0.4.363 — window pooling via stablehlo.reduce_window.
            OpKind.MAXPOOL2D, OpKind.AVGPOOL2D -> emitReduceWindow(
                step, name, ops[0], node, node.operands[0].type,
            )
            // §0.4.386 — the fused avgpool adjoint (padding solved at emit time).
            OpKind.AVGPOOL2D_GRAD -> emitAvgPoolGrad(step, name, ops[0], node)
            // §0.4.389 — the fused maxpool adjoint (upsample-and-mask, expanded here).
            OpKind.MAXPOOL2D_GRAD -> emitMaxPoolGrad(step, name, ops, node)
            OpKind.ARGMAX -> {
                val axis = readAxis(node, node.operands[0].type.rank)
                val refStr = emitArgmax(
                    step,
                    x = ops[0],
                    axis = axis,
                    inputType = node.operands[0].type,
                    outputType = node.type,
                )
                ssa[node.id] = listOf(refStr)
            }
            OpKind.CROSS_ENTROPY -> emitCrossEntropy(
                step, name,
                logits = ops[0], labels = ops[1],
                logitsType = node.operands[0].type,
                labelsType = node.operands[1].type,
                outType = node.type,
            )
            OpKind.SHARD_CONSTRAINT -> emitShardConstraint(
                step, name, ops[0], node, node.operands[0].type,
            )
            // §0.4.460 — Phase G3a: `stablehlo.all_reduce` with the reduction
            // region + dense replica_groups (see emitAllReduce).
            OpKind.ALL_REDUCE -> emitAllReduce(step, name, ops[0], node)
            OpKind.ALL_GATHER, OpKind.REDUCE_SCATTER -> emitGatherScatter(step, name, ops[0], node)
            OpKind.ALL_TO_ALL, OpKind.COLLECTIVE_PERMUTE -> emitCollectiveMove(step, name, ops[0], node)
            OpKind.RAGGED_DOT -> emitRaggedDot(step, name, ops, node)
            OpKind.FP8_MATMUL -> emitFp8Matmul(step, name, ops, node)
            OpKind.OPTIMIZATION_BARRIER -> {
                val types = node.operands.joinToString(", ") { it.type.toMlir() }
                if (ops.size == 1) {
                    out.appendLine("$step$name = stablehlo.optimization_barrier ${ops[0]} : $types")
                } else {
                    out.appendLine("$step$name:${ops.size} = stablehlo.optimization_barrier ${ops.joinToString(", ")} : $types")
                    ssa[node.id] = listOf("$name#0")
                }
            }
            OpKind.SCATTER -> emitScatter(
                step, name,
                operand = ops[0], scatterIndices = ops[1], updates = ops[2],
                node = node,
                operandType = node.operands[0].type,
                indicesType = node.operands[1].type,
                updatesType = node.operands[2].type,
            )
            OpKind.SCATTER_ADD -> emitScatterAdd(
                step, name,
                base = ops[0], idx = ops[1], value = ops[2],
                node = node,
                baseType = node.operands[0].type,
                idxType = node.operands[1].type,
                valueType = node.operands[2].type,
            )
            OpKind.BATCHNORM -> emitBatchNorm(step, name, ops, node)
            OpKind.MANUAL_COMPUTATION -> emitManualComputation(step, name, ops, node)
            // §0.4.60 — `stablehlo.not` / `stablehlo.and` on Bool (i1) inputs. Added
            // alongside the existing `stablehlo.power` arm at line 140; these three
            // were listed as "out of scope" in §0.4.53 but the underlying MLIR ops
            // are a one-liner each. Keeping them as errors forced Stage B's
            // coarsening output to avoid NOT/LAND even where they were the
            // structurally correct form (§0.4.55's break-hoist uses
            // `LAND(cond, NOT(break_cond))` and can now flow through the emitter
            // once D.3i PhiCalculus closure lands — no more "add StableHLO arm"
            // prerequisite.
            OpKind.NOT -> unary(step, name, "stablehlo.not", ops[0], outType)
            OpKind.LAND -> binary(step, name, "stablehlo.and", ops[0], ops[1], node.operands[0].type, node.operands[1].type, node.type)
            // Structured-control-flow ops: Stage B's coarsening pass closes IF / WHILE
            // regions into straight-line dxir before this emitter sees them. Lowering
            // either op directly to `stablehlo.if` / `stablehlo.while` is deferred
            // post-Stage-B; until then, an unclosed IF/WHILE reaching the emitter is a
            // compiler bug (the coarsening pass should have closed it or rejected the
            // primal). Loud failure beats silent miscompile.
            OpKind.IF -> error(
                "StableHLO lowering for OpKind.IF deferred post-Stage-B; the φ-calculus " +
                    "coarsening pass should close this IF before emission (op id=${node.id})",
            )
            OpKind.WHILE -> error(
                "StableHLO lowering for OpKind.WHILE deferred post-Stage-B; the φ-calculus " +
                    "coarsening pass should close this WHILE via C5/C6/C7/C8/C9 before " +
                    "emission (op id=${node.id})",
            )
            OpKind.COARSENED -> {
                // Layer 4.1 §0.4.261 — when L3.3's kernel-lowering pass has
                // attached a [KernelDescriptor] under [KernelDescriptor.ATTR_KEY],
                // emit a `stablehlo.custom_call` consuming that descriptor.
                // When the attr is absent the COARSENED is still a compile-time
                // artefact (the splice op): reaching here means the coarsen →
                // kernel-lowering chain neither annotated nor decomposed it,
                // which is a compiler bug. Loud failure beats silent miscompile.
                val descriptor = node.attrs[KernelDescriptor.ATTR_KEY] as? KernelDescriptor
                if (descriptor != null) {
                    emitCustomCall(step, name, ops, node, descriptor)
                } else {
                    error(
                        "StableHLO lowering for OpKind.COARSENED requires a " +
                            "'${KernelDescriptor.ATTR_KEY}' attr (set by L3.3 lowerKernelChoice) " +
                            "or decomposition; reaching here means the coarsen → kernel-lowering " +
                            "chain neither annotated nor decomposed this op (op id=${node.id})",
                    )
                }
            }
            OpKind.GATHER -> emitGather(
                step, name,
                operand = ops[0], startIndices = ops[1],
                node = node,
                operandType = node.operands[0].type,
                indicesType = node.operands[1].type,
            )
            OpKind.EMBEDDING -> emitEmbedding(
                step, name,
                table = ops[0], indices = ops[1],
                node = node,
                tableType = node.operands[0].type,
                indicesType = node.operands[1].type,
                outType = node.type,
            )
            // §0.4.400 — the shape template (operand 2) is deliberately not
            // referenced: the concrete result type already carries [V, D] here.
            OpKind.EMBEDDING_GRAD -> emitEmbeddingGrad(
                step, name,
                indices = ops[0], upstream = ops[1],
                node = node,
                indicesType = node.operands[0].type,
                upstreamType = node.operands[1].type,
            )
            OpKind.SCALED_DOT_PRODUCT_ATTENTION -> emitSdpa(
                step, name,
                q = ops[0], k = ops[1], v = ops[2],
                qType = node.operands[0].type,
                kType = node.operands[1].type,
                vType = node.operands[2].type,
                outType = node.type,
            )
            // §0.4.471 — Phase H4: when L3.3's claiming pass attached a
            // [KernelDescriptor] (the inference lane of lowerKernelChoice),
            // emit the fused kernel's `stablehlo.custom_call` instead of
            // the §0.4.465 gather-composed reference form. Unlike
            // COARSENED, the absence of a descriptor is NOT an error here:
            // PAGED_ATTENTION is a real op with its own lowering, and the
            // unclaimed path is the one every non-GB10 target takes.
            OpKind.PAGED_ATTENTION -> {
                val descriptor = node.attrs[KernelDescriptor.ATTR_KEY] as? KernelDescriptor
                if (node.attrs[PagedAttentionAttrs.FUSED_KERNEL] == true && fusedPagedAttention(step, name, ops, node)) {
                    // Emitted as the fused kernel.
                } else if (descriptor != null) {
                    require(node.attrs[PagedAttentionAttrs.RETURN_LSE] != true) {
                        "StablehloEmitter: a claimed PAGED_ATTENTION kernel returns no log-sum-exp; op id=${node.id} asks for one"
                    }
                    require(node.operands[1].type.dtype == node.operands[0].type.dtype) {
                        "StablehloEmitter: a claimed PAGED_ATTENTION kernel reads pools in the query's dtype; " +
                            "op id=${node.id} has ${node.operands[1].type.dtype} pools"
                    }
                    emitCustomCall(step, name, ops, node, descriptor)
                } else {
                    emitPagedAttention(step, name, ops, node)
                }
            }
            // A MOSAIC_KERNEL reaches the emitter resolved: claimed (a
            // descriptor from lowerMosaicKernels) or already replaced by its
            // reference. An unresolved one has no target decision behind it.
            OpKind.MOSAIC_KERNEL -> {
                val parsed = MosaicKernelAttrs.parse(node, "StablehloEmitter")
                val descriptor = node.attrs[KernelDescriptor.ATTR_KEY] as? KernelDescriptor
                    ?: error(
                        "StableHLO lowering for MOSAIC_KERNEL '${parsed.kernel.kernelName}' (op id=${node.id}) " +
                            "needs a target decision: run lowerMosaicKernels(fn, target) first — it " +
                            "claims the op on a TPU and substitutes the reference elsewhere only when the " +
                            "op declares reference_fallback",
                    )
                emitCustomCall(step, name, ops, node, descriptor)
            }
            OpKind.KV_CACHE_WRITE -> emitKvCacheWrite(step, name, ops, node)
            OpKind.DEQUANTIZE_KV -> emitDequantizeKv(step, name, ops, node)
            OpKind.CAUSAL_CONV1D -> emitCausalConv1d(step, name, ops, node)
            OpKind.GATED_DELTA_RULE -> emitGatedDeltaRule(step, name, ops, node)
            OpKind.MOE_EXPERTS -> emitMoeExperts(step, name, ops, node)
            OpKind.NGRAM_HASH -> emitNgramHash(step, name, ops, node)
            OpKind.INDEXER_TOPK -> emitIndexerTopk(step, name, ops, node)
            OpKind.GATED_RESIDUAL_PREP -> emitGatedResidualPrep(step, ops, node)
            OpKind.GATED_RESIDUAL_MIX -> emitGatedResidualMix(step, name, ops, node)
            OpKind.GDN_PREP -> emitGdnPrep(step, ops, node)
            OpKind.GDN_OUT_NORM_FP8 -> emitGdnOutNormFp8(step, ops, node)
            OpKind.SAMPLE_TOKENS -> emitSampleTokens(step, name, ops, node)
            OpKind.NVFP4_MATMUL -> emitNvfp4Matmul(step, name, ops, node)
            OpKind.NVFP4_EMBEDDING -> emitNvfp4Embedding(step, name, ops, node)
            OpKind.DOT -> emitDot(
                step,
                name,
                a = ops[0],
                b = ops[1],
                aType = node.operands[0].type,
                bType = node.operands[1].type,
                outType = node.type,
            )

            // §0.4.408 — Phase D1: a DELIBERATE refusal, not a gap.
            // `stablehlo.rng_bit_generator`'s threefry counter layout is
            // XLA-internal and does not reproduce the JAX-classic
            // split-halves stream the host/interpreter kernels in
            // §0.4.422 — the honest GPU RNG path: the §0.4.408 refusal flips
            // to EXPLICIT-THREEFRY emission, JAX's own approach (JAX never
            // emits rng_bit_generator for threefry keys — its counter layout
            // is XLA-internal and would fork the stream; it emits the
            // 20-round block as explicit HLO ops precisely to keep the
            // stream engine-independent). Every input is a compile-time
            // literal (key words + dims ride as attrs), so the whole graph
            // is static integer ARX ops: the BIT stream is exact on any
            // backend by construction. Uniform draws are therefore
            // BIT-EXACT against `:core/Random.kt` (integer ops + the
            // bitcast mantissa trick + one exact subtract). Normal draws
            // reproduce the host's Box-Muller formula in the same f64
            // intermediates, but f64 log/cos are correctly-rounded-ish
            // library calls that differ at ≤1 ulp between the JVM and
            // libdevice — so the BITS layer is exact while the final f32
            // narrowing can differ by an ulp; certified at tight tolerance,
            // never bit-pinned (see PjrtRngSmokeTest).
            OpKind.RNG_UNIFORM, OpKind.RNG_NORMAL -> emitRngDraw(step, name, node)

            // §0.4.415 — Phase B5 (customVjp): a DELIBERATE refusal, not a gap.
            // CHECK_SHAPE_LIKE is the runtime assert `handleCoarsenedAdjoint`
            // wraps around a USER-supplied gradient_body's returns. StableHLO
            // has no assert primitive; emitting the op as a silent value alias
            // would DROP the check on GPU while the host/interpreter enforce
            // it — a behaviour fork between engines, the exact failure mode
            // the RNG refusal above exists to prevent. customVjp gradient
            // bodies are host/interpreter-certified in v1; GPU emission of
            // user gradient bodies (assert-then-alias with a real runtime
            // check, or a shape-proof that elides it) is a recorded Phase B5
            // tail in docs/design/CUSTOM_DERIVATIVES_DESIGN.md.
            OpKind.CHECK_SHAPE_LIKE -> error(
                "${node.op} has no StableHLO emission: the customVjp " +
                    "user-gradient shape assert cannot be expressed in StableHLO, and " +
                    "silently dropping it would fork host/device behaviour; run customVjp " +
                    "gradient bodies on host (the synthesis path) or the interpreter",
            )

            // §0.4.418 — Phase E1b (sparse): a DELIBERATE refusal, not a gap —
            // the RATIFIED v1 GPU position (docs/audits/SPARSE_PARITY_AUDIT.md §2
            // "GPU", option 1; the §0.4.408 RNG precedent). StableHLO/XLA has
            // no sparse types; a faithful CSR SpMM over the component tensors
            // needs either a WHILE over rows (defeats XLA) or ELL-style
            // max-degree padding — a DIFFERENT storage format with its own
            // memory blowup on skewed degree distributions — and a
            // densify-and-matmul fallback would be correct but silently O(N²),
            // a behaviour fork worse than a named restriction (the §0.4.392
            // principle). This is DiffKT's own position (its sparse ops are
            // CPU-only Eigen JNI), so parity is not reduced by refusing.
            OpKind.SPARSE_MATMUL, OpKind.SPARSE_MATMUL_VALUES_ADJOINT -> error(
                "${node.op} has no StableHLO emission: StableHLO/XLA has no sparse types, and a densify fallback " +
                    "would be a silent O(N²) behaviour fork; run sparse matmuls on host " +
                    "(:core SparseTensor / the sparseMatmul* twins) or the interpreter " +
                    "(ELL-padded emission is not implemented)",
            )

            else -> error("StableHLO lowering not yet implemented for ${node.op}")
        }
        // Most ops emit a single line whose result is the literal `%N` we named above.
        // Multi-output ops (e.g. ARGMAX, which uses `%pair:2` and takes result #1)
        // set ssa[node.id] themselves earlier; we preserve those.
        if (node.id !in ssa) ssa[node.id] = listOf(name)
    }

    @Suppress("UNCHECKED_CAST")
    private fun intListAttr(node: DxirOp, key: String): List<Int> =
        (node.attrs[key] as? List<Int>)
            ?: error("op ${node.op} missing int-list attr '$key'; got attrs=${node.attrs}")

    private fun intAttr(node: DxirOp, key: String): Int =
        (node.attrs[key] as? Int)
            ?: error("op ${node.op} missing int attr '$key'; got attrs=${node.attrs}")

    private fun unary(step: String, name: String, op: String, x: String, type: String) {
        out.appendLine("$step$name = $op $x : $type")
    }

    private fun binary(
        step: String,
        name: String,
        op: String,
        a: String,
        b: String,
        aType: DxirType,
        bType: DxirType,
        resultType: DxirType,
    ) {
        val aFinal = broadcastIfNeeded(step, a, aType, resultType)
        val bFinal = broadcastIfNeeded(step, b, bType, resultType)
        out.appendLine("$step$name = $op $aFinal, $bFinal : ${resultType.toMlir()}")
    }

    /**
     * Inject `stablehlo.broadcast_in_dim` if [operandType] doesn't
     * match [resultType]. Returns the SSA name to use downstream (the original
     * if no broadcast was needed; the broadcast result otherwise).
     *
     * Broadcasting follows NumPy right-alignment, which is what the
     * elementwise binaries' implicit broadcasting needs: the operand's axis `j`
     * maps to result axis `offset + j` where `offset = resultRank − operandRank`,
     * a size-1 operand axis stretches, and the unlisted LEADING result axes are
     * new replicated ones. An operand of HIGHER rank than the result is still
     * refused — broadcasting never drops axes.
     */
    private fun broadcastIfNeeded(
        step: String,
        operandName: String,
        operandType: DxirType,
        resultType: DxirType,
    ): String {
        if (operandType == resultType) return operandName
        require(operandType.dtype == resultType.dtype) {
            "broadcastIfNeeded: dtype mismatch (operand=${operandType.dtype} result=${resultType.dtype}); " +
                "stablehlo.broadcast_in_dim is shape-only — dtype must match. Insert an explicit CAST first."
        }
        require(operandType.rank <= resultType.rank) {
            "broadcastIfNeeded: operand rank ${operandType.dims} exceeds result rank ${resultType.dims}; " +
                "broadcasting extends leading axes only (NumPy right-alignment)"
        }
        val offset = resultType.rank - operandType.rank
        for (i in 0 until operandType.rank) {
            require(operandType.dims[i] == resultType.dims[offset + i] || operandType.dims[i] == 1) {
                "broadcastIfNeeded: dim $i operand=${operandType.dims[i]} vs result=${resultType.dims[offset + i]} " +
                    "is not broadcast-compatible (operand must match or be 1); " +
                    "operand ${operandType.dims} result ${resultType.dims}"
            }
        }
        val bcast = synth()
        // Right-aligned axis map: operand axis i → result axis offset + i.
        val dims = (0 until operandType.rank).joinToString(", ") { "${it + offset}" }
        out.appendLine(
            "$step$bcast = stablehlo.broadcast_in_dim $operandName, dims = [$dims] : " +
                "(${operandType.toMlir()}) -> ${resultType.toMlir()}",
        )
        return bcast
    }

    /** CHLO unary elementwise assembly carries both types: `chlo.op %x : t -> t`. */
    private fun chloUnary(step: String, name: String, op: String, x: String, type: String) {
        out.appendLine("$step$name = $op $x : $type -> $type")
    }

    /**
     * Explicit-threefry RNG emission, used instead of
     * `stablehlo.rng_bit_generator` so every backend produces the same bits as
     * the host kernel. The draw's
     * key words and dims are literal attrs, so the whole graph is STATIC:
     * counters are an iota, the Threefry-2x32 key schedule and per-round
     * injection constants fold to Kotlin Int arithmetic at emit time
     * (wrapping Int add ≡ i32 add), and the 20 ARX rounds emit as
     * add/shift/or/xor over `tensor<half×i32>` — `:core/Random.kt`'s
     * [threefryBits] transcribed op for op, including the odd-n end-pad
     * lane whose counter reads 0 and whose output word is sliced away.
     */
    /**
     * A threefry key word as the emission sees it: either a compile-time literal Int (the
     * zero-operand attr form — folds into splat constants and emit-time key-schedule
     * arithmetic) or a rank-0 `tensor<i32>` SSA value (the runtime-key operand form — splats
     * via `broadcast_in_dim` and the key schedule EMITS as i32 ops). Inside
     * [emitThreefryUniform] the Dyn arm is re-used at counter width after broadcasting; the two
     * meanings never mix because the rank-0 → half-width conversion happens exactly once, up
     * front.
     */
    private sealed interface RngKeyWord {
        data class Lit(val v: Int) : RngKeyWord
        data class Dyn(val ssa: String) : RngKeyWord
    }

    /**
     * Resolve a draw's two key words: 0 operands → literal `key0`/`key1`
     * attrs; 2 operands → scalar-I32 SSA values. The
     * forms are exclusive — an op carrying both is refused, as is any other
     * arity. The `dims` attr stays literal in both forms: the result shape
     * must be static, the stream need not be.
     */
    private fun rngKeyWords(node: DxirOp): Pair<RngKeyWord, RngKeyWord> = when (node.operands.size) {
        0 -> {
            val k0 = (node.attrs["key0"] as? Number)?.toInt()
                ?: error("${node.op} is missing its integer 'key0' attr")
            val k1 = (node.attrs["key1"] as? Number)?.toInt()
                ?: error("${node.op} is missing its integer 'key1' attr")
            RngKeyWord.Lit(k0) to RngKeyWord.Lit(k1)
        }
        2 -> {
            require("key0" !in node.attrs && "key1" !in node.attrs) {
                "${node.op} carries both key operands and key0/key1 attrs — the " +
                    "literal-attr and runtime-operand key forms are exclusive"
            }
            for ((i, o) in node.operands.withIndex()) {
                require(o.type.isScalar && o.type.dtype == I32) {
                    "${node.op} key operand $i must be a scalar I32; got ${o.type}"
                }
            }
            RngKeyWord.Dyn(ref(node.operands[0])) to RngKeyWord.Dyn(ref(node.operands[1]))
        }
        else -> error(
            "${node.op} takes 0 operands (literal key0/key1 attrs) or 2 " +
                "(scalar I32 runtime key words); got ${node.operands.size}",
        )
    }

    private fun emitRngDraw(step: String, name: String, node: DxirOp) {
        // §0.4.456 (G1b) named refusal — the threefry bit-stream contract is
        // binary32 (top-23-bit mantissa trick, bit-exact vs the host kernel and
        // JAX); a bf16-typed draw would silently change the certified stream.
        // The sanctioned spelling is draw-at-f32 then CAST to bf16.
        require(node.type.dtype is F32) {
            "${node.op} emission is f32-only (the threefry mantissa trick is a binary32 " +
                "contract); got ${node.type.dtype.name} — draw at f32 and CAST to ${node.type.dtype.name}"
        }
        val (k0, k1) = rngKeyWords(node)
        val dims = node.type.dims
        require(dims.isNotEmpty() && dims.all { it > 0 }) {
            "${node.op} emission requires concrete positive dims; got $dims " +
                "(the shape is static in BOTH key forms — dims ride as literal attrs)"
        }
        val n = dims.fold(1) { acc, d -> acc * d }
        val flat = if (node.op == OpKind.RNG_UNIFORM) {
            emitThreefryUniform(step, k0, k1, n)
        } else {
            emitBoxMullerNormal(step, k0, k1, n)
        }
        // Uniform naming: the node's own %name binds via a (possibly
        // identity) reshape from the flat draw to the declared type.
        out.appendLine(
            "$step$name = stablehlo.reshape $flat : (tensor<${n}xf32>) -> ${node.type.toMlir()}",
        )
    }

    /**
     * The uniform [0, 1) core: [threefryBits] + the [uniformFloats] mantissa
     * trick, returning the SSA name of a flat `tensor<n×f32>`. Bit-exact
     * against the host kernel on every backend: integer ops only, then one
     * bitcast into [1, 2) and one exact subtract.
     *
     * Key words arrive as [RngKeyWord]s. Literal words fold into
     * splat constants and emit-time key-schedule arithmetic;
     * runtime words broadcast from their rank-0 SSA values once, and the
     * key schedule (ks2's xors, the five injection `+ (i+1)` adds) EMITS as
     * the same i32 ops the :core kernel computes in Kotlin. The ARX rounds
     * are untouched either way, so the bit stream stays exact.
     */
    private fun emitThreefryUniform(step: String, key0: RngKeyWord, key1: RngKeyWord, n: Int): String {
        val odd = n % 2
        val padded = n + odd
        val half = padded / 2
        val i32h = "tensor<${half}xi32>"
        // Emit-time splat cache: the rotation amounts repeat across the five
        // round groups; one constant per distinct value keeps the MLIR tight.
        val splats = HashMap<Int, String>()
        fun splat(v: Int): String = splats.getOrPut(v) {
            val s = synth()
            out.appendLine("$step$s = stablehlo.constant dense<$v> : $i32h")
            s
        }
        // §0.4.432 — inside this function a Dyn word holds a HALF-WIDTH SSA
        // name; `atHalf` converts an incoming rank-0 runtime key exactly once.
        fun atHalf(k: RngKeyWord): RngKeyWord = when (k) {
            is RngKeyWord.Lit -> k
            is RngKeyWord.Dyn -> {
                val b = synth()
                out.appendLine(
                    "$step$b = stablehlo.broadcast_in_dim ${k.ssa}, dims = [] : " +
                        "(tensor<i32>) -> $i32h",
                )
                RngKeyWord.Dyn(b)
            }
        }
        fun kwName(k: RngKeyWord): String = when (k) {
            is RngKeyWord.Lit -> splat(k.v)
            is RngKeyWord.Dyn -> k.ssa
        }
        // Wrapping Int add IS i32 add, so a literal word folds; a runtime
        // word emits the add against a splat of the literal addend.
        fun kwPlus(k: RngKeyWord, c: Int): RngKeyWord = when (k) {
            is RngKeyWord.Lit -> RngKeyWord.Lit(k.v + c)
            is RngKeyWord.Dyn -> {
                val a = synth()
                out.appendLine("$step$a = stablehlo.add ${k.ssa}, ${splat(c)} : $i32h")
                RngKeyWord.Dyn(a)
            }
        }
        val kw0 = atHalf(key0)
        val kw1 = atHalf(key1)
        // Counters: c0 = iota(half); c1 = c0 + half, with an odd n's END-PAD
        // lane (the single lane whose c1 would equal n) reading counter 0 —
        // exactly `threefryBits`'s `if (c1 < n) c1 else 0`.
        val c0 = synth()
        out.appendLine("$step$c0 = stablehlo.iota dim = 0 : $i32h")
        var c1 = synth()
        out.appendLine("$step$c1 = stablehlo.add $c0, ${splat(half)} : $i32h")
        if (odd == 1) {
            val mask = synth()
            val lits = (0 until half).joinToString(", ") { if (it < half - 1) "true" else "false" }
            out.appendLine("$step$mask = stablehlo.constant dense<[$lits]> : tensor<${half}xi1>")
            val sel = synth()
            out.appendLine("$step$sel = stablehlo.select $mask, $c1, ${splat(0)} : tensor<${half}xi1>, $i32h")
            c1 = sel
        }
        // Key schedule + 20 ARX rounds, the Random123 reference schedule.
        // ks2 = k0 ^ k1 ^ 0x1BD11BDA folds when both words are literal;
        // otherwise it emits as the same two xors.
        val ks2: RngKeyWord = if (kw0 is RngKeyWord.Lit && kw1 is RngKeyWord.Lit) {
            RngKeyWord.Lit(kw0.v xor kw1.v xor 0x1BD11BDA)
        } else {
            val x01 = synth()
            out.appendLine("$step$x01 = stablehlo.xor ${kwName(kw0)}, ${kwName(kw1)} : $i32h")
            val parity = synth()
            out.appendLine("$step$parity = stablehlo.xor $x01, ${splat(0x1BD11BDA)} : $i32h")
            RngKeyWord.Dyn(parity)
        }
        var x0 = synth()
        out.appendLine("$step$x0 = stablehlo.add $c0, ${kwName(kw0)} : $i32h")
        var x1 = synth()
        out.appendLine("$step$x1 = stablehlo.add $c1, ${kwName(kw1)} : $i32h")
        val rotEven = intArrayOf(13, 15, 26, 6)
        val rotOdd = intArrayOf(17, 29, 16, 24)
        for (i in 0 until 5) {
            val rots = if (i % 2 == 0) rotEven else rotOdd
            for (r in rots) {
                val a = synth()
                out.appendLine("$step$a = stablehlo.add $x0, $x1 : $i32h")
                x0 = a
                val shl = synth()
                out.appendLine("$step$shl = stablehlo.shift_left $x1, ${splat(r)} : $i32h")
                val shr = synth()
                out.appendLine("$step$shr = stablehlo.shift_right_logical $x1, ${splat(32 - r)} : $i32h")
                val rot = synth()
                out.appendLine("$step$rot = stablehlo.or $shl, $shr : $i32h")
                val xr = synth()
                out.appendLine("$step$xr = stablehlo.xor $rot, $x0 : $i32h")
                x1 = xr
            }
            // Key injection after each group — literal constants fold at emit
            // time (Kotlin's wrapping Int add is i32 add); runtime words emit
            // the `+ (i+1)` add via kwPlus before the injection itself.
            val (inj0, inj1) = when (i % 3) {
                0 -> kw1 to kwPlus(ks2, i + 1)
                1 -> ks2 to kwPlus(kw0, i + 1)
                else -> kw0 to kwPlus(kw1, i + 1)
            }
            val j0 = synth()
            out.appendLine("$step$j0 = stablehlo.add $x0, ${kwName(inj0)} : $i32h")
            x0 = j0
            val j1 = synth()
            out.appendLine("$step$j1 = stablehlo.add $x1, ${kwName(inj1)} : $i32h")
            x1 = j1
        }
        // [y0…, y1…] concatenation, odd-n tail word dropped.
        val cat = synth()
        out.appendLine(
            "$step$cat = stablehlo.concatenate $x0, $x1, dim = 0 : ($i32h, $i32h) -> tensor<${padded}xi32>",
        )
        var bits = cat
        if (odd == 1) {
            val sl = synth()
            out.appendLine(
                "$step$sl = stablehlo.slice $cat [0:$n] : (tensor<${padded}xi32>) -> tensor<${n}xi32>",
            )
            bits = sl
        }
        // bits → [0, 1): top 23 bits as mantissa, OR the exponent of 1.0f,
        // bitcast into [1, 2), subtract 1. All exact.
        val i32n = "tensor<${n}xi32>"
        val f32n = "tensor<${n}xf32>"
        val nine = synth()
        out.appendLine("$step$nine = stablehlo.constant dense<9> : $i32n")
        val mant = synth()
        out.appendLine("$step$mant = stablehlo.shift_right_logical $bits, $nine : $i32n")
        val expBits = synth()
        out.appendLine("$step$expBits = stablehlo.constant dense<1065353216> : $i32n")
        val orv = synth()
        out.appendLine("$step$orv = stablehlo.or $mant, $expBits : $i32n")
        val bc = synth()
        out.appendLine("$step$bc = stablehlo.bitcast_convert $orv : ($i32n) -> $f32n")
        val onef = synth()
        out.appendLine("$step$onef = stablehlo.constant dense<1.0> : $f32n")
        val u = synth()
        out.appendLine("$step$u = stablehlo.subtract $bc, $onef : $f32n")
        return u
    }

    /**
     * [normalFloats] transcribed: Box-Muller over one uniform(2n) stream
     * (first half radial, second half angular, the sine partner discarded),
     * in the SAME f64 intermediates the host uses. The bit stream and the
     * uniforms are exact; f64 log/cos differ from the JVM's at ≤1 ulp, so
     * the narrowed f32 result is certified at tolerance, never bit-pinned.
     */
    private fun emitBoxMullerNormal(step: String, k0: RngKeyWord, k1: RngKeyWord, n: Int): String {
        val u = emitThreefryUniform(step, k0, k1, 2 * n)
        val f32n = "tensor<${n}xf32>"
        val f322n = "tensor<${2 * n}xf32>"
        val f64n = "tensor<${n}xf64>"
        val u1 = synth()
        out.appendLine("$step$u1 = stablehlo.slice $u [0:$n] : ($f322n) -> $f32n")
        val u2 = synth()
        out.appendLine("$step$u2 = stablehlo.slice $u [$n:${2 * n}] : ($f322n) -> $f32n")
        val u1d = synth()
        out.appendLine("$step$u1d = stablehlo.convert $u1 : ($f32n) -> $f64n")
        val u2d = synth()
        out.appendLine("$step$u2d = stablehlo.convert $u2 : ($f32n) -> $f64n")
        val oned = synth()
        out.appendLine("$step$oned = stablehlo.constant dense<1.0> : $f64n")
        val omu = synth()
        out.appendLine("$step$omu = stablehlo.subtract $oned, $u1d : $f64n")
        val lg = synth()
        out.appendLine("$step$lg = stablehlo.log $omu : $f64n")
        val m2 = synth()
        out.appendLine("$step$m2 = stablehlo.constant dense<-2.0> : $f64n")
        val pr = synth()
        out.appendLine("$step$pr = stablehlo.multiply $lg, $m2 : $f64n")
        val rr = synth()
        out.appendLine("$step$rr = stablehlo.sqrt $pr : $f64n")
        val twoPi = synth()
        // Kotlin's `2.0 * PI` exactly.
        out.appendLine("$step$twoPi = stablehlo.constant dense<6.283185307179586> : $f64n")
        val th = synth()
        out.appendLine("$step$th = stablehlo.multiply $u2d, $twoPi : $f64n")
        val cs = synth()
        out.appendLine("$step$cs = stablehlo.cosine $th : $f64n")
        val zd = synth()
        out.appendLine("$step$zd = stablehlo.multiply $rr, $cs : $f64n")
        val z = synth()
        out.appendLine("$step$z = stablehlo.convert $zd : ($f64n) -> $f32n")
        return z
    }

    private fun emitPolygamma(step: String, name: String, x: String, type: DxirType, order: Int) {
        // §0.4.402/§0.4.405 — ψ⁽ⁿ⁾(x) = polygamma(n, x). CHLO's polygamma takes
        // the order n as a float TENSOR operand (n, x) — a splat n.0 pins the
        // order (TRIGAMMA routes here with order = 1; the general POLYGAMMA op
        // carries its literal `order` attr). Emitted in generic MLIR form
        // ("chlo.polygamma"(...)), the spelling the GB10's XLA parser is
        // smoke-certified to accept.
        val n = synth()
        val t = type.toMlir()
        out.appendLine("$step$n = stablehlo.constant dense<${order}.0> : $t")
        out.appendLine("$step$name = \"chlo.polygamma\"($n, $x) : ($t, $t) -> $t")
    }

    private fun emitAtan(step: String, name: String, x: String, type: DxirType) {
        // §0.4.395 — atan(x) = atan2(x, 1.0). StableHLO ships atan2 but no unary
        // atan; the x2 = 1 splat pins quadrant I/IV, where atan2(y, 1) ≡ atan(y)
        // exactly (including ±0.0 and ±∞ per IEEE atan2 semantics).
        val one = synth()
        out.appendLine("$step$one = stablehlo.constant dense<1.0> : ${type.toMlir()}")
        out.appendLine("$step$name = stablehlo.atan2 $x, $one : ${type.toMlir()}")
    }

    private fun emitRelu(step: String, name: String, x: String, type: DxirType) {
        val zero = synth()
        out.appendLine("$step$zero = stablehlo.constant dense<0.0> : ${type.toMlir()}")
        out.appendLine("$step$name = stablehlo.maximum $x, $zero : ${type.toMlir()}")
    }

    private fun emitStep(step: String, name: String, x: String, type: DxirType) {
        // step(x) = (x > 0) ? 1 : 0.  At x == 0 the output is 0, matching XLA's
        // `compare GT` + `select` semantics (NOT the mathematical H(0) = 1/2).
        val tMlir = type.toMlir()
        val boolType = DxirType(Bool, type.dims)
        val boolMlir = boolType.toMlir()
        val (zeroLit, oneLit, cmpSuffix) = when (type.dtype) {
            // §0.4.456 (G1b) — bf16 is a float dtype: same decimal splat
            // literals (MLIR rounds them to the element type) and FLOAT compare.
            is F32, is F64, is BF16, is io.tlaloc.core.F8E4M3FN -> Triple("0.0", "1.0", "FLOAT")
            is I8, is I32, is I64 -> Triple("0", "1", "SIGNED")
            is io.tlaloc.core.U8 -> Triple("0", "1", "UNSIGNED")
            is Bool -> error("STEP on bool input is not meaningful")
        }
        val zero = synth(); val one = synth(); val gt = synth()
        out.appendLine("$step$zero = stablehlo.constant dense<$zeroLit> : $tMlir")
        out.appendLine("$step$one = stablehlo.constant dense<$oneLit> : $tMlir")
        out.appendLine(
            "$step$gt = stablehlo.compare  GT, $x, $zero,  $cmpSuffix : ($tMlir, $tMlir) -> $boolMlir",
        )
        out.appendLine("$step$name = stablehlo.select $gt, $one, $zero : $boolMlir, $tMlir")
    }

    private fun emitSilu(step: String, name: String, x: String, type: DxirType) {
        // silu(x) = x * sigmoid(x)
        val tMlir = type.toMlir()
        val sig = synth()
        out.appendLine("$step$sig = stablehlo.logistic $x : $tMlir")
        out.appendLine("$step$name = stablehlo.multiply $x, $sig : $tMlir")
    }

    private fun emitGelu(step: String, name: String, x: String, type: DxirType) {
        // gelu(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
        val tMlir = type.toMlir()
        val half = synth(); val one = synth(); val sqrtTwoOverPi = synth(); val coeff = synth()
        out.appendLine("$step$half = stablehlo.constant dense<0.5> : $tMlir")
        out.appendLine("$step$one = stablehlo.constant dense<1.0> : $tMlir")
        out.appendLine("$step$sqrtTwoOverPi = stablehlo.constant dense<0.7978845608> : $tMlir")
        out.appendLine("$step$coeff = stablehlo.constant dense<0.044715> : $tMlir")

        val xSq = synth(); val xCubed = synth(); val scaled = synth()
        out.appendLine("$step$xSq = stablehlo.multiply $x, $x : $tMlir")
        out.appendLine("$step$xCubed = stablehlo.multiply $x, $xSq : $tMlir")
        out.appendLine("$step$scaled = stablehlo.multiply $coeff, $xCubed : $tMlir")

        val inner = synth(); val t = synth(); val tanh = synth()
        out.appendLine("$step$inner = stablehlo.add $x, $scaled : $tMlir")
        out.appendLine("$step$t = stablehlo.multiply $sqrtTwoOverPi, $inner : $tMlir")
        out.appendLine("$step$tanh = stablehlo.tanh $t : $tMlir")

        val onePlus = synth(); val halfX = synth()
        out.appendLine("$step$onePlus = stablehlo.add $one, $tanh : $tMlir")
        out.appendLine("$step$halfX = stablehlo.multiply $half, $x : $tMlir")
        out.appendLine("$step$name = stablehlo.multiply $halfX, $onePlus : $tMlir")
    }

    /**
     * Reads `axis` attr with default = last dim (rank - 1). Normalizes negatives.
     */
    private fun readAxis(node: DxirOp, inputRank: Int, default: Int = inputRank - 1): Int {
        val raw = node.attrs["axis"] ?: return normalizeAxis(default, inputRank)
        val asInt = (raw as? Int) ?: error("op ${node.op} 'axis' must be Int; got ${raw::class.simpleName}")
        return normalizeAxis(asInt, inputRank)
    }

    private fun emitSoftmax(step: String, name: String, x: String, node: DxirOp, inputType: DxirType) {
        val axis = readAxis(node, inputType.rank)
        val inT = inputType.toMlir()
        val reducedT = reducedType(inputType, listOf(axis))
        val reducedMlir = reducedT.toMlir()
        val scalarT = "tensor<${mlirElementType(inputType.dtype)}>"
        val bcDims = broadcastDimsAfterReducing(inputType.rank, listOf(axis))
        val bcDimsStr = bcDims.joinToString(", ")

        // max = reduce_max(x, dims=[axis])
        val maxInit = synth(); val max = synth()
        out.appendLine("$step$maxInit = stablehlo.constant dense<${negInfLiteral(inputType.dtype)}> : $scalarT")
        out.appendLine(
            "$step$max = stablehlo.reduce($x init: $maxInit) applies stablehlo.maximum across dimensions = [$axis] " +
                ": ($inT, $scalarT) -> $reducedMlir",
        )
        val maxBc = synth()
        out.appendLine("$step$maxBc = stablehlo.broadcast_in_dim $max, dims = [$bcDimsStr] : ($reducedMlir) -> $inT")
        val shifted = synth(); val e = synth()
        out.appendLine("$step$shifted = stablehlo.subtract $x, $maxBc : $inT")
        out.appendLine("$step$e = stablehlo.exponential $shifted : $inT")

        // s = reduce_sum(e, dims=[axis])
        val sumInit = synth(); val s = synth()
        out.appendLine("$step$sumInit = stablehlo.constant dense<0.0> : $scalarT")
        out.appendLine(
            "$step$s = stablehlo.reduce($e init: $sumInit) applies stablehlo.add across dimensions = [$axis] " +
                ": ($inT, $scalarT) -> $reducedMlir",
        )
        val sBc = synth()
        out.appendLine("$step$sBc = stablehlo.broadcast_in_dim $s, dims = [$bcDimsStr] : ($reducedMlir) -> $inT")
        out.appendLine("$step$name = stablehlo.divide $e, $sBc : $inT")
    }

    /**
     * LOG_SOFTMAX as `(x − M) − log1p(S)`, `S` the sum of `exp(x − M)` over the axis
     * without one maximum: the entries below the maximum plus one per further tied
     * maximum (`io.tlaloc.core.SoftmaxKernels`). `stablehlo.log_plus_one` keeps an `S`
     * below epsilon, which `log(Σ exp(x − M))` rounds away.
     */
    private fun emitLogSoftmax(step: String, name: String, x: String, node: DxirOp, inputType: DxirType) =
        emitLogSoftmaxAlong(step, name, x, inputType, readAxis(node, inputType.rank))

    private fun emitLogSoftmaxAlong(step: String, name: String, x: String, inputType: DxirType, axis: Int) {
        val inT = inputType.toMlir()
        val reducedMlir = reducedType(inputType, listOf(axis)).toMlir()
        val boolMlir = DxirType(Bool, inputType.dims).toMlir()
        val scalarT = "tensor<${mlirElementType(inputType.dtype)}>"
        val bcDimsStr = broadcastDimsAfterReducing(inputType.rank, listOf(axis)).joinToString(", ")

        val maxInit = synth(); val max = synth(); val maxBc = synth()
        out.appendLine("$step$maxInit = stablehlo.constant dense<${negInfLiteral(inputType.dtype)}> : $scalarT")
        out.appendLine(
            "$step$max = stablehlo.reduce($x init: $maxInit) applies stablehlo.maximum across dimensions = [$axis] " +
                ": ($inT, $scalarT) -> $reducedMlir",
        )
        out.appendLine("$step$maxBc = stablehlo.broadcast_in_dim $max, dims = [$bcDimsStr] : ($reducedMlir) -> $inT")
        val shifted = synth(); val isMax = synth(); val e = synth()
        out.appendLine("$step$shifted = stablehlo.subtract $x, $maxBc : $inT")
        out.appendLine("$step$isMax = stablehlo.compare  EQ, $x, $maxBc,  FLOAT : ($inT, $inT) -> $boolMlir")
        out.appendLine("$step$e = stablehlo.exponential $shifted : $inT")

        // S = Σ_{x < M} exp(x − M) + (ties − 1).
        val zero = synth(); val one = synth(); val rest = synth(); val tie = synth()
        out.appendLine("$step$zero = stablehlo.constant dense<0.0> : $inT")
        out.appendLine("$step$one = stablehlo.constant dense<1.0> : $inT")
        out.appendLine("$step$rest = stablehlo.select $isMax, $zero, $e : $boolMlir, $inT")
        out.appendLine("$step$tie = stablehlo.select $isMax, $one, $zero : $boolMlir, $inT")
        val sumInit = synth(); val restSum = synth(); val ties = synth()
        out.appendLine("$step$sumInit = stablehlo.constant dense<0.0> : $scalarT")
        out.appendLine(
            "$step$restSum = stablehlo.reduce($rest init: $sumInit) applies stablehlo.add across dimensions = [$axis] " +
                ": ($inT, $scalarT) -> $reducedMlir",
        )
        out.appendLine(
            "$step$ties = stablehlo.reduce($tie init: $sumInit) applies stablehlo.add across dimensions = [$axis] " +
                ": ($inT, $scalarT) -> $reducedMlir",
        )
        val oneR = synth(); val extra = synth(); val total = synth(); val logNorm = synth(); val logNormBc = synth()
        out.appendLine("$step$oneR = stablehlo.constant dense<1.0> : $reducedMlir")
        out.appendLine("$step$extra = stablehlo.subtract $ties, $oneR : $reducedMlir")
        out.appendLine("$step$total = stablehlo.add $restSum, $extra : $reducedMlir")
        out.appendLine("$step$logNorm = stablehlo.log_plus_one $total : $reducedMlir")
        out.appendLine(
            "$step$logNormBc = stablehlo.broadcast_in_dim $logNorm, dims = [$bcDimsStr] : ($reducedMlir) -> $inT",
        )
        out.appendLine("$step$name = stablehlo.subtract $shifted, $logNormBc : $inT")
    }

    /**
     * TAKE_ALONG(x [G, N, R…], idx [G, M]) as a `stablehlo.gather` with axis 0 a batching
     * dimension of both: each index picks a `[1, 1, R…]` slice of axis 1.
     */
    private fun emitTakeAlong(step: String, name: String, x: String, idx: String, node: DxirOp) {
        val xT = node.operands[0].type
        val iT = node.operands[1].type
        val rest = xT.dims.drop(2)
        val dimNumbers = "#stablehlo.gather<offset_dims = [${(2 until xT.rank).joinToString(", ")}], " +
            "collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], " +
            "start_index_map = [1], index_vector_dim = 2>"
        val sliceSizes = (listOf(1, 1) + rest).joinToString(", ")
        out.appendLine(
            "$step$name = \"stablehlo.gather\"($x, $idx) <{dimension_numbers = $dimNumbers, " +
                "slice_sizes = array<i64: $sliceSizes>}> : (${xT.toMlir()}, ${iT.toMlir()}) -> ${node.type.toMlir()}",
        )
    }

    /**
     * TAKE_ALONG_GRAD(upstream [G, M, R…], idx [G, M], template [G, N, R…]) as a
     * `stablehlo.scatter` adding into zeros, axis 0 a batching dimension. Repeated
     * indices accumulate.
     */
    private fun emitTakeAlongGrad(step: String, name: String, upstream: String, idx: String, node: DxirOp) {
        val upT = node.operands[0].type
        val iT = node.operands[1].type
        val outT = node.type
        val zeros = synth()
        out.appendLine("$step$zeros = stablehlo.constant dense<0.0> : ${outT.toMlir()}")
        val scalarT = "tensor<${mlirElementType(outT.dtype)}>"
        val dimNumbers = "#stablehlo.scatter<update_window_dims = [${(2 until upT.rank).joinToString(", ")}], " +
            "inserted_window_dims = [1], input_batching_dims = [0], scatter_indices_batching_dims = [0], " +
            "scatter_dims_to_operand_dims = [1], index_vector_dim = 2>"
        val cur = synth(); val upd = synth(); val sum = synth()
        out.appendLine(
            "$step$name = \"stablehlo.scatter\"($zeros, $idx, $upstream) <{scatter_dimension_numbers = $dimNumbers}> ({",
        )
        out.appendLine("$step ^bb0($cur: $scalarT, $upd: $scalarT):")
        out.appendLine("$step   $sum = stablehlo.add $cur, $upd : $scalarT")
        out.appendLine("$step   stablehlo.return $sum : $scalarT")
        out.appendLine("$step }) : (${outT.toMlir()}, ${iT.toMlir()}, ${upT.toMlir()}) -> ${outT.toMlir()}")
    }

    /**
     * SOFT_CROSS_ENTROPY as `−Σ_axis exp(logSoftmax(teacher)) ⊙ logSoftmax(student)`,
     * reshaped to the keepdims result.
     */
    private fun emitSoftCrossEntropy(step: String, name: String, zs: String, zt: String, node: DxirOp) {
        val inputType = node.operands[0].type
        val axis = readAxis(node, inputType.rank)
        val inT = inputType.toMlir()
        val reducedMlir = reducedType(inputType, listOf(axis)).toMlir()
        val scalarT = "tensor<${mlirElementType(inputType.dtype)}>"
        val logQ = synth(); val logP = synth(); val p = synth(); val prod = synth()
        emitLogSoftmaxAlong(step, logQ, zs, inputType, axis)
        emitLogSoftmaxAlong(step, logP, zt, inputType, axis)
        out.appendLine("$step$p = stablehlo.exponential $logP : $inT")
        out.appendLine("$step$prod = stablehlo.multiply $p, $logQ : $inT")
        val init = synth(); val sum = synth(); val neg = synth()
        out.appendLine("$step$init = stablehlo.constant dense<0.0> : $scalarT")
        out.appendLine(
            "$step$sum = stablehlo.reduce($prod init: $init) applies stablehlo.add across dimensions = [$axis] " +
                ": ($inT, $scalarT) -> $reducedMlir",
        )
        out.appendLine("$step$neg = stablehlo.negate $sum : $reducedMlir")
        out.appendLine("$step$name = stablehlo.reshape $neg : ($reducedMlir) -> ${node.type.toMlir()}")
    }

    private fun emitLogsumexp(
        step: String,
        name: String,
        x: String,
        node: DxirOp,
        inputType: DxirType,
        outputType: DxirType,
    ) {
        val axis = readAxis(node, inputType.rank)
        val expected = reducedType(inputType, listOf(axis))
        require(expected.dims == outputType.dims) {
            "LOGSUMEXP output shape ${outputType.dims} does not match expected ${expected.dims} for axis=$axis"
        }
        val inT = inputType.toMlir()
        val reducedMlir = outputType.toMlir()
        val scalarT = "tensor<${mlirElementType(inputType.dtype)}>"
        val bcDims = broadcastDimsAfterReducing(inputType.rank, listOf(axis))
        val bcDimsStr = bcDims.joinToString(", ")

        val maxInit = synth(); val max = synth()
        out.appendLine("$step$maxInit = stablehlo.constant dense<${negInfLiteral(inputType.dtype)}> : $scalarT")
        out.appendLine(
            "$step$max = stablehlo.reduce($x init: $maxInit) applies stablehlo.maximum across dimensions = [$axis] " +
                ": ($inT, $scalarT) -> $reducedMlir",
        )
        val maxBc = synth(); val shifted = synth(); val e = synth()
        out.appendLine("$step$maxBc = stablehlo.broadcast_in_dim $max, dims = [$bcDimsStr] : ($reducedMlir) -> $inT")
        out.appendLine("$step$shifted = stablehlo.subtract $x, $maxBc : $inT")
        out.appendLine("$step$e = stablehlo.exponential $shifted : $inT")

        val sumInit = synth(); val s = synth(); val logS = synth()
        out.appendLine("$step$sumInit = stablehlo.constant dense<0.0> : $scalarT")
        out.appendLine(
            "$step$s = stablehlo.reduce($e init: $sumInit) applies stablehlo.add across dimensions = [$axis] " +
                ": ($inT, $scalarT) -> $reducedMlir",
        )
        out.appendLine("$step$logS = stablehlo.log $s : $reducedMlir")
        // Final: logS + max, both reduced shape
        out.appendLine("$step$name = stablehlo.add $logS, $max : $reducedMlir")
    }

    /**
     * The `epsilon` attr as it is printed into a constant of [dtype]: at F64 the attr's
     * own value in Double (a Float attr widens exactly, the 1e-5 default is a Double),
     * otherwise [readEps]'s Float.
     */
    private fun epsLiteral(node: DxirOp, dtype: io.tlaloc.core.DType): String {
        if (dtype != F64) return readEps(node).toString()
        return when (val v = node.attrs["epsilon"]) {
            null -> 1e-5.toString()
            is Number -> v.toDouble().toString()
            else -> error("op ${node.op} 'epsilon' attr must be a Number; got ${v::class.simpleName}")
        }
    }

    private fun readEps(node: DxirOp, default: Float = 1e-5f): Float {
        val v = node.attrs["epsilon"]
        return when (v) {
            null -> default
            is Float -> v
            is Double -> v.toFloat()
            is Number -> v.toFloat()
            else -> error("op ${node.op} 'epsilon' attr must be a Number; got ${v::class.simpleName}")
        }
    }

    private fun emitLayerNorm(
        step: String,
        name: String,
        x: String,
        node: DxirOp,
        inputType: DxirType,
    ) {
        val axis = readAxis(node, inputType.rank)
        val eps = epsLiteral(node, inputType.dtype)
        val inT = inputType.toMlir()
        val reducedT = reducedType(inputType, listOf(axis))
        val reducedMlir = reducedT.toMlir()
        val scalarT = "tensor<${mlirElementType(inputType.dtype)}>"
        val bcDims = broadcastDimsAfterReducing(inputType.rank, listOf(axis))
        val bcDimsStr = bcDims.joinToString(", ")
        val n = inputType.dims[axis].toLong().coerceAtLeast(1L)

        // mean = sum(x, axis) / N
        val sumInit = synth(); val sum = synth(); val nConst = synth(); val mean = synth()
        out.appendLine("$step$sumInit = stablehlo.constant dense<0.0> : $scalarT")
        out.appendLine(
            "$step$sum = stablehlo.reduce($x init: $sumInit) applies stablehlo.add across dimensions = [$axis] " +
                ": ($inT, $scalarT) -> $reducedMlir",
        )
        out.appendLine("$step$nConst = stablehlo.constant dense<$n.0> : $reducedMlir")
        out.appendLine("$step$mean = stablehlo.divide $sum, $nConst : $reducedMlir")

        // centered = x - broadcast(mean)
        val meanBc = synth(); val centered = synth()
        out.appendLine("$step$meanBc = stablehlo.broadcast_in_dim $mean, dims = [$bcDimsStr] : ($reducedMlir) -> $inT")
        out.appendLine("$step$centered = stablehlo.subtract $x, $meanBc : $inT")

        // var = sum(centered^2, axis) / N
        val sq = synth(); val sqInit = synth(); val sqSum = synth(); val variance = synth()
        out.appendLine("$step$sq = stablehlo.multiply $centered, $centered : $inT")
        out.appendLine("$step$sqInit = stablehlo.constant dense<0.0> : $scalarT")
        out.appendLine(
            "$step$sqSum = stablehlo.reduce($sq init: $sqInit) applies stablehlo.add across dimensions = [$axis] " +
                ": ($inT, $scalarT) -> $reducedMlir",
        )
        out.appendLine("$step$variance = stablehlo.divide $sqSum, $nConst : $reducedMlir")

        // std = sqrt(var + eps)
        val epsC = synth(); val varPlus = synth(); val std = synth(); val stdBc = synth()
        out.appendLine("$step$epsC = stablehlo.constant dense<$eps> : $reducedMlir")
        out.appendLine("$step$varPlus = stablehlo.add $variance, $epsC : $reducedMlir")
        out.appendLine("$step$std = stablehlo.sqrt $varPlus : $reducedMlir")
        out.appendLine("$step$stdBc = stablehlo.broadcast_in_dim $std, dims = [$bcDimsStr] : ($reducedMlir) -> $inT")
        out.appendLine("$step$name = stablehlo.divide $centered, $stdBc : $inT")
    }

    private fun emitRmsNorm(
        step: String,
        name: String,
        x: String,
        node: DxirOp,
        inputType: DxirType,
    ) {
        val axis = readAxis(node, inputType.rank)
        val eps = epsLiteral(node, inputType.dtype)
        val inT = inputType.toMlir()
        val reducedT = reducedType(inputType, listOf(axis))
        val reducedMlir = reducedT.toMlir()
        val scalarT = "tensor<${mlirElementType(inputType.dtype)}>"
        val bcDims = broadcastDimsAfterReducing(inputType.rank, listOf(axis))
        val bcDimsStr = bcDims.joinToString(", ")
        val n = inputType.dims[axis].toLong().coerceAtLeast(1L)

        // ms = sum(x*x, axis) / N
        val sq = synth(); val sqInit = synth(); val sqSum = synth(); val nConst = synth(); val ms = synth()
        out.appendLine("$step$sq = stablehlo.multiply $x, $x : $inT")
        out.appendLine("$step$sqInit = stablehlo.constant dense<0.0> : $scalarT")
        out.appendLine(
            "$step$sqSum = stablehlo.reduce($sq init: $sqInit) applies stablehlo.add across dimensions = [$axis] " +
                ": ($inT, $scalarT) -> $reducedMlir",
        )
        out.appendLine("$step$nConst = stablehlo.constant dense<$n.0> : $reducedMlir")
        out.appendLine("$step$ms = stablehlo.divide $sqSum, $nConst : $reducedMlir")

        // rms = sqrt(ms + eps)
        val epsC = synth(); val msPlus = synth(); val rms = synth(); val rmsBc = synth()
        out.appendLine("$step$epsC = stablehlo.constant dense<$eps> : $reducedMlir")
        out.appendLine("$step$msPlus = stablehlo.add $ms, $epsC : $reducedMlir")
        out.appendLine("$step$rms = stablehlo.sqrt $msPlus : $reducedMlir")
        out.appendLine("$step$rmsBc = stablehlo.broadcast_in_dim $rms, dims = [$bcDimsStr] : ($reducedMlir) -> $inT")
        out.appendLine("$step$name = stablehlo.divide $x, $rmsBc : $inT")
    }

    /**
     * Shape after reducing the given dims from [inputType]. Dims are removed (not kept-as-1).
     * Element dtype is preserved. Empty dims list means no reduction (identity shape).
     */
    private fun reducedType(inputType: DxirType, dims: List<Int>): DxirType {
        val kept = (0 until inputType.rank).filter { it !in dims }
        return DxirType(inputType.dtype, kept.map { inputType.dims[it] })
    }

    /**
     * Resolve the intermediate (post-`stablehlo.reduce`) shape, plus whether
     * the caller wants keep-dims (size-1 reduced axes preserved in the output).
     *
     * Keep-dims is detected by [outputType] having the same rank
     * as [inputType] (with the reduced axes as size 1). The recognized pattern
     * for RmsNorm (`MUL → MEAN → ... → MUL`) emits the keepdims form, which
     * is what real Llama / Mistral code does. Without this, the LlamaDecoder
     * primal — and any other recognized RMS-norm chain — fails to lower.
     */
    private fun resolveReduceShape(
        inputType: DxirType,
        outputType: DxirType,
        dims: List<Int>,
    ): Pair<DxirType, Boolean> {
        val dropped = reducedType(inputType, dims)
        return when (outputType.rank) {
            dropped.rank -> {
                require(outputType.dims == dropped.dims) {
                    "reduce output shape ${outputType.dims} does not match expected ${dropped.dims} for reducing dims=$dims from ${inputType.dims}"
                }
                dropped to false
            }
            inputType.rank -> {
                val keepDimsExpected = inputType.dims.toMutableList().also { for (d in dims) it[d] = 1 }
                require(outputType.dims == keepDimsExpected) {
                    "keep-dims reduce output shape ${outputType.dims} does not match expected $keepDimsExpected for reducing dims=$dims from ${inputType.dims}"
                }
                dropped to true
            }
            else -> error(
                "reduce output rank ${outputType.rank} must equal either drop-dims rank ${dropped.rank} or input rank ${inputType.rank}; output=${outputType.dims} input=${inputType.dims} dims=$dims",
            )
        }
    }

    /**
     * Re-inflate a reduced (rank N-K) tensor back to the keep-dims (rank N)
     * shape via `stablehlo.broadcast_in_dim`. Returns the SSA name of the
     * inflated value.
     */
    private fun inflateKeepDims(
        step: String,
        name: String,
        intermName: String,
        intermType: DxirType,
        outputType: DxirType,
        inputRank: Int,
        dims: List<Int>,
    ) {
        val keptAxes = (0 until inputRank).filter { it !in dims }
        out.appendLine(
            "$step$name = stablehlo.broadcast_in_dim $intermName, dims = [${keptAxes.joinToString(", ")}] " +
                ": (${intermType.toMlir()}) -> ${outputType.toMlir()}",
        )
    }

    private fun emitReduce(
        step: String,
        name: String,
        x: String,
        inputType: DxirType,
        outputType: DxirType,
        reducer: String,
        initLiteral: String,
        dims: List<Int>,
    ) {
        val (intermType, keepDims) = resolveReduceShape(inputType, outputType, dims)
        val elem = mlirElementType(inputType.dtype)
        val scalarT = "tensor<$elem>"
        val init = synth()
        val reduceTarget = if (keepDims) synth() else name
        out.appendLine("$step$init = stablehlo.constant dense<$initLiteral> : $scalarT")
        out.appendLine(
            "$step$reduceTarget = stablehlo.reduce($x init: $init) applies $reducer across dimensions = [${dims.joinToString(", ")}] " +
                ": (${inputType.toMlir()}, $scalarT) -> ${intermType.toMlir()}",
        )
        if (keepDims) {
            inflateKeepDims(step, name, reduceTarget, intermType, outputType, inputType.rank, dims)
        }
    }

    private fun emitReduceMean(
        step: String,
        name: String,
        x: String,
        inputType: DxirType,
        outputType: DxirType,
        dims: List<Int>,
    ) {
        val (intermType, keepDims) = resolveReduceShape(inputType, outputType, dims)
        val elem = mlirElementType(inputType.dtype)
        val scalarT = "tensor<$elem>"
        val intermMlir = intermType.toMlir()
        val init = synth()
        val sumName = synth()

        out.appendLine("$step$init = stablehlo.constant dense<0.0> : $scalarT")
        out.appendLine(
            "$step$sumName = stablehlo.reduce($x init: $init) applies stablehlo.add across dimensions = [${dims.joinToString(", ")}] " +
                ": (${inputType.toMlir()}, $scalarT) -> $intermMlir",
        )
        // divisor = product of reduced-dim sizes, emitted at *intermediate* type
        // (so the divide happens before keep-dims inflation when applicable)
        val n = dims.map { inputType.dims[it].toLong() }.fold(1L) { acc, d -> acc * d }.coerceAtLeast(1L)
        val divisor = synth()
        out.appendLine("$step$divisor = stablehlo.constant dense<$n.0> : $intermMlir")
        val divTarget = if (keepDims) synth() else name
        out.appendLine("$step$divTarget = stablehlo.divide $sumName, $divisor : $intermMlir")
        if (keepDims) {
            inflateKeepDims(step, name, divTarget, intermType, outputType, inputType.rank, dims)
        }
    }

    /**
     * SUM_TO (numpy unbroadcast): reduce [value] (shape U) down to
     * [template]'s shape (T, T.rank ≤ U.rank, right-aligned). Reduce axes = the
     * leading (U.rank − T.rank) axes ∪ the aligned axes where T == 1 but U > 1.
     * Emitted as a `stablehlo.reduce(add)` over those axes (yielding the dropped
     * shape) followed by a `stablehlo.reshape` re-inserting the size-1 axes to
     * land exactly on T. Dims are concrete at emit time (never sentinels).
     */
    private fun emitSumTo(
        step: String,
        name: String,
        x: String,
        valueType: DxirType,
        templateType: DxirType,
    ) {
        val u = valueType.dims
        val t = templateType.dims
        val ru = u.size
        val rt = t.size
        require(rt <= ru) { "SUM_TO template rank $rt exceeds value rank $ru" }
        val offset = ru - rt
        val reduceAxes = mutableListOf<Int>()
        for (i in 0 until offset) reduceAxes.add(i)
        for (i in 0 until rt) {
            require(t[i] == u[offset + i] || t[i] == 1) {
                "SUM_TO template dim $i = ${t[i]} incompatible with value axis ${offset + i} = ${u[offset + i]}"
            }
            if (t[i] == 1 && u[offset + i] != 1) reduceAxes.add(offset + i)
        }
        if (reduceAxes.isEmpty()) {
            // True identity (T == U): pass the value through unchanged.
            emitReshape(step, name, x, valueType, templateType)
            return
        }
        val dropped = reducedType(valueType, reduceAxes)
        val needReshape = dropped.dims != templateType.dims
        val reduceTarget = if (needReshape) synth() else name
        val elem = mlirElementType(valueType.dtype)
        val scalarT = "tensor<$elem>"
        val init = synth()
        out.appendLine("$step$init = stablehlo.constant dense<0.0> : $scalarT")
        out.appendLine(
            "$step$reduceTarget = stablehlo.reduce($x init: $init) applies stablehlo.add across dimensions = [${reduceAxes.joinToString(", ")}] " +
                ": (${valueType.toMlir()}, $scalarT) -> ${dropped.toMlir()}",
        )
        if (needReshape) {
            emitReshape(step, name, reduceTarget, dropped, templateType)
        }
    }

    /**
     * Read `reduction_dims` attr as List<Int>. Defaults to "all dims" (full reduction, scalar
     * output) which preserves the pre-axis-aware emitter behavior.
     */
    private fun readReductionDims(node: DxirOp, inputType: DxirType): List<Int> {
        val raw = node.attrs["reduction_dims"] ?: return (0 until inputType.rank).toList()
        @Suppress("UNCHECKED_CAST")
        val list = (raw as? List<Int>)
            ?: error("op ${node.op} 'reduction_dims' must be List<Int>; got ${raw::class.simpleName}")
        val normalized = list.map { normalizeAxis(it, inputType.rank) }.sorted().distinct()
        require(normalized.size == list.size) {
            "op ${node.op} has duplicate entries in reduction_dims=$list (after normalization: $normalized)"
        }
        return normalized
    }

    private fun normalizeAxis(axis: Int, rank: Int): Int {
        val n = if (axis < 0) axis + rank else axis
        require(n in 0 until rank) { "axis $axis out of bounds for rank $rank" }
        return n
    }

    /** Broadcast-dimensions mapping for "re-inflating" a reduced tensor back to the original shape. */
    private fun broadcastDimsAfterReducing(originalRank: Int, reducedDims: List<Int>): List<Int> =
        (0 until originalRank).filter { it !in reducedDims }

    private fun emitMatmul(
        step: String,
        name: String,
        a: String,
        b: String,
        aType: DxirType,
        bType: DxirType,
        outType: DxirType,
        node: DxirOp,
    ) {
        val explicit = listOf(
            "lhs_contracting_dims", "rhs_contracting_dims",
            "lhs_batching_dims", "rhs_batching_dims",
        ).any { it in node.attrs }

        // Layer 1 §0.4.241+ — defensive named-inference path. When the
        // operands' DxirType.axisNames are populated AND no explicit
        // contracting/batching attrs were supplied (e.g. hand-built DXIR
        // from a builder test), derive contracting dim positions from the
        // shared axis name. The K2 plugin's contract lowering always sets
        // the explicit attrs (see emitContract in FirLambdaToDxirLowering),
        // so the production path goes through the explicit branch below;
        // this branch exists for emitter-test ergonomics and as a forward
        // compatibility hook for future builder APIs.
        if (!explicit && aType.axisNames.isNotEmpty() && bType.axisNames.isNotEmpty()) {
            val lhsNames = aType.axisNames
            val rhsNames = bType.axisNames
            val shared = lhsNames.filterNotNull().toSet()
                .intersect(rhsNames.filterNotNull().toSet())
            require(shared.size == 1) {
                "named MATMUL inference requires exactly one shared axis name; " +
                    "got lhs=$lhsNames rhs=$rhsNames shared=$shared. " +
                    "For multi-axis or no-shared-axis contraction, supply " +
                    "lhs_contracting_dims / rhs_contracting_dims explicitly."
            }
            val sharedName = shared.single()
            val lhsContract = listOf(lhsNames.indexOf(sharedName))
            val rhsContract = listOf(rhsNames.indexOf(sharedName))
            out.appendLine(
                "$step$name = stablehlo.dot_general $a, $b, " +
                    "contracting_dims = [${lhsContract.joinToString(", ")}] x [${rhsContract.joinToString(", ")}] " +
                    ": (${aType.toMlir()}, ${bType.toMlir()}) -> ${outType.toMlir()}",
            )
            return
        }

        if (!explicit) {
            // §0.4.135 — canonical batched MATMUL convention: all leading axes are
            // batching dims, and the last two are the M/K (lhs) / K/N (rhs) slot.
            // Rank-2 falls through with no batching dims (the original path).
            // Rank-3+ infers `batching_dims = [0..r-3]`, `contracting_dims = [r-1] x [r-2]`.
            require(aType.rank >= 2 && bType.rank >= 2) {
                "MATMUL without batching/contracting attrs requires rank ≥ 2 inputs; got ${aType.dims} x ${bType.dims}."
            }
            // A rank-2 rhs shared by a batched lhs (vmap's `x · W`): contract the lhs's last
            // axis with the rhs's first; the result's axes are the lhs's leading ones, then n.
            if (bType.rank == 2 && aType.rank > 2) {
                out.appendLine(
                    "$step$name = stablehlo.dot_general $a, $b, contracting_dims = [${aType.rank - 1}] x [0] " +
                        ": (${aType.toMlir()}, ${bType.toMlir()}) -> ${outType.toMlir()}",
                )
                return
            }
            require(aType.rank == bType.rank) {
                "MATMUL without batching/contracting attrs requires matching ranks for canonical " +
                    "batched matmul; got ${aType.dims} x ${bType.dims}. For mixed ranks, supply " +
                    "lhs_contracting_dims / rhs_contracting_dims explicitly."
            }
            val r = aType.rank
            val batchPart = if (r == 2) {
                ""
            } else {
                val batchDims = (0 until r - 2).joinToString(", ")
                "batching_dims = [$batchDims] x [$batchDims], "
            }
            out.appendLine(
                "$step$name = stablehlo.dot_general $a, $b, ${batchPart}" +
                    "contracting_dims = [${r - 1}] x [${r - 2}] " +
                    ": (${aType.toMlir()}, ${bType.toMlir()}) -> ${outType.toMlir()}",
            )
            return
        }

        val lhsContract = intListAttr(node, "lhs_contracting_dims")
        val rhsContract = intListAttr(node, "rhs_contracting_dims")
        @Suppress("UNCHECKED_CAST")
        val lhsBatch = (node.attrs["lhs_batching_dims"] as? List<Int>) ?: emptyList()
        @Suppress("UNCHECKED_CAST")
        val rhsBatch = (node.attrs["rhs_batching_dims"] as? List<Int>) ?: emptyList()

        require(lhsContract.size == rhsContract.size) {
            "MATMUL contracting_dims length mismatch: lhs=$lhsContract, rhs=$rhsContract"
        }
        require(lhsBatch.size == rhsBatch.size) {
            "MATMUL batching_dims length mismatch: lhs=$lhsBatch, rhs=$rhsBatch"
        }
        lhsContract.forEach { require(it in 0 until aType.rank) { "lhs_contracting_dim $it out of bounds for rank ${aType.rank}" } }
        rhsContract.forEach { require(it in 0 until bType.rank) { "rhs_contracting_dim $it out of bounds for rank ${bType.rank}" } }
        lhsBatch.forEach { require(it in 0 until aType.rank) { "lhs_batching_dim $it out of bounds for rank ${aType.rank}" } }
        rhsBatch.forEach { require(it in 0 until bType.rank) { "rhs_batching_dim $it out of bounds for rank ${bType.rank}" } }

        val batchingPart = if (lhsBatch.isNotEmpty() || rhsBatch.isNotEmpty()) {
            "batching_dims = [${lhsBatch.joinToString(", ")}] x [${rhsBatch.joinToString(", ")}], "
        } else {
            ""
        }
        out.appendLine(
            "$step$name = stablehlo.dot_general $a, $b, " +
                batchingPart +
                "contracting_dims = [${lhsContract.joinToString(", ")}] x [${rhsContract.joinToString(", ")}] " +
                ": (${aType.toMlir()}, ${bType.toMlir()}) -> ${outType.toMlir()}",
        )
    }

    /**
     * MAXPOOL2D / AVGPOOL2D as `stablehlo.reduce_window` in
     * generic form (there is no compact sugar for reduce_window): max
     * with −∞ init, add with 0 init; AVGPOOL2D follows with a splat
     * multiply by 1/(kh·kw) — the count_include_pad convention pinned at
     * the interpreter's [DxirInterpreter.evalPool2d].
     */
    private fun emitReduceWindow(
        step: String,
        name: String,
        x: String,
        node: DxirOp,
        inputType: DxirType,
    ) {
        require(inputType.rank == 4 && node.type.rank == 4) {
            "${node.op} requires rank-4 NCHW input/output; got ${inputType.dims} / ${node.type.dims}"
        }
        val window = intListAttr(node, "window")
        require(window.size == 2) { "${node.op} needs `window` [kh, kw]; got $window" }
        val strides = (node.attrs["window_strides"] as? List<*>)?.map { (it as Number).toInt() }
            ?: window
        val padding = (node.attrs["padding"] as? List<*>)
            ?.map { row -> (row as List<*>).map { (it as Number).toInt() } }
            ?: listOf(listOf(0, 0), listOf(0, 0))

        val isMax = node.op == OpKind.MAXPOOL2D
        val elem = mlirElementType(inputType.dtype)
        val scalarT = "tensor<$elem>"
        val initLit = if (isMax) negInfLiteral(inputType.dtype) else "0.0"
        val reducer = if (isMax) "stablehlo.maximum" else "stablehlo.add"

        val init = synth()
        val a = synth(); val b = synth(); val r = synth()
        val windowTarget = if (isMax) name else synth()
        val padRows = "[[0, 0], [0, 0], [${padding[0][0]}, ${padding[0][1]}], " +
            "[${padding[1][0]}, ${padding[1][1]}]]"
        out.appendLine("$step$init = stablehlo.constant dense<$initLit> : $scalarT")
        out.appendLine(
            """$step$windowTarget = "stablehlo.reduce_window"($x, $init) <{""" +
                "window_dimensions = array<i64: 1, 1, ${window[0]}, ${window[1]}>, " +
                "window_strides = array<i64: 1, 1, ${strides[0]}, ${strides[1]}>, " +
                "padding = dense<$padRows> : tensor<4x2xi64>}> ({",
        )
        out.appendLine("$step ^bb0($a: $scalarT, $b: $scalarT):")
        out.appendLine("$step   $r = $reducer $a, $b : $scalarT")
        out.appendLine("$step   stablehlo.return $r : $scalarT")
        out.appendLine("$step}) : (${inputType.toMlir()}, $scalarT) -> ${node.type.toMlir()}")
        if (!isMax) {
            val inv = synth()
            val invVal = 1.0 / (window[0] * window[1])
            out.appendLine(
                "$step$inv = stablehlo.constant dense<$invVal> : ${node.type.toMlir()}",
            )
            out.appendLine(
                "$step$name = stablehlo.multiply $windowTarget, $inv : ${node.type.toMlir()}",
            )
        }
    }

    private fun emitConv2d(
        step: String,
        name: String,
        lhs: String,
        rhs: String,
        node: DxirOp,
        lhsType: DxirType,
        rhsType: DxirType,
        kernelLayout: String,   // "[o, i, 0, 1]" for CONV2D, "[i, o, 0, 1]" for CONV_TRANSPOSE2D
    ) {
        val strides = intListAttr(node, "window_strides")
        require(strides.size == 2) { "conv window_strides must be length 2; got $strides" }
        // §0.4.362 — spatial kernel flip (the conv adjoint's dX needs it).
        val reversal = (node.attrs["window_reversal"] as? List<*>)?.map { it as Boolean }
        emitConvolution(
            step, name, lhs, rhs,
            lhsType = lhsType, rhsType = rhsType, outType = node.type,
            kernelLayout = kernelLayout,
            strides = strides,
            padding = conv2dPadding(node),
            lhsDilation = conv2dDilation(node, "lhs_dilation"),
            rhsDilation = conv2dDilation(node, "rhs_dilation"),
            reversal = reversal,
            featureGroupCount = (node.attrs["feature_group_count"] as? Number)?.toInt() ?: 1,
            batchGroupCount = (node.attrs["batch_group_count"] as? Number)?.toInt() ?: 1,
        )
    }

    /**
     * The `stablehlo.convolution` line itself, with every window attr
     * passed in rather than read off a [DxirOp]. [emitConv2d] supplies them from
     * the node's attrs; [emitConvAdjoint] supplies the padding it has just SOLVED
     * at emit time (and the dilations/stride/reversal the adjoint spelling needs).
     */
    private fun emitConvolution(
        step: String,
        name: String,
        lhs: String,
        rhs: String,
        lhsType: DxirType,
        rhsType: DxirType,
        outType: DxirType,
        kernelLayout: String,
        strides: List<Int>,
        padding: List<List<Int>>,
        lhsDilation: List<Int>,
        rhsDilation: List<Int>,
        reversal: List<Boolean>?,
        featureGroupCount: Int = 1,
        batchGroupCount: Int = 1,
    ) {
        require(lhsType.rank == 4) { "conv input must be rank-4 NCHW; got dims ${lhsType.dims}" }
        require(rhsType.rank == 4) { "conv kernel must be rank-4; got dims ${rhsType.dims}" }
        require(outType.rank == 4) { "conv output must be rank-4; got dims ${outType.dims}" }

        val strideStr = strides.joinToString(", ")
        val padStr = padding.joinToString(", ") { "[${it.joinToString(", ")}]" }
        val lhsDilStr = lhsDilation.joinToString(", ")
        val rhsDilStr = rhsDilation.joinToString(", ")
        val reverseStr = if (reversal != null && reversal.any { it }) {
            ", reverse = [${reversal.joinToString(", ")}]"
        } else {
            ""
        }

        out.appendLine(
            "$step$name = stablehlo.convolution($lhs, $rhs) " +
                "dim_numbers = [b, f, 0, 1]x${kernelLayout}->[b, f, 0, 1], " +
                "window = {stride = [$strideStr], pad = [$padStr], " +
                "lhs_dilate = [$lhsDilStr], rhs_dilate = [$rhsDilStr]$reverseStr} " +
                "{batch_group_count = $batchGroupCount : i64, " +
                "feature_group_count = $featureGroupCount : i64} " +
                ": (${lhsType.toMlir()}, ${rhsType.toMlir()}) -> ${outType.toMlir()}",
        )
    }

    /**
     * The fused conv adjoints (see [io.tlaloc.ir.OpKind.CONV2D_DATA_ADJOINT]).
     *
     * Their padding is a function of the primal's extents, and at EMIT time those
     * extents are concrete (the GPU path requires static shapes), so the very solve
     * the interpreter and the host twins perform at runtime is performed here once
     * — and what lands in the module is an ordinary `stablehlo.convolution`. The
     * resulting MLIR is the same the unfused gradient rule produced, so the
     * existing real-XLA certification of that form covers this path.
     *
     * The kernel adjoint emits its batch↔feature transposes EXPLICITLY rather than
     * spelling the swap through `dim_numbers`: identical semantics to the other two
     * engines and no reliance on output-dim-number subtleties. XLA folds the
     * transposes into the convolution's layout.
     */
    private fun emitConvAdjoint(step: String, name: String, ops: List<String>, node: DxirOp) {
        val dataAdj = node.op == OpKind.CONV2D_DATA_ADJOINT
        // §0.4.429 — grouped adjoint EMISSION is a named deferral: XLA spells a
        // grouped data-grad through a per-group kernel reshuffle ([O, I/g, kh, kw]
        // reshaped and transposed into the transposed conv's grouped layout) and a
        // grouped kernel-grad through batch_group_count, neither of which this
        // adjoint spelling performs. Refusing loudly beats emitting a groups = 1
        // convolution whose operand types no longer match. The interpreter handles
        // groups by symmetric per-group channel slicing.
        val fgcAdj = (node.attrs["feature_group_count"] as? Number)?.toInt() ?: 1
        require(fgcAdj == 1) {
            "${node.op}: feature_group_count $fgcAdj unsupported in emission — grouped " +
                "conv-adjoint emission is not supported (the interpreter handles groups)"
        }
        require(node.operands.size == 3) {
            "${node.op} takes (upstream, kernel, xTemplate) or (x, upstream, wTemplate); " +
                "got ${node.operands.size} operands"
        }
        val upType = if (dataAdj) node.operands[0].type else node.operands[1].type
        val otherType = if (dataAdj) node.operands[1].type else node.operands[0].type
        val upRef = if (dataAdj) ops[0] else ops[1]
        val otherRef = if (dataAdj) ops[1] else ops[0]
        val outType = node.type
        require(upType.rank == 4 && otherType.rank == 4 && outType.rank == 4) {
            "${node.op} requires rank-4 operands and result; got " +
                "${upType.dims} / ${otherType.dims} / ${outType.dims}"
        }
        val s = intListAttr(node, "window_strides")
        require(s.size == 2) { "${node.op} window_strides must be length 2; got $s" }
        val d = conv2dDilation(node, "rhs_dilation")
        val primalPad = conv2dPadding(node)
        // operands[2] is the shape template: its extents are the result's, which
        // `outType` already carries, so it contributes nothing to the MLIR.
        if (dataAdj) {
            emitDataAdjointConvolution(
                step, name, upRef, otherRef, upType, otherType, outType, s, d, primalPad,
            )
            return
        }
        emitKernelAdjointExpansion(
            step, name, otherRef, upRef, otherType, upType, outType, s, d, primalPad,
        )
    }

    /**
     * The solved-padding, lhs-dilated, tap-reversed transposed
     * convolution that IS a forward conv's data adjoint. Lifted out of
     * [emitConvAdjoint] so the transposed-conv adjoints can reuse it: there the
     * primal is `conv(dilate(x, L), swap01(w))`, so this runs against the DILATED
     * shape ([outType] = the dilated input's) and the caller slices the dilation
     * back out afterwards.
     *
     * The solve, per spatial axis, with `hOut` the upstream's extent and `H` the
     * target's: `dilSize = (hOut−1)·s + 1`, `kEff = (k−1)·d + 1`,
     * `low = kEff − 1 − p_low`, `high = p_low + H − dilSize`.
     */
    private fun emitDataAdjointConvolution(
        step: String,
        name: String,
        upRef: String,
        kernelRef: String,
        upType: DxirType,
        kernelType: DxirType,
        outType: DxirType,
        strides: List<Int>,
        rhsDil: List<Int>,
        primalPad: List<List<Int>>,
    ) {
        val padding = (0..1).map { a ->
            val dilSize = (upType.dims[2 + a] - 1) * strides[a] + 1
            val kEff = (kernelType.dims[2 + a] - 1) * rhsDil[a] + 1
            val low = kEff - 1 - primalPad[a][0]
            listOf(low, primalPad[a][0] + outType.dims[2 + a] - dilSize)
        }
        emitConvolution(
            step, name, upRef, kernelRef,
            lhsType = upType, rhsType = kernelType, outType = outType,
            kernelLayout = "[i, o, 0, 1]",
            strides = listOf(1, 1),
            padding = padding,
            lhsDilation = strides,
            rhsDilation = rhsDil,
            reversal = listOf(true, true),
        )
    }

    /**
     * The transpose/conv/transpose expansion that IS a forward conv's
     * kernel adjoint, lifted out of [emitConvAdjoint] for the same reason.
     * [outType] is the final OIHW kernel shape; the inner convolution produces it
     * with the channel axes swapped. Solve per axis: `dilSize = (hOut−1)·s + 1`,
     * `low = p_low`, `high = (k−1)·d + dilSize − H − p_low`, where `k` is the
     * target kernel's spatial extent and `H` the primal input's.
     */
    private fun emitKernelAdjointExpansion(
        step: String,
        name: String,
        xRef: String,
        upRef: String,
        xType: DxirType,
        upType: DxirType,
        outType: DxirType,
        strides: List<Int>,
        rhsDil: List<Int>,
        primalPad: List<List<Int>>,
    ) {
        val padding = (0..1).map { a ->
            val dilSize = (upType.dims[2 + a] - 1) * strides[a] + 1
            val low = primalPad[a][0]
            listOf(low, (outType.dims[2 + a] - 1) * rhsDil[a] + dilSize - xType.dims[2 + a] - low)
        }
        val swap = listOf(1, 0, 2, 3)
        val xTType = DxirType(outType.dtype, swap.map { xType.dims[it] })
        val upTType = DxirType(outType.dtype, swap.map { upType.dims[it] })
        val dwtType = DxirType(outType.dtype, swap.map { outType.dims[it] })
        val xT = synth()
        val upT = synth()
        val dwt = synth()
        out.appendLine(
            "$step$xT = stablehlo.transpose $xRef, dims = [1, 0, 2, 3] " +
                ": (${xType.toMlir()}) -> ${xTType.toMlir()}",
        )
        out.appendLine(
            "$step$upT = stablehlo.transpose $upRef, dims = [1, 0, 2, 3] " +
                ": (${upType.toMlir()}) -> ${upTType.toMlir()}",
        )
        emitConvolution(
            step, dwt, xT, upT,
            lhsType = xTType, rhsType = upTType, outType = dwtType,
            kernelLayout = "[o, i, 0, 1]",
            strides = rhsDil,
            padding = padding,
            lhsDilation = listOf(1, 1),
            rhsDilation = strides,
            reversal = null,
        )
        out.appendLine(
            "$step$name = stablehlo.transpose $dwt, dims = [1, 0, 2, 3] " +
                ": (${dwtType.toMlir()}) -> ${outType.toMlir()}",
        )
    }

    /**
     * The fused TRANSPOSED-conv adjoints (`CONV_TRANSPOSE2D_DATA_ADJOINT`
     * / `_KERNEL_ADJOINT`).
     *
     * The interpreter and host twins invert the primal's tap equation per element,
     * which StableHLO has no primitive for, so emission goes through the identity
     * that a transposed conv IS a forward conv of the dilated input:
     *
     *     convT(x, w; s, L, d, p) ≡ conv(dilate(x, L), swap01(w); s, d, p)
     *
     * which reduces both adjoints to pieces this emitter already has:
     * - `dX` = strided-slice( [emitDataAdjointConvolution] of `dy` against
     *   `swap01(w)`, stride `L` ). The data adjoint lands on the DILATED shape, and
     *   every L-th element of an interior-dilated tensor is the original value, so a
     *   strided slice undoes the dilation — the intervening positions are the
     *   inserted zeros, which the data gradient only ever contributes to spuriously.
     * - `dW` = `swap01`( [emitKernelAdjointExpansion] over `dilate(x, L)` and `dy` ).
     *   The kernel adjoint produces the gradient w.r.t. the FORWARD conv's OIHW
     *   kernel, so one channel swap maps it back to the IOHW layout `convT` uses.
     *
     * `window_reversal` is REJECTED here. With a reversed primal the data side would
     * need `!r` and the kernel side a compensating flip, and that identity is
     * unverified; nothing user-reachable sets it (`convTranspose2d`'s FIR arm never
     * emits the attr, and the host sugar passes `false`), while the interpreter and
     * host twins handle any reversal. Failing loudly beats shipping a
     * plausible-looking wrong kernel; the maxpool adjoint emitter makes the same
     * call.
     */
    private fun emitConvTransposeAdjoint(step: String, name: String, ops: List<String>, node: DxirOp) {
        val dataAdj = node.op == OpKind.CONV_TRANSPOSE2D_DATA_ADJOINT
        // §0.4.429 — same named deferral as emitConvAdjoint's; nothing produces
        // these nodes with groups today (ConvTranspose2dRule refuses first).
        val fgcAdj = (node.attrs["feature_group_count"] as? Number)?.toInt() ?: 1
        require(fgcAdj == 1) {
            "${node.op}: feature_group_count $fgcAdj unsupported in emission — grouped " +
                "conv-adjoint emission is not supported"
        }
        require(node.operands.size == 3) {
            "${node.op} takes (upstream, kernel, xTemplate) or (x, upstream, wTemplate); " +
                "got ${node.operands.size} operands"
        }
        val upType = if (dataAdj) node.operands[0].type else node.operands[1].type
        val otherType = if (dataAdj) node.operands[1].type else node.operands[0].type
        val upRef = if (dataAdj) ops[0] else ops[1]
        val otherRef = if (dataAdj) ops[1] else ops[0]
        val outType = node.type
        require(upType.rank == 4 && otherType.rank == 4 && outType.rank == 4) {
            "${node.op} requires rank-4 operands and result; got " +
                "${upType.dims} / ${otherType.dims} / ${outType.dims}"
        }
        val s = intListAttr(node, "window_strides")
        require(s.size == 2) { "${node.op} window_strides must be length 2; got $s" }
        val lhsDil = conv2dDilation(node, "lhs_dilation")
        val rhsDil = conv2dDilation(node, "rhs_dilation")
        val primalPad = conv2dPadding(node)
        val rev = (node.attrs["window_reversal"] as? List<*>)?.map { it as Boolean }
        require(rev == null || rev.none { it }) {
            "${node.op}: StableHLO emission does not support window_reversal $rev — the " +
                "convolution identity it is built on would need !r on the data side and a " +
                "compensating flip on the kernel side, which is unverified. The interpreter " +
                "and host twins handle any reversal."
        }

        // x's extents: the data adjoint's RESULT is x; for the kernel adjoint x is
        // operand 0. The IOHW kernel is operand 1 for dX and the result for dW.
        val xType = if (dataAdj) outType else otherType
        val wType = if (dataAdj) otherType else outType
        val hDil = (xType.dims[2] - 1) * lhsDil[0] + 1
        val wDil = (xType.dims[3] - 1) * lhsDil[1] + 1
        val dilType = DxirType(outType.dtype, listOf(xType.dims[0], xType.dims[1], hDil, wDil))
        // swap01 of the IOHW kernel: [Ci, Co, kh, kw] → OIHW [Co, Ci, kh, kw].
        val swappedType = DxirType(
            outType.dtype,
            listOf(wType.dims[1], wType.dims[0], wType.dims[2], wType.dims[3]),
        )

        if (dataAdj) {
            val wSwapped = synth()
            out.appendLine(
                "$step$wSwapped = stablehlo.transpose $otherRef, dims = [1, 0, 2, 3] " +
                    ": (${wType.toMlir()}) -> ${swappedType.toMlir()}",
            )
            val conv = synth()
            emitDataAdjointConvolution(
                step, conv, upRef, wSwapped, upType, swappedType, dilType, s, rhsDil, primalPad,
            )
            // Undo the dilation: take every lhsDil-th element of each spatial axis.
            val dims = dilType.dims
            out.appendLine(
                "$step$name = stablehlo.slice $conv [" +
                    dims.indices.joinToString(", ") { i ->
                        val stride = if (i >= 2) lhsDil[i - 2] else 1
                        if (stride == 1) "0:${dims[i]}" else "0:${dims[i]}:$stride"
                    } +
                    "] : (${dilType.toMlir()}) -> ${outType.toMlir()}",
            )
            return
        }

        val xDil = synth()
        emitPadLine(
            step, xDil, otherRef, otherType, dilType,
            low = List(4) { 0 },
            high = List(4) { 0 },
            interior = listOf(0, 0, lhsDil[0] - 1, lhsDil[1] - 1),
        )
        val dk = synth()
        emitKernelAdjointExpansion(
            step, dk, xDil, upRef, dilType, upType, swappedType, s, rhsDil, primalPad,
        )
        out.appendLine(
            "$step$name = stablehlo.transpose $dk, dims = [1, 0, 2, 3] " +
                ": (${swappedType.toMlir()}) -> ${outType.toMlir()}",
        )
    }

    /**
     * The fused avgpool adjoint, expanded into exactly the MLIR the
     * unfused gradient rule produced: fold channels into the batch dim, one lhs-dilated
     * `stablehlo.convolution` against a uniform `1/(kh·kw)` splat kernel (IOHW
     * `[1,1,kh,kw]`, so a single-channel kernel applies depthwise without
     * grouped-conv support), then fold back.
     *
     * Emit time is where the padding gets solved — the dims are concrete here,
     * unlike at transform time under `grad {}` — with the same formula the
     * interpreter and the host twin apply at runtime:
     *
     *     dilSize = (hOut−1)·s + 1,   low = kh − 1 − p_low,   high = p_low + H − dilSize
     *
     * Keeping this expansion rather than a `feature_group_count = C` depthwise convolution
     * means the module uses only the convolution and reduce_window patterns already certified
     * against real XLA. The value convention matches the interpreter's count_include_pad: the
     * splat carries `1/(kh·kw)` for the FULL window.
     */
    private fun emitAvgPoolGrad(step: String, name: String, up: String, node: DxirOp) {
        val upType = node.operands[0].type
        val outType = node.type
        require(upType.rank == 4 && outType.rank == 4) {
            "${node.op} requires rank-4 NCHW upstream/result; got ${upType.dims} / ${outType.dims}"
        }
        val window = intListAttr(node, "window")
        require(window.size == 2) { "${node.op} needs `window` [kh, kw]; got $window" }
        val strides = intListAttr(node, "window_strides").let { if (it.size == 2) it else window }
        val primalPad = conv2dPadding(node)
        val (nB, c, h, w) = outType.dims
        val hOut = upType.dims[2]
        val wOut = upType.dims[3]
        val padding = (0..1).map { a ->
            val dilSize = (upType.dims[2 + a] - 1) * strides[a] + 1
            val low = window[a] - 1 - primalPad[a][0]
            listOf(low, primalPad[a][0] + outType.dims[2 + a] - dilSize)
        }

        val foldedT = DxirType(outType.dtype, listOf(nB * c, 1, hOut, wOut))
        val kernelT = DxirType(outType.dtype, listOf(1, 1, window[0], window[1]))
        val convT = DxirType(outType.dtype, listOf(nB * c, 1, h, w))
        val folded = synth()
        val kernel = synth()
        val conv = synth()
        emitReshape(step, folded, up, upType, foldedT)
        // An f64 graph gets the reciprocal in Double; the Float spelling stays for f32.
        val scale = if (outType.dtype == F64) {
            mlirFloatLiteral((1.0 / (window[0] * window[1])).toString())
        } else {
            mlirFloatLiteral((1.0f / (window[0] * window[1])).toString())
        }
        out.appendLine("$step$kernel = stablehlo.constant dense<$scale> : ${kernelT.toMlir()}")
        emitConvolution(
            step, conv, folded, kernel,
            lhsType = foldedT, rhsType = kernelT, outType = convT,
            kernelLayout = "[i, o, 0, 1]",
            strides = listOf(1, 1),
            padding = padding,
            lhsDilation = strides,
            rhsDilation = listOf(1, 1),
            reversal = null,
        )
        emitReshape(step, name, conv, convT, outType)
    }

    /**
     * The fused maxpool adjoint, expanded into the upsample-and-mask MLIR
     * the unfused gradient rule produced (certified against real XLA on GPU):
     * nearest-upsample both the pooled value and the upstream back to x's shape via
     * `[N,C,Ho,Wo] → [N,C,Ho,1,Wo,1] → broadcast → [N,C,Ho,kh,Wo,kw] → [N,C,H,W]`,
     * then `select(x == U(y), U(dY), 0)`. Row-major flattening makes that
     * reshape/broadcast/reshape exactly per-window replication.
     *
     * Which is why it needs exact tiling — `strides == window`, zero padding, and
     * `H == Ho·kh` / `W == Wo·kw` — and why those are checked HERE rather than in
     * MaxPool2dRule: they are extent facts, and emit time is the first moment the
     * extents exist. Under `grad {}` they are -1 sentinels, which is what made the
     * rule's old `h % k[0] == 0` guard reject every symbolic maxpool. The host and
     * interpreter invert the window instead and handle a remainder correctly (inputs
     * the truncated last window never covered get no gradient), so a general-stride
     * or padded maxpool gradient works there and fails loudly here.
     *
     * Deliberately NOT `stablehlo.select_and_scatter`, the canonical single-op
     * spelling: it picks ONE winner per window, while every other engine routes the
     * full upstream to every within-window tie. Exact ties are common after a relu,
     * and the backends must not disagree.
     */
    private fun emitMaxPoolGrad(step: String, name: String, ops: List<String>, node: DxirOp) {
        require(node.operands.size == 3) {
            "${node.op} takes (upstream, x, y); got ${node.operands.size} operands"
        }
        val upType = node.operands[0].type
        val xType = node.operands[1].type
        val yType = node.operands[2].type
        val outType = node.type
        require(upType.rank == 4 && xType.rank == 4 && outType.rank == 4) {
            "${node.op} requires rank-4 NCHW operands/result; got " +
                "${upType.dims} / ${xType.dims} / ${outType.dims}"
        }
        val window = intListAttr(node, "window")
        require(window.size == 2) { "${node.op} needs `window` [kh, kw]; got $window" }
        val strides = intListAttr(node, "window_strides").let { if (it.size == 2) it else window }
        val padding = conv2dPadding(node)
        require(strides == window && padding.all { it == listOf(0, 0) }) {
            "${node.op}: StableHLO emission needs the non-overlapping zero-padding pool — the " +
                "upsample expansion cannot tile otherwise; got window=$window strides=$strides " +
                "padding=$padding"
        }
        val (nB, c, h, w) = outType.dims
        val hOut = upType.dims[2]
        val wOut = upType.dims[3]
        require(h == hOut * window[0] && w == wOut * window[1]) {
            "${node.op}: StableHLO emission needs window-divisible spatial dims " +
                "([$h, $w] vs [$hOut, $wOut] × $window); the host and interpreter paths handle " +
                "a remainder, this expansion cannot"
        }

        val narrow = DxirType(outType.dtype, listOf(nB, c, hOut, 1, wOut, 1))
        val wide = DxirType(outType.dtype, listOf(nB, c, hOut, window[0], wOut, window[1]))
        val boolT = DxirType(Bool, outType.dims)
        val dims6 = (0 until 6).joinToString(", ")

        fun upsample(src: String, srcType: DxirType): String {
            val r6 = synth()
            val b6 = synth()
            val back = synth()
            emitReshape(step, r6, src, srcType, narrow)
            out.appendLine(
                "$step$b6 = stablehlo.broadcast_in_dim $r6, dims = [$dims6] " +
                    ": (${narrow.toMlir()}) -> ${wide.toMlir()}",
            )
            emitReshape(step, back, b6, wide, outType)
            return back
        }

        val uy = upsample(ops[2], yType)
        val uup = upsample(ops[0], upType)
        val mask = synth()
        val zero = synth()
        // Both compare operands are at x's shape: `uy` is the UPSAMPLED pooled
        // value, so its type is `outType`, not the pooled `yType` it came from.
        out.appendLine(
            "$step$mask = stablehlo.compare  EQ, ${ops[1]}, $uy,  FLOAT : " +
                "(${xType.toMlir()}, ${outType.toMlir()}) -> ${boolT.toMlir()}",
        )
        out.appendLine("$step$zero = stablehlo.constant dense<0.0> : ${outType.toMlir()}")
        out.appendLine(
            "$step$name = stablehlo.select $mask, $uup, $zero : " +
                "${boolT.toMlir()}, ${outType.toMlir()}",
        )
    }

    private fun emitScatter(
        step: String,
        name: String,
        operand: String,
        scatterIndices: String,
        updates: String,
        node: DxirOp,
        operandType: DxirType,
        indicesType: DxirType,
        updatesType: DxirType,
    ) {
        // §0.4.114 — substrate-shape detection. The autograd-emitted SCATTER (§0.4.41,
        // §0.4.114) carries scalar I32 idx + no attrs and means `arr[idx] = v` (rank-1)
        // or `arr[idx, :] = row` (rank-2). Synthesize the canonical stablehlo.scatter
        // attrs for those shapes; the general attr-driven path handles everything else.
        val isSubstrateShape = "scatter_dims_to_operand_dims" !in node.attrs &&
            indicesType.isScalar &&
            indicesType.dtype == I32
        if (isSubstrateShape) {
            emitSubstrateScatter(
                step, name, operand, scatterIndices, updates,
                operandType = operandType,
                indicesType = indicesType,
                updatesType = updatesType,
                outType = node.type,
            )
            return
        }

        @Suppress("UNCHECKED_CAST")
        val updateWindowDims = (node.attrs["update_window_dims"] as? List<Int>) ?: emptyList()
        @Suppress("UNCHECKED_CAST")
        val insertedWindowDims = (node.attrs["inserted_window_dims"] as? List<Int>) ?: emptyList()
        val scatterDimsToOperandDims = intListAttr(node, "scatter_dims_to_operand_dims")
        val indexVectorDim = intAttr(node, "index_vector_dim")
        val reduction = (node.attrs["reduction"] as? String) ?: "replace"
        val indicesAreSorted = (node.attrs["indices_are_sorted"] as? Boolean) ?: false
        val uniqueIndices = (node.attrs["unique_indices"] as? Boolean) ?: false

        require(node.type.dims == operandType.dims) {
            "SCATTER output shape ${node.type.dims} must match operand shape ${operandType.dims}"
        }
        require(indexVectorDim in 0..indicesType.rank) {
            "SCATTER index_vector_dim $indexVectorDim out of bounds for indices rank ${indicesType.rank}"
        }

        val scalarT = "tensor<${mlirElementType(operandType.dtype)}>"

        val dimNumbers = buildString {
            append("#stablehlo.scatter<")
            val parts = mutableListOf<String>()
            if (updateWindowDims.isNotEmpty()) {
                parts += "update_window_dims = [${updateWindowDims.joinToString(", ")}]"
            }
            if (insertedWindowDims.isNotEmpty()) {
                parts += "inserted_window_dims = [${insertedWindowDims.joinToString(", ")}]"
            }
            parts += "scatter_dims_to_operand_dims = [${scatterDimsToOperandDims.joinToString(", ")}]"
            parts += "index_vector_dim = $indexVectorDim"
            append(parts.joinToString(", "))
            append(">")
        }

        val flagParts = mutableListOf("scatter_dimension_numbers = $dimNumbers")
        if (indicesAreSorted) flagParts += "indices_are_sorted = true"
        if (uniqueIndices) flagParts += "unique_indices = true"

        val cur = synth(); val upd = synth(); val body = synth()

        out.appendLine(
            """$step$name = "stablehlo.scatter"($operand, $scatterIndices, $updates) <{${flagParts.joinToString(", ")}}> ({""",
        )
        out.appendLine("$step ^bb0($cur: $scalarT, $upd: $scalarT):")
        val returnVal = when (reduction) {
            "replace" -> upd
            "add" -> {
                out.appendLine("$step   $body = stablehlo.add $cur, $upd : $scalarT")
                body
            }
            "multiply", "mul" -> {
                out.appendLine("$step   $body = stablehlo.multiply $cur, $upd : $scalarT")
                body
            }
            "max", "maximum" -> {
                out.appendLine("$step   $body = stablehlo.maximum $cur, $upd : $scalarT")
                body
            }
            "min", "minimum" -> {
                out.appendLine("$step   $body = stablehlo.minimum $cur, $upd : $scalarT")
                body
            }
            else -> error(
                "SCATTER unknown 'reduction'='$reduction'; expected one of: replace, add, mul, max, min",
            )
        }
        out.appendLine("$step   stablehlo.return $returnVal : $scalarT")
        out.appendLine(
            "$step }) : (${operandType.toMlir()}, ${indicesType.toMlir()}, ${updatesType.toMlir()}) -> ${node.type.toMlir()}",
        )
    }

    /**
     * Lowering for the `:autograd`-emitted [OpKind.SCATTER_ADD] substrate
     * shape (`base[idx] += value`, no attrs). Two operand ranks are supported,
     * matching the [DxirInterpreter] arms:
     *
     *  - rank-1: `base: tensor<NxF>, idx: scalar I32, value: scalar F`.
     *  - rank-2: `base: tensor<MxNxF>, idx: scalar I32, value: tensor<NxF>`.
     *
     * Both operands flow into `stablehlo.scatter` directly with no reshape: with
     * `index_vector_dim = 0` and a rank-0 `scatter_indices`, the StableHLO spec
     * implicitly expands by a trailing 1-dim, and the rank arithmetic
     * `rank(updates) == rank(scatter_indices_expanded) - 1 + size(update_window_dims)`
     * collapses cleanly to `rank(value)`. The body computation is `stablehlo.add`
     * (the "_ADD" in `SCATTER_ADD`). The general [emitScatter] path handles arbitrary
     * stablehlo-style scatter; this path is dedicated to the substrate shape that
     * `GatherRule` emits.
     *
     * The `in_place` attr (the destructive-mutation marker) is intentionally
     * IGNORED here: stablehlo.scatter is functional, not in-place. The marker is a
     * synthesis-side hint for the host-runtime path; emitting through StableHLO
     * always produces a fresh tensor regardless.
     */
    private fun emitScatterAdd(
        step: String,
        name: String,
        base: String,
        idx: String,
        value: String,
        node: DxirOp,
        baseType: DxirType,
        idxType: DxirType,
        valueType: DxirType,
    ) {
        require(baseType.rank >= 1) {
            "SCATTER_ADD base must be rank ≥ 1 (substrate shape); got rank=${baseType.rank}"
        }
        require(idxType.isScalar && idxType.dtype == I32) {
            "SCATTER_ADD idx must be scalar I32 (substrate shape); got $idxType"
        }
        val expectedValueRank = baseType.rank - 1
        require(valueType.rank == expectedValueRank) {
            "SCATTER_ADD value must be rank-$expectedValueRank for rank-${baseType.rank} base; got rank=${valueType.rank}"
        }
        require(node.type.dims == baseType.dims) {
            "SCATTER_ADD result shape ${node.type.dims} must match base shape ${baseType.dims}"
        }

        val scalarT = "tensor<${mlirElementType(baseType.dtype)}>"

        // Dimension numbers: scalar idx (rank-0) with index_vector_dim=0 triggers
        // implicit trailing-1 expansion, so the effective scatter_indices rank is 1.
        // `update_window_dims` indexes into UPDATES' axes (not operand's). For rank-r
        // base, updates is rank-(r-1) (all dims except axis 0 of operand), so the
        // window dims are 0..r-2 of updates — those map to operand axes 1..r-1
        // (since operand axis 0 is inserted via the index). For rank-1 base, updates
        // is rank-0 (scalar) and there are no window dims at all.
        val updateWindowDims = (0 until expectedValueRank).toList()
        val dimNumbers = buildString {
            append("#stablehlo.scatter<")
            val parts = mutableListOf<String>()
            if (updateWindowDims.isNotEmpty()) {
                parts += "update_window_dims = [${updateWindowDims.joinToString(", ")}]"
            }
            parts += "inserted_window_dims = [0]"
            parts += "scatter_dims_to_operand_dims = [0]"
            parts += "index_vector_dim = 0"
            append(parts.joinToString(", "))
            append(">")
        }

        val cur = synth(); val upd = synth()
        out.appendLine(
            """$step$name = "stablehlo.scatter"($base, $idx, $value) <{scatter_dimension_numbers = $dimNumbers, unique_indices = true}> ({""",
        )
        out.appendLine("$step ^bb0($cur: $scalarT, $upd: $scalarT):")
        if (isZeroBroadcastBase(node.operands[0])) {
            // §0.4.133 — scatter-into-zeros peephole. SCATTER_ADD with a base of
            // BROADCAST(const(0), …) (the canonical shape produced by [GatherRule]'s
            // adjoint) is structurally equivalent to a replace-body scatter, since
            // 0 + x = x. Emit `return upd` directly so the lowered MLIR matches the
            // SCATTER (replace) substrate's body — gives XLA's optimiser a head start
            // and removes a dead `cur` SSA value from the inner block.
            out.appendLine("$step   stablehlo.return $upd : $scalarT")
        } else {
            val sum = synth()
            out.appendLine("$step   $sum = stablehlo.add $cur, $upd : $scalarT")
            out.appendLine("$step   stablehlo.return $sum : $scalarT")
        }
        out.appendLine(
            "$step }) : (${baseType.toMlir()}, ${idxType.toMlir()}, ${valueType.toMlir()}) -> ${node.type.toMlir()}",
        )
    }

    /**
     * Recognise the scatter-into-zeros base pattern: `BROADCAST(const(0))`
     * (the canonical shape [GatherRule] emits for the gradient of GATHER) or a
     * literal rank-N const tensor where every element is zero. Returns true if the
     * operand is a compile-time-known zero tensor.
     *
     * This is intentionally narrow — only the BROADCAST-of-scalar-zero shape and
     * the FloatArray-of-zeros shape match. More elaborate "is zero" detection
     * (e.g., zero literal arithmetic, transitive zero propagation) is out of
     * scope for this emitter peephole.
     */
    private fun isZeroBroadcastBase(node: io.tlaloc.ir.DxirNode): Boolean {
        if (node !is DxirOp) return false
        if (node.op != OpKind.BROADCAST) return false
        if (node.operands.size != 1) return false
        val operand = node.operands[0]
        if (operand !is io.tlaloc.ir.DxirConst) return false
        return when (val v = operand.value) {
            is Number -> v.toDouble() == 0.0
            is FloatArray -> v.all { it == 0f }
            else -> false
        }
    }

    /**
     * Lowering for the autograd-emitted [OpKind.SCATTER] substrate shape
     * (`base[idx] = value`, no attrs). Two operand ranks are supported,
     * matching the [DxirInterpreter] arms:
     *
     *  - rank-1 base + scalar idx + scalar value → rank-1 result.
     *  - rank-2 base + scalar idx + rank-1 [N] value → rank-2 [M, N] result (replaces
     *    row [idx]).
     *
     * Same dimension-numbers shape as [emitScatterAdd]; the only difference is the
     * body computation: SCATTER returns `upd` directly (replace semantics), whereas
     * SCATTER_ADD adds `cur + upd`.
     */
    private fun emitSubstrateScatter(
        step: String,
        name: String,
        base: String,
        idx: String,
        value: String,
        operandType: DxirType,
        indicesType: DxirType,
        updatesType: DxirType,
        outType: DxirType,
    ) {
        require(operandType.rank >= 1) {
            "substrate SCATTER base must be rank ≥ 1; got rank=${operandType.rank}"
        }
        require(indicesType.isScalar && indicesType.dtype == I32) {
            "substrate SCATTER idx must be scalar I32; got $indicesType"
        }
        val expectedValueRank = operandType.rank - 1
        require(updatesType.rank == expectedValueRank) {
            "substrate SCATTER value must be rank-$expectedValueRank for rank-${operandType.rank} base; got rank=${updatesType.rank}"
        }
        require(outType.dims == operandType.dims) {
            "substrate SCATTER result shape ${outType.dims} must match base shape ${operandType.dims}"
        }

        val scalarT = "tensor<${mlirElementType(operandType.dtype)}>"

        // §0.4.132 — generalised to any rank ≥ 1. `update_window_dims` covers all
        // axes of `updates` (rank r-1), since the indexed axis 0 of operand is
        // inserted via the scalar index and not present in updates.
        val updateWindowDims = (0 until expectedValueRank).toList()
        val dimNumbers = buildString {
            append("#stablehlo.scatter<")
            val parts = mutableListOf<String>()
            if (updateWindowDims.isNotEmpty()) {
                parts += "update_window_dims = [${updateWindowDims.joinToString(", ")}]"
            }
            parts += "inserted_window_dims = [0]"
            parts += "scatter_dims_to_operand_dims = [0]"
            parts += "index_vector_dim = 0"
            append(parts.joinToString(", "))
            append(">")
        }

        val cur = synth(); val upd = synth()
        out.appendLine(
            """$step$name = "stablehlo.scatter"($base, $idx, $value) <{scatter_dimension_numbers = $dimNumbers, unique_indices = true}> ({""",
        )
        out.appendLine("$step ^bb0($cur: $scalarT, $upd: $scalarT):")
        // Replace semantics: return the update value, ignoring the current value.
        out.appendLine("$step   stablehlo.return $upd : $scalarT")
        out.appendLine(
            "$step }) : (${operandType.toMlir()}, ${indicesType.toMlir()}, ${updatesType.toMlir()}) -> ${outType.toMlir()}",
        )
    }

    private fun emitManualComputation(
        step: String,
        name: String,
        operandNames: List<String>,
        node: DxirOp,
    ) {
        @Suppress("UNCHECKED_CAST")
        val inShardings = (node.attrs["in_shardings"] as? List<DxirSharding>)
            ?: error("MANUAL_COMPUTATION requires 'in_shardings' attr: List<DxirSharding>")
        @Suppress("UNCHECKED_CAST")
        val outShardings = (node.attrs["out_shardings"] as? List<DxirSharding>)
            ?: error("MANUAL_COMPUTATION requires 'out_shardings' attr: List<DxirSharding>")
        @Suppress("UNCHECKED_CAST")
        val manualAxes = (node.attrs["manual_axes"] as? List<String>)
            ?: emptyList()

        require(inShardings.size == operandNames.size) {
            "MANUAL_COMPUTATION in_shardings length ${inShardings.size} ≠ operand count ${operandNames.size}"
        }
        require(outShardings.size == node.numResults) {
            "MANUAL_COMPUTATION out_shardings length ${outShardings.size} ≠ result count ${node.numResults}"
        }
        require(node.regions.size == 1) {
            "MANUAL_COMPUTATION expects exactly one region (the SPMD body); got ${node.regions.size}"
        }
        val region = node.regions.single()
        require(region.blocks.size == 1) {
            "MANUAL_COMPUTATION v0 supports single-block regions; got ${region.blocks.size}"
        }
        val block = region.entryBlock
        require(block.args.size == operandNames.size) {
            "MANUAL_COMPUTATION body must have one arg per operand; got args=${block.args.size}, operands=${operandNames.size}"
        }

        val inStr = inShardings.joinToString(", ") { it.toSdyAttr() }
        val outStr = outShardings.joinToString(", ") { it.toSdyAttr() }
        val axesStr = manualAxes.joinToString(", ") { "\"$it\"" }
        val operandList = operandNames.joinToString(", ")

        val blockArgList = block.args.joinToString(", ") { arg ->
            ssa[arg.id] = listOf("%${arg.id}")
            "%${arg.id}: ${arg.type.toMlir()}"
        }

        // Single-result output type vs multi-result tuple.
        val resultTypeMlir = if (node.isMultiResult) {
            "(${node.types.joinToString(", ") { it.toMlir() }})"
        } else {
            node.type.toMlir()
        }
        val lhs = if (node.isMultiResult) "$name:${node.numResults}" else name

        val operandTypes = node.operands.joinToString(", ") { it.type.toMlir() }

        out.appendLine(
            "$step$lhs = sdy.manual_computation($operandList) " +
                "in_shardings=[$inStr] " +
                "out_shardings=[$outStr] " +
                "manual_axes={$axesStr} " +
                "($blockArgList) {",
        )
        val innerStep = "$step  "
        emitBlockBody(innerStep, block)
        // Terminator: `sdy.return` with the block's yielded values.
        if (block.terminator.isNotEmpty()) {
            val termRefs = block.terminator.joinToString(", ") { ref(it) }
            val termTypes = block.terminator.joinToString(", ") { it.type.toMlir() }
            out.appendLine("$innerStep" + "sdy.return $termRefs : $termTypes")
        } else {
            out.appendLine("${innerStep}sdy.return")
        }
        out.appendLine("$step} : ($operandTypes) -> $resultTypeMlir")
    }

    /**
     * Emit `stablehlo.custom_call` for a COARSENED op
     * carrying a [KernelDescriptor]. The descriptor's `kernelName` becomes
     * the call_target_name (`@<kernelName>`); `customCallAttrs` is encoded
     * into the `backend_config` string (deterministic alphabetic key order
     * so tests can pin the exact emitted text).
     *
     * When [node].sharding is non-null, attach
     * `sdy.sharding = #sdy.sharding_per_value<[<...>]>` so the SDY
     * propagation pass can carry shardings *across* the kernel boundary.
     * Custom calls are opaque to propagation — without an explicit
     * op-level sharding, propagation stops at the kernel and the result
     * stays unsharded. The `per_value` form handles single-result and
     * multi-result uniformly.
     *
     * Several results are emitted without a tuple (`%name:N = ...`), and
     * [KernelDescriptor.outputOperandAliases] become `output_operand_aliases`.
     * A descriptor carrying a [KernelDescriptor.mosaic] kernel emits the
     * `tpu_custom_call` form JAX emits for a Pallas kernel instead of the
     * `customCallAttrs` encodings.
     */
    private fun emitCustomCall(
        step: String,
        name: String,
        operandNames: List<String>,
        node: DxirOp,
        descriptor: KernelDescriptor,
    ) {
        val operandList = operandNames.joinToString(", ")
        val operandTypes = node.operands.joinToString(", ") { it.type.toMlir() }
        // §0.4.351 — scratch results (multi-stage launch-chain intermediates,
        // see KernelDescriptor.scratchResults) are appended after the op's
        // own results. They are XLA-owned and referenced by nothing: the
        // node's value stays result #0, pre-registered in the SSA map so
        // downstream ops print `%name#0`.
        val scratchTypes = descriptor.scratchResults.map { dims ->
            if (dims.isEmpty()) "tensor<f32>" else "tensor<${dims.joinToString("x")}xf32>"
        }
        val allResultTypes = node.types.map { it.toMlir() } + scratchTypes
        val resultTypeMlir = if (allResultTypes.size > 1) {
            "(${allResultTypes.joinToString(", ")})"
        } else {
            allResultTypes.single()
        }
        val lhs = if (allResultTypes.size > 1) "$name:${allResultTypes.size}" else name
        if (allResultTypes.size > 1) {
            ssa[node.id] = List(node.numResults) { i -> "$name#$i" }
        }
        val attrs = mutableListOf<String>()
        val mosaic = descriptor.mosaic
        if (mosaic != null) {
            // The form JAX emits for a Pallas kernel: JSON backend_config as
            // an escaped string (api_version defaults to 1), kernel_name,
            // and row-major layouts for every operand and result.
            attrs += "backend_config = ${mlirStringLiteral(mosaic.backendConfigJson())}"
            if (mosaic.hasSideEffect) attrs += "has_side_effect = true"
            attrs += "kernel_name = ${mlirStringLiteral(mosaic.kernelName)}"
            attrs += "mhlo.frontend_attributes = {kernel_metadata = \"{}\"}"
            attrs += "operand_layouts = [${node.operands.joinToString(", ") { rowMajorLayout(it.type.rank) }}]"
            outputOperandAliasesAttr(descriptor, node, allResultTypes.size).takeIf { it.isNotEmpty() }?.let { attrs += it }
            attrs += "result_layouts = [${node.types.joinToString(", ") { rowMajorLayout(it.rank) }}]"
            node.sharding?.let { sharding ->
                attrs += "sdy.sharding = #sdy.sharding_per_value<[${sharding.toSdyAttr()}]>"
            }
            out.appendLine(
                "$step$lhs = stablehlo.custom_call @${descriptor.kernelName}($operandList) " +
                    "{${attrs.joinToString(", ")}} : " +
                    "($operandTypes) -> $resultTypeMlir",
            )
            return
        }
        if (descriptor.typedFfi) {
            // KPTX v1.6 §0.4.332 — typed-FFI convention: api_version 4 with
            // attrs as a `backend_config` *dictionary* attribute (StableHLO's
            // canonical form for API_VERSION_TYPED_FFI; omitted when empty).
            // XLA converts the dict into XLA_FFI_Attrs delivered to the
            // registered handler's call frame. Note: NOT the JAX-lowering
            // `mhlo.backend_config` discardable-attr spelling — the plugin's
            // StableHLO import reads the dict from the op's own attr, and
            // attrs sent via `mhlo.backend_config` arrive empty (verified
            // against jaxlib 0.10.0 in KptxTypedFfiEmitDispatchTest).
            attrs += "api_version = 4 : i32"
            if (descriptor.customCallAttrs.isNotEmpty()) {
                attrs += "backend_config = {${encodeTypedFfiConfig(descriptor.customCallAttrs)}}"
            }
        } else {
            attrs += "backend_config = \"${encodeBackendConfig(descriptor.customCallAttrs)}\""
        }
        attrs += "has_side_effect = false"
        // Kernels index their buffers row-major. Without explicit layouts XLA may
        // hand one a transposed operand as a column-major bitcast.
        attrs += "operand_layouts = [${node.operands.joinToString(", ") { rowMajorLayout(it.type.rank) }}]"
        outputOperandAliasesAttr(descriptor, node, allResultTypes.size).takeIf { it.isNotEmpty() }?.let { attrs += it }
        val resultRanks = node.types.map { it.rank } + descriptor.scratchResults.map { it.size }
        attrs += "result_layouts = [${resultRanks.joinToString(", ") { rowMajorLayout(it) }}]"
        node.sharding?.let { sharding ->
            attrs += "sdy.sharding = #sdy.sharding_per_value<[${sharding.toSdyAttr()}]>"
        }
        out.appendLine(
            "$step$lhs = stablehlo.custom_call @${descriptor.kernelName}($operandList) " +
                "{${attrs.joinToString(", ")}} : " +
                "($operandTypes) -> $resultTypeMlir",
        )
    }

    /**
     * `output_operand_aliases = [...]` for [descriptor]'s aliases, or "" when
     * there are none. `output_tuple_indices` is `[i]` when the call has
     * several results and `[]` when it has one, as JAX emits it. Each aliased
     * result must have its operand's type.
     */
    private fun outputOperandAliasesAttr(descriptor: KernelDescriptor, node: DxirOp, resultCount: Int): String {
        if (descriptor.outputOperandAliases.isEmpty()) return ""
        val entries = descriptor.outputOperandAliases.sortedBy { it.outputIndex }.map { alias ->
            require(alias.outputIndex < node.types.size && alias.operandIndex < node.operands.size) {
                "custom_call @${descriptor.kernelName}: alias $alias is out of range for " +
                    "${node.operands.size} operands and ${node.types.size} results"
            }
            require(node.types[alias.outputIndex] == node.operands[alias.operandIndex].type) {
                "custom_call @${descriptor.kernelName}: result ${alias.outputIndex} " +
                    "(${node.types[alias.outputIndex]}) cannot alias operand ${alias.operandIndex} " +
                    "(${node.operands[alias.operandIndex].type}); the types differ"
            }
            val outIdx = if (resultCount > 1) "[${alias.outputIndex}]" else "[]"
            "#stablehlo.output_operand_alias<output_tuple_indices = $outIdx, " +
                "operand_index = ${alias.operandIndex}, operand_tuple_indices = []>"
        }
        return "output_operand_aliases = [${entries.joinToString(", ")}]"
    }

    /** `dense<[r-1, ..., 0]> : tensor<rxindex>`, the row-major layout. */
    private fun rowMajorLayout(rank: Int): String = when (rank) {
        0 -> "dense<> : tensor<0xindex>"
        else -> "dense<[${(rank - 1 downTo 0).joinToString(", ")}]> : tensor<${rank}xindex>"
    }

    /**
     * `operand_layouts` and `result_layouts`, all row-major, for a hand-written
     * custom call whose operands and results have these ranks. Kernels index
     * their buffers row-major; without the attributes XLA may hand one a
     * transposed operand as a column-major bitcast. [emit] refuses a custom
     * call without them.
     */
    private fun rowMajorLayouts(operandRanks: List<Int>, resultRanks: List<Int>): String =
        "operand_layouts = [${operandRanks.joinToString(", ") { rowMajorLayout(it) }}], " +
            "result_layouts = [${resultRanks.joinToString(", ") { rowMajorLayout(it) }}]"

    /**
     * Encode [customCallAttrs] into the `backend_config` string body.
     * Empty map produces an empty string. Keys are sorted alphabetically
     * for deterministic emit. Strings are emitted bare (the v1 attrs in
     * [KernelDescriptor] are dtype tags like `f32`/`bf16`, not arbitrary
     * text); lists use `[v1, v2, ...]`; numbers and booleans are bare.
     */
    private fun encodeBackendConfig(customCallAttrs: Map<String, Any>): String {
        if (customCallAttrs.isEmpty()) return ""
        return customCallAttrs.entries
            .sortedBy { it.key }
            .joinToString(", ", "{", "}") { (k, v) -> "$k = ${encodeAttrValue(v)}" }
    }

    private fun encodeAttrValue(v: Any): String = when (v) {
        is List<*> -> v.joinToString(", ", "[", "]") { encodeAttrValue(it!!) }
        is Boolean, is Number, is String -> v.toString()
        else -> error("unsupported customCallAttrs value type: ${v::class.simpleName}")
    }

    /**
     * Encode [customCallAttrs] as the *body* of an
     * `mhlo.backend_config` dictionary attribute for typed-FFI custom
     * calls. Unlike [encodeBackendConfig]'s free-form string, dictionary
     * values are typed MLIR attribute literals: ints are `: i64`, floats
     * `: f32` (doubles `: f64`), strings quoted, booleans bare. XLA turns
     * these into `XLA_FFI_Attrs` scalars/strings on the handler's call
     * frame (decoded Kotlin-side by XlaFfi in :runtime-pjrt). Keys sorted
     * alphabetically for deterministic emit, matching [encodeBackendConfig].
     */
    private fun encodeTypedFfiConfig(customCallAttrs: Map<String, Any>): String =
        customCallAttrs.entries
            .sortedBy { it.key }
            .joinToString(", ") { (k, v) -> "$k = ${encodeTypedFfiValue(v)}" }

    private fun encodeTypedFfiValue(v: Any): String = when (v) {
        is Boolean -> v.toString()
        is Int, is Long -> "$v : i64"
        is Float -> "${mlirFloatLiteral(v.toString())} : f32"
        is Double -> "${mlirFloatLiteral(v.toString())} : f64"
        is String -> "\"$v\""
        is List<*> -> v.joinToString(", ", "[", "]") { encodeTypedFfiValue(it!!) }
        else -> error("unsupported typed-FFI customCallAttrs value type: ${v::class.simpleName}")
    }

    /** Kotlin renders exponents as `1.0E-5`; MLIR float literals use a
     * lowercase `e`. Also guarantees a decimal point for whole values. */
    private fun mlirFloatLiteral(s: String): String {
        val lower = s.lowercase()
        return if (lower.contains('.') || lower.contains('e')) lower else "$lower.0"
    }

    /**
     * Emit the body of a block (ops only, excluding the block args which are emitted
     * inline at the block header, and excluding the terminator which is op-specific).
     */
    private fun emitBlockBody(step: String, block: DxirBlock) {
        for (node in block.body) {
            when (node) {
                is DxirConst -> emitConst(step, node)
                is DxirOp -> emitOp(step, node)
                is DxirParam -> error("DxirParam should not appear in a block body")
                is DxirCall -> error("DxirCall lowering in block bodies not yet supported")
                is DxirOpResult -> error("DxirOpResult should not appear directly in a block body")
                is DxirBlockArg -> error("DxirBlockArg should not appear directly in a block body")
            }
        }
    }

    private fun emitBatchNorm(
        step: String,
        name: String,
        operandNames: List<String>,
        node: DxirOp,
    ) {
        require(operandNames.size == 5) {
            "BATCHNORM requires 5 operands (input, scale, offset, mean, variance); got ${operandNames.size}"
        }
        val inputType = node.operands[0].type
        val scaleType = node.operands[1].type
        val offsetType = node.operands[2].type
        val meanType = node.operands[3].type
        val varianceType = node.operands[4].type
        val outputType = node.type

        val eps = readEps(node)
        val featureIndex = (node.attrs["feature_index"] as? Int) ?: 1

        require(inputType.rank >= 2) {
            "BATCHNORM input must be rank ≥ 2; got rank ${inputType.rank}"
        }
        require(featureIndex in 0 until inputType.rank) {
            "BATCHNORM feature_index $featureIndex out of bounds for input rank ${inputType.rank}"
        }
        require(inputType.dims == outputType.dims) {
            "BATCHNORM output shape ${outputType.dims} must match input ${inputType.dims}"
        }
        val expectedPerChannel = inputType.dims[featureIndex]
        for ((label, t) in listOf(
            "scale" to scaleType, "offset" to offsetType,
            "mean" to meanType, "variance" to varianceType,
        )) {
            require(t.rank == 1 && t.dims.single() == expectedPerChannel) {
                "BATCHNORM $label must be rank-1 of size $expectedPerChannel (input dim $featureIndex); got ${t.dims}"
            }
        }

        val (x, scale, offset, mean, variance) = operandNames
        val inputTypes = listOf(inputType, scaleType, offsetType, meanType, varianceType)
            .joinToString(", ") { it.toMlir() }
        out.appendLine(
            """$step$name = "stablehlo.batch_norm_inference"($x, $scale, $offset, $mean, $variance) <{epsilon = $eps : f32, feature_index = $featureIndex : i64}> : ($inputTypes) -> ${outputType.toMlir()}""",
        )
    }

    private fun emitShardConstraint(
        step: String,
        name: String,
        x: String,
        node: DxirOp,
        inputType: DxirType,
    ) {
        val sharding = node.sharding
            ?: error("SHARD_CONSTRAINT requires a sharding attribute on the op; got null")
        require(inputType.dims == node.type.dims) {
            "SHARD_CONSTRAINT preserves shape; got input=${inputType.dims} output=${node.type.dims}"
        }
        out.appendLine(
            "$step$name = sdy.sharding_constraint $x ${sharding.toSdyAttr()} : ${inputType.toMlir()}",
        )
    }

    /**
     * `stablehlo.all_reduce` in the generic region form
     * (guaranteed-parseable MLIR; StableHLO has no compact `applies` printer
     * for all_reduce the way `stablehlo.reduce` does):
     *
     * ```
     * %y = "stablehlo.all_reduce"(%x) ({
     * ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
     *   %s = stablehlo.add %arg0, %arg1 : tensor<f32>
     *   stablehlo.return %s : tensor<f32>
     * }) {replica_groups = dense<[[0]]> : tensor<1x1xi64>, channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>, use_global_device_ids} : (tensor<4xf32>) -> tensor<4xf32>
     * ```
     *
     * The reduction region is the element-typed `stablehlo.add` twin of the
     * house `stablehlo.reduce ... applies stablehlo.add` spelling
     * ([AllReduceAttrs.parse] refuses non-sum reductions by name before this
     * point). `replica_groups` comes from the validated attr (uniform group
     * sizes — ragged groups need StableHLO's -1 padding and are not supported; absent =
     * `[[0]]`, the single-replica program). With a `channel_handle` and
     * `use_global_device_ids` the groups name global device ids, the form JAX's
     * shard_map emits, so a group means the same devices under SPMD partitioning.
     * Region-local SSA names (`%arg0` etc.) are block-scoped in MLIR, so two
     * all_reduce ops in one function cannot collide.
     */
    private fun emitAllReduce(step: String, name: String, x: String, node: DxirOp) {
        val inputType = node.operands[0].type
        require(inputType.dims == node.type.dims && inputType.dtype == node.type.dtype) {
            "ALL_REDUCE preserves type; got input=$inputType output=${node.type}"
        }
        val parsed = AllReduceAttrs.parse(node, "StablehloEmitter")
        val groups = parsed.groups
        val rows = groups.joinToString(", ") { g -> "[${g.joinToString(", ")}]" }
        // Flattened-id mode, as TorchTPU and JAX's shard_map emit it: a channel and
        // use_global_device_ids, so the groups are global device ids. Under one replica and N
        // partitions (CompileOptions.spmd) that is the only form that reduces across devices;
        // under N replicas and one partition the ids equal the replica ids. The handle is the
        // op's id, which keeps the text, and with it the executable cache key, deterministic.
        val groupsAttr =
            "replica_groups = dense<[$rows]> : tensor<${groups.size}x${groups[0].size}xi64>, " +
                "channel_handle = #stablehlo.channel_handle<handle = ${node.id + 1}, type = 1>, use_global_device_ids"
        val elemTy = DxirType(node.type.dtype, emptyList()).toMlir()
        val tensorTy = inputType.toMlir()
        out.appendLine("$step$name = \"stablehlo.all_reduce\"($x) ({")
        out.appendLine("$step^bb0(%arg0: $elemTy, %arg1: $elemTy):")
        out.appendLine("$step  %all_reduce_sum = stablehlo.add %arg0, %arg1 : $elemTy")
        out.appendLine("$step  stablehlo.return %all_reduce_sum : $elemTy")
        out.appendLine("$step}) {$groupsAttr} : ($tensorTy) -> ${node.type.toMlir()}")
    }

    /**
     * ALL_GATHER / REDUCE_SCATTER ([io.tlaloc.ir.GatherScatterAttrs]) as `stablehlo.all_gather`
     * and `stablehlo.reduce_scatter` (a sum region), in ALL_REDUCE's flattened-id form: a channel
     * (the op's id) and use_global_device_ids.
     */
    private fun emitGatherScatter(step: String, name: String, x: String, node: DxirOp) {
        val p = io.tlaloc.ir.GatherScatterAttrs.parse(node, "StablehloEmitter")
        val rows = p.groups.joinToString(", ") { g -> "[${g.joinToString(", ")}]" }
        val groupsAttr =
            "replica_groups = dense<[$rows]> : tensor<${p.groups.size}x${p.groups[0].size}xi64>, " +
                "channel_handle = #stablehlo.channel_handle<handle = ${node.id + 1}, type = 1>, use_global_device_ids"
        val inT = node.operands[0].type.toMlir()
        if (node.op == OpKind.ALL_GATHER) {
            out.appendLine("$step$name = \"stablehlo.all_gather\"($x) {all_gather_dim = ${p.dimension} : i64, $groupsAttr} : ($inT) -> ${node.type.toMlir()}")
            return
        }
        val elemTy = DxirType(node.type.dtype, emptyList()).toMlir()
        out.appendLine("$step$name = \"stablehlo.reduce_scatter\"($x) ({")
        out.appendLine("$step^bb0(%arg0: $elemTy, %arg1: $elemTy):")
        out.appendLine("$step  %reduce_scatter_sum = stablehlo.add %arg0, %arg1 : $elemTy")
        out.appendLine("$step  stablehlo.return %reduce_scatter_sum : $elemTy")
        out.appendLine("$step}) {scatter_dimension = ${p.dimension} : i64, $groupsAttr} : ($inT) -> ${node.type.toMlir()}")
    }

    /**
     * FP8_MATMUL ([io.tlaloc.ir.Fp8MatmulAttrs]): `dot_general` on the f8e4m3fn operands with an
     * f32 result, then the row and column scales, then the result dtype.
     */
    private fun emitFp8Matmul(step: String, name: String, ops: List<String>, node: DxirOp) {
        val p = io.tlaloc.ir.Fp8MatmulAttrs.parse(node, "StablehloEmitter")
        val (a, b, sa, sb) = node.operands.map { it.type }
        val f = DxirType(F32, listOf(p.m, p.n)).toMlir()
        val prod = if (node.type.dtype == F32) {
            synth().also {
                out.appendLine("$step$it = stablehlo.dot_general ${ops[0]}, ${ops[1]}, contracting_dims = [1] x [0] : (${a.toMlir()}, ${b.toMlir()}) -> $f")
            }
        } else {
            // BF16 output: let cuBLASLt write BF16 directly (halving GEMM output bandwidth and
            // unlocking SM121 TMA kernels) while accumulating internally in F32.
            val bt = node.type.toMlir()
            val prodB = synth()
            out.appendLine("$step$prodB = stablehlo.dot_general ${ops[0]}, ${ops[1]}, contracting_dims = [1] x [0] : (${a.toMlir()}, ${b.toMlir()}) -> $bt")
            synth().also {
                out.appendLine("$step$it = stablehlo.convert $prodB : ($bt) -> $f")
            }
        }
        val ra = synth(); val rb = synth(); val scaled = synth(); val both = synth()
        out.appendLine("$step$ra = stablehlo.broadcast_in_dim ${ops[2]}, dims = [${if (p.rowwiseA) "0" else ""}] : (${sa.toMlir()}) -> $f")
        out.appendLine("$step$rb = stablehlo.broadcast_in_dim ${ops[3]}, dims = [${if (p.rowwiseB) "1" else ""}] : (${sb.toMlir()}) -> $f")
        out.appendLine("$step$scaled = stablehlo.multiply $prod, $ra : $f")
        if (node.type.dtype == F32) {
            out.appendLine("$step$name = stablehlo.multiply $scaled, $rb : $f")
        } else {
            out.appendLine("$step$both = stablehlo.multiply $scaled, $rb : $f")
            out.appendLine("$step$name = stablehlo.convert $both : ($f) -> ${node.type.toMlir()}")
        }
    }

    /**
     * RAGGED_DOT ([io.tlaloc.ir.RaggedDotAttrs]) as `chlo.ragged_dot`: `rows` is XLA's ragged
     * non-contracting mode (lhs rows grouped, rhs's leading axis the group), `contraction` its
     * ragged contracting mode (the grouped axis contracted, the result's leading axis the group).
     * f32 products at HIGHEST precision.
     */
    private fun emitRaggedDot(step: String, name: String, ops: List<String>, node: DxirOp) {
        val p = io.tlaloc.ir.RaggedDotAttrs.parse(node, "StablehloEmitter")
        val (l, r, s) = node.operands.map { it.type }
        val precision = if (l.dtype == F32) "HIGHEST" else "DEFAULT"
        val dims = if (!p.contraction) {
            "lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1], lhs_ragged_dimensions = [0], rhs_group_dimensions = [0]"
        } else {
            "lhs_contracting_dimensions = [0], rhs_contracting_dimensions = [0], lhs_ragged_dimensions = [0], rhs_group_dimensions = []"
        }
        out.appendLine(
            "$step$name = \"chlo.ragged_dot\"(${ops[0]}, ${ops[1]}, ${ops[2]}) <{precision_config = [#chlo<precision $precision>, #chlo<precision $precision>], " +
                "ragged_dot_dimension_numbers = #chlo.ragged_dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], $dims>}> : " +
                "(${l.toMlir()}, ${r.toMlir()}, ${s.toMlir()}) -> ${node.type.toMlir()}",
        )
    }

    /**
     * ALL_TO_ALL and COLLECTIVE_PERMUTE ([io.tlaloc.ir.CollectiveAttrs]) as `stablehlo.all_to_all`
     * and `stablehlo.collective_permute`. Neither op has `use_global_device_ids`; with a channel
     * (the op's id) XLA reads their groups and pairs as partition ids, which under one replica
     * and N partitions are the device ids, as JAX's shard_map emits them.
     */
    private fun emitCollectiveMove(step: String, name: String, x: String, node: DxirOp) {
        val channel = "channel_handle = #stablehlo.channel_handle<handle = ${node.id + 1}, type = 1>"
        val inT = node.operands[0].type.toMlir()
        if (node.op == OpKind.ALL_TO_ALL) {
            val p = io.tlaloc.ir.CollectiveAttrs.parseAllToAll(node, "StablehloEmitter")
            val rows = p.groups.joinToString(", ") { g -> "[${g.joinToString(", ")}]" }
            out.appendLine(
                "$step$name = \"stablehlo.all_to_all\"($x) {split_dimension = ${p.splitDimension} : i64, " +
                    "concat_dimension = ${p.concatDimension} : i64, split_count = ${p.groupSize} : i64, " +
                    "replica_groups = dense<[$rows]> : tensor<${p.groups.size}x${p.groupSize}xi64>, $channel} : ($inT) -> ${node.type.toMlir()}",
            )
            return
        }
        val pairs = io.tlaloc.ir.CollectiveAttrs.parsePermute(node, "StablehloEmitter").pairs
        val rows = pairs.joinToString(", ") { (s, t) -> "[$s, $t]" }
        out.appendLine(
            "$step$name = \"stablehlo.collective_permute\"($x) {source_target_pairs = dense<[$rows]> : tensor<${pairs.size}x2xi64>, " +
                "$channel} : ($inT) -> ${node.type.toMlir()}",
        )
    }

    /**
     * Returns the SSA ref to use for the op's result (typically `%pair#1` since ARGMAX uses
     * a two-output reduce whose second result is the indices tensor).
     */
    private fun emitArgmax(
        step: String,
        x: String,
        axis: Int,
        inputType: DxirType,
        outputType: DxirType,
    ): String {
        val expected = reducedType(inputType, listOf(axis))
        require(expected.dims == outputType.dims) {
            "ARGMAX output shape ${outputType.dims} does not match expected ${expected.dims} for axis=$axis"
        }
        require(outputType.dtype is I32 || outputType.dtype is I64) {
            "ARGMAX output dtype must be integer; got ${outputType.dtype.name}"
        }
        val valueT = inputType.toMlir()
        val idxFullT = DxirType(outputType.dtype, inputType.dims).toMlir()
        val reducedValT = DxirType(inputType.dtype, expected.dims).toMlir()
        val reducedIdxT = outputType.toMlir()
        val scalarValT = "tensor<${mlirElementType(inputType.dtype)}>"
        val scalarIdxT = "tensor<${mlirElementType(outputType.dtype)}>"
        val cmpSuffix = when (inputType.dtype) {
            // §0.4.456 (G1b) — bf16 values compare as floats.
            is F32, is F64, is BF16, is io.tlaloc.core.F8E4M3FN -> "FLOAT"
            is I8, is I32, is I64 -> "SIGNED"
            is Bool, is io.tlaloc.core.U8 -> "UNSIGNED"
        }

        // 1. Iota along reduction axis at the output int dtype.
        val iota = synth()
        out.appendLine("$step$iota = stablehlo.iota dim = $axis : $idxFullT")

        // 2. Reduction init values.
        val neginf = synth(); val zeroIdx = synth()
        out.appendLine("$step$neginf = stablehlo.constant dense<${negInfLiteral(inputType.dtype)}> : $scalarValT")
        out.appendLine("$step$zeroIdx = stablehlo.constant dense<0> : $scalarIdxT")

        // 3. Two-input, two-output reduce.
        val pair = synth()
        val curV = synth(); val newV = synth(); val curI = synth(); val newI = synth()
        val gt = synth(); val selV = synth(); val selI = synth()
        out.appendLine(
            "$step$pair:2 = stablehlo.reduce($x init: $neginf), ($iota init: $zeroIdx) across dimensions = [$axis] " +
                ": ($valueT, $idxFullT, $scalarValT, $scalarIdxT) -> ($reducedValT, $reducedIdxT)",
        )
        out.appendLine("$step reducer($curV: $scalarValT, $newV: $scalarValT) ($curI: $scalarIdxT, $newI: $scalarIdxT)  {")
        // Keep the current pair when its value is larger, or equal at a lower index: the
        // first index of the largest value whatever order the reduction combines in.
        val gtV = synth(); val eqV = synth(); val ltI = synth(); val tie = synth()
        out.appendLine("$step   $gtV = stablehlo.compare  GT, $curV, $newV,  $cmpSuffix : ($scalarValT, $scalarValT) -> tensor<i1>")
        out.appendLine("$step   $eqV = stablehlo.compare  EQ, $curV, $newV,  $cmpSuffix : ($scalarValT, $scalarValT) -> tensor<i1>")
        out.appendLine("$step   $ltI = stablehlo.compare  LT, $curI, $newI,  SIGNED : ($scalarIdxT, $scalarIdxT) -> tensor<i1>")
        out.appendLine("$step   $tie = stablehlo.and $eqV, $ltI : tensor<i1>")
        out.appendLine("$step   $gt = stablehlo.or $gtV, $tie : tensor<i1>")
        out.appendLine("$step   $selV = stablehlo.select $gt, $curV, $newV : tensor<i1>, $scalarValT")
        out.appendLine("$step   $selI = stablehlo.select $gt, $curI, $newI : tensor<i1>, $scalarIdxT")
        out.appendLine("$step   stablehlo.return $selV, $selI : $scalarValT, $scalarIdxT")
        out.appendLine("$step }")

        // The op's "result" is the indices, which is %pair#1.
        return "$pair#1"
    }

    private fun emitCrossEntropy(
        step: String,
        name: String,
        logits: String,
        labels: String,
        logitsType: DxirType,
        labelsType: DxirType,
        outType: DxirType,
    ) {
        require(logitsType.rank == 2) {
            "CROSS_ENTROPY logits must be rank-2 (B, C); got ${logitsType.dims}"
        }
        require(labelsType.rank == 1) {
            "CROSS_ENTROPY labels must be rank-1 (B,); got ${labelsType.dims}"
        }
        require(labelsType.dims[0] == logitsType.dims[0]) {
            "CROSS_ENTROPY batch dim mismatch: logits B=${logitsType.dims[0]}, labels B=${labelsType.dims[0]}"
        }
        require(labelsType.dtype is I32 || labelsType.dtype is I64) {
            "CROSS_ENTROPY labels must be integer; got ${labelsType.dtype.name}"
        }
        require(outType.dims == listOf(logitsType.dims[0])) {
            "CROSS_ENTROPY output must be rank-1 (B,); got ${outType.dims}"
        }

        val b = logitsType.dims[0]
        val c = logitsType.dims[1]
        val logitsMlir = logitsType.toMlir()
        val labelsMlir = labelsType.toMlir()
        val outMlir = outType.toMlir()

        val elemF = mlirElementType(logitsType.dtype)
        val elemI = mlirElementType(labelsType.dtype)
        val scalarT = "tensor<$elemF>"
        val iotaRowT = "tensor<${c}x${elemI}>"                    // (C,)
        val idxMatT = "tensor<${b}x${c}x${elemI}>"                // (B, C)
        val boolMatT = "tensor<${b}x${c}xi1>"

        // --- log_softmax(logits) along the class axis, the LOG_SOFTMAX form ---
        val logSoftmax = synth()
        emitLogSoftmaxAlong(step, logSoftmax, logits, logitsType, 1)

        // --- one_hot(labels, C) via iota + compare + convert ---
        val iota = synth(); val iotaBc = synth(); val labelsBc = synth()
        out.appendLine("$step$iota = stablehlo.iota dim = 0 : $iotaRowT")
        out.appendLine("$step$iotaBc = stablehlo.broadcast_in_dim $iota, dims = [1] : ($iotaRowT) -> $idxMatT")
        out.appendLine("$step$labelsBc = stablehlo.broadcast_in_dim $labels, dims = [0] : ($labelsMlir) -> $idxMatT")

        val eq = synth(); val oneHotF = synth()
        val intCmp = if (labelsType.dtype is I32 || labelsType.dtype is I64) "SIGNED" else "UNSIGNED"
        out.appendLine("$step$eq = stablehlo.compare  EQ, $labelsBc, $iotaBc,  $intCmp : ($idxMatT, $idxMatT) -> $boolMatT")
        out.appendLine("$step$oneHotF = stablehlo.convert $eq : ($boolMatT) -> $logitsMlir")

        // --- nll = -sum(one_hot * log_softmax, axis=-1) ---
        val product = synth(); val sumInit2 = synth(); val summed = synth()
        out.appendLine("$step$product = stablehlo.multiply $oneHotF, $logSoftmax : $logitsMlir")
        out.appendLine("$step$sumInit2 = stablehlo.constant dense<0.0> : $scalarT")
        out.appendLine(
            "$step$summed = stablehlo.reduce($product init: $sumInit2) applies stablehlo.add across dimensions = [1] " +
                ": ($logitsMlir, $scalarT) -> $outMlir",
        )
        out.appendLine("$step$name = stablehlo.negate $summed : $outMlir")
    }

    @Suppress("UNCHECKED_CAST")
    private fun conv2dPadding(node: DxirOp): List<List<Int>> {
        val raw = node.attrs["padding"]
            ?: return listOf(listOf(0, 0), listOf(0, 0))
        val list = (raw as? List<List<Int>>)
            ?: error("CONV2D 'padding' must be List<List<Int>> [[top, bot],[left, right]]; got ${raw::class.simpleName}")
        require(list.size == 2 && list.all { it.size == 2 }) {
            "CONV2D padding shape must be [2][2]; got $list"
        }
        return list
    }

    private fun conv2dDilation(node: DxirOp, key: String): List<Int> {
        val raw = node.attrs[key] ?: return listOf(1, 1)
        @Suppress("UNCHECKED_CAST")
        val list = (raw as? List<Int>)
            ?: error("CONV2D '$key' must be List<Int> length 2; got ${raw::class.simpleName}")
        require(list.size == 2) { "CONV2D '$key' must be length 2; got $list" }
        return list
    }

    private fun emitSdpa(
        step: String,
        name: String,
        q: String, k: String, v: String,
        qType: DxirType,
        kType: DxirType,
        vType: DxirType,
        outType: DxirType,
    ) {
        require(qType.rank >= 2 && kType.rank == qType.rank && vType.rank == qType.rank) {
            "SDPA requires Q/K/V of equal rank ≥ 2; got ${qType.rank}, ${kType.rank}, ${vType.rank}"
        }
        val r = qType.rank
        // Last two dims: (sequence, head_dim). Everything before is batch.
        val dK = qType.dims[r - 1]
        val dKK = kType.dims[r - 1]
        val sQ = qType.dims[r - 2]
        val sK = kType.dims[r - 2]
        val sV = vType.dims[r - 2]
        val dV = vType.dims[r - 1]
        require(dK == dKK) { "SDPA Q and K must share last dim (head_dim); got $dK vs $dKK" }
        require(sK == sV) { "SDPA K and V must share sequence length dim; got $sK vs $sV" }
        // Batch dims must match.
        for (i in 0 until r - 2) {
            require(qType.dims[i] == kType.dims[i] && qType.dims[i] == vType.dims[i]) {
                "SDPA batch dim $i mismatch across Q/K/V: ${qType.dims[i]}, ${kType.dims[i]}, ${vType.dims[i]}"
            }
        }
        // Expected output shape: (...batch, sQ, dV)
        val expectedOutDims = qType.dims.take(r - 2) + listOf(sQ, dV)
        require(outType.dims == expectedOutDims) {
            "SDPA output shape ${outType.dims} does not match expected $expectedOutDims"
        }

        val scalarT = "tensor<${mlirElementType(qType.dtype)}>"
        val batchDims = (0 until r - 2).toList()
        val batchDimsStr = batchDims.joinToString(", ")

        // scores shape = (..., sQ, sK)
        val scoresType = DxirType(qType.dtype, qType.dims.take(r - 2) + listOf(sQ, sK))
        val scoresMlir = scoresType.toMlir()

        // 1. scores = Q @ K^T — contract last dim (head_dim) of both.
        val scores = synth()
        out.appendLine(
            "$step$scores = stablehlo.dot_general $q, $k, " +
                (if (batchDims.isNotEmpty()) "batching_dims = [$batchDimsStr] x [$batchDimsStr], " else "") +
                "contracting_dims = [${r - 1}] x [${r - 1}] " +
                ": (${qType.toMlir()}, ${kType.toMlir()}) -> $scoresMlir",
        )

        // 2. Scale by 1/sqrt(d_k), broadcast scalar → scores shape.
        val scaleVal: Any = if (qType.dtype == F64) 1.0 / kotlin.math.sqrt(dK.toDouble()) else 1.0f / kotlin.math.sqrt(dK.toFloat())
        val scaleConst = synth(); val scaleBc = synth(); val scaled = synth()
        out.appendLine("$step$scaleConst = stablehlo.constant dense<$scaleVal> : $scalarT")
        out.appendLine("$step$scaleBc = stablehlo.broadcast_in_dim $scaleConst, dims = [] : ($scalarT) -> $scoresMlir")
        out.appendLine("$step$scaled = stablehlo.multiply $scores, $scaleBc : $scoresMlir")

        // 3. Softmax along sK (last dim of scores).
        val softmaxAxis = r - 1
        val reducedT = reducedType(scoresType, listOf(softmaxAxis))
        val reducedMlir = reducedT.toMlir()
        val bcDimsStr = broadcastDimsAfterReducing(r, listOf(softmaxAxis)).joinToString(", ")

        val maxInit = synth(); val max = synth()
        out.appendLine("$step$maxInit = stablehlo.constant dense<${negInfLiteral(qType.dtype)}> : $scalarT")
        out.appendLine(
            "$step$max = stablehlo.reduce($scaled init: $maxInit) applies stablehlo.maximum across dimensions = [$softmaxAxis] " +
                ": ($scoresMlir, $scalarT) -> $reducedMlir",
        )
        val maxBc = synth(); val shifted = synth(); val e = synth()
        out.appendLine("$step$maxBc = stablehlo.broadcast_in_dim $max, dims = [$bcDimsStr] : ($reducedMlir) -> $scoresMlir")
        out.appendLine("$step$shifted = stablehlo.subtract $scaled, $maxBc : $scoresMlir")
        out.appendLine("$step$e = stablehlo.exponential $shifted : $scoresMlir")

        val sumInit = synth(); val s = synth(); val sBc = synth(); val attn = synth()
        out.appendLine("$step$sumInit = stablehlo.constant dense<0.0> : $scalarT")
        out.appendLine(
            "$step$s = stablehlo.reduce($e init: $sumInit) applies stablehlo.add across dimensions = [$softmaxAxis] " +
                ": ($scoresMlir, $scalarT) -> $reducedMlir",
        )
        out.appendLine("$step$sBc = stablehlo.broadcast_in_dim $s, dims = [$bcDimsStr] : ($reducedMlir) -> $scoresMlir")
        out.appendLine("$step$attn = stablehlo.divide $e, $sBc : $scoresMlir")

        // 4. output = attn @ V — contract attn's last dim (sK) with V's second-last dim (sK).
        out.appendLine(
            "$step$name = stablehlo.dot_general $attn, $v, " +
                (if (batchDims.isNotEmpty()) "batching_dims = [$batchDimsStr] x [$batchDimsStr], " else "") +
                "contracting_dims = [${r - 1}] x [${r - 2}] " +
                ": ($scoresMlir, ${vType.toMlir()}) -> ${outType.toMlir()}",
        )
    }

    /**
     * PAGED_ATTENTION's GATHER-COMPOSED REFERENCE FORM.
     * Correctness first; a fused vendor/KPTX paged kernel claimed by the
     * recognizer replaces it, and is the reason the coarse kind is a kind at all.
     *
     * The shape:
     * ```
     *   1. Kg = gather(keyCache,   blockTables)  [S, M, P, Hkv, D]
     *      Vg = gather(valueCache, blockTables)
     *   2. reshape both to the dense context window [S, M*P, Hkv, D]
     *   3. Qr = reshape(query) [S, Hkv, G, D]                 (GQA grouping)
     *   4. scores = dot_general(Qr, Kg) batching S,Hkv → [S, Hkv, G, M*P]
     *   5. scale, then MASK: iota over the context axis >= seqLens[s] → -Inf
     *      (and, with a sliding window W, iota < seqLens[s] - W → -Inf)
     *   6. max-shifted softmax over the context axis
     *   7. out = dot_general(probs, Vg) → [S, Hkv, G, D], reshape → [S, H, D]
     * ```
     *
     * REJECTED alternative for step 5: slicing each sequence's live prefix
     * (a `real_dynamic_slice` per row) — that is data-dependent output shape,
     * exactly what XLA's static-shape contract forbids, and it is why vLLM's
     * own TPU backend masks-and-buckets instead. The -Inf mask makes the
     * padded lanes contribute `exp(-Inf) = 0` to both softmax sums, so the
     * result is bit-identical to a walk that never reads them — *provided*
     * every sequence has at least one live position, which the interpreter's
     * own `len == 0` arm and this mask agree on as the one degenerate case.
     *
     * REJECTED alternative for steps 1–2: gathering per (sequence, position)
     * with a computed flat index. It avoids materialising unused pages, but it
     * needs an index tensor of shape [S, M*P] built by arithmetic on the block
     * table — more ops, a second indexing convention to keep consistent, and no
     * benefit at decode sizes where the page gather is one contiguous copy per
     * block. A fused paged kernel removes the materialisation entirely; without
     * one, the simplest correct form is the right one.
     */
    /**
     * PAGED_ATTENTION as `custom_call @tlaloc_paged_attention` (the CUDA kernel
     * in triton/kernels/paged_attention.cu, registered by libtlaloc_kernels.so),
     * when the op is one it runs: f32 queries, no sliding window or ring, a
     * head dim of at most 256, and at most [FUSED_PAGED_MAX_QUERIES] query
     * vectors per table and KV head; or more (prefill rows) with an e4m3fn
     * pool, a head dim of [FUSED_PREFILL_HEAD_DIM] and a group of at most
     * [FUSED_PAGED_MAX_QUERIES] heads, which the kernel's prefill form takes.
     * The second result is the kernel's scratch, one `[max, sum, values]` per
     * slice of [FUSED_PAGED_SLICE] positions (one element for the prefill
     * form, which writes the outputs directly); false when the op is left to
     * the XLA form. [PagedAttentionAttrs.PREFILL_F16] on prefill rows adds
     * `prefill_f16 = 1` to the backend config: the f16 prefill form.
     */
    private fun fusedPagedAttention(step: String, name: String, ops: List<String>, node: DxirOp): Boolean {
        val p = PagedAttentionAttrs.parse(node, "StablehloEmitter")
        val qType = node.operands[0].type
        // The kernel takes head dims of a multiple of 16 up to 256. A sliding window wider
        // than or equal to the bucket's max context never masks any position; a narrower one
        // is handled in the slice kernel (non-prefill).
        val sw = p.slidingWindow
        val windowActive = sw != null && p.maxContextLen > sw
        if (qType.dtype != F32 || p.ring || p.headDim > 256 || p.headDim % 16 != 0) return false
        // A keep mask: i32, in chunks of an even number of positions (the kernels read one per pair).
        val keepChunk = p.keepChunk
        if (keepChunk != null && (node.operands[5].type.dtype != io.tlaloc.core.I32 || keepChunk % 2 != 0)) return false
        val prefill = p.rowsPerTable * p.group > FUSED_PAGED_MAX_QUERIES
        if (prefill &&
            (windowActive || node.operands[1].type.dtype != F8E4M3FN || p.headDim != FUSED_PREFILL_HEAD_DIM || p.group > FUSED_PAGED_MAX_QUERIES)
        ) {
            return false
        }
        val slices = (p.maxContextLen + FUSED_PAGED_SLICE - 1) / FUSED_PAGED_SLICE
        val outT = node.type.toMlir()
        val scratchShape = if (prefill) listOf(1, 1, 1, 1) else listOf(slices, p.numSeqs, p.numHeads, p.headDim + 2)
        val scratchT = DxirType(F32, scratchShape).toMlir()
        val operandTypes = node.operands.joinToString(", ") { it.type.toMlir() }
        val f16 = if (prefill && node.attrs[PagedAttentionAttrs.PREFILL_F16] == true) ", prefill_f16 = 1 : i32" else ""
        val win = if (windowActive) ", sliding_window = $sw : i32" else ""
        val kbp = if (p.keepBitpacked) ", keep_bitpacked = 1 : i32" else ""
        val r = synth()
        out.appendLine(
            "$step$r:2 = stablehlo.custom_call @tlaloc_paged_attention(${ops.joinToString(", ")}) " +
                "{api_version = 4 : i32, backend_config = {scale = ${p.scale.toFloat()} : f32$f16$win$kbp}, has_side_effect = false, " +
                "${rowMajorLayouts(node.operands.map { it.type.rank }, listOf(node.type.rank, scratchShape.size))}} : " +
                "($operandTypes) -> ($outT, $scratchT)",
        )
        out.appendLine("$step$name = stablehlo.reshape $r#0 : ($outT) -> $outT")
        return true
    }

    /**
     * NVFP4_MATMUL ([Nvfp4MatmulAttrs]). Marked `fused_kernel` and with at most
     * [Nvfp4MatmulAttrs.KERNEL_MAX_ROWS] rows: `custom_call @tlaloc_fp4_gemm`
     * (triton/kernels/fp4_gemm.cu), whose second result is its per-split
     * partial sums. Up to [Nvfp4MatmulAttrs.KERNEL_PASSES_MAX_ROWS] rows: one such
     * call per [Nvfp4MatmulAttrs.KERNEL_MAX_ROWS] rows, each reading the whole
     * weight. Otherwise the weight is unpacked to bf16 (a transpose back
     * to the checkpoint's order, the nibbles, their values times the group
     * scales: exact) and multiplied by bf16(x) into f32, then by each row's scale2.
     */
    private fun emitNvfp4Matmul(step: String, name: String, ops: List<String>, node: DxirOp) {
        val p = Nvfp4MatmulAttrs.parse(node, "StablehloEmitter")
        val (x, codes, scales, s2) = ops
        val m = p.rows
        val k = p.inFeatures
        val n = p.outFeatures
        val g = k / 64
        val np = 16 * p.tiles
        val outT = node.type.toMlir()
        if (Nvfp4MatmulAttrs.actFp4(node)) {
            // W4A4: the rows quantized to NVFP4 and multiplied on the FP4 tensor cores, all in the kernel.
            val layouts = rowMajorLayouts(node.operands.map { it.type.rank }, listOf(node.type.rank, 1))
            val ins = node.operands.joinToString(", ") { it.type.toMlir() }
            val scratchT = "tensor<${Nvfp4MatmulAttrs.actFp4ScratchBytes(m, k)}xui8>"
            val r = synth()
            out.appendLine(
                "$step$r:2 = stablehlo.custom_call @tlaloc_fp4_gemm_a4($x, $codes, $scales, $s2) " +
                    "{api_version = 4 : i32, backend_config = {}, has_side_effect = false, " +
                    "$layouts} : ($ins) -> ($outT, $scratchT)",
            )
            out.appendLine("$step$name = stablehlo.reshape $r#0 : ($outT) -> $outT")
            return
        }
        if (node.attrs[Nvfp4MatmulAttrs.FUSED_KERNEL] == true && m <= Nvfp4MatmulAttrs.KERNEL_PASSES_MAX_ROWS) {
            val layouts = rowMajorLayouts(node.operands.map { it.type.rank }, listOf(node.type.rank, 3))
            val rest = node.operands.drop(1).joinToString(", ") { it.type.toMlir() }
            val splits = if (m <= Nvfp4MatmulAttrs.KERNEL_MAX_ROWS) (k + fp4GemmChunk(m) - 1) / fp4GemmChunk(m) else 1
            val partShape = if (m <= Nvfp4MatmulAttrs.KERNEL_MAX_ROWS) listOf(splits, m, n) else listOf(1, 1, 1)
            val partT = DxirType(F32, partShape).toMlir()
            val inT = DxirType(F32, listOf(m, k)).toMlir()
            val r = synth()
            out.appendLine(
                "$step$r:2 = stablehlo.custom_call @tlaloc_fp4_gemm($x, $codes, $scales, $s2) " +
                    "{api_version = 4 : i32, backend_config = {}, has_side_effect = false, " +
                    "$layouts} : ($inT, $rest) -> ($outT, $partT)",
            )
            out.appendLine("$step$name = stablehlo.reshape $r#0 : ($outT) -> $outT")
            return
        }
        fun t(dt: String, vararg dims: Int) = "tensor<${dims.joinToString("x")}x$dt>"
        fun emit(rhs: String): String = synth().also { out.appendLine("$step$it = $rhs") }
        fun splatU8(v: Int, vararg dims: Int): String {
            val c = emit("stablehlo.constant dense<$v> : tensor<ui8>")
            return emit("stablehlo.broadcast_in_dim $c, dims = [] : (tensor<ui8>) -> ${t("ui8", *dims)}")
        }
        fun splatF32(v: Float, vararg dims: Int): String {
            val c = emit("stablehlo.constant dense<$v> : tensor<f32>")
            return emit("stablehlo.broadcast_in_dim $c, dims = [] : (tensor<f32>) -> ${t("f32", *dims)}")
        }
        // Codes [T, G, 512] -> [T, G, r 8, j 4, s 4, h 2, q 2] -> [T, q, r, G, s, h, j] -> [Np, K / 2].
        val c7 = emit("stablehlo.reshape $codes : (${t("ui8", p.tiles, g, 512)}) -> ${t("ui8", p.tiles, g, 8, 4, 4, 2, 2)}")
        val ct = emit(
            "stablehlo.transpose $c7, dims = [0, 6, 2, 1, 4, 5, 3] : (${t("ui8", p.tiles, g, 8, 4, 4, 2, 2)}) -> " +
                t("ui8", p.tiles, 2, 8, g, 4, 2, 4),
        )
        val cb = emit("stablehlo.reshape $ct : (${t("ui8", p.tiles, 2, 8, g, 4, 2, 4)}) -> ${t("ui8", np, k / 2, 1)}")
        // The nibbles, low first: [Np, K / 2, 2] -> [Np, K].
        val lo = emit("stablehlo.and $cb, ${splatU8(15, np, k / 2, 1)} : ${t("ui8", np, k / 2, 1)}")
        val hi = emit("stablehlo.shift_right_logical $cb, ${splatU8(4, np, k / 2, 1)} : ${t("ui8", np, k / 2, 1)}")
        val both = emit("stablehlo.concatenate $lo, $hi, dim = 2 : (${t("ui8", np, k / 2, 1)}, ${t("ui8", np, k / 2, 1)}) -> ${t("ui8", np, k / 2, 2)}")
        val nib = emit("stablehlo.reshape $both : (${t("ui8", np, k / 2, 2)}) -> ${t("ui8", np, k)}")
        // e2m1: magnitude m (3 bits) is 0.5 m below 4, m - 2 from 4 to 6, and 6 at 7.
        val mag = emit("stablehlo.and $nib, ${splatU8(7, np, k)} : ${t("ui8", np, k)}")
        val magF = emit("stablehlo.convert $mag : (${t("ui8", np, k)}) -> ${t("f32", np, k)}")
        val small = emit("stablehlo.compare LT, $mag, ${splatU8(4, np, k)}, UNSIGNED : (${t("ui8", np, k)}, ${t("ui8", np, k)}) -> ${t("i1", np, k)}")
        val seven = emit("stablehlo.compare EQ, $mag, ${splatU8(7, np, k)}, UNSIGNED : (${t("ui8", np, k)}, ${t("ui8", np, k)}) -> ${t("i1", np, k)}")
        val half = emit("stablehlo.multiply $magF, ${splatF32(0.5f, np, k)} : ${t("f32", np, k)}")
        val less2 = emit("stablehlo.subtract $magF, ${splatF32(2f, np, k)} : ${t("f32", np, k)}")
        val big = emit("stablehlo.select $seven, ${splatF32(6f, np, k)}, $less2 : ${t("i1", np, k)}, ${t("f32", np, k)}")
        val absV = emit("stablehlo.select $small, $half, $big : ${t("i1", np, k)}, ${t("f32", np, k)}")
        val neg = emit("stablehlo.compare GE, $nib, ${splatU8(8, np, k)}, UNSIGNED : (${t("ui8", np, k)}, ${t("ui8", np, k)}) -> ${t("i1", np, k)}")
        val negV = emit("stablehlo.negate $absV : ${t("f32", np, k)}")
        val value = emit("stablehlo.select $neg, $negV, $absV : ${t("i1", np, k)}, ${t("f32", np, k)}")
        // Scales [T, G, 64] -> [T, G, r 16, s 4] -> [T, r, G, s] -> [Np, K / 16], widened, one per 16 values.
        val s4 = emit("stablehlo.reshape $scales : (${t("ui8", p.tiles, g, 64)}) -> ${t("ui8", p.tiles, g, 16, 4)}")
        val st = emit("stablehlo.transpose $s4, dims = [0, 2, 1, 3] : (${t("ui8", p.tiles, g, 16, 4)}) -> ${t("ui8", p.tiles, 16, g, 4)}")
        val sr = emit("stablehlo.reshape $st : (${t("ui8", p.tiles, 16, g, 4)}) -> ${t("ui8", np, k / 16)}")
        val sf8 = emit("stablehlo.bitcast_convert $sr : (${t("ui8", np, k / 16)}) -> ${t("f8E4M3FN", np, k / 16)}")
        val sf = emit("stablehlo.convert $sf8 : (${t("f8E4M3FN", np, k / 16)}) -> ${t("f32", np, k / 16)}")
        val sb = emit("stablehlo.broadcast_in_dim $sf, dims = [0, 1] : (${t("f32", np, k / 16)}) -> ${t("f32", np, k / 16, 16)}")
        val sk = emit("stablehlo.reshape $sb : (${t("f32", np, k / 16, 16)}) -> ${t("f32", np, k)}")
        val w = emit("stablehlo.multiply $value, $sk : ${t("f32", np, k)}")
        val wn = if (np == n) {
            w
        } else {
            emit("stablehlo.slice $w [0:$n, 0:$k] : (${t("f32", np, k)}) -> ${t("f32", n, k)}")
        }
        val wb = emit("stablehlo.convert $wn : (${t("f32", n, k)}) -> ${t("bf16", n, k)}")
        val xb = emit("stablehlo.convert $x : (${t("f32", m, k)}) -> ${t("bf16", m, k)}")
        val y = emit("stablehlo.dot_general $xb, $wb, contracting_dims = [1] x [1] : (${t("bf16", m, k)}, ${t("bf16", n, k)}) -> $outT")
        val s2n = emit("stablehlo.broadcast_in_dim $s2, dims = [1] : (${node.operands[3].type.toMlir()}) -> $outT")
        out.appendLine("$step$name = stablehlo.multiply $y, $s2n : $outT")
    }

    /**
     * NVFP4_EMBEDDING ([Nvfp4EmbeddingAttrs]): the ids' rows of codes and of group
     * scales gathered, the nibbles (low first) widened as [emitNvfp4Matmul] widens
     * them, times their e4m3 group scale and then the table's scale, in f32 (each
     * value exact before the last product, as the interpreters compute it).
     */
    private fun emitNvfp4Embedding(step: String, name: String, ops: List<String>, node: DxirOp) {
        val p = Nvfp4EmbeddingAttrs.parse(node, "StablehloEmitter")
        val (codes, scales, s2, ids) = ops
        val idsT = node.operands[3].type
        val n = p.lookups
        val d = p.dim
        val half = p.codeBytes
        val gs = p.groups
        fun t(dt: String, vararg dims: Int) = "tensor<${dims.joinToString("x")}x$dt>"
        fun emit(rhs: String): String = synth().also { out.appendLine("$step$it = $rhs") }
        fun splatU8(v: Int, vararg dims: Int): String {
            val c = emit("stablehlo.constant dense<$v> : tensor<ui8>")
            return emit("stablehlo.broadcast_in_dim $c, dims = [] : (tensor<ui8>) -> ${t("ui8", *dims)}")
        }
        fun splatF32(v: Float, vararg dims: Int): String {
            val c = emit("stablehlo.constant dense<$v> : tensor<f32>")
            return emit("stablehlo.broadcast_in_dim $c, dims = [] : (tensor<f32>) -> ${t("f32", *dims)}")
        }
        val flatIdsT = DxirType(idsT.dtype, listOf(n))
        val flatIds = emit("stablehlo.reshape $ids : (${idsT.toMlir()}) -> ${flatIdsT.toMlir()}")
        fun rows(table: String, width: Int): String {
            val r = synth()
            emitGatherOp(
                step = step, name = r, operand = table, startIndices = flatIds,
                operandType = DxirType(io.tlaloc.core.U8, listOf(p.rows, width)), indicesType = flatIdsT,
                outType = DxirType(io.tlaloc.core.U8, listOf(n, width)),
                offsetDims = listOf(1), collapsedSliceDims = listOf(0), startIndexMap = listOf(0),
                indexVectorDim = 1, sliceSizes = listOf(1, width), indicesAreSorted = false,
            )
            return r
        }
        val cb = emit("stablehlo.reshape ${rows(codes, half)} : (${t("ui8", n, half)}) -> ${t("ui8", n, half, 1)}")
        val lo = emit("stablehlo.and $cb, ${splatU8(15, n, half, 1)} : ${t("ui8", n, half, 1)}")
        val hi = emit("stablehlo.shift_right_logical $cb, ${splatU8(4, n, half, 1)} : ${t("ui8", n, half, 1)}")
        val both = emit("stablehlo.concatenate $lo, $hi, dim = 2 : (${t("ui8", n, half, 1)}, ${t("ui8", n, half, 1)}) -> ${t("ui8", n, half, 2)}")
        val nib = emit("stablehlo.reshape $both : (${t("ui8", n, half, 2)}) -> ${t("ui8", n, d)}")
        // e2m1: magnitude m (3 bits) is 0.5 m below 4, m - 2 from 4 to 6, and 6 at 7.
        val mag = emit("stablehlo.and $nib, ${splatU8(7, n, d)} : ${t("ui8", n, d)}")
        val magF = emit("stablehlo.convert $mag : (${t("ui8", n, d)}) -> ${t("f32", n, d)}")
        val small = emit("stablehlo.compare LT, $mag, ${splatU8(4, n, d)}, UNSIGNED : (${t("ui8", n, d)}, ${t("ui8", n, d)}) -> ${t("i1", n, d)}")
        val seven = emit("stablehlo.compare EQ, $mag, ${splatU8(7, n, d)}, UNSIGNED : (${t("ui8", n, d)}, ${t("ui8", n, d)}) -> ${t("i1", n, d)}")
        val halfV = emit("stablehlo.multiply $magF, ${splatF32(0.5f, n, d)} : ${t("f32", n, d)}")
        val less2 = emit("stablehlo.subtract $magF, ${splatF32(2f, n, d)} : ${t("f32", n, d)}")
        val big = emit("stablehlo.select $seven, ${splatF32(6f, n, d)}, $less2 : ${t("i1", n, d)}, ${t("f32", n, d)}")
        val absV = emit("stablehlo.select $small, $halfV, $big : ${t("i1", n, d)}, ${t("f32", n, d)}")
        val neg = emit("stablehlo.compare GE, $nib, ${splatU8(8, n, d)}, UNSIGNED : (${t("ui8", n, d)}, ${t("ui8", n, d)}) -> ${t("i1", n, d)}")
        val negV = emit("stablehlo.negate $absV : ${t("f32", n, d)}")
        val value = emit("stablehlo.select $neg, $negV, $absV : ${t("i1", n, d)}, ${t("f32", n, d)}")
        val sf8 = emit("stablehlo.bitcast_convert ${rows(scales, gs)} : (${t("ui8", n, gs)}) -> ${t("f8E4M3FN", n, gs)}")
        val sf = emit("stablehlo.convert $sf8 : (${t("f8E4M3FN", n, gs)}) -> ${t("f32", n, gs)}")
        val sb = emit("stablehlo.broadcast_in_dim $sf, dims = [0, 1] : (${t("f32", n, gs)}) -> ${t("f32", n, gs, p.group)}")
        val sk = emit("stablehlo.reshape $sb : (${t("f32", n, gs, p.group)}) -> ${t("f32", n, d)}")
        val w = emit("stablehlo.multiply $value, $sk : ${t("f32", n, d)}")
        val s2n = emit("stablehlo.broadcast_in_dim $s2, dims = [1] : (${t("f32", 1)}) -> ${t("f32", n, d)}")
        val y = emit("stablehlo.multiply $w, $s2n : ${t("f32", n, d)}")
        out.appendLine("$step$name = stablehlo.reshape $y : (${t("f32", n, d)}) -> ${node.type.toMlir()}")
    }

    /**
     * GATED_DELTA_RULE as `custom_call @tlaloc_gated_delta` (<= [FUSED_GDR_MAX_TOKENS] tokens)
     * or `custom_call @tlaloc_gated_delta_chunked` (> [FUSED_GDR_MAX_TOKENS] tokens, prefill
     * chunked WY Tensor-Core kernel in triton/kernels/gated_delta.cu). The state pool is updated
     * in place (result 1 aliases operand 5). False when left to the XLA forms.
     */
    private fun fusedGatedDelta(step: String, ops: List<String>, node: DxirOp, p: GatedDeltaRuleAttrs.Parsed): Boolean {
        val f32 = io.tlaloc.core.F32
        val bf16 = io.tlaloc.core.BF16
        val qDt = node.operands[0].type.dtype
        val outDt = node.types[0].dtype
        if (node.operands.drop(6).take(3).any { it.type.dtype != io.tlaloc.core.I32 }) return false
        fun alias(result: Int, operand: Int) =
            "#stablehlo.output_operand_alias<output_tuple_indices = [$result], operand_index = $operand, operand_tuple_indices = []>"
        val aliases = listOf(alias(1, 5)) + if (p.commit != null) listOf(alias(2, 9)) else emptyList()
        val operandTypes = node.operands.joinToString(", ") { it.type.toMlir() }
        val n = node.types.size
        if (p.tokens <= FUSED_GDR_MAX_TOKENS) {
            if (qDt != f32 || outDt != f32) return false
            if (p.keyDim > 128 || p.valueDim % 32 != 0) return false
            val r = synth()
            // Committed: mode 1 (final) or 2 (records), and the records pool updated in place too.
            val mode = when (p.commit) {
                null -> ""
                GatedDeltaRuleAttrs.Commit.FINAL -> "mode = 1 : i32"
                GatedDeltaRuleAttrs.Commit.RECORDS -> "mode = 2 : i32"
            }
            out.appendLine(
                "$step$r:$n = stablehlo.custom_call @tlaloc_gated_delta(${ops.joinToString(", ")}) " +
                    "{api_version = 4 : i32, backend_config = {$mode}, has_side_effect = false, " +
                    "output_operand_aliases = [${aliases.joinToString(", ")}], " +
                    "${rowMajorLayouts(node.operands.map { it.type.rank }, node.types.map { it.rank })}} : " +
                    "($operandTypes) -> (${node.types.joinToString(", ") { it.toMlir() }})",
            )
            ssa[node.id] = List(n) { "$r#$it" }
            return true
        }
        // Chunked WY Tensor-Core prefill kernel (C = 64, Dk = 128, Dv % 64 == 0, non-records; f32 or bf16 q/k/v/out).
        if ((qDt != f32 && qDt != bf16) || (outDt != f32 && outDt != bf16)) return false
        if (node.operands[3].type.dtype != f32 || node.operands[4].type.dtype != f32) return false
        if (p.perTokenWrites || p.commit == GatedDeltaRuleAttrs.Commit.RECORDS || p.keyDim != 128 || p.valueDim % 64 != 0) return false
        fun align16(v: Long) = (v + 15L) / 16L * 16L
        val chunks = ((p.tokens + 63) / 64).toLong()
        val m = p.batch.toLong() * p.valueHeads.toLong() * chunks
        val scratchBytes = align16(m * 64L * p.valueDim * 2L) +
            align16(m * 64L * 128L * 2L) +
            align16(m * 64L * 64L * 2L) +
            align16(m * 64L * 4L) +
            align16(m * 64L * 4L) +
            align16(m * 4L)
        val scratchType = "tensor<${scratchBytes}xui8>"
        val retTypes = node.types.map { it.toMlir() } + scratchType
        val retRanks = node.types.map { it.rank } + 1
        val r = synth()
        out.appendLine(
            "$step$r:${n + 1} = stablehlo.custom_call @tlaloc_gated_delta_chunked(${ops.joinToString(", ")}) " +
                "{api_version = 4 : i32, has_side_effect = false, " +
                "output_operand_aliases = [${aliases.joinToString(", ")}], " +
                "${rowMajorLayouts(node.operands.map { it.type.rank }, retRanks)}} : " +
                "($operandTypes) -> (${retTypes.joinToString(", ")})",
        )
        ssa[node.id] = List(n) { "$r#$it" }
        return true
    }

    /**
     * CAUSAL_CONV1D as `custom_call @tlaloc_causal_conv1d` (triton/kernels/causal_conv.cu)
     * for prefill chunks (T >= 16, K <= 16, f32, non-records, i32 slots). Updates pool
     * in place (result 1 aliases operand 2; with commit FINAL, result 2 aliases operand 6).
     */
    private fun fusedCausalConv1d(step: String, ops: List<String>, node: DxirOp, p: CausalConv1dAttrs.Parsed): Boolean {
        val f32 = io.tlaloc.core.F32
        val bf16 = io.tlaloc.core.BF16
        if (p.kernel > 16 || p.perTokenWrites) return false
        val xDt = node.operands[0].type.dtype
        if ((xDt != f32 && xDt != bf16) || node.operands[1].type.dtype != f32 || node.operands[2].type.dtype != f32) return false
        if (node.operands[3].type.dtype != io.tlaloc.core.I32 || node.operands[4].type.dtype != io.tlaloc.core.I32) return false
        fun alias(result: Int, operand: Int) =
            "#stablehlo.output_operand_alias<output_tuple_indices = [$result], operand_index = $operand, operand_tuple_indices = []>"
        val aliases = listOf(alias(1, 2)) + if (p.commit != null) listOf(alias(2, 6)) else emptyList()
        val operandTypes = node.operands.joinToString(", ") { it.type.toMlir() }
        val n = node.types.size
        val r = synth()
        val cfgParts = buildList {
            if (p.silu) add("silu = 1 : i32")
            if (p.commit == GatedDeltaRuleAttrs.Commit.RECORDS) add("mode = 2 : i32")
        }
        val cfg = "backend_config = {${cfgParts.joinToString(", ")}}, "
        out.appendLine(
            "$step$r:$n = stablehlo.custom_call @tlaloc_causal_conv1d(${ops.joinToString(", ")}) " +
                "{api_version = 4 : i32, has_side_effect = false, $cfg" +
                "output_operand_aliases = [${aliases.joinToString(", ")}], " +
                "${rowMajorLayouts(node.operands.map { it.type.rank }, node.types.map { it.rank })}} : " +
                "($operandTypes) -> (${node.types.joinToString(", ") { it.toMlir() }})",
        )
        ssa[node.id] = List(n) { "$r#$it" }
        return true
    }

    private fun emitGatedResidualPrep(step: String, ops: List<String>, node: DxirOp) {
        val p = io.tlaloc.ir.GatedResidualPrepAttrs.parse(node, "StablehloEmitter")
        val n = node.types.size
        val r = synth()
        val operandTypes = node.operands.joinToString(", ") { it.type.toMlir() }
        val resultTypes = node.types.joinToString(", ") { it.toMlir() }
        out.appendLine(
            "$step$r:$n = stablehlo.custom_call @tlaloc_hc_prep(${ops.joinToString(", ")}) " +
                "{api_version = 4 : i32, backend_config = {eps = ${p.eps.toFloat()} : f32}, has_side_effect = false, " +
                "${rowMajorLayouts(node.operands.map { it.type.rank }, node.types.map { it.rank })}} : " +
                "($operandTypes) -> ($resultTypes)",
        )
        ssa[node.id] = List(n) { "$r#$it" }
    }

    private fun emitGatedResidualMix(step: String, name: String, ops: List<String>, node: DxirOp) {
        io.tlaloc.ir.GatedResidualMixAttrs.parse(node, "StablehloEmitter")
        val operandTypes = node.operands.joinToString(", ") { it.type.toMlir() }
        val n = node.types.size
        if (n == 1) {
            out.appendLine(
                "$step$name = stablehlo.custom_call @tlaloc_hc_mix(${ops.joinToString(", ")}) " +
                    "{api_version = 4 : i32, backend_config = {}, has_side_effect = false, " +
                    "${rowMajorLayouts(node.operands.map { it.type.rank }, listOf(node.type.rank))}} : " +
                    "($operandTypes) -> ${node.type.toMlir()}",
            )
        } else {
            val r = synth()
            val resultTypes = node.types.joinToString(", ") { it.toMlir() }
            out.appendLine(
                "$step$r:$n = stablehlo.custom_call @tlaloc_hc_mix(${ops.joinToString(", ")}) " +
                    "{api_version = 4 : i32, backend_config = {}, has_side_effect = false, " +
                    "${rowMajorLayouts(node.operands.map { it.type.rank }, node.types.map { it.rank })}} : " +
                    "($operandTypes) -> ($resultTypes)",
            )
            ssa[node.id] = List(n) { "$r#$it" }
        }
    }

    private fun emitGdnPrep(step: String, ops: List<String>, node: DxirOp) {
        val p = io.tlaloc.ir.GdnPrepAttrs.parse(node, "StablehloEmitter")
        fun alias(result: Int, operand: Int) =
            "#stablehlo.output_operand_alias<output_tuple_indices = [$result], operand_index = $operand, operand_tuple_indices = []>"
        val aliases = listOf(alias(4, 4)) + if (p.committed) listOf(alias(5, 8)) else emptyList()
        val operandTypes = node.operands.joinToString(", ") { it.type.toMlir() }
        val resultTypes = node.types.joinToString(", ") { it.toMlir() }
        val n = node.types.size
        val r = synth()
        out.appendLine(
            "$step$r:$n = stablehlo.custom_call @tlaloc_gdn_prep(${ops.joinToString(", ")}) " +
                "{api_version = 4 : i32, backend_config = {}, has_side_effect = false, " +
                "output_operand_aliases = [${aliases.joinToString(", ")}], " +
                "${rowMajorLayouts(node.operands.map { it.type.rank }, node.types.map { it.rank })}} : " +
                "($operandTypes) -> ($resultTypes)",
        )
        ssa[node.id] = List(n) { "$r#$it" }
    }

    private fun emitGdnOutNormFp8(step: String, ops: List<String>, node: DxirOp) {
        val p = io.tlaloc.ir.GdnOutNormFp8Attrs.parse(node, "StablehloEmitter")
        val operandTypes = node.operands.joinToString(", ") { it.type.toMlir() }
        val resultTypes = node.types.joinToString(", ") { it.toMlir() }
        val n = node.types.size
        val r = synth()
        val sig = if (p.sigmoidGate) 1 else 0
        out.appendLine(
            "$step$r:$n = stablehlo.custom_call @tlaloc_gdn_out_norm_fp8(${ops.joinToString(", ")}) " +
                "{api_version = 4 : i32, backend_config = {dv = ${p.dv} : i32, eps = ${p.eps.toFloat()} : f32, " +
                "hv = ${p.hv} : i32, sigmoid_gate = $sig : i32}, has_side_effect = false, " +
                "${rowMajorLayouts(node.operands.map { it.type.rank }, node.types.map { it.rank })}} : " +
                "($operandTypes) -> ($resultTypes)",
        )
        ssa[node.id] = List(n) { "$r#$it" }
    }

    /**
     * The pages a block table names, gathered from a `[P, bs, Hkv, D]` pool
     * into `[rows, m * bs, Hkv, D]` in [dt]. An e4m3fn pool is gathered as
     * codes and widened after the gather, so only the pages read are
     * converted.
     */
    private fun emitPageWindow(
        step: String,
        cache: String,
        cacheType: DxirType,
        tables: String,
        tType: DxirType,
        rows: Int,
        m: Int,
        bs: Int,
        dt: io.tlaloc.core.DType,
    ): String {
        val (_, _, hkv, d) = cacheType.dims
        val stored = cacheType.dtype
        val gatheredT = DxirType(stored, listOf(rows, m, bs, hkv, d))
        val storedWindowT = DxirType(stored, listOf(rows, m * bs, hkv, d))
        val gathered = synth()
        emitGatherOp(
            step, gathered, cache, tables, cacheType, tType, gatheredT,
            offsetDims = listOf(2, 3, 4),
            collapsedSliceDims = listOf(0),
            startIndexMap = listOf(0),
            indexVectorDim = tType.rank,
            sliceSizes = listOf(1, bs, hkv, d),
            indicesAreSorted = false,
        )
        val flat = synth()
        out.appendLine("$step$flat = stablehlo.reshape $gathered : (${gatheredT.toMlir()}) -> ${storedWindowT.toMlir()}")
        if (stored == dt) return flat
        val wide = synth()
        val windowT = DxirType(dt, storedWindowT.dims)
        out.appendLine("$step$wide = stablehlo.convert $flat : (${storedWindowT.toMlir()}) -> ${windowT.toMlir()}")
        return wide
    }

    /**
     * NGRAM_HASH ([NgramHashAttrs]) in i64: each token column times its
     * multiplier (a multiply wraps, as the reference's does), the products
     * XORed for each order, then per head the remainder by its modulus (moved
     * to the divisor's sign), plus its offset, as i32.
     */
    private fun emitNgramHash(step: String, name: String, ops: List<String>, node: DxirOp) {
        val p = NgramHashAttrs.parse(node, "StablehloEmitter")
        val n = p.rows
        val tT = node.operands[0].type
        val i64 = io.tlaloc.core.I64
        val wideT = DxirType(i64, listOf(n, p.width))
        val colT = DxirType(i64, listOf(n, 1)).toMlir()
        fun v(expr: String): String = synth().also { out.appendLine("$step$it = $expr") }
        fun splat(c: Long, t: String): String {
            val k = v("stablehlo.constant dense<$c> : tensor<i64>")
            return v("stablehlo.broadcast_in_dim $k, dims = [] : (tensor<i64>) -> $t")
        }
        val tokens = if (tT.dtype == i64) ops[0] else v("stablehlo.convert ${ops[0]} : (${tT.toMlir()}) -> ${wideT.toMlir()}")
        val products = (0 until p.width).map { i ->
            val col = v("stablehlo.slice $tokens [0:$n, $i:${i + 1}] : (${wideT.toMlir()}) -> $colT")
            v("stablehlo.multiply $col, ${splat(p.multipliers[i], colT)} : $colT")
        }
        val mixed = HashMap<Int, String>()
        var acc = products[0]
        for (order in 2..p.width) {
            acc = v("stablehlo.xor $acc, ${products[order - 1]} : $colT")
            mixed[order] = acc
        }
        val heads = p.heads
        val hT = DxirType(i64, listOf(n, heads)).toMlir()
        val cols = p.orders.map { mixed.getValue(it) }
        val all = if (heads == 1) cols[0] else v("stablehlo.concatenate ${cols.joinToString(", ")}, dim = 1 : (${cols.joinToString(", ") { colT }}) -> $hT")
        fun row(values: List<Long>): String {
            val k = v("stablehlo.constant dense<[${values.joinToString(", ")}]> : tensor<${heads}xi64>")
            return v("stablehlo.broadcast_in_dim $k, dims = [1] : (tensor<${heads}xi64>) -> $hT")
        }
        val moduli = row(p.moduli)
        val rem = v("stablehlo.remainder $all, $moduli : $hT")
        val predT = DxirType(io.tlaloc.core.Bool, listOf(n, heads)).toMlir()
        val negative = v("stablehlo.compare LT, $rem, ${splat(0, hT)}, SIGNED : ($hT, $hT) -> $predT")
        val lifted = v("stablehlo.add $rem, $moduli : $hT")
        val mod = v("stablehlo.select $negative, $lifted, $rem : $predT, $hT")
        val ids = v("stablehlo.add $mod, ${row(p.offsets)} : $hT")
        out.appendLine("$step$name = stablehlo.convert $ids : ($hT) -> ${node.type.toMlir()}")
    }

    /**
     * INDEXER_TOPK ([IndexerTopkAttrs]): the pages of each table gathered,
     * the key at each chunk's last position, the queries' dot products with
     * them (f32 products and sums), relu, summed over the heads and scaled;
     * the chunks not complete set to -inf. A stable descending sort of the
     * scores carrying the chunk ids, then a sort of those ids carrying their
     * ranks, gives each chunk its rank (equal scores keep the lower chunk);
     * a complete chunk is kept when its rank is below top_k, and the
     * incomplete chunk at the end is kept.
     */
    private fun emitIndexerTopk(step: String, name: String, ops: List<String>, node: DxirOp) {
        val p = IndexerTopkAttrs.parse(node, "StablehloEmitter")
        if (node.attrs[IndexerTopkAttrs.FUSED_KERNEL] == true && fusedIndexerTopk(step, name, ops, node, p)) return
        val f32 = io.tlaloc.core.F32
        val i32 = io.tlaloc.core.I32
        val r = p.numTables; val qn = p.rowsPerTable; val h = p.heads; val d = p.dim
        val ctx = p.maxBlocksPerSeq * p.blockSize
        val nc = p.chunks
        val rows = p.rows
        fun v(expr: String): String = synth().also { out.appendLine("$step$it = $expr") }
        fun t(dt: io.tlaloc.core.DType, vararg dims: Int) = DxirType(dt, dims.toList()).toMlir()
        val qT = node.operands[0].type
        val q = if (qT.dtype == f32) ops[0] else v("stablehlo.convert ${ops[0]} : (${qT.toMlir()}) -> ${t(f32, rows, h, d)}")
        val win = emitPageWindow(step, ops[1], node.operands[1].type, ops[2], node.operands[2].type, r, p.maxBlocksPerSeq, p.blockSize, f32)
        // [r, ctx, 1, d] -> [r, nc, chunk, d] -> each chunk's last position, [r, nc, d].
        val chunked = v("stablehlo.reshape $win : (${t(f32, r, ctx, 1, d)}) -> ${t(f32, r, nc, p.chunk, d)}")
        val lastT = t(f32, r, nc, 1, d)
        val last = v("stablehlo.slice $chunked [0:$r, 0:$nc, ${p.chunk - 1}:${p.chunk}, 0:$d] : (${t(f32, r, nc, p.chunk, d)}) -> $lastT")
        val keys = v("stablehlo.reshape $last : ($lastT) -> ${t(f32, r, nc, d)}")
        val q4 = v("stablehlo.reshape $q : (${t(f32, rows, h, d)}) -> ${t(f32, r, qn * h, d)}")
        val dotsT = t(f32, r, qn * h, nc)
        val dots = v(
            "stablehlo.dot_general $q4, $keys, batching_dims = [0] x [0], contracting_dims = [2] x [2]$F32_DOT_ALGORITHM " +
                ": (${t(f32, r, qn * h, d)}, ${t(f32, r, nc, d)}) -> $dotsT",
        )
        fun fsplat(c: String, ty: String): String {
            val k = v("stablehlo.constant dense<$c> : tensor<f32>")
            return v("stablehlo.broadcast_in_dim $k, dims = [] : (tensor<f32>) -> $ty")
        }
        val relu = v("stablehlo.maximum $dots, ${fsplat("0.0", dotsT)} : $dotsT")
        val perHead = v("stablehlo.reshape $relu : ($dotsT) -> ${t(f32, rows, h, nc)}")
        // NemoChonk's DSA: the per-head weights scale each relu'd dot before the sum.
        val weighted = if (p.hasWeights) {
            val w3 = v("stablehlo.reshape ${ops[4]} : (${t(f32, rows, h)}) -> ${t(f32, rows, h, 1)}")
            val wB = v("stablehlo.broadcast_in_dim $w3, dims = [0, 1, 2] : (${t(f32, rows, h, 1)}) -> ${t(f32, rows, h, nc)}")
            v("stablehlo.multiply $perHead, $wB : ${t(f32, rows, h, nc)}")
        } else {
            perHead
        }
        val sT = t(f32, rows, nc)
        val zero = v("stablehlo.constant dense<0.0> : tensor<f32>")
        val summed = v("stablehlo.reduce($weighted init: $zero) applies stablehlo.add across dimensions = [1] : (${t(f32, rows, h, nc)}, tensor<f32>) -> $sT")
        val scores = v("stablehlo.multiply $summed, ${fsplat(p.scale.toFloat().toString(), sT)} : $sT")
        // Chunk c of row j is complete when (c + 1) * chunk <= seqLens[j].
        val lT = node.operands[3].type
        val idxT = t(lT.dtype, rows, nc)
        val predT = t(io.tlaloc.core.Bool, rows, nc)
        val idxS = "tensor<${mlirElementType(lT.dtype)}>"
        fun isplat(c: Int): String {
            val k = v("stablehlo.constant dense<$c> : $idxS")
            return v("stablehlo.broadcast_in_dim $k, dims = [] : ($idxS) -> $idxT")
        }
        val chunkIota = v("stablehlo.iota dim = 1 : $idxT")
        val lens = v("stablehlo.broadcast_in_dim ${ops[3]}, dims = [0] : (${lT.toMlir()}) -> $idxT")
        val startPos = v("stablehlo.multiply $chunkIota, ${isplat(p.chunk)} : $idxT")
        val endPos = v("stablehlo.add $startPos, ${isplat(p.chunk)} : $idxT")
        val complete = v("stablehlo.compare LE, $endPos, $lens, SIGNED : ($idxT, $idxT) -> $predT")
        val started = v("stablehlo.compare LT, $startPos, $lens, SIGNED : ($idxT, $idxT) -> $predT")
        val tail = v("stablehlo.and $started, ${v("stablehlo.compare GT, $endPos, $lens, SIGNED : ($idxT, $idxT) -> $predT")} : $predT")
        val masked = v("stablehlo.select $complete, $scores, ${fsplat(negInfLiteral(f32), sT)} : $predT, $sT")
        val iT = t(i32, rows, nc)
        val ids = v("stablehlo.iota dim = 1 : $iT")
        val fS = "tensor<f32>"
        val iS = "tensor<i32>"
        val byScore = synth()
        run {
            val a = synth(); val b = synth(); val c = synth(); val e = synth()
            out.appendLine("$step$byScore:2 = \"stablehlo.sort\"($masked, $ids) <{dimension = 1 : i64, is_stable = true}> ({")
            out.appendLine("$step  ^bb0($a: $fS, $b: $fS, $c: $iS, $e: $iS):")
            val cmp = synth()
            out.appendLine("$step    $cmp = stablehlo.compare GT, $a, $b, FLOAT : ($fS, $fS) -> tensor<i1>")
            out.appendLine("$step    stablehlo.return $cmp : tensor<i1>")
            out.appendLine("$step}) : ($sT, $iT) -> ($sT, $iT)")
        }
        val byChunk = synth()
        run {
            val a = synth(); val b = synth(); val c = synth(); val e = synth()
            out.appendLine("$step$byChunk:2 = \"stablehlo.sort\"($byScore#1, $ids) <{dimension = 1 : i64, is_stable = true}> ({")
            out.appendLine("$step  ^bb0($a: $iS, $b: $iS, $c: $iS, $e: $iS):")
            val cmp = synth()
            out.appendLine("$step    $cmp = stablehlo.compare LT, $a, $b, SIGNED : ($iS, $iS) -> tensor<i1>")
            out.appendLine("$step    stablehlo.return $cmp : tensor<i1>")
            out.appendLine("$step}) : ($iT, $iT) -> ($iT, $iT)")
        }
        val topK = v("stablehlo.constant dense<${p.topK}> : $iS")
        val topKs = v("stablehlo.broadcast_in_dim $topK, dims = [] : ($iS) -> $iT")
        val ranked = v("stablehlo.compare LT, $byChunk#1, $topKs, SIGNED : ($iT, $iT) -> $predT")
        val chosen = v("stablehlo.and $ranked, $complete : $predT")
        val kept = v("stablehlo.or $chosen, $tail : $predT")
        out.appendLine("$step$name = stablehlo.convert $kept : ($predT) -> ${node.type.toMlir()}")
    }

    /**
     * INDEXER_TOPK as `custom_call @tlaloc_indexer_topk` (triton/kernels/indexer.cu) when it
     * applies: f32 queries and keys, i32 tables and lengths, at most
     * [IndexerTopkAttrs.KERNEL_MAX_HEADS] heads of at most [IndexerTopkAttrs.KERNEL_MAX_DIM].
     * Its second result is the scores, scratch. False when left to the XLA form.
     */
    private fun fusedIndexerTopk(step: String, name: String, ops: List<String>, node: DxirOp, p: IndexerTopkAttrs.Parsed): Boolean {
        val (q, k, t, l) = node.operands.map { it.type.dtype }
        if (q != F32 || k != F32 || t != io.tlaloc.core.I32 || l != io.tlaloc.core.I32) return false
        // The optional per-head weights (NemoChonk's DSA) are f32 [R, H]; the kernel
        // applies them after the relu.
        if (p.hasWeights && node.operands[4].type.dtype != F32) return false
        if (p.heads > IndexerTopkAttrs.KERNEL_MAX_HEADS || p.dim > IndexerTopkAttrs.KERNEL_MAX_DIM ||
            4L * (32L * (p.dim + 1) + 8L * p.heads * p.dim) > 96 * 1024
        ) {
            return false
        }
        val scoresT = DxirType(F32, listOf(p.rows, p.chunks)).toMlir()
        val operandTypes = node.operands.joinToString(", ") { it.type.toMlir() }
        val bp = if (p.bitpacked) ", bitpacked = 1 : i32" else ""
        val r = synth()
        out.appendLine(
            "$step$r:2 = stablehlo.custom_call @tlaloc_indexer_topk(${ops.joinToString(", ")}) " +
                "{api_version = 4 : i32, backend_config = {chunk = ${p.chunk} : i32, top_k = ${p.topK} : i32, " +
                "scale = ${p.scale.toFloat()} : f32$bp}, has_side_effect = false, " +
                "${rowMajorLayouts(node.operands.map { it.type.rank }, listOf(node.type.rank, 2))}} : ($operandTypes) -> (${node.type.toMlir()}, $scoresT)",
        )
        out.appendLine("$step$name = stablehlo.reshape $r#0 : (${node.type.toMlir()}) -> ${node.type.toMlir()}")
        return true
    }

    private fun emitPagedAttention(step: String, name: String, ops: List<String>, node: DxirOp) {
        val p = PagedAttentionAttrs.parse(node, "StablehloEmitter")
        if (p.rowsPerTable > 1) return emitSharedPagedAttention(step, name, ops, node, p)
        val qType = node.operands[0].type
        val kType = node.operands[1].type
        val vType = node.operands[2].type
        val tType = node.operands[3].type
        val lType = node.operands[4].type
        val dt = qType.dtype
        val s = p.numSeqs; val hkv = p.numKvHeads; val g = p.group
        val d = p.headDim; val m = p.maxBlocksPerSeq; val bs = p.blockSize
        val ctx = p.maxContextLen
        val scalarT = "tensor<${mlirElementType(dt)}>"

        // 1. Gather the pages named by the block table. index_vector_dim == the
        // indices' rank spells "each entry is a scalar page id" (StableHLO's
        // implicit trailing index dim), so one slice of [1, P, Hkv, D] per
        // (sequence, table slot), with the page axis collapsed.
        val windowT = DxirType(dt, listOf(s, ctx, hkv, d))
        fun gatherPages(cache: String, cacheType: DxirType): String =
            emitPageWindow(step, cache, cacheType, ops[3], tType, s, m, bs, dt)
        val kWin = gatherPages(ops[1], kType)
        val vWin = gatherPages(ops[2], vType)

        // 2. GQA grouping: [S, H, D] → [S, Hkv, G, D]. Query head h reads kv
        // head h / G — heads grouped CONTIGUOUSLY per kv head, so the reshape
        // IS the grouping (no transpose), which is what makes this convention
        // worth pinning in PagedAttentionAttrs rather than rediscovering.
        val qGroupedT = DxirType(dt, listOf(s, hkv, g, d))
        val qr = synth()
        out.appendLine("$step$qr = stablehlo.reshape ${ops[0]} : (${qType.toMlir()}) -> ${qGroupedT.toMlir()}")

        // 3. scores = Q · Kᵀ over headDim, batched over (sequence, kv head).
        // Both attention dots are exact f32 when f32: XLA's default lets a
        // GPU run an f32 dot in TF32 (a 10-bit mantissa), and with normalized,
        // scaled queries the scores reach tens, where TF32 moves a softmax
        // weight by percents. Spelled as an algorithm rather than `precision
        // = HIGHEST` (see F32_DOT_ALGORITHM): four rows over a 32K bucket of a
        // Qwen3.8-27B layer take 5.2 ms instead of 13.1 on the GB10.
        val precision = if (dt == F32) F32_DOT_ALGORITHM else ""
        val scoresT = DxirType(dt, listOf(s, hkv, g, ctx))
        val scoresMlir = scoresT.toMlir()
        val scores = synth()
        out.appendLine(
            "$step$scores = stablehlo.dot_general $qr, $kWin, batching_dims = [0, 1] x [0, 2], " +
                "contracting_dims = [3] x [3]$precision : (${qGroupedT.toMlir()}, ${windowT.toMlir()}) -> $scoresMlir",
        )
        val scaleC = synth(); val scaleBc = synth(); val scaled = synth()
        out.appendLine("$step$scaleC = stablehlo.constant dense<${if (dt == F64) p.scale else p.scale.toFloat()}> : $scalarT")
        out.appendLine("$step$scaleBc = stablehlo.broadcast_in_dim $scaleC, dims = [] : ($scalarT) -> $scoresMlir")
        out.appendLine("$step$scaled = stablehlo.multiply $scores, $scaleBc : $scoresMlir")

        // 4. The seqLens mask: context position t is LIVE iff t < seqLens[s].
        // The iota rides in the seqLens dtype so the compare needs no convert.
        val idxT = DxirType(lType.dtype, listOf(s, hkv, g, ctx))
        val predT = DxirType(Bool, listOf(s, hkv, g, ctx))
        val iota = synth(); val lensBc = synth()
        out.appendLine("$step$iota = stablehlo.iota dim = 3 : ${idxT.toMlir()}")
        out.appendLine("$step$lensBc = stablehlo.broadcast_in_dim ${ops[4]}, dims = [0] : (${lType.toMlir()}) -> ${idxT.toMlir()}")
        val live = emitKeptMask(step, emitLiveMask(step, iota, lensBc, idxT, predT, p), ops, node, p, listOf(s), predT, listOf(0, 3))
        val negInf = synth(); val negInfBc = synth(); val masked = synth()
        out.appendLine("$step$negInf = stablehlo.constant dense<${negInfLiteral(dt)}> : $scalarT")
        out.appendLine("$step$negInfBc = stablehlo.broadcast_in_dim $negInf, dims = [] : ($scalarT) -> $scoresMlir")
        out.appendLine("$step$masked = stablehlo.select $live, $scaled, $negInfBc : ${predT.toMlir()}, $scoresMlir")

        // 5. Max-shifted softmax over the context axis (dim 3) — the house
        // numeric convention, identical in shape to emitSdpa's.
        val reducedT = DxirType(dt, listOf(s, hkv, g))
        val reducedMlir = reducedT.toMlir()
        val bcDims = "0, 1, 2"
        val maxInit = synth(); val mx = synth(); val mxBc = synth(); val shifted = synth(); val e = synth()
        out.appendLine("$step$maxInit = stablehlo.constant dense<${negInfLiteral(dt)}> : $scalarT")
        out.appendLine(
            "$step$mx = stablehlo.reduce($masked init: $maxInit) applies stablehlo.maximum across dimensions = [3] " +
                ": ($scoresMlir, $scalarT) -> $reducedMlir",
        )
        // With return_lse a row with no live position is shifted by 0 (not -inf - -inf) and
        // divided by 1, so its output is 0 and its log-sum-exp -inf.
        val mxShift = if (p.returnLse) safeMax(step, mx, reducedT) else mx
        out.appendLine("$step$mxBc = stablehlo.broadcast_in_dim $mxShift, dims = [$bcDims] : ($reducedMlir) -> $scoresMlir")
        out.appendLine("$step$shifted = stablehlo.subtract $masked, $mxBc : $scoresMlir")
        out.appendLine("$step$e = stablehlo.exponential $shifted : $scoresMlir")
        val sumInit = synth(); val sum = synth(); val sumBc = synth(); val probs = synth()
        out.appendLine("$step$sumInit = stablehlo.constant dense<0.0> : $scalarT")
        out.appendLine(
            "$step$sum = stablehlo.reduce($e init: $sumInit) applies stablehlo.add across dimensions = [3] " +
                ": ($scoresMlir, $scalarT) -> $reducedMlir",
        )
        val den = if (p.returnLse) positiveOrOne(step, sum, reducedT) else sum
        out.appendLine("$step$sumBc = stablehlo.broadcast_in_dim $den, dims = [$bcDims] : ($reducedMlir) -> $scoresMlir")
        out.appendLine("$step$probs = stablehlo.divide $e, $sumBc : $scoresMlir")
        val lse = if (p.returnLse) emitLse(step, mxShift, sum, reducedT, null, node) else null

        // 6. out = probs · V, then ungroup the heads.
        val ctxOutT = DxirType(dt, listOf(s, hkv, g, d))
        val ctxOut = synth()
        out.appendLine(
            "$step$ctxOut = stablehlo.dot_general $probs, $vWin, batching_dims = [0, 1] x [0, 2], " +
                "contracting_dims = [3] x [1]$precision : ($scoresMlir, ${windowT.toMlir()}) -> ${ctxOutT.toMlir()}",
        )
        out.appendLine("$step$name = stablehlo.reshape $ctxOut : (${ctxOutT.toMlir()}) -> ${node.type.toMlir()}")
        if (lse != null) ssa[node.id] = listOf(name, lse)
    }

    /** [mx] where finite, else 0 (a row with no live position). */
    private fun safeMax(step: String, mx: String, t: DxirType): String {
        val fin = synth(); val z = synth(); val zb = synth(); val r = synth()
        val predT = DxirType(Bool, t.dims).toMlir()
        val scalarT = "tensor<${mlirElementType(t.dtype)}>"
        out.appendLine("$step$fin = stablehlo.is_finite $mx : (${t.toMlir()}) -> $predT")
        out.appendLine("$step$z = stablehlo.constant dense<0.0> : $scalarT")
        out.appendLine("$step$zb = stablehlo.broadcast_in_dim $z, dims = [] : ($scalarT) -> ${t.toMlir()}")
        out.appendLine("$step$r = stablehlo.select $fin, $mx, $zb : $predT, ${t.toMlir()}")
        return r
    }

    /** [sum] where positive, else 1. */
    private fun positiveOrOne(step: String, sum: String, t: DxirType): String {
        val z = synth(); val zb = synth(); val one = synth(); val ob = synth(); val pos = synth(); val r = synth()
        val predT = DxirType(Bool, t.dims).toMlir()
        val scalarT = "tensor<${mlirElementType(t.dtype)}>"
        out.appendLine("$step$z = stablehlo.constant dense<0.0> : $scalarT")
        out.appendLine("$step$zb = stablehlo.broadcast_in_dim $z, dims = [] : ($scalarT) -> ${t.toMlir()}")
        out.appendLine("$step$one = stablehlo.constant dense<1.0> : $scalarT")
        out.appendLine("$step$ob = stablehlo.broadcast_in_dim $one, dims = [] : ($scalarT) -> ${t.toMlir()}")
        out.appendLine("$step$pos = stablehlo.compare GT, $sum, $zb, FLOAT : (${t.toMlir()}, ${t.toMlir()}) -> $predT")
        out.appendLine("$step$r = stablehlo.select $pos, $sum, $ob : $predT, ${t.toMlir()}")
        return r
    }

    /**
     * PAGED_ATTENTION's log-sum-exp result, f32 `[numSeqs, numHeads]`, from the shift [mx] and
     * the sum [sum] of shape [t]: `[S, Hkv, G]`, or `[R, Hkv, Q, G]` when rows share tables
     * ([sharedRows] = Q), whose rows are then transposed to `[R, Q, Hkv, G]`.
     */
    private fun emitLse(step: String, mx: String, sum: String, t: DxirType, sharedRows: Int?, node: DxirOp): String {
        val lg = synth(); val add = synth()
        out.appendLine("$step$lg = stablehlo.log $sum : ${t.toMlir()}")
        out.appendLine("$step$add = stablehlo.add $mx, $lg : ${t.toMlir()}")
        var x = add
        var xt = t
        if (sharedRows != null) {
            val tr = synth()
            val trT = DxirType(t.dtype, listOf(t.dims[0], t.dims[2], t.dims[1], t.dims[3]))
            out.appendLine("$step$tr = stablehlo.transpose $x, dims = [0, 2, 1, 3] : (${t.toMlir()}) -> ${trT.toMlir()}")
            x = tr; xt = trT
        }
        val lseT = node.types[1]
        if (xt.dtype != lseT.dtype) {
            val c = synth()
            val ct = DxirType(lseT.dtype, xt.dims)
            out.appendLine("$step$c = stablehlo.convert $x : (${xt.toMlir()}) -> ${ct.toMlir()}")
            x = c; xt = ct
        }
        val r = synth()
        out.appendLine("$step$r = stablehlo.reshape $x : (${xt.toMlir()}) -> ${lseT.toMlir()}")
        return r
    }

    /**
     * PAGED_ATTENTION when consecutive query rows share a block table (a
     * prefill chunk: `rowsPerTable` tokens of one sequence). The pages of each
     * table are gathered ONCE, into `[numTables, ctx, Hkv, D]`, and all the
     * rows of that table attend over them, each masked by its own length:
     * ```
     *   Qr     = reshape(query)                 [R, Q, Hkv, G, D]
     *   scores = dot_general(Qr, Kg) batching R,Hkv → [R, Hkv, Q, G, ctx]
     *   mask   t >= seqLens[r*Q + q] (and t < seqLens - W) → -Inf
     *   probs  = max-shifted softmax over ctx
     *   out    = dot_general(probs, Vg)           [R, Hkv, Q, G, D]
     *          → transpose [R, Q, Hkv, G, D] → reshape [R*Q, H, D]
     * ```
     * Row by row this is the per-row form's arithmetic (the same products,
     * the same masked lanes); what changes is that the gathered window is
     * `Q` times smaller. The per-row form gathers `numSeqs * ctx` positions,
     * which for a prefill chunk of `T` tokens at context `ctx` is `T * ctx`
     * keys and values per layer: 8 GiB per layer for Muse Glimmer at
     * `T = ctx = 2048`, against 4 MiB here.
     */
    private fun emitSharedPagedAttention(
        step: String,
        name: String,
        ops: List<String>,
        node: DxirOp,
        p: PagedAttentionAttrs.Parsed,
    ) {
        val qType = node.operands[0].type
        val kType = node.operands[1].type
        val vType = node.operands[2].type
        val tType = node.operands[3].type
        val lType = node.operands[4].type
        val dt = qType.dtype
        val r = p.numTables; val qn = p.rowsPerTable; val hkv = p.numKvHeads; val g = p.group
        val d = p.headDim; val m = p.maxBlocksPerSeq; val bs = p.blockSize
        val ctx = p.maxContextLen
        val scalarT = "tensor<${mlirElementType(dt)}>"
        val keyBlocks = blockwiseKeyPages(p)
        if (keyBlocks != null && dt == F32 && qn >= BLOCKWISE_MIN_ROWS && p.keepChunk == null) {
            return emitBlockwisePagedAttention(step, name, ops, node, p, keyBlocks)
        }

        val windowT = DxirType(dt, listOf(r, ctx, hkv, d))
        fun gatherPages(cache: String, cacheType: DxirType): String =
            emitPageWindow(step, cache, cacheType, ops[3], tType, r, m, bs, dt)
        val kWin = gatherPages(ops[1], kType)
        val vWin = gatherPages(ops[2], vType)

        val qGroupedT = DxirType(dt, listOf(r, qn, hkv, g, d))
        val qr = synth()
        out.appendLine("$step$qr = stablehlo.reshape ${ops[0]} : (${qType.toMlir()}) -> ${qGroupedT.toMlir()}")

        // f32 products and sums, as in the per-row form, spelled as an
        // algorithm (see F32_DOT_ALGORITHM).
        val precision = if (dt == F32) F32_DOT_ALGORITHM else ""
        val scoresT = DxirType(dt, listOf(r, hkv, qn, g, ctx))
        val scoresMlir = scoresT.toMlir()
        val scores = synth()
        out.appendLine(
            "$step$scores = stablehlo.dot_general $qr, $kWin, batching_dims = [0, 2] x [0, 2], " +
                "contracting_dims = [4] x [3]$precision : (${qGroupedT.toMlir()}, ${windowT.toMlir()}) -> $scoresMlir",
        )
        val scaleC = synth(); val scaleBc = synth(); val scaled = synth()
        out.appendLine("$step$scaleC = stablehlo.constant dense<${if (dt == F64) p.scale else p.scale.toFloat()}> : $scalarT")
        out.appendLine("$step$scaleBc = stablehlo.broadcast_in_dim $scaleC, dims = [] : ($scalarT) -> $scoresMlir")
        out.appendLine("$step$scaled = stablehlo.multiply $scores, $scaleBc : $scoresMlir")

        // Each row's own length: seqLens [R*Q] → [R, Q], broadcast over Hkv, G, ctx.
        val idxT = DxirType(lType.dtype, listOf(r, hkv, qn, g, ctx))
        val predT = DxirType(Bool, listOf(r, hkv, qn, g, ctx))
        val lens2T = DxirType(lType.dtype, listOf(r, qn))
        val iota = synth(); val lens2 = synth(); val lensBc = synth()
        out.appendLine("$step$iota = stablehlo.iota dim = 4 : ${idxT.toMlir()}")
        out.appendLine("$step$lens2 = stablehlo.reshape ${ops[4]} : (${lType.toMlir()}) -> ${lens2T.toMlir()}")
        out.appendLine("$step$lensBc = stablehlo.broadcast_in_dim $lens2, dims = [0, 2] : (${lens2T.toMlir()}) -> ${idxT.toMlir()}")
        val live = emitKeptMask(step, emitLiveMask(step, iota, lensBc, idxT, predT, p), ops, node, p, listOf(r, qn), predT, listOf(0, 2, 4))
        val negInf = synth(); val negInfBc = synth(); val masked = synth()
        out.appendLine("$step$negInf = stablehlo.constant dense<${negInfLiteral(dt)}> : $scalarT")
        out.appendLine("$step$negInfBc = stablehlo.broadcast_in_dim $negInf, dims = [] : ($scalarT) -> $scoresMlir")
        out.appendLine("$step$masked = stablehlo.select $live, $scaled, $negInfBc : ${predT.toMlir()}, $scoresMlir")

        val reducedT = DxirType(dt, listOf(r, hkv, qn, g))
        val reducedMlir = reducedT.toMlir()
        val bcDims = "0, 1, 2, 3"
        val maxInit = synth(); val mx = synth(); val mxBc = synth(); val shifted = synth(); val e = synth()
        out.appendLine("$step$maxInit = stablehlo.constant dense<${negInfLiteral(dt)}> : $scalarT")
        out.appendLine(
            "$step$mx = stablehlo.reduce($masked init: $maxInit) applies stablehlo.maximum across dimensions = [4] " +
                ": ($scoresMlir, $scalarT) -> $reducedMlir",
        )
        val mxShift = if (p.returnLse) safeMax(step, mx, reducedT) else mx
        out.appendLine("$step$mxBc = stablehlo.broadcast_in_dim $mxShift, dims = [$bcDims] : ($reducedMlir) -> $scoresMlir")
        out.appendLine("$step$shifted = stablehlo.subtract $masked, $mxBc : $scoresMlir")
        out.appendLine("$step$e = stablehlo.exponential $shifted : $scoresMlir")
        val sumInit = synth(); val sum = synth(); val sumBc = synth(); val probs = synth()
        out.appendLine("$step$sumInit = stablehlo.constant dense<0.0> : $scalarT")
        out.appendLine(
            "$step$sum = stablehlo.reduce($e init: $sumInit) applies stablehlo.add across dimensions = [4] " +
                ": ($scoresMlir, $scalarT) -> $reducedMlir",
        )
        val den = if (p.returnLse) positiveOrOne(step, sum, reducedT) else sum
        out.appendLine("$step$sumBc = stablehlo.broadcast_in_dim $den, dims = [$bcDims] : ($reducedMlir) -> $scoresMlir")
        out.appendLine("$step$probs = stablehlo.divide $e, $sumBc : $scoresMlir")
        val lse = if (p.returnLse) emitLse(step, mxShift, sum, reducedT, qn, node) else null

        val ctxOutT = DxirType(dt, listOf(r, hkv, qn, g, d))
        val ctxOut = synth()
        out.appendLine(
            "$step$ctxOut = stablehlo.dot_general $probs, $vWin, batching_dims = [0, 1] x [0, 2], " +
                "contracting_dims = [4] x [1]$precision : ($scoresMlir, ${windowT.toMlir()}) -> ${ctxOutT.toMlir()}",
        )
        val rowsT = DxirType(dt, listOf(r, qn, hkv, g, d))
        val rows = synth()
        out.appendLine("$step$rows = stablehlo.transpose $ctxOut, dims = [0, 2, 1, 3, 4] : (${ctxOutT.toMlir()}) -> ${rowsT.toMlir()}")
        out.appendLine("$step$name = stablehlo.reshape $rows : (${rowsT.toMlir()}) -> ${node.type.toMlir()}")
        if (lse != null) ssa[node.id] = listOf(name, lse)
    }

    /**
     * The predicate "position [iota] is live for its row", given the row's
     * length broadcast to the same shape ([lensBc]).
     *
     * - Full attention: `iota < L`.
     * - A sliding window `W`: also `iota >= L - W` (transformers'
     *   `kv_idx > q_idx - window` with the query at `L - 1`).
     * - A ring of `N` positions ([PagedAttentionAttrs.Parsed.ring]): [iota] is
     *   the index into the ring, and the position it holds is `age` positions
     *   behind the row's last one, `age = (L - 1 - iota) mod N`, computed as
     *   `(L + N - 1 - iota) rem N` so that the dividend is never negative. It
     *   is live when `age < W` (inside the window) and `age < L` (a position
     *   the row has, not one before position 0).
     */
    /**
     * [live] and, with a keep operand ([PagedAttentionAttrs.Parsed.keepChunk]),
     * the positions it keeps: keep `[rows, chunks]`, reshaped to [rowDims], each
     * entry repeated over its chunk's positions and broadcast into [predT] at
     * [bcastDims] (the row dims, then the context dim).
     */
    private fun emitKeptMask(
        step: String,
        live: String,
        ops: List<String>,
        node: DxirOp,
        p: PagedAttentionAttrs.Parsed,
        rowDims: List<Int>,
        predT: DxirType,
        bcastDims: List<Int>,
    ): String {
        val chunk = p.keepChunk ?: return live
        val kT = node.operands[5].type
        val nc = kT.dims[1]
        val ctx = p.maxContextLen
        fun v(expr: String): String = synth().also { out.appendLine("$step$it = $expr") }
        val rowsT = DxirType(kT.dtype, rowDims + nc)
        val keep = if (rowDims.size == 1) ops[5] else v("stablehlo.reshape ${ops[5]} : (${kT.toMlir()}) -> ${rowsT.toMlir()}")
        val spreadT = DxirType(kT.dtype, rowDims + listOf(nc, chunk))
        val spread = v("stablehlo.broadcast_in_dim $keep, dims = [${rowDims.indices.joinToString(", ")}, ${rowDims.size}] : (${rowsT.toMlir()}) -> ${spreadT.toMlir()}")
        val posT = DxirType(kT.dtype, rowDims + ctx)
        val perPos = v("stablehlo.reshape $spread : (${spreadT.toMlir()}) -> ${posT.toMlir()}")
        val zero = v("stablehlo.constant dense<0> : tensor<${mlirElementType(kT.dtype)}>")
        val zeros = v("stablehlo.broadcast_in_dim $zero, dims = [] : (tensor<${mlirElementType(kT.dtype)}>) -> ${posT.toMlir()}")
        val posPredT = DxirType(Bool, posT.dims)
        val kept = v("stablehlo.compare NE, $perPos, $zeros, SIGNED : (${posT.toMlir()}, ${posT.toMlir()}) -> ${posPredT.toMlir()}")
        val keptBc = v("stablehlo.broadcast_in_dim $kept, dims = [${bcastDims.joinToString(", ")}] : (${posPredT.toMlir()}) -> ${predT.toMlir()}")
        return v("stablehlo.and $live, $keptBc : ${predT.toMlir()}")
    }

    private fun emitLiveMask(
        step: String,
        iota: String,
        lensBc: String,
        idxT: DxirType,
        predT: DxirType,
        p: PagedAttentionAttrs.Parsed,
    ): String {
        val it = idxT.toMlir()
        val pt = predT.toMlir()
        val idxScalarT = "tensor<${mlirElementType(idxT.dtype)}>"
        fun splat(v: Int): String {
            val c = synth(); val bc = synth()
            out.appendLine("$step$c = stablehlo.constant dense<$v> : $idxScalarT")
            out.appendLine("$step$bc = stablehlo.broadcast_in_dim $c, dims = [] : ($idxScalarT) -> $it")
            return bc
        }
        fun cmp(dir: String, a: String, b: String): String {
            val r = synth()
            out.appendLine("$step$r = stablehlo.compare $dir, $a, $b, SIGNED : ($it, $it) -> $pt")
            return r
        }
        fun and(a: String, b: String): String {
            val r = synth()
            out.appendLine("$step$r = stablehlo.and $a, $b : $pt")
            return r
        }
        val window = p.slidingWindow
        if (p.ring) {
            val n = p.maxContextLen
            val shifted = synth(); val num = synth(); val age = synth()
            out.appendLine("$step$shifted = stablehlo.add $lensBc, ${splat(n - 1)} : $it")
            out.appendLine("$step$num = stablehlo.subtract $shifted, $iota : $it")
            out.appendLine("$step$age = stablehlo.remainder $num, ${splat(n)} : $it")
            return and(cmp("LT", age, splat(window!!)), cmp("LT", age, lensBc))
        }
        val beforeEnd = cmp("LT", iota, lensBc)
        if (window == null) return beforeEnd
        val start = synth()
        out.appendLine("$step$start = stablehlo.subtract $lensBc, ${splat(window)} : $it")
        return and(beforeEnd, cmp("GE", iota, start))
    }

    /**
     * How many pages one key block of [emitBlockwisePagedAttention] spans,
     * or null when the shared-table form keeps its one-pass shape: a ring
     * (at most a window and a chunk wide), or a context of a single block.
     * The block is the largest divisor of the table's width that spans at
     * most [BLOCKWISE_KEY_POSITIONS] positions, so that every block starts
     * inside the gathered window and `dynamic_slice` never clamps it.
     */
    private fun blockwiseKeyPages(p: PagedAttentionAttrs.Parsed): Int? {
        if (p.ring) return null
        val m = p.maxBlocksPerSeq
        val most = maxOf(1, BLOCKWISE_KEY_POSITIONS / p.blockSize)
        val pages = (minOf(m, most) downTo 1).first { m % it == 0 }
        return if (m / pages >= 2 && pages * p.blockSize >= BLOCKWISE_MIN_KEY_POSITIONS) pages else null
    }

    /**
     * PAGED_ATTENTION with shared tables over a context of several key
     * blocks: attention one block of keys at a time, with a running max and
     * sum (the online softmax), so that no `[rows, heads, context]` score or
     * probability tensor is ever materialised, and only up to the longest
     * row of the call.
     * ```
     *   Kg, Vg = gather(pools, blockTables)       [R, ctx, Hkv, D]
     *   m = -Inf, l = 0, acc = 0                   per (row, head)
     *   for block i in [first, last):              a stablehlo.while
     *     s    = scale * Qr · Kg[i]ᵀ, masked       [R, Hkv, Q, G, kb]
     *     m'   = max(m, max(s))
     *     e    = exp(s - m'),  c = exp(m - m')
     *     l    = l * c + sum(e)
     *     acc  = acc * c + e · Vg[i]
     *   out = acc / l
     * ```
     * `last` is the block holding the longest row's last position, so a
     * call early in a large bucket scores only the positions it has. With a
     * sliding window, `first` is the block of the earliest live position of
     * any row. A block where a row has no live position yet leaves that row's
     * `m` at -Inf; the exponentials are then taken against 0 instead, so they
     * are `exp(-Inf) = 0` and never NaN. A row with no live position at all
     * (length 0) comes out 0, as in the interpreter.
     *
     * The dots are the shared one-pass form's ([F32_DOT_ALGORITHM]); what
     * differs is the order of the sums, and the division by `l` coming after
     * the V sum instead of before it.
     */
    private fun emitBlockwisePagedAttention(
        step: String,
        name: String,
        ops: List<String>,
        node: DxirOp,
        p: PagedAttentionAttrs.Parsed,
        keyPages: Int,
    ) {
        val qType = node.operands[0].type
        val kType = node.operands[1].type
        val vType = node.operands[2].type
        val tType = node.operands[3].type
        val lType = node.operands[4].type
        val dt = qType.dtype
        val r = p.numTables; val qn = p.rowsPerTable; val hkv = p.numKvHeads; val g = p.group
        val d = p.headDim; val m = p.maxBlocksPerSeq; val bs = p.blockSize
        val ctx = p.maxContextLen
        val kb = keyPages * bs
        val blocks = ctx / kb
        val scalarT = "tensor<${mlirElementType(dt)}>"
        val idx = lType.dtype
        val idxS = "tensor<${mlirElementType(idx)}>"

        val windowT = DxirType(dt, listOf(r, ctx, hkv, d))
        fun gatherPages(cache: String, cacheType: DxirType): String =
            emitPageWindow(step, cache, cacheType, ops[3], tType, r, m, bs, dt)
        val kWin = gatherPages(ops[1], kType)
        val vWin = gatherPages(ops[2], vType)
        val qGroupedT = DxirType(dt, listOf(r, qn, hkv, g, d))
        val qr = synth()
        out.appendLine("$step$qr = stablehlo.reshape ${ops[0]} : (${qType.toMlir()}) -> ${qGroupedT.toMlir()}")
        val lens2T = DxirType(idx, listOf(r, qn))
        val lens2 = synth()
        out.appendLine("$step$lens2 = stablehlo.reshape ${ops[4]} : (${lType.toMlir()}) -> ${lens2T.toMlir()}")

        fun iconst(v: Int): String {
            val c = synth()
            out.appendLine("$step$c = stablehlo.constant dense<$v> : $idxS")
            return c
        }
        // The blocks [first, last): last holds the longest row's last position.
        val maxLen = synth()
        out.appendLine(
            "$step$maxLen = stablehlo.reduce($lens2 init: ${iconst(0)}) applies stablehlo.maximum " +
                "across dimensions = [0, 1] : (${lens2T.toMlir()}, $idxS) -> $idxS",
        )
        val lastUp = synth(); val lastQ = synth(); val last = synth()
        out.appendLine("$step$lastUp = stablehlo.add $maxLen, ${iconst(kb - 1)} : $idxS")
        out.appendLine("$step$lastQ = stablehlo.divide $lastUp, ${iconst(kb)} : $idxS")
        out.appendLine("$step$last = stablehlo.minimum $lastQ, ${iconst(blocks)} : $idxS")
        val window = p.slidingWindow
        val first = if (window == null) {
            iconst(0)
        } else {
            // The earliest live position of any row: min(L) - W, at least 0.
            val minLen = synth(); val early = synth(); val clamped = synth(); val f = synth()
            out.appendLine(
                "$step$minLen = stablehlo.reduce($lens2 init: ${iconst(ctx)}) applies stablehlo.minimum " +
                    "across dimensions = [0, 1] : (${lens2T.toMlir()}, $idxS) -> $idxS",
            )
            out.appendLine("$step$early = stablehlo.subtract $minLen, ${iconst(window)} : $idxS")
            out.appendLine("$step$clamped = stablehlo.maximum $early, ${iconst(0)} : $idxS")
            out.appendLine("$step$f = stablehlo.divide $clamped, ${iconst(kb)} : $idxS")
            f
        }

        val statT = DxirType(dt, listOf(r, hkv, qn, g))
        val accT = DxirType(dt, listOf(r, hkv, qn, g, d))
        val blkT = DxirType(dt, listOf(r, kb, hkv, d))
        val sT = DxirType(dt, listOf(r, hkv, qn, g, kb))
        val idx5T = DxirType(idx, sT.dims)
        val pred5T = DxirType(Bool, sT.dims)
        val predStatT = DxirType(Bool, statT.dims)
        fun fsplat(lit: String, t: DxirType): String {
            val c = synth(); val bc = synth()
            out.appendLine("$step$c = stablehlo.constant dense<$lit> : $scalarT")
            out.appendLine("$step$bc = stablehlo.broadcast_in_dim $c, dims = [] : ($scalarT) -> ${t.toMlir()}")
            return bc
        }
        val m0 = fsplat(negInfLiteral(dt), statT)
        val l0 = fsplat("0.0", statT)
        val acc0 = fsplat("0.0", accT)

        val carriedT = listOf(
            idxS, idxS, statT.toMlir(), statT.toMlir(), accT.toMlir(),
            windowT.toMlir(), windowT.toMlir(), qGroupedT.toMlir(), lens2T.toMlir(),
        )
        val typesStr = carriedT.joinToString(", ")
        val loop = synth()
        out.appendLine(
            "$step$loop:${carriedT.size} = \"stablehlo.while\"($first, $last, $m0, $l0, $acc0, $kWin, $vWin, $qr, $lens2) ({",
        )
        val inner = "$step    "
        // cond: i < last
        run {
            val a = List(carriedT.size) { synth() }
            out.appendLine("$step  ^bb0(${a.indices.joinToString(", ") { "${a[it]}: ${carriedT[it]}" }}):")
            val c = synth()
            out.appendLine("$inner$c = stablehlo.compare LT, ${a[0]}, ${a[1]}, SIGNED : ($idxS, $idxS) -> tensor<i1>")
            out.appendLine("$inner\"stablehlo.return\"($c) : (tensor<i1>) -> ()")
        }
        out.appendLine("$step}, {")
        run {
            val a = List(carriedT.size) { synth() }
            val (i, lastA, mA, lA, accA) = a
            val kA = a[5]; val vA = a[6]; val qA = a[7]; val lensA = a[8]
            out.appendLine("$step  ^bb0(${a.indices.joinToString(", ") { "${a[it]}: ${carriedT[it]}" }}):")
            fun ic(v: Int): String {
                val c = synth()
                out.appendLine("$inner$c = stablehlo.constant dense<$v> : $idxS")
                return c
            }
            fun fs(lit: String, t: DxirType): String {
                val c = synth(); val bc = synth()
                out.appendLine("$inner$c = stablehlo.constant dense<$lit> : $scalarT")
                out.appendLine("$inner$bc = stablehlo.broadcast_in_dim $c, dims = [] : ($scalarT) -> ${t.toMlir()}")
                return bc
            }
            val off = synth(); val zero = ic(0)
            out.appendLine("$inner$off = stablehlo.multiply $i, ${ic(kb)} : $idxS")
            val kBlk = synth(); val vBlk = synth()
            out.appendLine(
                "$inner$kBlk = stablehlo.dynamic_slice $kA, $zero, $off, $zero, $zero, sizes = [$r, $kb, $hkv, $d] " +
                    ": (${windowT.toMlir()}, $idxS, $idxS, $idxS, $idxS) -> ${blkT.toMlir()}",
            )
            out.appendLine(
                "$inner$vBlk = stablehlo.dynamic_slice $vA, $zero, $off, $zero, $zero, sizes = [$r, $kb, $hkv, $d] " +
                    ": (${windowT.toMlir()}, $idxS, $idxS, $idxS, $idxS) -> ${blkT.toMlir()}",
            )
            val precision = F32_DOT_ALGORITHM
            val sc = synth(); val scaled = synth()
            out.appendLine(
                "$inner$sc = stablehlo.dot_general $qA, $kBlk, batching_dims = [0, 2] x [0, 2], " +
                    "contracting_dims = [4] x [3]$precision : (${qGroupedT.toMlir()}, ${blkT.toMlir()}) -> ${sT.toMlir()}",
            )
            out.appendLine("$inner$scaled = stablehlo.multiply $sc, ${fs(p.scale.toFloat().toString(), sT)} : ${sT.toMlir()}")
            // Positions of this block, and each row's length.
            val iota = synth(); val offBc = synth(); val pos = synth(); val lensBc = synth()
            out.appendLine("$inner$iota = stablehlo.iota dim = 4 : ${idx5T.toMlir()}")
            out.appendLine("$inner$offBc = stablehlo.broadcast_in_dim $off, dims = [] : ($idxS) -> ${idx5T.toMlir()}")
            out.appendLine("$inner$pos = stablehlo.add $iota, $offBc : ${idx5T.toMlir()}")
            out.appendLine("$inner$lensBc = stablehlo.broadcast_in_dim $lensA, dims = [0, 2] : (${lens2T.toMlir()}) -> ${idx5T.toMlir()}")
            val live = emitLiveMask(inner, pos, lensBc, idx5T, pred5T, p)
            val masked = synth()
            out.appendLine("$inner$masked = stablehlo.select $live, $scaled, ${fs(negInfLiteral(dt), sT)} : ${pred5T.toMlir()}, ${sT.toMlir()}")
            val fin = synth(); val mSafe = synth(); val mNew = synth(); val e = synth()
            val lNew = synth(); val corr = synth()
            val maxInit = synth(); val bm = synth()
            out.appendLine("$inner$maxInit = stablehlo.constant dense<${negInfLiteral(dt)}> : $scalarT")
            out.appendLine(
                "$inner$bm = stablehlo.reduce($masked init: $maxInit) applies stablehlo.maximum across dimensions = [4] " +
                    ": (${sT.toMlir()}, $scalarT) -> ${statT.toMlir()}",
            )
            out.appendLine("$inner$mNew = stablehlo.maximum $mA, $bm : ${statT.toMlir()}")
            // Exponentials against the running max, or against 0 while a row has none.
            out.appendLine("$inner$fin = stablehlo.is_finite $mNew : (${statT.toMlir()}) -> ${predStatT.toMlir()}")
            out.appendLine("$inner$mSafe = stablehlo.select $fin, $mNew, ${fs("0.0", statT)} : ${predStatT.toMlir()}, ${statT.toMlir()}")
            val mBc = synth(); val shifted = synth()
            out.appendLine("$inner$mBc = stablehlo.broadcast_in_dim $mSafe, dims = [0, 1, 2, 3] : (${statT.toMlir()}) -> ${sT.toMlir()}")
            out.appendLine("$inner$shifted = stablehlo.subtract $masked, $mBc : ${sT.toMlir()}")
            out.appendLine("$inner$e = stablehlo.exponential $shifted : ${sT.toMlir()}")
            val dm = synth()
            out.appendLine("$inner$dm = stablehlo.subtract $mA, $mSafe : ${statT.toMlir()}")
            out.appendLine("$inner$corr = stablehlo.exponential $dm : ${statT.toMlir()}")
            val sumInit = synth(); val bsum = synth(); val lScaled = synth()
            out.appendLine("$inner$sumInit = stablehlo.constant dense<0.0> : $scalarT")
            out.appendLine(
                "$inner$bsum = stablehlo.reduce($e init: $sumInit) applies stablehlo.add across dimensions = [4] " +
                    ": (${sT.toMlir()}, $scalarT) -> ${statT.toMlir()}",
            )
            out.appendLine("$inner$lScaled = stablehlo.multiply $lA, $corr : ${statT.toMlir()}")
            out.appendLine("$inner$lNew = stablehlo.add $lScaled, $bsum : ${statT.toMlir()}")
            val pv = synth(); val corrBc = synth(); val accScaled = synth(); val accNew = synth()
            out.appendLine(
                "$inner$pv = stablehlo.dot_general $e, $vBlk, batching_dims = [0, 1] x [0, 2], " +
                    "contracting_dims = [4] x [1]$precision : (${sT.toMlir()}, ${blkT.toMlir()}) -> ${accT.toMlir()}",
            )
            out.appendLine("$inner$corrBc = stablehlo.broadcast_in_dim $corr, dims = [0, 1, 2, 3] : (${statT.toMlir()}) -> ${accT.toMlir()}")
            out.appendLine("$inner$accScaled = stablehlo.multiply $accA, $corrBc : ${accT.toMlir()}")
            out.appendLine("$inner$accNew = stablehlo.add $accScaled, $pv : ${accT.toMlir()}")
            val iNew = synth()
            out.appendLine("$inner$iNew = stablehlo.add $i, ${ic(1)} : $idxS")
            out.appendLine(
                "$inner\"stablehlo.return\"($iNew, $lastA, $mNew, $lNew, $accNew, $kA, $vA, $qA, $lensA) : ($typesStr) -> ()",
            )
        }
        out.appendLine("$step}) : ($typesStr) -> ($typesStr)")

        // out = acc / l, and 0 for a row with no live position (l = 0).
        val lSum = "$loop#3"; val acc = "$loop#4"
        val pos = synth(); val den = synth(); val denBc = synth(); val ctxOut = synth()
        out.appendLine("$step$pos = stablehlo.compare GT, $lSum, ${fsplat("0.0", statT)}, FLOAT : (${statT.toMlir()}, ${statT.toMlir()}) -> ${predStatT.toMlir()}")
        out.appendLine("$step$den = stablehlo.select $pos, $lSum, ${fsplat("1.0", statT)} : ${predStatT.toMlir()}, ${statT.toMlir()}")
        out.appendLine("$step$denBc = stablehlo.broadcast_in_dim $den, dims = [0, 1, 2, 3] : (${statT.toMlir()}) -> ${accT.toMlir()}")
        out.appendLine("$step$ctxOut = stablehlo.divide $acc, $denBc : ${accT.toMlir()}")
        val rowsT = DxirType(dt, listOf(r, qn, hkv, g, d))
        val rows = synth()
        out.appendLine("$step$rows = stablehlo.transpose $ctxOut, dims = [0, 2, 1, 3, 4] : (${accT.toMlir()}) -> ${rowsT.toMlir()}")
        out.appendLine("$step$name = stablehlo.reshape $rows : (${rowsT.toMlir()}) -> ${node.type.toMlir()}")
        // The running max is -inf and the sum 0 for a row with no live position: -inf.
        if (p.returnLse) ssa[node.id] = listOf(name, emitLse(step, "$loop#2", lSum, statT, qn, node))
    }

    /**
     * KV_CACHE_WRITE lowers to ONE `stablehlo.scatter`,
     * bracketed by two free reshapes:
     * ```
     *   flat = reshape(cache)  [numBlocks*blockSize, numKvHeads, headDim]
     *   upd  = scatter(flat, slotMapping, newKv)   body: return the update
     *   out  = reshape(upd)    back to the pool's [B, P, Hkv, D]
     * ```
     * The flat-slot convention is what makes this a single op: `slotMapping[i]`
     * is ALREADY `blockIdx*blockSize + offset`, which is exactly the index into
     * the pool's row-major first axis once the two leading dims are collapsed.
     * No arithmetic on the block table appears anywhere in the lowering — the
     * convention was chosen for that (see [io.tlaloc.ir.KvCacheWriteAttrs]).
     *
     * Dimension numbers: `index_vector_dim = 1` == the indices' rank, the
     * implicit-trailing-index spelling for "each entry is a scalar slot id";
     * `inserted_window_dims = [0]` + `scatter_dims_to_operand_dims = [0]`
     * because the slot indexes the collapsed slot axis; `update_window_dims =
     * [1, 2]` because a token's update is a whole [numKvHeads, headDim] window.
     *
     * PADDING rides StableHLO's out-of-bounds rule: a scatter whose target
     * index is out of bounds has its update IGNORED, so a `-1` slot writes
     * nothing — which is precisely the interpreter's explicit `slot < 0 →
     * skip`. Two different mechanisms reaching the same result is worth a
     * pinned oracle rather than a comment, and `PjrtKvCacheWriteSmokeTest`
     * carries a padding lane for exactly that reason. REJECTED alternative:
     * masking the padding lanes explicitly (build a `slot >= 0` predicate,
     * `select` the token's old pool row back over its update). It is three more
     * ops, it needs a gather of the CURRENT pool rows to have something to
     * select back, and it would be defending against a rule the spec states.
     *
     * `unique_indices = false` is deliberate and NOT a statement about the live
     * slots (those are required distinct). It is about the padding lanes: a
     * bucketed batch may carry many `-1`s, and while their updates are dropped,
     * promising the compiler that every index is unique when several are
     * literally equal is a lie with an optimizer on the other side of it. The
     * promise is worth less than the risk at decode sizes.
     */
    /**
     * DEQUANTIZE_KV — `pool = codes * scales[kvHead]`, in
     * three ops and no cleverness at all:
     *
     * ```
     *   %f  = stablehlo.convert %codes                        // i32 -> f32
     *   %sb = stablehlo.broadcast_in_dim %scales, dims = [2]  // [H] -> pool
     *   %r  = stablehlo.multiply %f, %sb
     * ```
     *
     * `dims = [2]` IS the whole per-head convention: axis 2 of
     * `[numBlocks, blockSize, numKvHeads, headDim]` is the kv-head axis, so a
     * `[numKvHeads]` scale vector broadcasts along it and a `[1]` per-tensor
     * scale broadcasts along everything. Both spellings go through the same
     * `broadcast_in_dim`, which is why the per-tensor case needs no arm of its
     * own — StableHLO's size-1-expands rule does it.
     *
     * The CONVERT exists because there is no I8 DType yet: the
     * codes ride an i32 tensor, so what XLA sees is an i32→f32 widen of a
     * tensor whose values happen to fit in a byte. The day a narrow dtype
     * lands, exactly one thing changes here — the operand's element type — and
     * neither the broadcast nor the multiply notices.
     *
     * REJECTED: emitting the multiply against a scalar constant in the
     * per-tensor case (folding the scale into the graph). The scale is
     * RUNTIME data — a loader computes it from the weights it just read, and a
     * re-quantization mid-deployment changes it — so baking it in would pin a
     * checkpoint's numbers into a compiled executable the artifact promises is
     * reusable across checkpoints of one shape.
     */
    private fun emitDequantizeKv(step: String, name: String, ops: List<String>, node: DxirOp) {
        DequantizeKvAttrs.parse(node, "StablehloEmitter")
        val codesType = node.operands[0].type
        val scalesType = node.operands[1].type
        val outType = node.type
        val outMlir = outType.toMlir()

        val widened = synth()
        out.appendLine("$step$widened = stablehlo.convert ${ops[0]} : (${codesType.toMlir()}) -> $outMlir")

        // The scales may be narrower than the pool (an f32 scale vector against
        // a bf16 pool is the ordinary case once G1's bf16 pools are in play);
        // StableHLO's multiply wants identical element types, so widen first.
        var scales = ops[1]
        var scalesT = scalesType
        if (scalesType.dtype != outType.dtype) {
            val cs = synth()
            val target = DxirType(outType.dtype, scalesType.dims)
            out.appendLine("$step$cs = stablehlo.convert $scales : (${scalesType.toMlir()}) -> ${target.toMlir()}")
            scales = cs
            scalesT = target
        }

        val bcast = synth()
        out.appendLine(
            "$step$bcast = stablehlo.broadcast_in_dim $scales, dims = [2] : " +
                "(${scalesT.toMlir()}) -> $outMlir",
        )
        out.appendLine("$step$name = stablehlo.multiply $widened, $bcast : $outMlir")
    }

    private fun emitKvCacheWrite(step: String, name: String, ops: List<String>, node: DxirOp) {
        val p = KvCacheWriteAttrs.parse(node, "StablehloEmitter")
        val cacheType = node.operands[0].type
        val updatesType = node.operands[1].type
        val slotsType = node.operands[2].type
        val dt = cacheType.dtype
        val flatType = DxirType(dt, listOf(p.numSlots, p.numKvHeads, p.headDim))
        val scalarT = "tensor<${mlirElementType(dt)}>"

        val flat = synth()
        out.appendLine("$step$flat = stablehlo.reshape ${ops[0]} : (${cacheType.toMlir()}) -> ${flatType.toMlir()}")

        // An e4m3fn pool stores the new keys or values clamped to its range
        // (it has no infinity) and rounded to nearest even.
        var updates = ops[1]
        var updatesT = updatesType
        if (updatesType.dtype != dt) {
            val wideS = "tensor<${mlirElementType(updatesType.dtype)}>"
            val lo = synth(); val hi = synth(); val loB = synth(); val hiB = synth(); val clamped = synth(); val codes = synth()
            out.appendLine("$step$lo = stablehlo.constant dense<-${F8E4M3FN_MAX}> : $wideS")
            out.appendLine("$step$hi = stablehlo.constant dense<${F8E4M3FN_MAX}> : $wideS")
            out.appendLine("$step$loB = stablehlo.broadcast_in_dim $lo, dims = [] : ($wideS) -> ${updatesType.toMlir()}")
            out.appendLine("$step$hiB = stablehlo.broadcast_in_dim $hi, dims = [] : ($wideS) -> ${updatesType.toMlir()}")
            out.appendLine("$step$clamped = stablehlo.clamp $loB, ${ops[1]}, $hiB : ${updatesType.toMlir()}")
            updatesT = DxirType(dt, updatesType.dims)
            out.appendLine("$step$codes = stablehlo.convert $clamped : (${updatesType.toMlir()}) -> ${updatesT.toMlir()}")
            updates = codes
        }

        val dimNumbers = "#stablehlo.scatter<" +
            "update_window_dims = [1, 2], " +
            "inserted_window_dims = [0], " +
            "scatter_dims_to_operand_dims = [0], " +
            "index_vector_dim = ${slotsType.rank}>"
        val scattered = synth()
        val cur = synth()
        val upd = synth()
        out.appendLine(
            """$step$scattered = "stablehlo.scatter"($flat, ${ops[2]}, $updates) <{scatter_dimension_numbers = $dimNumbers, unique_indices = false}> ({""",
        )
        out.appendLine("$step ^bb0($cur: $scalarT, $upd: $scalarT):")
        // Replace semantics: the new token's value wins outright. The current
        // pool value is deliberately unused — a cache write overwrites whatever
        // stale token used to own the slot.
        out.appendLine("$step   stablehlo.return $upd : $scalarT")
        out.appendLine(
            "$step }) : (${flatType.toMlir()}, ${slotsType.toMlir()}, ${updatesT.toMlir()}) -> ${flatType.toMlir()}",
        )
        out.appendLine("$step$name = stablehlo.reshape $scattered : (${flatType.toMlir()}) -> ${node.type.toMlir()}")
    }

    // ------------------------------------------------ linear-state ops

    /**
     * The per-row facts of a `[B, T]` token block under the row rules of
     * [io.tlaloc.ir.LinearStateRows]: which tokens are live, how many, the
     * row's slot (-1 for a row with none, so a scatter at it is dropped as
     * KV_CACHE_WRITE's padding is), the slot clamped into the pool for a
     * gather, and whether the row starts at position 0.
     */
    private class StateRows(
        val live: String,
        val nLive: String,
        val rowSlot: String,
        val gatherSlot: String,
        val reset: String,
        val rowT: DxirType,
    )

    private fun emitStateRows(step: String, slots: String, pos: String, idxT: DxirType, numSlots: Int): StateRows {
        val b = idxT.dims[0]
        val idx = idxT.dtype
        val idxS = "tensor<${mlirElementType(idx)}>"
        val rowT = DxirType(idx, listOf(b))
        val predT = DxirType(Bool, idxT.dims)
        val predRowT = DxirType(Bool, listOf(b))
        fun scalar(v: Int): String = synth().also { out.appendLine("$step$it = stablehlo.constant dense<$v> : $idxS") }
        fun splat(v: Int, t: DxirType): String = synth().also {
            out.appendLine("$step$it = stablehlo.broadcast_in_dim ${scalar(v)}, dims = [] : ($idxS) -> ${t.toMlir()}")
        }
        val live = synth()
        out.appendLine("$step$live = stablehlo.compare GE, $slots, ${splat(0, idxT)}, SIGNED : (${idxT.toMlir()}, ${idxT.toMlir()}) -> ${predT.toMlir()}")
        val liveI = synth()
        out.appendLine("$step$liveI = stablehlo.select $live, ${splat(1, idxT)}, ${splat(0, idxT)} : ${predT.toMlir()}, ${idxT.toMlir()}")
        val nLive = synth()
        out.appendLine("$step$nLive = stablehlo.reduce($liveI init: ${scalar(0)}) applies stablehlo.add across dimensions = [1] : (${idxT.toMlir()}, $idxS) -> ${rowT.toMlir()}")
        val rowSlot = synth()
        out.appendLine("$step$rowSlot = stablehlo.reduce($slots init: ${scalar(-1)}) applies stablehlo.maximum across dimensions = [1] : (${idxT.toMlir()}, $idxS) -> ${rowT.toMlir()}")
        val livePos = synth()
        out.appendLine("$step$livePos = stablehlo.select $live, $pos, ${splat(Int.MAX_VALUE, idxT)} : ${predT.toMlir()}, ${idxT.toMlir()}")
        val firstPos = synth()
        out.appendLine("$step$firstPos = stablehlo.reduce($livePos init: ${scalar(Int.MAX_VALUE)}) applies stablehlo.minimum across dimensions = [1] : (${idxT.toMlir()}, $idxS) -> ${rowT.toMlir()}")
        val reset = synth()
        out.appendLine("$step$reset = stablehlo.compare EQ, $firstPos, ${splat(0, rowT)}, SIGNED : (${rowT.toMlir()}, ${rowT.toMlir()}) -> ${predRowT.toMlir()}")
        val lo = synth()
        out.appendLine("$step$lo = stablehlo.maximum $rowSlot, ${splat(0, rowT)} : ${rowT.toMlir()}")
        val gatherSlot = synth()
        out.appendLine("$step$gatherSlot = stablehlo.minimum $lo, ${splat(numSlots - 1, rowT)} : ${rowT.toMlir()}")
        return StateRows(live, nLive, rowSlot, gatherSlot, reset, rowT)
    }

    /**
     * Each row's state, `pool[slot]`, or zeros for a row that starts at
     * position 0, in [dt] (a bf16 pool's rows are widened after the gather).
     */
    private fun emitInitialRowStates(
        step: String,
        pool: String,
        poolT: DxirType,
        rows: StateRows,
        dt: io.tlaloc.core.DType = poolT.dtype,
    ): Pair<String, DxirType> {
        val b = rows.rowT.dims[0]
        val rest = poolT.dims.drop(1)
        val outT = DxirType(poolT.dtype, listOf(b) + rest)
        val gathered = synth()
        emitGatherOp(
            step, gathered, pool, rows.gatherSlot, poolT, rows.rowT, outT,
            offsetDims = (1 until poolT.rank).toList(), collapsedSliceDims = listOf(0), startIndexMap = listOf(0),
            indexVectorDim = 1, sliceSizes = listOf(1) + rest, indicesAreSorted = false,
        )
        val resetB = synth()
        val predT = DxirType(Bool, outT.dims)
        out.appendLine("$step$resetB = stablehlo.broadcast_in_dim ${rows.reset}, dims = [0] : (${DxirType(Bool, listOf(b)).toMlir()}) -> ${predT.toMlir()}")
        val zeros = fsplatAt(step, "0.0", outT)
        val init = synth()
        out.appendLine("$step$init = stablehlo.select $resetB, $zeros, $gathered : ${predT.toMlir()}, ${outT.toMlir()}")
        if (dt == poolT.dtype) return init to outT
        val wideT = DxirType(dt, outT.dims)
        val wide = synth()
        out.appendLine("$step$wide = stablehlo.convert $init : (${outT.toMlir()}) -> ${wideT.toMlir()}")
        return wide to wideT
    }

    /** [x] in the pool's dtype (rounded to nearest even when narrower), for a scatter into it. */
    private fun emitToPoolDtype(step: String, x: String, xT: DxirType, poolT: DxirType): Pair<String, DxirType> {
        if (xT.dtype == poolT.dtype) return x to xT
        val nT = DxirType(poolT.dtype, xT.dims)
        val r = synth()
        out.appendLine("$step$r = stablehlo.convert $x : (${xT.toMlir()}) -> ${nT.toMlir()}")
        return r to nT
    }

    /** `pool` with row `b` of [updates] written at `rowSlot[b]`; a slot of -1 is out of bounds and dropped. */
    private fun emitScatterRows(step: String, name: String, pool: String, poolT: DxirType, wideUpdates: String, wideT: DxirType, rows: StateRows) {
        val (updates, updT) = emitToPoolDtype(step, wideUpdates, wideT, poolT)
        val scalarT = "tensor<${mlirElementType(poolT.dtype)}>"
        val dimNumbers = "#stablehlo.scatter<update_window_dims = [${(1 until poolT.rank).joinToString(", ")}], " +
            "inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>"
        val cur = synth()
        val upd = synth()
        out.appendLine(
            """$step$name = "stablehlo.scatter"($pool, ${rows.rowSlot}, $updates) <{scatter_dimension_numbers = $dimNumbers, unique_indices = false}> ({""",
        )
        out.appendLine("$step ^bb0($cur: $scalarT, $upd: $scalarT):")
        out.appendLine("$step   stablehlo.return $upd : $scalarT")
        out.appendLine("$step }) : (${poolT.toMlir()}, ${rows.rowT.toMlir()}, ${updT.toMlir()}) -> ${poolT.toMlir()}")
    }

    /**
     * `pool` with row `n` of [updates] (`[N, ...]`) written at `slots[n]`
     * (`[B, T]`, flattened to N); a slot of -1 is out of bounds and dropped.
     */
    private fun emitScatterAtSlots(
        step: String,
        name: String,
        pool: String,
        poolT: DxirType,
        wideUpdates: String,
        wideT: DxirType,
        slots: String,
        slotsT: DxirType,
    ) {
        val (updates, updT) = emitToPoolDtype(step, wideUpdates, wideT, poolT)
        val n = updT.dims[0]
        val flatT = DxirType(slotsT.dtype, listOf(n))
        val flat = synth()
        out.appendLine("$step$flat = stablehlo.reshape $slots : (${slotsT.toMlir()}) -> ${flatT.toMlir()}")
        val scalarT = "tensor<${mlirElementType(poolT.dtype)}>"
        val dimNumbers = "#stablehlo.scatter<update_window_dims = [${(1 until poolT.rank).joinToString(", ")}], " +
            "inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>"
        val cur = synth()
        val upd = synth()
        out.appendLine(
            """$step$name = "stablehlo.scatter"($pool, $flat, $updates) <{scatter_dimension_numbers = $dimNumbers, unique_indices = false}> ({""",
        )
        out.appendLine("$step ^bb0($cur: $scalarT, $upd: $scalarT):")
        out.appendLine("$step   stablehlo.return $upd : $scalarT")
        out.appendLine("$step }) : (${poolT.toMlir()}, ${flatT.toMlir()}, ${updT.toMlir()}) -> ${poolT.toMlir()}")
    }

    /** Pieces `[B, ...]` stacked along a new axis 1: `[B, n, ...]`. */
    private fun emitStackRows(step: String, pieces: List<String>, pieceT: DxirType): Pair<String, DxirType> {
        val oneT = DxirType(pieceT.dtype, listOf(pieceT.dims[0], 1) + pieceT.dims.drop(1))
        val rs = pieces.map { pc -> synth().also { out.appendLine("$step$it = stablehlo.reshape $pc : (${pieceT.toMlir()}) -> ${oneT.toMlir()}") } }
        val allT = DxirType(pieceT.dtype, listOf(pieceT.dims[0], pieces.size) + pieceT.dims.drop(1))
        if (rs.size == 1) {
            return rs[0] to allT
        }
        val cat = synth()
        out.appendLine("$step$cat = stablehlo.concatenate ${rs.joinToString(", ")}, dim = 1 : (${rs.joinToString(", ") { oneT.toMlir() }}) -> ${allT.toMlir()}")
        return cat to allT
    }

    /** [x] `[B, T, ...]` as `[B * T, ...]`. */
    private fun emitFlattenRows(step: String, x: String, xT: DxirType): Pair<String, DxirType> {
        val flatT = DxirType(xT.dtype, listOf(xT.dims[0] * xT.dims[1]) + xT.dims.drop(2))
        val r = synth()
        out.appendLine("$step$r = stablehlo.reshape $x : (${xT.toMlir()}) -> ${flatT.toMlir()}")
        return r to flatT
    }

    private fun fsplatAt(step: String, lit: String, t: DxirType): String {
        val scalarT = "tensor<${mlirElementType(t.dtype)}>"
        val c = synth()
        val bc = synth()
        out.appendLine("$step$c = stablehlo.constant dense<$lit> : $scalarT")
        out.appendLine("$step$bc = stablehlo.broadcast_in_dim $c, dims = [] : ($scalarT) -> ${t.toMlir()}")
        return bc
    }

    /**
     * Rows `[B, T, ...]` read at a per-row offset along the token axis:
     * `out[b, i] = src[b, i + offset[b]]`, from [src] (`[B, L, ...]`, `L >= T + offset`).
     */
    private fun emitRowWindow(step: String, src: String, srcT: DxirType, offset: String, rows: StateRows, width: Int): Pair<String, DxirType> {
        val b = srcT.dims[0]
        val idx = rows.rowT.dtype
        val col = DxirType(idx, listOf(b, 1))
        val iota = synth()
        out.appendLine("$step$iota = stablehlo.iota dim = 0 : ${col.toMlir()}")
        val off = synth()
        out.appendLine("$step$off = stablehlo.reshape $offset : (${rows.rowT.toMlir()}) -> ${col.toMlir()}")
        val starts = synth()
        val startsT = DxirType(idx, listOf(b, 2))
        out.appendLine("$step$starts = stablehlo.concatenate $iota, $off, dim = 1 : (${col.toMlir()}, ${col.toMlir()}) -> ${startsT.toMlir()}")
        val rest = srcT.dims.drop(2)
        val outT = DxirType(srcT.dtype, listOf(b, width) + rest)
        val win = synth()
        emitGatherOp(
            step, win, src, starts, srcT, startsT, outT,
            offsetDims = (1 until srcT.rank).toList(), collapsedSliceDims = listOf(0), startIndexMap = listOf(0, 1),
            indexVectorDim = 1, sliceSizes = listOf(1, width) + rest, indicesAreSorted = false,
        )
        return win to outT
    }

    /**
     * CAUSAL_CONV1D, without a loop. Each row's live tokens are moved to the
     * front (a gather at `T - n`), preceded by the row's K-1 history values:
     * `Z = [h | x_live]`, `[B, K-1+T, C]`. Then `y' = sum_j w[j] * Z[:, j:j+T]`,
     * moved back behind the padding (a gather at `n` from y' padded with T
     * zeros in front), and the new history is `Z[:, n : n+K-1]`.
     */
    private fun emitCausalConv1d(step: String, name: String, ops: List<String>, node: DxirOp) {
        val p = CausalConv1dAttrs.parse(node, "StablehloEmitter")
        if (node.attrs[GatedDeltaRuleAttrs.FUSED_KERNEL] == true && fusedCausalConv1d(step, ops, node, p)) return
        val b = p.batch; val t = p.tokens; val c = p.channels; val k = p.kernel
        val origXT = node.operands[0].type
        val wT = node.operands[1].type
        val poolT = node.operands[2].type
        val idxT = node.operands[3].type
        val dt = poolT.dtype
        val xT = DxirType(dt, origXT.dims)
        val xOp = if (origXT.dtype == dt) {
            ops[0]
        } else {
            synth().also { out.appendLine("$step$it = stablehlo.convert ${ops[0]} : (${origXT.toMlir()}) -> ${xT.toMlir()}") }
        }
        val idxS = "tensor<${mlirElementType(idxT.dtype)}>"
        val rows0 = emitStateRows(step, ops[3], ops[4], idxT, p.numSlots)
        // A committed call ([CausalConv1dAttrs.COMMIT]): the rows read and write at the base
        // (FINAL) or read at the base and write at the target (RECORDS), and the history
        // starts after the base's first count records.
        val committed = p.commit?.let { emitCommitRows(step, ops[5], node.operands[5].type, rows0, p.numSlots) }
        val rows = committed?.let { if (p.commit == GatedDeltaRuleAttrs.Commit.FINAL) it.atBase else it.atTarget } ?: rows0
        val (hist, histT) = if (committed == null) {
            emitInitialRowStates(step, ops[2], poolT, rows0)
        } else {
            emitCommittedHistory(step, ops[2], poolT, ops[6], node.operands[6].type, committed, p.recordTokens)
        }

        // Live tokens to the front: x padded with T zeros behind, read at T - n.
        val zero = synth()
        out.appendLine("$step$zero = stablehlo.constant dense<0.0> : tensor<${mlirElementType(dt)}>")
        val padT = DxirType(dt, listOf(b, 2 * t, c))
        val xPad = synth()
        out.appendLine("$step$xPad = stablehlo.pad $xOp, $zero, low = [0, 0, 0], high = [0, $t, 0], interior = [0, 0, 0] : (${xT.toMlir()}, tensor<${mlirElementType(dt)}>) -> ${padT.toMlir()}")
        val tc = synth()
        out.appendLine("$step$tc = stablehlo.constant dense<$t> : $idxS")
        val tcB = synth()
        out.appendLine("$step$tcB = stablehlo.broadcast_in_dim $tc, dims = [] : ($idxS) -> ${rows.rowT.toMlir()}")
        val front = synth()
        out.appendLine("$step$front = stablehlo.subtract $tcB, ${rows.nLive} : ${rows.rowT.toMlir()}")
        val (xLive, _) = emitRowWindow(step, xPad, padT, front, rows, t)
        val zT = DxirType(dt, listOf(b, k - 1 + t, c))
        val z = synth()
        out.appendLine("$step$z = stablehlo.concatenate $hist, $xLive, dim = 1 : (${histT.toMlir()}, ${xT.toMlir()}) -> ${zT.toMlir()}")

        // y' = sum_j w[j] * Z[:, j : j+T], in the interpreter's order of j.
        var acc: String? = null
        val rowW = DxirType(dt, listOf(1, c))
        val vecW = DxirType(dt, listOf(c))
        for (j in 0 until k) {
            val zj = synth()
            out.appendLine("$step$zj = stablehlo.slice $z [0:$b, $j:${j + t}, 0:$c] : (${zT.toMlir()}) -> ${xT.toMlir()}")
            val wj = synth()
            out.appendLine("$step$wj = stablehlo.slice ${ops[1]} [$j:${j + 1}, 0:$c] : (${wT.toMlir()}) -> ${rowW.toMlir()}")
            val wv = synth()
            out.appendLine("$step$wv = stablehlo.reshape $wj : (${rowW.toMlir()}) -> ${vecW.toMlir()}")
            val wb = synth()
            out.appendLine("$step$wb = stablehlo.broadcast_in_dim $wv, dims = [2] : (${vecW.toMlir()}) -> ${xT.toMlir()}")
            val prod = synth()
            out.appendLine("$step$prod = stablehlo.multiply $wb, $zj : ${xT.toMlir()}")
            acc = if (acc == null) prod else synth().also { out.appendLine("$step$it = stablehlo.add $acc, $prod : ${xT.toMlir()}") }
        }

        // Back behind the padding: y'' = [zeros(T) | y'], read at n.
        val yAct = if (!p.silu) {
            acc!!
        } else {
            val sig = synth()
            val prod = synth()
            out.appendLine("$step$sig = stablehlo.logistic ${acc!!} : ${xT.toMlir()}")
            out.appendLine("$step$prod = stablehlo.multiply ${acc!!}, $sig : ${xT.toMlir()}")
            prod
        }
        val yPad = synth()
        out.appendLine("$step$yPad = stablehlo.pad $yAct, $zero, low = [0, $t, 0], high = [0, 0, 0], interior = [0, 0, 0] : (${xT.toMlir()}, tensor<${mlirElementType(dt)}>) -> ${padT.toMlir()}")
        val (yWide, _) = emitRowWindow(step, yPad, padT, rows.nLive, rows, t)
        val y = if (origXT.dtype == dt) {
            yWide
        } else {
            synth().also { out.appendLine("$step$it = stablehlo.convert $yWide : (${xT.toMlir()}) -> ${origXT.toMlir()}") }
        }

        val pool = synth()
        if (p.commit == GatedDeltaRuleAttrs.Commit.RECORDS) {
            // The starting history and the live inputs (moved to the front) at the target.
            emitScatterRows(step, pool, ops[2], poolT, hist, histT, rows)
            val recPool = synth()
            emitScatterRows(step, recPool, ops[6], node.operands[6].type, xLive, xT, rows)
            ssa[node.id] = listOf(y, pool, recPool)
            return
        }
        if (p.perTokenWrites) {
            // The state after token i, the (i + 1 - (T - n))-th live token: Z[:, i+1-T+n : i+n+K-T].
            val hists = (0 until t).map { i ->
                val c0 = synth(); val cB = synth(); val off = synth(); val lo = synth(); val hiC = synth()
                out.appendLine("$step$c0 = stablehlo.constant dense<${i + 1 - t}> : $idxS")
                out.appendLine("$step$cB = stablehlo.broadcast_in_dim $c0, dims = [] : ($idxS) -> ${rows.rowT.toMlir()}")
                out.appendLine("$step$off = stablehlo.add ${rows.nLive}, $cB : ${rows.rowT.toMlir()}")
                val zc = synth(); val zB = synth(); val tc2 = synth(); val tB = synth()
                out.appendLine("$step$zc = stablehlo.constant dense<0> : $idxS")
                out.appendLine("$step$zB = stablehlo.broadcast_in_dim $zc, dims = [] : ($idxS) -> ${rows.rowT.toMlir()}")
                out.appendLine("$step$tc2 = stablehlo.constant dense<$t> : $idxS")
                out.appendLine("$step$tB = stablehlo.broadcast_in_dim $tc2, dims = [] : ($idxS) -> ${rows.rowT.toMlir()}")
                out.appendLine("$step$lo = stablehlo.maximum $off, $zB : ${rows.rowT.toMlir()}")
                out.appendLine("$step$hiC = stablehlo.minimum $lo, $tB : ${rows.rowT.toMlir()}")
                emitRowWindow(step, z, zT, hiC, rows, k - 1).first
            }
            val (stacked, stackedT) = emitStackRows(step, hists, DxirType(dt, listOf(b, k - 1, c)))
            val (flat, flatT) = emitFlattenRows(step, stacked, stackedT)
            emitScatterAtSlots(step, pool, ops[2], poolT, flat, flatT, ops[5], node.operands[5].type)
        } else {
            // The new history: Z[:, n : n+K-1].
            val (newHist, newHistT) = emitRowWindow(step, z, zT, rows.nLive, rows, k - 1)
            emitScatterRows(step, pool, ops[2], poolT, newHist, newHistT, rows)
        }
        ssa[node.id] = if (p.commit == null) listOf(y, pool) else listOf(y, pool, ops[6])
    }

    /** A committed call's rows ([GatedDeltaRuleAttrs.Commit]): writing at the base, at the target, and each row's count. */
    private class CommitRows(val atBase: StateRows, val atTarget: StateRows, val count: String)

    /**
     * The commit rows `[B, 3]` (base, target, count) as [StateRows] over [rows]' liveness:
     * a dead row's slots are -1 (a scatter drops them), the gather slots clamped into the pool.
     */
    private fun emitCommitRows(step: String, commit: String, cT: DxirType, rows: StateRows, numSlots: Int): CommitRows {
        val b = cT.dims[0]
        val idx = cT.dtype
        val idxS = "tensor<${mlirElementType(idx)}>"
        val rowT = DxirType(idx, listOf(b))
        val predRowT = DxirType(Bool, listOf(b))
        fun v(expr: String): String = synth().also { out.appendLine("$step$it = $expr") }
        fun splat(x: Int): String {
            val c = v("stablehlo.constant dense<$x> : $idxS")
            return v("stablehlo.broadcast_in_dim $c, dims = [] : ($idxS) -> ${rowT.toMlir()}")
        }
        fun column(j: Int): String {
            val colT = DxirType(idx, listOf(b, 1))
            val sl = v("stablehlo.slice $commit [0:$b, $j:${j + 1}] : (${cT.toMlir()}) -> ${colT.toMlir()}")
            return v("stablehlo.reshape $sl : (${colT.toMlir()}) -> ${rowT.toMlir()}")
        }
        val base = column(0); val target = column(1); val count = column(2)
        val alive = v("stablehlo.compare GE, ${rows.rowSlot}, ${splat(0)}, SIGNED : (${rowT.toMlir()}, ${rowT.toMlir()}) -> ${predRowT.toMlir()}")
        fun live(x: String): String = v("stablehlo.select $alive, $x, ${splat(-1)} : ${predRowT.toMlir()}, ${rowT.toMlir()}")
        fun clamp(x: String): String = v("stablehlo.minimum ${v("stablehlo.maximum $x, ${splat(0)} : ${rowT.toMlir()}")}, ${splat(numSlots - 1)} : ${rowT.toMlir()}")
        return CommitRows(
            StateRows(rows.live, rows.nLive, live(base), clamp(base), rows.reset, rows.rowT),
            StateRows(rows.live, rows.nLive, live(target), clamp(target), rows.reset, rows.rowT),
            count,
        )
    }

    /**
     * A committed conv's starting history `[B, K-1, C]`: the base's history followed by its
     * R records, read at `count` for K-1 rows (the last K-1 of the history and the first
     * `count` records); zeros for a row that starts at position 0.
     */
    private fun emitCommittedHistory(
        step: String,
        pool: String,
        poolT: DxirType,
        records: String,
        recT: DxirType,
        rows: CommitRows,
        r: Int,
    ): Pair<String, DxirType> {
        val base = rows.atBase
        val b = base.rowT.dims[0]
        val km1 = poolT.dims[1]
        val c = poolT.dims[2]
        val histT = DxirType(poolT.dtype, listOf(b, km1, c))
        val recRowsT = DxirType(recT.dtype, listOf(b, r, c))
        val hist = synth()
        emitGatherOp(
            step, hist, pool, base.gatherSlot, poolT, base.rowT, histT,
            offsetDims = listOf(1, 2), collapsedSliceDims = listOf(0), startIndexMap = listOf(0),
            indexVectorDim = 1, sliceSizes = listOf(1, km1, c), indicesAreSorted = false,
        )
        val recs = synth()
        emitGatherOp(
            step, recs, records, base.gatherSlot, recT, base.rowT, recRowsT,
            offsetDims = listOf(1, 2), collapsedSliceDims = listOf(0), startIndexMap = listOf(0),
            indexVectorDim = 1, sliceSizes = listOf(1, r, c), indicesAreSorted = false,
        )
        val seqT = DxirType(poolT.dtype, listOf(b, km1 + r, c))
        val seq = synth()
        out.appendLine("$step$seq = stablehlo.concatenate $hist, $recs, dim = 1 : (${histT.toMlir()}, ${recRowsT.toMlir()}) -> ${seqT.toMlir()}")
        val (start, _) = emitRowWindow(step, seq, seqT, rows.count, base, km1)
        val resetB = synth()
        out.appendLine("$step$resetB = stablehlo.broadcast_in_dim ${base.reset}, dims = [0] : (${DxirType(Bool, listOf(b)).toMlir()}) -> ${DxirType(Bool, histT.dims).toMlir()}")
        val init = synth()
        out.appendLine("$step$init = stablehlo.select $resetB, ${fsplatAt(step, "0.0", histT)}, $start : ${DxirType(Bool, histT.dims).toMlir()}, ${histT.toMlir()}")
        return init to histT
    }

    /**
     * GATED_DELTA_RULE as a `stablehlo.while` over the T tokens, carrying each
     * row's state `[B, Hv, Dk, Dv]` (gathered from the pool before the loop,
     * zero for a row that starts at position 0) and the output block. A dead
     * token leaves its row's state as it was and writes a zero output row.
     * After the loop the row states are scattered back at the rows' slots.
     */
    private fun emitGatedDeltaRule(step: String, name: String, ops: List<String>, node: DxirOp, start: Pair<String, DxirType>? = null) {
        val p = GatedDeltaRuleAttrs.parse(node, "StablehloEmitter")
        if (node.attrs[GatedDeltaRuleAttrs.FUSED_KERNEL] == true && fusedGatedDelta(step, ops, node, p)) return
        if (p.commit != null) return emitGatedDeltaRuleCommitted(step, name, ops, node, p)
        if (p.perTokenWrites) {
            emitGatedDeltaRuleUnrolled(step, ops, node, p)
            return
        }
        if (p.tokens > 1) return emitGatedDeltaRuleChunked(step, ops, node, p, start)
        val b = p.batch; val t = p.tokens; val hk = p.keyHeads; val hv = p.valueHeads
        val dk = p.keyDim; val dv = p.valueDim; val g = p.group
        val qT = node.operands[0].type
        val vT = node.operands[2].type
        val gT = node.operands[3].type
        val poolT = node.operands[5].type
        val idxT = node.operands[6].type
        val dt = qT.dtype
        val idx = idxT.dtype
        val idxS = "tensor<${mlirElementType(idx)}>"
        val rows = emitStateRows(step, ops[6], ops[7], idxT, p.numSlots)
        val (s0, sT) = start ?: emitInitialRowStates(step, ops[5], poolT, rows, dt)

        // Query and key heads repeated to the value heads: head j reads j / g.
        val qvT = DxirType(dt, listOf(b, t, hv, dk))
        fun expand(x: String): String {
            if (g == 1) return x
            val gT5 = DxirType(dt, listOf(b, t, hk, g, dk))
            val bc = synth()
            out.appendLine("$step$bc = stablehlo.broadcast_in_dim $x, dims = [0, 1, 2, 4] : (${qT.toMlir()}) -> ${gT5.toMlir()}")
            val r = synth()
            out.appendLine("$step$r = stablehlo.reshape $bc : (${gT5.toMlir()}) -> ${qvT.toMlir()}")
            return r
        }
        val qv = expand(ops[0])
        val kv = expand(ops[1])
        val o0 = fsplatAt(step, "0.0", vT)
        val liveT = DxirType(Bool, idxT.dims)

        val lo = synth(); val hi = synth()
        out.appendLine("$step$lo = stablehlo.constant dense<0> : $idxS")
        out.appendLine("$step$hi = stablehlo.constant dense<$t> : $idxS")
        val carried = listOf(
            idxS, idxS, sT.toMlir(), vT.toMlir(), qvT.toMlir(), qvT.toMlir(), vT.toMlir(), gT.toMlir(), gT.toMlir(), liveT.toMlir(),
        )
        val typesStr = carried.joinToString(", ")
        val loop = synth()
        out.appendLine("$step$loop:${carried.size} = \"stablehlo.while\"($lo, $hi, $s0, $o0, $qv, $kv, ${ops[2]}, ${ops[3]}, ${ops[4]}, ${rows.live}) ({")
        val inner = "$step    "
        run {
            val a = List(carried.size) { synth() }
            out.appendLine("$step  ^bb0(${a.indices.joinToString(", ") { "${a[it]}: ${carried[it]}" }}):")
            val cnd = synth()
            out.appendLine("$inner$cnd = stablehlo.compare LT, ${a[0]}, ${a[1]}, SIGNED : ($idxS, $idxS) -> tensor<i1>")
            out.appendLine("$inner\"stablehlo.return\"($cnd) : (tensor<i1>) -> ()")
        }
        out.appendLine("$step}, {")
        run {
            val a = List(carried.size) { synth() }
            val (i, n, st, o) = a
            val qA = a[4]; val kA = a[5]; val vA = a[6]; val gA = a[7]; val betaA = a[8]; val liveA = a[9]
            out.appendLine("$step  ^bb0(${a.indices.joinToString(", ") { "${a[it]}: ${carried[it]}" }}):")
            val z = synth()
            out.appendLine("$inner$z = stablehlo.constant dense<0> : $idxS")
            fun tokenSlice(src: String, srcT: DxirType): Pair<String, DxirType> {
                val oneT = DxirType(srcT.dtype, listOf(b, 1) + srcT.dims.drop(2))
                val sl = synth()
                val starts = (listOf(z, i) + List(srcT.rank - 2) { z }).joinToString(", ")
                out.appendLine(
                    "$inner$sl = stablehlo.dynamic_slice $src, $starts, sizes = [${oneT.dims.joinToString(", ")}] : " +
                        "(${srcT.toMlir()}, ${List(srcT.rank) { idxS }.joinToString(", ")}) -> ${oneT.toMlir()}",
                )
                val flatT = DxirType(srcT.dtype, listOf(b) + srcT.dims.drop(2))
                val r = synth()
                out.appendLine("$inner$r = stablehlo.reshape $sl : (${oneT.toMlir()}) -> ${flatT.toMlir()}")
                return r to flatT
            }
            val (qt, qtT) = tokenSlice(qA, qvT)
            val (kt, _) = tokenSlice(kA, qvT)
            val (vt, vtT) = tokenSlice(vA, vT)
            val (gt, headT) = tokenSlice(gA, gT)
            val (bt, _) = tokenSlice(betaA, gT)
            val (lt, ltT) = tokenSlice(liveA, liveT)
            // S = S * exp(g)
            val dec = synth()
            out.appendLine("$inner$dec = stablehlo.exponential $gt : ${headT.toMlir()}")
            val decB = synth()
            out.appendLine("$inner$decB = stablehlo.broadcast_in_dim $dec, dims = [0, 1] : (${headT.toMlir()}) -> ${sT.toMlir()}")
            val sd = synth()
            out.appendLine("$inner$sd = stablehlo.multiply $st, $decB : ${sT.toMlir()}")
            // delta = beta * (v - kᵀS)
            val kS = synth()
            out.appendLine(
                "$inner$kS = stablehlo.dot_general $kt, $sd, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2]$F32_DOT_ALGORITHM " +
                    ": (${qtT.toMlir()}, ${sT.toMlir()}) -> ${vtT.toMlir()}",
            )
            val diff = synth()
            out.appendLine("$inner$diff = stablehlo.subtract $vt, $kS : ${vtT.toMlir()}")
            val betaB = synth()
            out.appendLine("$inner$betaB = stablehlo.broadcast_in_dim $bt, dims = [0, 1] : (${headT.toMlir()}) -> ${vtT.toMlir()}")
            val delta = synth()
            out.appendLine("$inner$delta = stablehlo.multiply $diff, $betaB : ${vtT.toMlir()}")
            // S = S + k ⊗ delta
            val kB = synth(); val dB = synth(); val outer = synth(); val sn = synth()
            out.appendLine("$inner$kB = stablehlo.broadcast_in_dim $kt, dims = [0, 1, 2] : (${qtT.toMlir()}) -> ${sT.toMlir()}")
            out.appendLine("$inner$dB = stablehlo.broadcast_in_dim $delta, dims = [0, 1, 3] : (${vtT.toMlir()}) -> ${sT.toMlir()}")
            out.appendLine("$inner$outer = stablehlo.multiply $kB, $dB : ${sT.toMlir()}")
            out.appendLine("$inner$sn = stablehlo.add $sd, $outer : ${sT.toMlir()}")
            // out = qᵀS
            val ot = synth()
            out.appendLine(
                "$inner$ot = stablehlo.dot_general $qt, $sn, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2]$F32_DOT_ALGORITHM " +
                    ": (${qtT.toMlir()}, ${sT.toMlir()}) -> ${vtT.toMlir()}",
            )
            // A dead token keeps the state and outputs zero.
            val predS = DxirType(Bool, sT.dims)
            val predO = DxirType(Bool, vtT.dims)
            val lS = synth(); val lO = synth(); val sNext = synth(); val oLive = synth()
            out.appendLine("$inner$lS = stablehlo.broadcast_in_dim $lt, dims = [0] : (${ltT.toMlir()}) -> ${predS.toMlir()}")
            out.appendLine("$inner$sNext = stablehlo.select $lS, $sn, $st : ${predS.toMlir()}, ${sT.toMlir()}")
            out.appendLine("$inner$lO = stablehlo.broadcast_in_dim $lt, dims = [0] : (${ltT.toMlir()}) -> ${predO.toMlir()}")
            val zerosO = run {
                val c0 = synth(); val bc = synth()
                out.appendLine("$inner$c0 = stablehlo.constant dense<0.0> : tensor<${mlirElementType(dt)}>")
                out.appendLine("$inner$bc = stablehlo.broadcast_in_dim $c0, dims = [] : (tensor<${mlirElementType(dt)}>) -> ${vtT.toMlir()}")
                bc
            }
            out.appendLine("$inner$oLive = stablehlo.select $lO, $ot, $zerosO : ${predO.toMlir()}, ${vtT.toMlir()}")
            val oneT = DxirType(dt, listOf(b, 1, hv, dv))
            val oRow = synth(); val oNext = synth()
            out.appendLine("$inner$oRow = stablehlo.reshape $oLive : (${vtT.toMlir()}) -> ${oneT.toMlir()}")
            out.appendLine(
                "$inner$oNext = stablehlo.dynamic_update_slice $o, $oRow, $z, $i, $z, $z : " +
                    "(${vT.toMlir()}, ${oneT.toMlir()}, $idxS, $idxS, $idxS, $idxS) -> ${vT.toMlir()}",
            )
            val one = synth(); val iNext = synth()
            out.appendLine("$inner$one = stablehlo.constant dense<1> : $idxS")
            out.appendLine("$inner$iNext = stablehlo.add $i, $one : $idxS")
            out.appendLine(
                "$inner\"stablehlo.return\"($iNext, $n, $sNext, $oNext, $qA, $kA, $vA, $gA, $betaA, $liveA) : ($typesStr) -> ()",
            )
        }
        out.appendLine("$step}) : ($typesStr) -> ($typesStr)")
        val pool = synth()
        emitScatterRows(step, pool, ops[5], poolT, "$loop#2", sT, rows)
        ssa[node.id] = listOf("$loop#3", pool)
    }

    /**
     * GATED_DELTA_RULE with per-token state writes (a speculative step of a
     * few tokens): the recurrence unrolled over the T tokens, each token's
     * state kept, and all of them scattered at `writeSlots` (`[B, T]`) after
     * the last. The row slots are only read. Unrolled rather than a while
     * loop: XLA runs each iteration of a while loop with a host round trip.
     */
    private fun emitGatedDeltaRuleUnrolled(
        step: String,
        ops: List<String>,
        node: DxirOp,
        p: GatedDeltaRuleAttrs.Parsed,
        start: Pair<String, DxirType>? = null,
        records: MutableList<String>? = null,
    ): String? {
        val b = p.batch; val t = p.tokens; val hk = p.keyHeads; val hv = p.valueHeads
        val dk = p.keyDim; val dv = p.valueDim; val g = p.group
        val qT = node.operands[0].type
        val vT = node.operands[2].type
        val gT = node.operands[3].type
        val poolT = node.operands[5].type
        val idxT = node.operands[6].type
        val dt = qT.dtype
        val rows = emitStateRows(step, ops[6], ops[7], idxT, p.numSlots)
        var (st, sT) = start ?: emitInitialRowStates(step, ops[5], poolT, rows, dt)
        val liveT = DxirType(Bool, idxT.dims)

        /** Token [i] of [src] (`[B, T, ...]`), as `[B, ...]`; key-side tensors repeated to the value heads. */
        fun token(src: String, srcT: DxirType, i: Int, expand: Boolean = false): Pair<String, DxirType> {
            val oneT = DxirType(srcT.dtype, listOf(b, 1) + srcT.dims.drop(2))
            val sl = synth()
            val lims = srcT.dims.mapIndexed { a, n -> if (a == 1) "$i:${i + 1}" else "0:$n" }.joinToString(", ")
            out.appendLine("$step$sl = stablehlo.slice $src [$lims] : (${srcT.toMlir()}) -> ${oneT.toMlir()}")
            val flatT = DxirType(srcT.dtype, listOf(b) + srcT.dims.drop(2))
            val r = synth()
            out.appendLine("$step$r = stablehlo.reshape $sl : (${oneT.toMlir()}) -> ${flatT.toMlir()}")
            if (!expand || g == 1) return r to flatT
            val gT4 = DxirType(dt, listOf(b, hk, g, dk))
            val bc = synth()
            out.appendLine("$step$bc = stablehlo.broadcast_in_dim $r, dims = [0, 1, 3] : (${flatT.toMlir()}) -> ${gT4.toMlir()}")
            val e = synth()
            val eT = DxirType(dt, listOf(b, hv, dk))
            out.appendLine("$step$e = stablehlo.reshape $bc : (${gT4.toMlir()}) -> ${eT.toMlir()}")
            return e to eT
        }
        val outs = ArrayList<String>(t)
        val states = ArrayList<String>(t)
        var vtT: DxirType? = null
        for (i in 0 until t) {
            val (qt, qtT) = token(ops[0], qT, i, expand = true)
            val (kt, _) = token(ops[1], qT, i, expand = true)
            val (vt, vT1) = token(ops[2], vT, i)
            vtT = vT1
            val (gt, headT) = token(ops[3], gT, i)
            val (bt, _) = token(ops[4], gT, i)
            val (lt, ltT) = token(rows.live, liveT, i)
            val dec = synth(); val decB = synth(); val sd = synth()
            out.appendLine("$step$dec = stablehlo.exponential $gt : ${headT.toMlir()}")
            out.appendLine("$step$decB = stablehlo.broadcast_in_dim $dec, dims = [0, 1] : (${headT.toMlir()}) -> ${sT.toMlir()}")
            out.appendLine("$step$sd = stablehlo.multiply $st, $decB : ${sT.toMlir()}")
            val kS = synth()
            out.appendLine(
                "$step$kS = stablehlo.dot_general $kt, $sd, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2]$F32_DOT_ALGORITHM " +
                    ": (${qtT.toMlir()}, ${sT.toMlir()}) -> ${vT1.toMlir()}",
            )
            val diff = synth(); val betaB = synth(); val delta = synth()
            out.appendLine("$step$diff = stablehlo.subtract $vt, $kS : ${vT1.toMlir()}")
            out.appendLine("$step$betaB = stablehlo.broadcast_in_dim $bt, dims = [0, 1] : (${headT.toMlir()}) -> ${vT1.toMlir()}")
            out.appendLine("$step$delta = stablehlo.multiply $diff, $betaB : ${vT1.toMlir()}")
            val kB = synth(); val dB = synth(); val outer = synth(); val sn = synth()
            out.appendLine("$step$kB = stablehlo.broadcast_in_dim $kt, dims = [0, 1, 2] : (${qtT.toMlir()}) -> ${sT.toMlir()}")
            out.appendLine("$step$dB = stablehlo.broadcast_in_dim $delta, dims = [0, 1, 3] : (${vT1.toMlir()}) -> ${sT.toMlir()}")
            out.appendLine("$step$outer = stablehlo.multiply $kB, $dB : ${sT.toMlir()}")
            out.appendLine("$step$sn = stablehlo.add $sd, $outer : ${sT.toMlir()}")
            val ot = synth()
            out.appendLine(
                "$step$ot = stablehlo.dot_general $qt, $sn, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2]$F32_DOT_ALGORITHM " +
                    ": (${qtT.toMlir()}, ${sT.toMlir()}) -> ${vT1.toMlir()}",
            )
            // A dead token keeps the state and outputs zero.
            val predS = DxirType(Bool, sT.dims)
            val predO = DxirType(Bool, vT1.dims)
            val lS = synth(); val lO = synth(); val sNext = synth(); val oLive = synth()
            out.appendLine("$step$lS = stablehlo.broadcast_in_dim $lt, dims = [0] : (${ltT.toMlir()}) -> ${predS.toMlir()}")
            out.appendLine("$step$sNext = stablehlo.select $lS, $sn, $st : ${predS.toMlir()}, ${sT.toMlir()}")
            out.appendLine("$step$lO = stablehlo.broadcast_in_dim $lt, dims = [0] : (${ltT.toMlir()}) -> ${predO.toMlir()}")
            out.appendLine("$step$oLive = stablehlo.select $lO, $ot, ${fsplatAt(step, "0.0", vT1)} : ${predO.toMlir()}, ${vT1.toMlir()}")
            outs += oLive
            states += sNext
            st = sNext
            if (records != null) {
                // The token's record (k, kv, g, 3 zeros); a dead token's is zero.
                val recT = DxirType(dt, listOf(b, hv, GatedDeltaRuleAttrs.recordWidth(dk, dv)))
                val gR = synth()
                out.appendLine("$step$gR = stablehlo.reshape $gt : (${headT.toMlir()}) -> ${DxirType(dt, listOf(b, hv, 1)).toMlir()}")
                val pad = fsplatAt(step, "0.0", DxirType(dt, listOf(b, hv, 3)))
                val cat = synth()
                out.appendLine(
                    "$step$cat = stablehlo.concatenate $kt, $delta, $gR, $pad, dim = 2 : (${qtT.toMlir()}, ${vT1.toMlir()}, " +
                        "${DxirType(dt, listOf(b, hv, 1)).toMlir()}, ${DxirType(dt, listOf(b, hv, 3)).toMlir()}) -> ${recT.toMlir()}",
                )
                val predR = DxirType(Bool, recT.dims)
                val lR = synth(); val rec = synth()
                out.appendLine("$step$lR = stablehlo.broadcast_in_dim $lt, dims = [0] : (${ltT.toMlir()}) -> ${predR.toMlir()}")
                out.appendLine("$step$rec = stablehlo.select $lR, $cat, ${fsplatAt(step, "0.0", recT)} : ${predR.toMlir()}, ${recT.toMlir()}")
                records += rec
            }
        }
        val (o, _) = emitStackRows(step, outs, vtT!!)
        if (start != null) return o
        // The token states stacked and scattered at once. Scattering each on its
        // own (T scatters into the pool) measured 4 to 5% slower per Qwen3.8-27B
        // verify step for four sequences.
        val (stacked, stackedT) = emitStackRows(step, states, sT)
        val (flat, flatT) = emitFlattenRows(step, stacked, stackedT)
        val pool = synth()
        emitScatterAtSlots(step, pool, ops[5], poolT, flat, flatT, ops[8], node.operands[8].type)
        ssa[node.id] = listOf(o, pool)
        return null
    }

    /**
     * A committed GATED_DELTA_RULE ([GatedDeltaRuleAttrs.Commit]): each live row's
     * base state (`state[base]`, zero at position 0) with its first `count` records
     * applied, the R records unrolled under a mask. FINAL writes that state at the
     * base and runs the plain forms there; RECORDS writes it at the target and runs
     * the tokens unrolled from it, scattering one record per token at the target.
     */
    private fun emitGatedDeltaRuleCommitted(step: String, name: String, ops: List<String>, node: DxirOp, p: GatedDeltaRuleAttrs.Parsed) {
        val b = p.batch; val t = p.tokens; val hv = p.valueHeads
        val dk = p.keyDim; val dv = p.valueDim
        val width = GatedDeltaRuleAttrs.recordWidth(dk, dv)
        val r = p.recordTokens
        val qT = node.operands[0].type
        val poolT = node.operands[5].type
        val idxT = node.operands[6].type
        val cT = node.operands[8].type
        val recPoolT = node.operands[9].type
        val dt = qT.dtype
        val idx = cT.dtype
        val idxS = "tensor<${mlirElementType(idx)}>"
        val rows = emitStateRows(step, ops[6], ops[7], idxT, p.numSlots)
        val rowT = DxirType(idx, listOf(b))
        val predRowT = DxirType(Bool, listOf(b))
        fun v(expr: String): String = synth().also { out.appendLine("$step$it = $expr") }
        fun splat(x: Int, ty: DxirType): String {
            val c = v("stablehlo.constant dense<$x> : $idxS")
            return v("stablehlo.broadcast_in_dim $c, dims = [] : ($idxS) -> ${ty.toMlir()}")
        }
        fun column(j: Int): String {
            val sl = v("stablehlo.slice ${ops[8]} [0:$b, $j:${j + 1}] : (${cT.toMlir()}) -> ${DxirType(idx, listOf(b, 1)).toMlir()}")
            return v("stablehlo.reshape $sl : (${DxirType(idx, listOf(b, 1)).toMlir()}) -> ${rowT.toMlir()}")
        }
        val base = column(0); val target = column(1); val count = column(2)
        // A dead row writes nothing: its slots become -1, out of bounds for a scatter.
        val alive = v("stablehlo.compare GE, ${rows.rowSlot}, ${splat(0, rowT)}, SIGNED : (${rowT.toMlir()}, ${rowT.toMlir()}) -> ${predRowT.toMlir()}")
        fun live(x: String): String = v("stablehlo.select $alive, $x, ${splat(-1, rowT)} : ${predRowT.toMlir()}, ${rowT.toMlir()}")
        fun clamp(x: String): String = v("stablehlo.minimum ${v("stablehlo.maximum $x, ${splat(0, rowT)} : ${rowT.toMlir()}")}, ${splat(p.numSlots - 1, rowT)} : ${rowT.toMlir()}")
        val atBase = StateRows(rows.live, rows.nLive, live(base), clamp(base), rows.reset, rows.rowT)
        val atTarget = StateRows(rows.live, rows.nLive, live(target), clamp(target), rows.reset, rows.rowT)
        var (st, sT) = emitInitialRowStates(step, ops[5], poolT, atBase, dt)
        // The base slot's records, [B, R, Hv, W], applied while j < count (not on a reset row).
        val recRowsT = DxirType(io.tlaloc.core.F32, listOf(b, r, hv, width))
        val recRows = synth()
        emitGatherOp(
            step, recRows, ops[9], atBase.gatherSlot, recPoolT, rowT, recRowsT,
            offsetDims = listOf(1, 2, 3), collapsedSliceDims = listOf(0), startIndexMap = listOf(0),
            indexVectorDim = 1, sliceSizes = listOf(1, r, hv, width), indicesAreSorted = false,
        )
        val notReset = v("stablehlo.not ${rows.reset} : ${predRowT.toMlir()}")
        val predS = DxirType(Bool, sT.dims)
        val khT = DxirType(dt, listOf(b, hv, dk)); val kvT = DxirType(dt, listOf(b, hv, dv)); val hT = DxirType(dt, listOf(b, hv))
        for (j in 0 until r) {
            fun part(lo: Int, n: Int, ty: DxirType): String {
                val sl = v(
                    "stablehlo.slice $recRows [0:$b, $j:${j + 1}, 0:$hv, $lo:${lo + n}] : (${recRowsT.toMlir()}) -> " +
                        DxirType(dt, listOf(b, 1, hv, n)).toMlir(),
                )
                return v("stablehlo.reshape $sl : (${DxirType(dt, listOf(b, 1, hv, n)).toMlir()}) -> ${ty.toMlir()}")
            }
            val kj = part(0, dk, khT); val kvj = part(dk, dv, kvT); val gj = part(dk + dv, 1, hT)
            val dec = v("stablehlo.exponential $gj : ${hT.toMlir()}")
            val sd = v("stablehlo.multiply $st, ${v("stablehlo.broadcast_in_dim $dec, dims = [0, 1] : (${hT.toMlir()}) -> ${sT.toMlir()}")} : ${sT.toMlir()}")
            val kB = v("stablehlo.broadcast_in_dim $kj, dims = [0, 1, 2] : (${khT.toMlir()}) -> ${sT.toMlir()}")
            val dB = v("stablehlo.broadcast_in_dim $kvj, dims = [0, 1, 3] : (${kvT.toMlir()}) -> ${sT.toMlir()}")
            val sn = v("stablehlo.add $sd, ${v("stablehlo.multiply $kB, $dB : ${sT.toMlir()}")} : ${sT.toMlir()}")
            val due = v("stablehlo.compare LT, ${splat(j, rowT)}, $count, SIGNED : (${rowT.toMlir()}, ${rowT.toMlir()}) -> ${predRowT.toMlir()}")
            val apply = v("stablehlo.and $due, $notReset : ${predRowT.toMlir()}")
            val applyB = v("stablehlo.broadcast_in_dim $apply, dims = [0] : (${predRowT.toMlir()}) -> ${predS.toMlir()}")
            st = v("stablehlo.select $applyB, $sn, $st : ${predS.toMlir()}, ${sT.toMlir()}")
        }
        if (p.commit == GatedDeltaRuleAttrs.Commit.FINAL) {
            // The plain forms from the committed state (carried in f32), writing at the base.
            val pool = ops[5]
            val idxRowT = DxirType(idxT.dtype, listOf(b))
            val baseBT = v("stablehlo.broadcast_in_dim ${atBase.gatherSlot}, dims = [0] : (${idxRowT.toMlir()}) -> ${idxT.toMlir()}")
            val slots = v("stablehlo.select ${rows.live}, $baseBT, ${ops[6]} : ${DxirType(Bool, idxT.dims).toMlir()}, ${idxT.toMlir()}")
            val plain = DxirOp(node.id, node.op, node.operands.take(8), emptyMap(), node.types.take(2), node.sharding, node.regions)
            emitGatedDeltaRule(step, name, ops.take(5) + listOf(pool, slots, ops[7]), plain, st to sT)
            ssa[node.id] = ssa.getValue(node.id) + ops[9]
            return
        }
        val pool = synth()
        emitScatterRows(step, pool, ops[5], poolT, st, sT, atTarget)
        val recs = ArrayList<String>(t)
        val o = emitGatedDeltaRuleUnrolled(step, ops, node, p, st to sT, recs)!!
        val (stacked, _) = emitStackRows(step, recs, DxirType(dt, listOf(b, hv, width)))
        val recPool = synth()
        emitScatterRows(step, recPool, ops[9], recPoolT, stacked, DxirType(dt, listOf(b, t, hv, width)), atTarget)
        ssa[node.id] = listOf(o, pool, recPool)
    }

    /**
     * GATED_DELTA_RULE over several tokens per row in the chunked form
     * (transformers' `torch_chunk_gated_delta_rule`, the FLA algorithm): the
     * tokens are cut into chunks of [GDN_CHUNK] (or one chunk of T when T is
     * smaller), the work inside a chunk is matmuls and one unit lower
     * triangular solve, and a `stablehlo.while` over the chunks carries the
     * row states. Per chunk, with `cum` the running sum of g inside it and
     * `P[i, j] = exp(cum_i - cum_j)` for `j <= i` (0 above):
     * ```
     *   A    = strict_lower((beta k) kᵀ * P)
     *   U    = (I + A)^-1 (beta v)           W = (I + A)^-1 (beta k exp(cum))
     *   per chunk n, state S:
     *     V  = U_n - W_n S
     *     o  = (q exp(cum))_n S + ((q kᵀ) * P)_n V
     *     S  = S exp(cum_last) + (k exp(cum_last - cum))_nᵀ V
     * ```
     * A dead token enters with k, beta and g at 0, which leaves every
     * quantity of the live tokens unchanged; its output row is set to 0.
     * T is padded at the end to a whole number of chunks with dead tokens.
     */
    private fun emitGatedDeltaRuleChunked(
        step: String,
        ops: List<String>,
        node: DxirOp,
        p: GatedDeltaRuleAttrs.Parsed,
        start: Pair<String, DxirType>? = null,
    ) {
        val b = p.batch; val t = p.tokens; val hk = p.keyHeads; val hv = p.valueHeads
        val dk = p.keyDim; val dv = p.valueDim; val g = p.group
        val qT = node.operands[0].type
        val vT = node.operands[2].type
        val gT = node.operands[3].type
        val poolT = node.operands[5].type
        val idxT = node.operands[6].type
        val dt = qT.dtype
        val et = mlirElementType(dt)
        val scalarT = "tensor<$et>"
        val idxS = "tensor<${mlirElementType(idxT.dtype)}>"
        val c = minOf(GDN_CHUNK, t)
        val n = (t + c - 1) / c
        val tp = n * c
        fun v(text: String): String = synth().also { out.appendLine("$step$it = $text") }
        fun ty(vararg dims: Int, d: io.tlaloc.core.DType = dt) = DxirType(d, dims.toList())
        fun zeros(tt: DxirType) = fsplatAt(step, "0.0", tt)

        val rows = emitStateRows(step, ops[6], ops[7], idxT, p.numSlots)
        val (s0, sT) = start ?: emitInitialRowStates(step, ops[5], poolT, rows, dt)

        // Dead tokens: k, beta and g to 0 (q and v need not be).
        fun liveOnly(x: String, xt: DxirType): String {
            val pred = ty(*xt.dims.toIntArray(), d = Bool)
            val lb = v("stablehlo.broadcast_in_dim ${rows.live}, dims = [0, 1] : (${ty(b, t, d = Bool).toMlir()}) -> ${pred.toMlir()}")
            return v("stablehlo.select $lb, $x, ${zeros(xt)} : ${pred.toMlir()}, ${xt.toMlir()}")
        }
        val kLive = liveOnly(ops[1], qT)
        val gLive = liveOnly(ops[3], gT)
        val betaLive = liveOnly(ops[4], gT)

        // To [N, B, Hv, C, D] (and [N, B, Hv, C]): chunk axis N first so every while-loop slice is contiguous.
        fun toChunks(x: String, xt: DxirType, heads: Int, width: Int?): String {
            var cur = x
            var curT = xt
            if (heads != hv) {
                val g5 = ty(b, t, heads, g, width!!)
                val bc = v("stablehlo.broadcast_in_dim $cur, dims = [0, 1, 2, 4] : (${curT.toMlir()}) -> ${g5.toMlir()}")
                curT = ty(b, t, hv, width)
                cur = v("stablehlo.reshape $bc : (${g5.toMlir()}) -> ${curT.toMlir()}")
            }
            if (tp != t) {
                val padded = if (width == null) ty(b, tp, hv) else ty(b, tp, hv, width)
                val zero = v("stablehlo.constant dense<0.0> : $scalarT")
                val hi = if (width == null) "[0, ${tp - t}, 0]" else "[0, ${tp - t}, 0, 0]"
                val lo = if (width == null) "[0, 0, 0]" else "[0, 0, 0, 0]"
                cur = v("stablehlo.pad $cur, $zero, low = $lo, high = $hi, interior = $lo : (${curT.toMlir()}, $scalarT) -> ${padded.toMlir()}")
                curT = padded
            }
            return if (width == null) {
                val r = ty(b, n, c, hv)
                val rs = v("stablehlo.reshape $cur : (${curT.toMlir()}) -> ${r.toMlir()}")
                v("stablehlo.transpose $rs, dims = [1, 0, 3, 2] : (${r.toMlir()}) -> ${ty(n, b, hv, c).toMlir()}")
            } else {
                val r = ty(b, n, c, hv, width)
                val rs = v("stablehlo.reshape $cur : (${curT.toMlir()}) -> ${r.toMlir()}")
                v("stablehlo.transpose $rs, dims = [1, 0, 3, 2, 4] : (${r.toMlir()}) -> ${ty(n, b, hv, c, width).toMlir()}")
            }
        }
        val q5 = toChunks(ops[0], qT, hk, dk)
        val k5 = toChunks(kLive, qT, hk, dk)
        val v5 = toChunks(ops[2], vT, hv, dv)
        val g4 = toChunks(gLive, gT, hv, null)
        val beta4 = toChunks(betaLive, gT, hv, null)
        val t4 = ty(n, b, hv, c)
        val tk = ty(n, b, hv, c, dk)
        val tv = ty(n, b, hv, c, dv)
        val tcc = ty(n, b, hv, c, c)
        val dotAlg = if (t >= 128 && dt == F32) TF32_DOT_ALGORITHM else F32_DOT_ALGORITHM

        // cum[i] = sum_{j <= i} g[j], a dot with the lower-triangular ones matrix.
        val ccI = ty(c, c, d = idxT.dtype)
        val ccP = ty(c, c, d = Bool)
        val rowI = v("stablehlo.iota dim = 0 : ${ccI.toMlir()}")
        val colI = v("stablehlo.iota dim = 1 : ${ccI.toMlir()}")
        val upTo = v("stablehlo.compare LE, $rowI, $colI, SIGNED : (${ccI.toMlir()}, ${ccI.toMlir()}) -> ${ccP.toMlir()}")
        val ones = v("stablehlo.select $upTo, ${fsplatAt(step, "1.0", ty(c, c))}, ${fsplatAt(step, "0.0", ty(c, c))} : ${ccP.toMlir()}, ${ty(c, c).toMlir()}")
        val cum = v(
            "stablehlo.dot_general $g4, $ones, contracting_dims = [3] x [0], precision = [HIGHEST, HIGHEST] " +
                ": (${t4.toMlir()}, ${ty(c, c).toMlir()}) -> ${t4.toMlir()}",
        )
        // P[i, j] = exp(cum_i - cum_j) for j <= i, else 0.
        val ci = v("stablehlo.broadcast_in_dim $cum, dims = [0, 1, 2, 3] : (${t4.toMlir()}) -> ${tcc.toMlir()}")
        val cj = v("stablehlo.broadcast_in_dim $cum, dims = [0, 1, 2, 4] : (${t4.toMlir()}) -> ${tcc.toMlir()}")
        val diff = v("stablehlo.subtract $ci, $cj : ${tcc.toMlir()}")
        val pcc = ty(n, b, hv, c, c, d = Bool)
        val lowIncl = v("stablehlo.compare GE, $rowI, $colI, SIGNED : (${ccI.toMlir()}, ${ccI.toMlir()}) -> ${ccP.toMlir()}")
        val lowStrict = v("stablehlo.compare GT, $rowI, $colI, SIGNED : (${ccI.toMlir()}, ${ccI.toMlir()}) -> ${ccP.toMlir()}")
        val inclB = v("stablehlo.broadcast_in_dim $lowIncl, dims = [3, 4] : (${ccP.toMlir()}) -> ${pcc.toMlir()}")
        val strictB = v("stablehlo.broadcast_in_dim $lowStrict, dims = [3, 4] : (${ccP.toMlir()}) -> ${pcc.toMlir()}")
        val diffM = v("stablehlo.select $inclB, $diff, ${fsplatAt(step, negInfLiteral(dt), tcc)} : ${pcc.toMlir()}, ${tcc.toMlir()}")
        val pw = v("stablehlo.exponential $diffM : ${tcc.toMlir()}")

        fun scaleRows(x: String, xt: DxirType, w: String, width: Int): String {
            val wb = v("stablehlo.broadcast_in_dim $w, dims = [0, 1, 2, 3] : (${t4.toMlir()}) -> ${xt.toMlir()}")
            return v("stablehlo.multiply $x, $wb : ${xt.toMlir()}")
        }
        val kb = scaleRows(k5, tk, beta4, dk)
        val vb = scaleRows(v5, tv, beta4, dv)
        val expCum = v("stablehlo.exponential $cum : ${t4.toMlir()}")
        fun chunkDot(a: String, at: DxirType, bb: String, bt: DxirType, ca: Int, cb: Int, outT: DxirType) = v(
            "stablehlo.dot_general $a, $bb, batching_dims = [0, 1, 2] x [0, 1, 2], contracting_dims = [$ca] x [$cb]$dotAlg " +
                ": (${at.toMlir()}, ${bt.toMlir()}) -> ${outT.toMlir()}",
        )
        val kk = chunkDot(kb, tk, k5, tk, 4, 4, tcc)
        val aFull = v("stablehlo.multiply $kk, $pw : ${tcc.toMlir()}")
        val aStrict = v("stablehlo.select $strictB, $aFull, ${zeros(tcc)} : ${pcc.toMlir()}, ${tcc.toMlir()}")
        // Solve (I + A)^-1 [vb | kb * exp(cum)] in one batched triangular_solve instead of two.
        val ke = scaleRows(kb, tk, expCum, dk)
        val tuw = ty(n, b, hv, c, dv + dk)
        val rhsUW = v("stablehlo.concatenate $vb, $ke, dim = 4 : (${tv.toMlir()}, ${tk.toMlir()}) -> ${tuw.toMlir()}")
        val uw = v(
            "\"stablehlo.triangular_solve\"($aStrict, $rhsUW) {left_side = true, lower = true, unit_diagonal = true, " +
                "transpose_a = #stablehlo<transpose NO_TRANSPOSE>} : (${tcc.toMlir()}, ${tuw.toMlir()}) -> ${tuw.toMlir()}",
        )
        val u = v("stablehlo.slice $uw [0:$n, 0:$b, 0:$hv, 0:$c, 0:$dv] : (${tuw.toMlir()}) -> ${tv.toMlir()}")
        val w = v("stablehlo.slice $uw [0:$n, 0:$b, 0:$hv, 0:$c, $dv:${dv + dk}] : (${tuw.toMlir()}) -> ${tk.toMlir()}")
        val qk = chunkDot(q5, tk, k5, tk, 4, 4, tcc)
        val intra = v("stablehlo.multiply $qk, $pw : ${tcc.toMlir()}")
        val qd = scaleRows(q5, tk, expCum, dk)
        // Pack [w | qd] along the chunk-row axis (dim 3 -> 2*C) so the loop multiplies both by state S in one GEMM.
        val twq = ty(n, b, hv, 2 * c, dk)
        val wqAll = v("stablehlo.concatenate $w, $qd, dim = 3 : (${tk.toMlir()}, ${tk.toMlir()}) -> ${twq.toMlir()}")
        val t3 = ty(n, b, hv)
        val cumLast3 = v("stablehlo.slice $cum [0:$n, 0:$b, 0:$hv, ${c - 1}:$c] : (${t4.toMlir()}) -> ${ty(n, b, hv, 1).toMlir()}")
        val cumLast = v("stablehlo.reshape $cumLast3 : (${ty(n, b, hv, 1).toMlir()}) -> ${t3.toMlir()}")
        val lastB = v("stablehlo.broadcast_in_dim $cumLast, dims = [0, 1, 2] : (${t3.toMlir()}) -> ${t4.toMlir()}")
        val toEnd = v("stablehlo.exponential ${v("stablehlo.subtract $lastB, $cum : ${t4.toMlir()}")} : ${t4.toMlir()}")
        val kd = scaleRows(k5, tk, toEnd, dk)
        val chunkDecay = v("stablehlo.exponential $cumLast : ${t3.toMlir()}")

        // The scan over chunks (axis 0 = chunk index, contiguous slices).
        val lo = v("stablehlo.constant dense<0> : $idxS")
        val hi = v("stablehlo.constant dense<$n> : $idxS")
        val o0 = zeros(tv)
        val carried = listOf(idxS, idxS, sT.toMlir(), tv.toMlir(), tv.toMlir(), twq.toMlir(), tk.toMlir(), tcc.toMlir(), t3.toMlir())
        val typesStr = carried.joinToString(", ")
        val loop = synth()
        out.appendLine("$step$loop:${carried.size} = \"stablehlo.while\"($lo, $hi, $s0, $o0, $u, $wqAll, $kd, $intra, $chunkDecay) ({")
        val inner = "$step    "
        fun iv(text: String): String = synth().also { out.appendLine("$inner$it = $text") }
        run {
            val a = List(carried.size) { synth() }
            out.appendLine("$step  ^bb0(${a.indices.joinToString(", ") { "${a[it]}: ${carried[it]}" }}):")
            val cnd = iv("stablehlo.compare LT, ${a[0]}, ${a[1]}, SIGNED : ($idxS, $idxS) -> tensor<i1>")
            out.appendLine("$inner\"stablehlo.return\"($cnd) : (tensor<i1>) -> ()")
        }
        out.appendLine("$step}, {")
        run {
            val a = List(carried.size) { synth() }
            val i = a[0]; val st = a[2]; val o = a[3]
            out.appendLine("$step  ^bb0(${a.indices.joinToString(", ") { "${a[it]}: ${carried[it]}" }}):")
            val z = iv("stablehlo.constant dense<0> : $idxS")
            fun at(src: String, st5: DxirType): Pair<String, DxirType> {
                val one = DxirType(st5.dtype, listOf(1) + st5.dims.drop(1))
                val flat = DxirType(st5.dtype, st5.dims.drop(1))
                val starts = (listOf(i) + List(st5.rank - 1) { z }).joinToString(", ")
                val sl = iv(
                    "stablehlo.dynamic_slice $src, $starts, sizes = [${one.dims.joinToString(", ")}] : " +
                        "(${st5.toMlir()}, ${List(st5.rank) { idxS }.joinToString(", ")}) -> ${one.toMlir()}",
                )
                return iv("stablehlo.reshape $sl : (${one.toMlir()}) -> ${flat.toMlir()}") to flat
            }
            val (un, unT) = at(a[4], tv)
            val (wqn, wqnT) = at(a[5], twq)
            val (kn, knT) = at(a[6], tk)
            val (itn, itT) = at(a[7], tcc)
            val (cd, cdT) = at(a[8], t3)
            fun bdot(x: String, xt: DxirType, y: String, yt: DxirType, cx: Int, cy: Int, ot: DxirType) = iv(
                "stablehlo.dot_general $x, $y, batching_dims = [0, 1] x [0, 1], contracting_dims = [$cx] x [$cy]$dotAlg " +
                    ": (${xt.toMlir()}, ${yt.toMlir()}) -> ${ot.toMlir()}",
            )
            val wqsT = ty(b, hv, 2 * c, dv)
            val wqs = bdot(wqn, wqnT, st, sT, 3, 2, wqsT)
            val ws = iv("stablehlo.slice $wqs [0:$b, 0:$hv, 0:$c, 0:$dv] : (${wqsT.toMlir()}) -> ${unT.toMlir()}")
            val inter = iv("stablehlo.slice $wqs [0:$b, 0:$hv, $c:${2 * c}, 0:$dv] : (${wqsT.toMlir()}) -> ${unT.toMlir()}")
            val vNew = iv("stablehlo.subtract $un, $ws : ${unT.toMlir()}")
            val intraO = bdot(itn, itT, vNew, unT, 3, 2, unT)
            val oc = iv("stablehlo.add $inter, $intraO : ${unT.toMlir()}")
            val one5 = ty(1, b, hv, c, dv)
            val oc5 = iv("stablehlo.reshape $oc : (${unT.toMlir()}) -> ${one5.toMlir()}")
            val oNext = iv(
                "stablehlo.dynamic_update_slice $o, $oc5, $i, $z, $z, $z, $z : " +
                    "(${tv.toMlir()}, ${one5.toMlir()}, $idxS, $idxS, $idxS, $idxS, $idxS) -> ${tv.toMlir()}",
            )
            val cdB = iv("stablehlo.broadcast_in_dim $cd, dims = [0, 1] : (${cdT.toMlir()}) -> ${sT.toMlir()}")
            val decayed = iv("stablehlo.multiply $st, $cdB : ${sT.toMlir()}")
            val upd = bdot(kn, knT, vNew, unT, 2, 2, sT)
            val sNext = iv("stablehlo.add $decayed, $upd : ${sT.toMlir()}")
            val one = iv("stablehlo.constant dense<1> : $idxS")
            val iNext = iv("stablehlo.add $i, $one : $idxS")
            out.appendLine("$inner\"stablehlo.return\"($iNext, ${a[1]}, $sNext, $oNext, ${a.drop(4).joinToString(", ")}) : ($typesStr) -> ()")
        }
        out.appendLine("$step}) : ($typesStr) -> ($typesStr)")

        // Back to [B, T, Hv, Dv], dead tokens 0.
        val r5 = ty(b, n, c, hv, dv)
        val back = v("stablehlo.transpose $loop#3, dims = [1, 0, 3, 2, 4] : (${tv.toMlir()}) -> ${r5.toMlir()}")
        val flatT = ty(b, tp, hv, dv)
        var o = v("stablehlo.reshape $back : (${r5.toMlir()}) -> ${flatT.toMlir()}")
        if (tp != t) o = v("stablehlo.slice $o [0:$b, 0:$t, 0:$hv, 0:$dv] : (${flatT.toMlir()}) -> ${vT.toMlir()}")
        val outVal = liveOnly(o, vT)
        val pool = synth()
        emitScatterRows(step, pool, ops[5], poolT, "$loop#2", sT, rows)
        ssa[node.id] = listOf(outVal, pool)
    }

    /**
     * SAMPLE_TOKENS ([SampleTokensAttrs]). With `kernel = true` the CUDA kernel `tlaloc_sample`
     * (triton/kernels/sample.cu; a runtime that serves it registers libtlaloc_kernels.so);
     * otherwise [emitSampleTokensXla]. Both draw exactly what the interpreters draw.
     */
    private fun emitSampleTokens(step: String, name: String, ops: List<String>, node: DxirOp) {
        val p = SampleTokensAttrs.parse(node, "StablehloEmitter")
        if (!p.kernel) return emitSampleTokensXla(step, name, ops, p)
        val types = node.operands.joinToString(", ") { it.type.toMlir() }
        out.appendLine(
            "$step$name = stablehlo.custom_call @tlaloc_sample(${ops.joinToString(", ")}) " +
                "{api_version = 4 : i32, backend_config = {}, has_side_effect = false, " +
                "${rowMajorLayouts(node.operands.map { it.type.rank }, listOf(node.type.rank))}} : ($types) -> ${node.type.toMlir()}",
        )
    }

    /**
     * SAMPLE_TOKENS in StableHLO, [SampleTokensAttrs.choose] step for step without a sort of the
     * vocabulary:
     *  - the argmax (the lowest id holding the max);
     *  - the candidates: `chlo.top_k` of each row's order key (the logit's bits mapped so that
     *    integer order is Float.compareTo order; equal keys keep the lower id first), so the
     *    candidates come in the reference's order, logit descending, then id;
     *  - their weights by [SampleTokensAttrs.exp2Fixed]'s f32 steps, top-k by rank, top-p by an
     *    inclusive prefix sum (Hillis-Steele: log2 C shifted adds of i64), the kept mass;
     *  - the draft test with the uniforms of (seed, position) (splitmix64 in i64);
     *  - the draw: the kept candidates but the draft, sorted by id, prefix-summed, the first
     *    whose sum passes the target.
     * C = min(V, [SampleTokensAttrs.XLA_CANDIDATES]). Tokens past the candidates have weights
     * no larger than the last candidate's, so the draw is exact when every sampled row keeps
     * at most C tokens or its last candidate weighs 0; otherwise a `stablehlo.if` runs the same
     * steps with C = V.
     */
    private fun emitSampleTokensXla(step: String, name: String, ops: List<String>, p: SampleTokensAttrs.Parsed) {
        val n = p.rows
        val vocab = p.vocab
        val log2e = 1.4426950408889634f
        val poly = listOf(
            1.5403530393381606e-4f, 1.3333558146428443e-3f, 9.6181291076284772e-3f, 5.5504108664821580e-2f,
            2.4022650695910071e-1f, 6.9314718055994531e-1f, 1f,
        )
        fun t(d: String, vararg dims: Int) = if (dims.isEmpty()) "tensor<$d>" else "tensor<${dims.joinToString("x")}x$d>"
        var indent = step
        fun v(text: String): String = synth().also { out.appendLine("$indent$it = $text") }
        fun cst(c: String, ty: String) = v("stablehlo.constant dense<$c> : $ty")
        fun f32Lit(x: Float) = "0x%08X".format(x.toRawBits())
        val logits = ops[0]
        val tNV = t("f32", n, vocab)
        val tNVi = t("i32", n, vocab)
        val tN = t("f32", n)
        val tNi = t("i32", n)
        val tNl = t("i64", n)
        val tNb = t("i1", n)
        fun bcN(x: String, from: String, to: String) = v("stablehlo.broadcast_in_dim $x, dims = [0] : ($from) -> $to")
        fun splat(c: String, ty: String) = cst(c, ty)
        fun reduce(x: String, init: String, how: String, from: String, scalar: String, to: String) =
            v("stablehlo.reduce($x init: ${cst(init, scalar)}) applies stablehlo.$how across dimensions = [1] : ($from, $scalar) -> $to")
        fun sel(pr: String, a: String, b: String, prT: String, ty: String) = v("stablehlo.select $pr, $a, $b : $prT, $ty")
        fun cmp(dir: String, a: String, b: String, kind: String, ty: String, to: String) = v("stablehlo.compare $dir, $a, $b, $kind : ($ty, $ty) -> $to")
        fun bin(o: String, a: String, b: String, ty: String) = v("stablehlo.$o $a, $b : $ty")
        fun conv(x: String, from: String, to: String) = v("stablehlo.convert $x : ($from) -> $to")

        // The argmax and the logit there.
        val iotaV = v("stablehlo.iota dim = 1 : $tNVi")
        val mx = reduce(logits, f32Lit(Float.NEGATIVE_INFINITY), "maximum", tNV, t("f32"), tN)
        val atMax = cmp("EQ", logits, bcN(mx, tN, tNV), "FLOAT", tNV, t("i1", n, vocab))
        val argmax = reduce(sel(atMax, iotaV, splat("$vocab", tNVi), t("i1", n, vocab), tNVi), "$vocab", "minimum", tNVi, t("i32"), tNi)
        val isArg = cmp("EQ", iotaV, bcN(argmax, tNi, tNVi), "SIGNED", tNVi, t("i1", n, vocab))
        val xm = reduce(sel(isArg, logits, splat(f32Lit(Float.NEGATIVE_INFINITY), tNV), t("i1", n, vocab), tNV), f32Lit(Float.NEGATIVE_INFINITY), "maximum", tNV, t("f32"), tN)
        // Order keys: f32 bits, negatives with the magnitude bits flipped.
        val bits = v("stablehlo.bitcast_convert $logits : ($tNV) -> $tNVi")
        val neg = cmp("LT", bits, splat("0", tNVi), "SIGNED", tNVi, t("i1", n, vocab))
        val keys = sel(neg, bin("xor", bits, splat("2147483647", tNVi), tNVi), bits, t("i1", n, vocab), tNVi)
        // Per-row parameters.
        val temp = ops[2]
        val sampled = cmp("GT", temp, splat("0.0", tN), "FLOAT", tN, tNb)
        val topK = ops[4]
        val kAll = v("stablehlo.or ${cmp("LE", topK, splat("0", tNi), "SIGNED", tNi, tNb)}, ${cmp("GE", topK, splat("$vocab", tNi), "SIGNED", tNi, tNb)} : $tNb")
        val k = sel(kAll, splat("$vocab", tNi), topK, tNb, tNi)
        val pClamped = bin("maximum", ops[3], splat("0.0", tN), tN)
        val pFull = cmp("GE", ops[3], splat("1.0", tN), "FLOAT", tN, tNb)
        val p24 = sel(pFull, splat("16777216", tNl), conv(bin("multiply", pClamped, splat("16777216.0", tN), tN), tN, tNl), tNb, tNl)
        // The uniforms of (seed, position).
        fun splitMix(x0: String): String {
            var x = bin("add", x0, splat("${-0x61c8864680b583ebL}", tNl), tNl)
            x = bin("multiply", bin("xor", x, bin("shift_right_logical", x, splat("30", tNl), tNl), tNl), splat("${-0x40a7b892e31b1a47L}", tNl), tNl)
            x = bin("multiply", bin("xor", x, bin("shift_right_logical", x, splat("27", tNl), tNl), tNl), splat("${-0x6b2fb644ecceee15L}", tNl), tNl)
            return bin("xor", x, bin("shift_right_logical", x, splat("31", tNl), tNl), tNl)
        }
        val seedL = bin("shift_left", conv(ops[5], tNi, tNl), splat("32", tNl), tNl)
        val posL = bin("and", conv(ops[6], tNi, tNl), splat("4294967295", tNl), tNl)
        val key64 = bin("or", seedL, posL, tNl)
        val u0 = bin("shift_right_logical", splitMix(key64), splat("40", tNl), tNl)
        val u1 = bin("shift_right_logical", splitMix(bin("xor", key64, splat("${0x5851F42D4C957F2DL}", tNl), tNl)), splat("40", tNl), tNl)
        val draft = ops[1]
        val tempSafe = sel(sampled, temp, splat("1.0", tN), tNb, tN)

        /** The draw of every row from its top [c] candidates; also whether each row's draw is exact. */
        fun drawFrom(c: Int): Pair<String, String> {
            val tC = t("f32", n, c); val tCi = t("i32", n, c); val tCl = t("i64", n, c); val tCb = t("i1", n, c)
            val top = synth()
            out.appendLine("$indent$top:2 = chlo.top_k($keys, k = $c) : $tNVi -> ($tCi, $tCi)")
            val ck = "$top#0"
            val ids = "$top#1"
            val cneg = cmp("LT", ck, splat("0", tCi), "SIGNED", tCi, tCb)
            val cx = v("stablehlo.bitcast_convert ${sel(cneg, bin("xor", ck, splat("2147483647", tCi), tCi), ck, tCb, tCi)} : ($tCi) -> $tC")
            fun bcC(x: String, from: String, to: String) = v("stablehlo.broadcast_in_dim $x, dims = [0] : ($from) -> $to")
            // z = ((x - m) / t) log2 e, then floor(2^20 2^z) by exp2Fixed's steps.
            val z = bin("multiply", bin("divide", bin("subtract", cx, bcC(xm, tN, tC), tC), bcC(tempSafe, tN, tC), tC), splat(f32Lit(log2e), tC), tC)
            val fi = v("stablehlo.floor $z : $tC")
            val f = bin("subtract", z, fi, tC)
            var pp = splat(f32Lit(poly[0]), tC)
            for (co in poly.drop(1)) pp = bin("add", bin("multiply", pp, f, tC), splat(f32Lit(co), tC), tC)
            val valid = cmp("GT", z, splat(f32Lit(-21f), tC), "FLOAT", tC, tCb)
            val fiSafe = sel(valid, fi, splat("0.0", tC), tCb, tC)
            val e = bin("add", conv(fiSafe, tC, tCi), splat("20", tCi), tCi)
            val eOk = v("stablehlo.and $valid, ${cmp("GE", e, splat("0", tCi), "SIGNED", tCi, tCb)} : $tCb")
            val eSafe = sel(eOk, e, splat("0", tCi), tCb, tCi)
            val scale = v("stablehlo.bitcast_convert ${bin("shift_left", bin("add", eSafe, splat("127", tCi), tCi), splat("23", tCi), tCi)} : ($tCi) -> $tC")
            val w = sel(eOk, conv(bin("multiply", pp, scale, tC), tC, tCl), splat("0", tCl), tCb, tCl)
            // An inclusive prefix sum along the candidates.
            fun scan(x: String): String {
                var acc = x
                var s = 1
                while (s < c) {
                    val head = v("stablehlo.slice $acc [0:$n, 0:${c - s}] : ($tCl) -> ${t("i64", n, c - s)}")
                    val shifted = v("stablehlo.pad $head, ${cst("0", t("i64"))}, low = [0, $s], high = [0, 0], interior = [0, 0] : (${t("i64", n, c - s)}, ${t("i64")}) -> $tCl")
                    acc = bin("add", acc, shifted, tCl)
                    s *= 2
                }
                return acc
            }
            fun sumC(x: String) = reduce(x, "0", "add", tCl, t("i64"), tNl)
            val rank = v("stablehlo.iota dim = 1 : $tCi")
            val inK = cmp("LT", rank, bcC(k, tNi, tCi), "SIGNED", tCi, tCb)
            val wK = sel(inK, w, splat("0", tCl), tCb, tCl)
            val sumK = sumC(wK)
            var need = bin("shift_right_logical", bin("add", bin("multiply", p24, sumK, tNl), splat("16777215", tNl), tNl), splat("24", tNl), tNl)
            need = bin("maximum", need, splat("1", tNl), tNl)
            val below = v("stablehlo.and $inK, ${cmp("LT", scan(wK), bcC(need, tNl, tCl), "SIGNED", tCl, tCb)} : $tCb")
            val nBelow = reduce(conv(below, tCb, tCi), "0", "add", tCi, t("i32"), tNi)
            val byP = bin("minimum", k, bin("add", nBelow, splat("1", tNi), tNi), tNi)
            val kept = sel(cmp("LT", p24, splat("16777216", tNl), "SIGNED", tNl, tNb), byP, k, tNb, tNi)
            val inKept = cmp("LT", rank, bcC(kept, tNi, tCi), "SIGNED", tCi, tCb)
            val mass = sumC(sel(inKept, w, splat("0", tCl), tCb, tCl))
            val isDraft = v("stablehlo.and $inKept, ${cmp("EQ", ids, bcC(draft, tNi, tCi), "SIGNED", tCi, tCb)} : $tCb")
            val wd = sumC(sel(isDraft, w, splat("0", tCl), tCb, tCl))
            val dKept = reduce(conv(isDraft, tCb, tCi), "0", "add", tCi, t("i32"), tNi)
            val accept = v(
                "stablehlo.and ${cmp("GT", dKept, splat("0", tNi), "SIGNED", tNi, tNb)}, " +
                    "${cmp("LT", bin("multiply", u0, mass, tNl), bin("shift_left", wd, splat("24", tNl), tNl), "SIGNED", tNl, tNb)} : $tNb",
            )
            val m2 = bin("subtract", mass, wd, tNl)
            val target = bin("shift_right_logical", bin("multiply", u1, m2, tNl), splat("24", tNl), tNl)
            // The draw in id order: the kept candidates but the draft.
            val drawW = sel(v("stablehlo.and $inKept, ${v("stablehlo.not $isDraft : $tCb")} : $tCb"), w, splat("0", tCl), tCb, tCl)
            val sorted = synth()
            val a = synth(); val b = synth(); val cc = synth(); val d = synth()
            out.appendLine("$indent$sorted:2 = \"stablehlo.sort\"($ids, $drawW) <{dimension = 1 : i64, is_stable = true}> ({")
            out.appendLine("$indent  ^bb0($a: ${t("i32")}, $b: ${t("i32")}, $cc: ${t("i64")}, $d: ${t("i64")}):")
            val lt = synth()
            out.appendLine("$indent    $lt = stablehlo.compare LT, $a, $b, SIGNED : (${t("i32")}, ${t("i32")}) -> ${t("i1")}")
            out.appendLine("$indent    stablehlo.return $lt : ${t("i1")}")
            out.appendLine("$indent}) : ($tCi, $tCl) -> ($tCi, $tCl)")
            val notPast = cmp("LE", scan("$sorted#1"), bcC(target, tNl, tCl), "SIGNED", tCl, tCb)
            val at = reduce(conv(notPast, tCb, tCi), "0", "add", tCi, t("i32"), tNi)
            val hit = cmp("EQ", rank, bcC(at, tNi, tCi), "SIGNED", tCi, tCb)
            val drawn = reduce(sel(hit, "$sorted#0", splat("0", tCi), tCb, tCi), "0", "add", tCi, t("i32"), tNi)
            val found = cmp("LT", at, splat("$c", tNi), "SIGNED", tNi, tNb)
            // The reference's order of returns, last first.
            var tok = sel(found, drawn, argmax, tNb, tNi)
            tok = sel(cmp("EQ", m2, splat("0", tNl), "SIGNED", tNl, tNb), argmax, tok, tNb, tNi)
            tok = sel(accept, draft, tok, tNb, tNi)
            tok = sel(cmp("EQ", mass, splat("0", tNl), "SIGNED", tNl, tNb), argmax, tok, tNb, tNi)
            tok = sel(sampled, tok, argmax, tNb, tNi)
            // Exact unless a sampled row keeps more than c tokens and its last candidate weighs something.
            val lastW = v("stablehlo.slice $w [0:$n, ${c - 1}:$c] : ($tCl) -> ${t("i64", n, 1)}")
            val inexact = v(
                "stablehlo.and ${v("stablehlo.and $sampled, ${cmp("GT", k, splat("$c", tNi), "SIGNED", tNi, tNb)} : $tNb")}, " +
                    "${cmp("GT", v("stablehlo.reshape $lastW : (${t("i64", n, 1)}) -> $tNl"), splat("0", tNl), "SIGNED", tNl, tNb)} : $tNb",
            )
            return tok to inexact
        }

        val c = minOf(vocab, SampleTokensAttrs.XLA_CANDIDATES)
        val (fast, inexact) = drawFrom(c)
        if (c == vocab) {
            out.appendLine("$step$name = stablehlo.add $fast, ${cst("0", tNi)} : $tNi")
            return
        }
        val any = v("stablehlo.reduce($inexact init: ${cst("false", t("i1"))}) applies stablehlo.or across dimensions = [0] : ($tNb, ${t("i1")}) -> ${t("i1")}")
        out.appendLine("$step$name = \"stablehlo.if\"($any) ({")
        indent = "$step  "
        val (full, _) = drawFrom(vocab)
        out.appendLine("$indent\"stablehlo.return\"($full) : ($tNi) -> ()")
        out.appendLine("$step}, {")
        out.appendLine("$indent\"stablehlo.return\"($fast) : ($tNi) -> ()")
        out.appendLine("$step}) : (${t("i1")}) -> $tNi")
    }

    /**
     * MOE_EXPERTS. The routing per row is a softmax and a stable descending
     * sort of the probabilities (so equal values keep the lower expert
     * first, as the interpreter does); the first top_k are renormalized.
     * The R * top_k (row, expert) pairs are then sorted by expert and cut
     * into tiles of at most [tile] pairs of one expert, and a
     * `stablehlo.while` over the tiles runs, per tile:
     * ```
     *   rows = the tile's rows of x                       [tile, H]
     *   gu   = rows · gateUp[e]ᵀ                           [tile, 2I]
     *   y    = (silu(g) * u) · down[e]ᵀ, times the weights [tile, H]
     *   out  = scatter-add y at the tile's rows
     * ```
     * NemoChonk's squared-ReLU experts ([MoeExpertsAttrs.SQUARED_RELU_CLAMPED])
     * are up-only (`gateUp [E, I, H]`, `gu [tile, I]`) and the activation is
     * `relu(clamp·tanh(gu/clamp))²`.
     * so an expert's weights are read once per tile of its rows. The
     * counts and offsets per expert are exact sums of small integers, taken
     * as f32 dots against triangular matrices.
     */
    private fun emitMoeExperts(step: String, name: String, ops: List<String>, node: DxirOp) {
        val p = MoeExpertsAttrs.parse(node, "StablehloEmitter")
        val r = p.rows; val h = p.hidden; val e = p.experts; val inter = p.intermediate; val k = p.topK
        // The router's width (every expert; more than e when the op holds a slice of them).
        val eR = p.routedExperts
        val biasAt = ops.size - 1 - if (p.expertParallel) 1 else 0
        val pairs = r * k
        val tile = run {
            var t = 4
            while (t < 64 && t < (pairs + e - 1) / e) t *= 2
            t
        }
        val xT = node.operands[0].type
        val wdt = xT.dtype
        val q = p.quantized
        val dnIdx = MoeExpertsAttrs.downIndex(p)
        val guT = node.operands[2].type
        val dnT = node.operands[dnIdx].type
        val cdt = guT.dtype // the stored weights: wdt, or int8 / e4m3fn codes
        val guS = if (q) ops[3] else null
        val dnS = if (q) ops[5] else null
        val f32 = io.tlaloc.core.F32
        val i32 = io.tlaloc.core.I32
        val idxS = "tensor<i32>"
        val fS = "tensor<f32>"
        val dotAlg = if (wdt == f32) F32_DOT_ALGORITHM else ""
        fun ty(vararg dims: Int, d: io.tlaloc.core.DType = f32) = DxirType(d, dims.toList())
        fun v(text: String): String = synth().also { out.appendLine("$step$it = $text") }
        fun ic(c: Int) = v("stablehlo.constant dense<$c> : $idxS")
        fun fc(c: String) = v("stablehlo.constant dense<$c> : $fS")
        fun bc(x: String, xt: DxirType, dims: List<Int>, to: DxirType) =
            v("stablehlo.broadcast_in_dim $x, dims = [${dims.joinToString(", ")}] : (${xt.toMlir()}) -> ${to.toMlir()}")

        // Routing: softmax, the top_k (the order a stable descending sort gives), renormalized.
        val tRE = ty(r, eR)
        val tR = ty(r)
        val tREi = ty(r, eR, d = i32)
        val iotaE = v("stablehlo.iota dim = 1 : ${tREi.toMlir()}")
        val tRK = ty(r, k)
        val tRKi = ty(r, k, d = i32)
        /**
         * The top [k] of each row of [sel] without a sort: k rounds of a row max, the lowest
         * expert holding it (so ties go to the lower id, as a stable descending sort orders
         * them) and a mask; [vals] at the chosen experts. A sort over e experts is a bitonic
         * network of log2(e)^2 / 2 stages; k rounds are 5 k elementwise and reduce ops.
         */
        fun topKRows(sel: String, vals: String): Pair<String, String> {
            val tR1i = ty(r, 1, d = i32)
            val tR1 = ty(r, 1)
            val pE = "tensor<${r}x${eR}xi1>"
            val tRi = ty(r, d = i32)
            val negInf = bc(fc(negInfLiteral(f32)), ty(), emptyList(), tRE)
            val zeros = bc(fc("0.0"), ty(), emptyList(), tRE)
            val beyond = bc(ic(eR), ty(d = i32), emptyList(), tREi)
            var cur = sel
            val ids = ArrayList<String>()
            val got = ArrayList<String>()
            for (j in 0 until k) {
                val m = v("stablehlo.reduce($cur init: ${fc(negInfLiteral(f32))}) applies stablehlo.maximum across dimensions = [1] : (${tRE.toMlir()}, $fS) -> ${tR.toMlir()}")
                val atMax = v("stablehlo.compare EQ, $cur, ${bc(m, tR, listOf(0), tRE)}, FLOAT : (${tRE.toMlir()}, ${tRE.toMlir()}) -> $pE")
                val cand = v("stablehlo.select $atMax, $iotaE, $beyond : $pE, ${tREi.toMlir()}")
                val id = v("stablehlo.reduce($cand init: ${ic(eR)}) applies stablehlo.minimum across dimensions = [1] : (${tREi.toMlir()}, $idxS) -> ${tRi.toMlir()}")
                val hit = v("stablehlo.compare EQ, $iotaE, ${bc(id, tRi, listOf(0), tREi)}, SIGNED : (${tREi.toMlir()}, ${tREi.toMlir()}) -> $pE")
                val picked = v("stablehlo.select $hit, $vals, $zeros : $pE, ${tRE.toMlir()}")
                val value = v("stablehlo.reduce($picked init: ${fc("0.0")}) applies stablehlo.add across dimensions = [1] : (${tRE.toMlir()}, $fS) -> ${tR.toMlir()}")
                ids += v("stablehlo.reshape $id : (${tRi.toMlir()}) -> ${tR1i.toMlir()}")
                got += v("stablehlo.reshape $value : (${tR.toMlir()}) -> ${tR1.toMlir()}")
                if (j + 1 < k) cur = v("stablehlo.select $hit, $negInf, $cur : $pE, ${tRE.toMlir()}")
            }
            fun cat(xs: List<String>, from: DxirType, to: DxirType) = if (xs.size == 1) xs[0] else
                v("stablehlo.concatenate ${xs.joinToString(", ")}, dim = 1 : (${xs.joinToString(", ") { from.toMlir() }}) -> ${to.toMlir()}")
            return cat(ids, tR1i, tRKi) to cat(got, tR1, tRK)
        }
        var topi: String
        var wts: String
        if (p.routeKernel) {
            // The CUDA kernel tlaloc_moe_route (triton/kernels/moe_route.cu): one warp per row, the
            // same choice and weights as the sort below.
            val res = synth()
            val operands = listOf(ops[1]) + if (p.sigmoidBias) listOf(ops[biasAt]) else emptyList()
            val operandTypes = listOf(tRE.toMlir()) + if (p.sigmoidBias) listOf(ty(eR).toMlir()) else emptyList()
            val config = if (p.sigmoidBias) {
                "sigmoid = 1 : i32, routed_scale = ${p.routedScale.toFloat()} : f32"
            } else {
                "sigmoid = 0 : i32"
            }
            out.appendLine(
                "$step$res:2 = stablehlo.custom_call @tlaloc_moe_route(${operands.joinToString(", ")}) " +
                    "{api_version = 4 : i32, backend_config = {$config}, has_side_effect = false, " +
                    "${rowMajorLayouts(listOf(2) + if (p.sigmoidBias) listOf(1) else emptyList(), listOf(2, 2))}} : " +
                    "(${operandTypes.joinToString(", ")}) -> (${tRKi.toMlir()}, ${tRK.toMlir()})",
            )
            topi = "$res#0"
            wts = "$res#1"
        } else if (p.sigmoidBias) {
            // Sigmoid routing: choose by sigmoid + bias (lower expert first on ties), weigh by the
            // sigmoid, normalized (+ 1e-20) and scaled.
            val probs = v("stablehlo.logistic ${ops[1]} : ${tRE.toMlir()}")
            val biasOp = ops[biasAt]
            val sel = v("stablehlo.add $probs, ${bc(biasOp, ty(eR), listOf(1), tRE)} : ${tRE.toMlir()}")
            val (ti, topv) = topKRows(sel, probs)
            topi = ti
            val tsum = v("stablehlo.reduce($topv init: ${fc("0.0")}) applies stablehlo.add across dimensions = [1] : (${tRK.toMlir()}, $fS) -> ${tR.toMlir()}")
            val den = v("stablehlo.add $tsum, ${bc(fc("1.0E-20"), ty(), emptyList(), tR)} : ${tR.toMlir()}")
            val norm = v("stablehlo.divide $topv, ${bc(den, tR, listOf(0), tRK)} : ${tRK.toMlir()}")
            wts = v("stablehlo.multiply $norm, ${bc(fc(p.routedScale.toFloat().toString()), ty(), emptyList(), tRK)} : ${tRK.toMlir()}")
        } else if (p.logitBias) {
            // NemoChonk route_logit_space: select by logits + bias (logit space), weigh by the
            // UNBIASED sigmoid(logits) at the chosen ids, normalized (+ 1e-20) and scaled.
            val biasOp = ops[biasAt]
            val sel = v("stablehlo.add ${ops[1]}, ${bc(biasOp, ty(eR), listOf(1), tRE)} : ${tRE.toMlir()}")
            val probs = v("stablehlo.logistic ${ops[1]} : ${tRE.toMlir()}")
            val (ti, topv) = topKRows(sel, probs)
            topi = ti
            val tsum = v("stablehlo.reduce($topv init: ${fc("0.0")}) applies stablehlo.add across dimensions = [1] : (${tRK.toMlir()}, $fS) -> ${tR.toMlir()}")
            val den = v("stablehlo.add $tsum, ${bc(fc("1.0E-20"), ty(), emptyList(), tR)} : ${tR.toMlir()}")
            val norm = v("stablehlo.divide $topv, ${bc(den, tR, listOf(0), tRK)} : ${tRK.toMlir()}")
            wts = v("stablehlo.multiply $norm, ${bc(fc(p.routedScale.toFloat().toString()), ty(), emptyList(), tRK)} : ${tRK.toMlir()}")
        } else {
            val lmax = v("stablehlo.reduce(${ops[1]} init: ${fc(negInfLiteral(f32))}) applies stablehlo.maximum across dimensions = [1] : (${tRE.toMlir()}, $fS) -> ${tR.toMlir()}")
            val shifted = v("stablehlo.subtract ${ops[1]}, ${bc(lmax, tR, listOf(0), tRE)} : ${tRE.toMlir()}")
            val ex = v("stablehlo.exponential $shifted : ${tRE.toMlir()}")
            val esum = v("stablehlo.reduce($ex init: ${fc("0.0")}) applies stablehlo.add across dimensions = [1] : (${tRE.toMlir()}, $fS) -> ${tR.toMlir()}")
            val probs = v("stablehlo.divide $ex, ${bc(esum, tR, listOf(0), tRE)} : ${tRE.toMlir()}")
            val (ti, topv) = topKRows(probs, probs)
            topi = ti
            val tsum = v("stablehlo.reduce($topv init: ${fc("0.0")}) applies stablehlo.add across dimensions = [1] : (${tRK.toMlir()}, $fS) -> ${tR.toMlir()}")
            wts = v("stablehlo.divide $topv, ${bc(tsum, tR, listOf(0), tRK)} : ${tRK.toMlir()}")
        }
        if (p.expertParallel) {
            // The chosen experts as this op's local indices; one it does not hold weighs 0 (and
            // reads local expert 0, so every lowering below sees indices in range).
            val off = v("stablehlo.reshape ${ops.last()} : (tensor<1xi32>) -> $idxS")
            val local = v("stablehlo.subtract $topi, ${bc(off, ty(d = i32), emptyList(), tRKi)} : ${tRKi.toMlir()}")
            val pK = "tensor<${r}x${k}xi1>"
            val ge = v("stablehlo.compare GE, $local, ${bc(ic(0), ty(d = i32), emptyList(), tRKi)}, SIGNED : (${tRKi.toMlir()}, ${tRKi.toMlir()}) -> $pK")
            val lt = v("stablehlo.compare LT, $local, ${bc(ic(e), ty(d = i32), emptyList(), tRKi)}, SIGNED : (${tRKi.toMlir()}, ${tRKi.toMlir()}) -> $pK")
            val held = v("stablehlo.and $ge, $lt : $pK")
            topi = v("stablehlo.select $held, $local, ${bc(ic(0), ty(d = i32), emptyList(), tRKi)} : $pK, ${tRKi.toMlir()}")
            wts = v("stablehlo.select $held, $wts, ${bc(fc("0.0"), ty(), emptyList(), tRK)} : $pK, ${tRK.toMlir()}")
        }
        // The expert operands, without a sigmoid/logit-bias routing's bias or an expert-parallel offset.
        val tail = (if (p.sigmoidBias || p.logitBias) 1 else 0) + (if (p.expertParallel) 1 else 0)
        val expertOps = ops.dropLast(tail)
        val expertNodes = node.operands.dropLast(tail)

        // NemoChonk's squared-ReLU experts lower via the gathered, while-loop and ragged-dot
        // forms (up-only gateUp, relu(clamp·tanh(x/clamp))²); the NVFP4 kernel still computes
        // silu(g)*u — refuse it rather than emit the wrong activation (the MXFP4→NVFP4
        // conversion is NemoChonk checklist item 5).
        if (p.squaredReluClamp != null && p.nvfp4) {
            throw IllegalArgumentException(
                "MOE_EXPERTS activation=squared_relu_clamped does not lower via the NVFP4 kernel yet " +
                    "(NemoChonk checklist item 5); got nvfp4=${p.nvfp4}.",
            )
        }

        if (p.nvfp4) {
            // The CUDA kernel tlaloc_moe_fp4 (triton/kernels/moe_fp4.cu): each expert used read once per 8 of its rows.
            val scratchT = "tensor<${MoeExpertsAttrs.nvfp4ScratchBytes(p)}xui8>"
            val operandTypes = listOf(xT.toMlir(), tRKi.toMlir(), tRK.toMlir()) + expertNodes.drop(2).map { it.type.toMlir() }
            val res = synth()
            out.appendLine(
                "$step$res:2 = stablehlo.custom_call @tlaloc_moe_fp4(${ops[0]}, $topi, $wts, ${expertOps.drop(2).joinToString(", ")}) " +
                    "{api_version = 4 : i32, backend_config = {${if (p.actFp4) "act_fp4 = 1 : i32" else ""}}, has_side_effect = false, " +
                    "${rowMajorLayouts(listOf(xT.rank, 2, 2) + expertNodes.drop(2).map { it.type.rank }, listOf(node.type.rank, 1))}} : " +
                    "(${operandTypes.joinToString(", ")}) -> (${node.type.toMlir()}, $scratchT)",
            )
            out.appendLine("$step$name = stablehlo.reshape $res#0 : (${node.type.toMlir()}) -> ${node.type.toMlir()}")
            return
        }
        if (p.raggedDot) {
            emitMoeExpertsRagged(step, ops, node, p, topi, wts)
            return
        }
        val tP = ty(pairs)
        val tPi = ty(pairs, d = i32)
        if (pairs <= MOE_GATHER_PAIRS) {
            emitMoeExpertsGathered(step, ops, node, p, topi, wts)
            return
        }
        // The pairs, sorted by expert (stable: rows ascending within an expert).
        val pe = v("stablehlo.reshape $topi : (${tRKi.toMlir()}) -> ${tPi.toMlir()}")
        val pw = v("stablehlo.reshape $wts : (${tRK.toMlir()}) -> ${tP.toMlir()}")
        val prow = v("stablehlo.reshape ${v("stablehlo.iota dim = 0 : ${tRKi.toMlir()}")} : (${tRKi.toMlir()}) -> ${tPi.toMlir()}")
        val ps = synth()
        run {
            val a = List(6) { synth() }
            out.appendLine("$step$ps:3 = \"stablehlo.sort\"($pe, $prow, $pw) <{dimension = 0 : i64, is_stable = true}> ({")
            out.appendLine("$step  ^bb0(${a[0]}: $idxS, ${a[1]}: $idxS, ${a[2]}: $idxS, ${a[3]}: $idxS, ${a[4]}: $fS, ${a[5]}: $fS):")
            val cmp = synth()
            out.appendLine("$step    $cmp = stablehlo.compare LT, ${a[0]}, ${a[1]}, SIGNED : ($idxS, $idxS) -> tensor<i1>")
            out.appendLine("$step    stablehlo.return $cmp : tensor<i1>")
            out.appendLine("$step}) : (${tPi.toMlir()}, ${tPi.toMlir()}, ${tP.toMlir()}) -> (${tPi.toMlir()}, ${tPi.toMlir()}, ${tP.toMlir()})")
        }
        // Pairs per expert, their offsets, tiles per expert and the tiles' offsets.
        val tEP = ty(e, pairs, d = i32)
        val tEPp = ty(e, pairs, d = io.tlaloc.core.Bool)
        val tEi = ty(e, d = i32)
        val tE = ty(e)
        val seB = bc("$ps#0", tPi, listOf(1), tEP)
        val eIota = v("stablehlo.iota dim = 0 : ${tEP.toMlir()}")
        val hit = v("stablehlo.compare EQ, $seB, $eIota, SIGNED : (${tEP.toMlir()}, ${tEP.toMlir()}) -> ${tEPp.toMlir()}")
        val hitI = v("stablehlo.select $hit, ${bc(ic(1), ty(d = i32), emptyList(), tEP)}, ${bc(ic(0), ty(d = i32), emptyList(), tEP)} : ${tEPp.toMlir()}, ${tEP.toMlir()}")
        val counts = v("stablehlo.reduce($hitI init: ${ic(0)}) applies stablehlo.add across dimensions = [1] : (${tEP.toMlir()}, $idxS) -> ${tEi.toMlir()}")
        val tEE = ty(e, e)
        val tEEi = ty(e, e, d = i32)
        val before = run {
            val ri = v("stablehlo.iota dim = 0 : ${tEEi.toMlir()}")
            val ci = v("stablehlo.iota dim = 1 : ${tEEi.toMlir()}")
            val lt = v("stablehlo.compare LT, $ri, $ci, SIGNED : (${tEEi.toMlir()}, ${tEEi.toMlir()}) -> ${ty(e, e, d = io.tlaloc.core.Bool).toMlir()}")
            v("stablehlo.select $lt, ${bc(fc("1.0"), ty(), emptyList(), tEE)}, ${bc(fc("0.0"), ty(), emptyList(), tEE)} : ${ty(e, e, d = io.tlaloc.core.Bool).toMlir()}, ${tEE.toMlir()}")
        }
        fun exclusiveSum(c: String): String {
            val cf = v("stablehlo.convert $c : (${tEi.toMlir()}) -> ${tE.toMlir()}")
            val sf = v("stablehlo.dot_general $cf, $before, contracting_dims = [0] x [0], precision = [HIGHEST, HIGHEST] : (${tE.toMlir()}, ${tEE.toMlir()}) -> ${tE.toMlir()}")
            return v("stablehlo.convert $sf : (${tE.toMlir()}) -> ${tEi.toMlir()}")
        }
        val offsets = exclusiveSum(counts)
        val tiles = v("stablehlo.divide ${v("stablehlo.add $counts, ${bc(ic(tile - 1), ty(d = i32), emptyList(), tEi)} : ${tEi.toMlir()}")}, ${bc(ic(tile), ty(d = i32), emptyList(), tEi)} : ${tEi.toMlir()}")
        val tileOff = exclusiveSum(tiles)
        val total = v("stablehlo.reduce($tiles init: ${ic(0)}) applies stablehlo.add across dimensions = [0] : (${tEi.toMlir()}, $idxS) -> $idxS")
        // Rows and weights in expert order, padded by one tile so a tile never reads past the end.
        val tPp = ty(pairs + tile)
        val tPpi = ty(pairs + tile, d = i32)
        val rowsP = v("stablehlo.pad $ps#1, ${ic(0)}, low = [0], high = [$tile], interior = [0] : (${tPi.toMlir()}, $idxS) -> ${tPpi.toMlir()}")
        val wP = v("stablehlo.pad $ps#2, ${fc("0.0")}, low = [0], high = [$tile], interior = [0] : (${tP.toMlir()}, $fS) -> ${tPp.toMlir()}")

        val tRH = ty(r, h)
        val out0 = bc(fc("0.0"), ty(), emptyList(), tRH)
        // Squared-ReLU experts are up-only: the gateUp scale table is [E, I], not [E, 2I].
        val guST = ty(e, if (p.squaredReluClamp != null) inter else 2 * inter)
        val dnST = ty(e, h)
        val carried = listOf(
            idxS, idxS, tRH.toMlir(), tPpi.toMlir(), tPp.toMlir(), tEi.toMlir(), tEi.toMlir(), tEi.toMlir(), tEi.toMlir(),
            xT.toMlir(), guT.toMlir(), dnT.toMlir(),
        ) + if (q) listOf(guST.toMlir(), dnST.toMlir()) else emptyList()
        val typesStr = carried.joinToString(", ")
        val loop = synth()
        out.appendLine(
            "$step$loop:${carried.size} = \"stablehlo.while\"(${ic(0)}, $total, $out0, $rowsP, $wP, $offsets, $counts, $tileOff, $tiles, " +
                "${ops[0]}, ${ops[2]}, ${ops[dnIdx]}" + (if (q) ", $guS, $dnS" else "") + ") ({",
        )
        val inner = "$step    "
        fun iv(text: String): String = synth().also { out.appendLine("$inner$it = $text") }
        fun iic(c: Int) = iv("stablehlo.constant dense<$c> : $idxS")
        run {
            val a = List(carried.size) { synth() }
            out.appendLine("$step  ^bb0(${a.indices.joinToString(", ") { "${a[it]}: ${carried[it]}" }}):")
            val cnd = iv("stablehlo.compare LT, ${a[0]}, ${a[1]}, SIGNED : ($idxS, $idxS) -> tensor<i1>")
            out.appendLine("$inner\"stablehlo.return\"($cnd) : (tensor<i1>) -> ()")
        }
        out.appendLine("$step}, {")
        run {
            val a = List(carried.size) { synth() }
            val (t, tot, acc, rws) = a
            val wv = a[4]; val off = a[5]; val cnt = a[6]; val toff = a[7]; val tls = a[8]
            val xa = a[9]; val gua = a[10]; val dna = a[11]
            val gusa = if (q) a[12] else null; val dnsa = if (q) a[13] else null
            /** Row [ex] of a per-expert scale table [E, n], broadcast over the tile's rows. */
            fun scaleRow(table: String, n: Int, expert: String): String {
                val tbl = ty(e, n)
                val sl = iv("stablehlo.dynamic_slice $table, $expert, ${iic(0)}, sizes = [1, $n] : (${tbl.toMlir()}, $idxS, $idxS) -> ${ty(1, n).toMlir()}")
                val row = iv("stablehlo.reshape $sl : (${ty(1, n).toMlir()}) -> ${ty(n).toMlir()}")
                return iv("stablehlo.broadcast_in_dim $row, dims = [1] : (${ty(n).toMlir()}) -> ${ty(tile, n).toMlir()}")
            }
            out.appendLine("$step  ^bb0(${a.indices.joinToString(", ") { "${a[it]}: ${carried[it]}" }}):")
            fun ibc(x: String, xt: DxirType, dims: List<Int>, to: DxirType) =
                iv("stablehlo.broadcast_in_dim $x, dims = [${dims.joinToString(", ")}] : (${xt.toMlir()}) -> ${to.toMlir()}")
            // This tile's expert: the last expert with tiles whose first tile is at or before t.
            val tB = ibc(t, ty(d = i32), emptyList(), tEi)
            val le = iv("stablehlo.compare LE, $toff, $tB, SIGNED : (${tEi.toMlir()}, ${tEi.toMlir()}) -> ${ty(e, d = io.tlaloc.core.Bool).toMlir()}")
            val has = iv("stablehlo.compare GT, $tls, ${ibc(iic(0), ty(d = i32), emptyList(), tEi)}, SIGNED : (${tEi.toMlir()}, ${tEi.toMlir()}) -> ${ty(e, d = io.tlaloc.core.Bool).toMlir()}")
            val both = iv("stablehlo.and $le, $has : ${ty(e, d = io.tlaloc.core.Bool).toMlir()}")
            val eI = iv("stablehlo.iota dim = 0 : ${tEi.toMlir()}")
            val cand = iv("stablehlo.select $both, $eI, ${ibc(iic(-1), ty(d = i32), emptyList(), tEi)} : ${ty(e, d = io.tlaloc.core.Bool).toMlir()}, ${tEi.toMlir()}")
            val ex = iv("stablehlo.reduce($cand init: ${iic(-1)}) applies stablehlo.maximum across dimensions = [0] : (${tEi.toMlir()}, $idxS) -> $idxS")
            fun pick(vec: String): String {
                val sl = iv("stablehlo.dynamic_slice $vec, $ex, sizes = [1] : (${tEi.toMlir()}, $idxS) -> tensor<1xi32>")
                return iv("stablehlo.reshape $sl : (tensor<1xi32>) -> $idxS")
            }
            val j = iv("stablehlo.subtract $t, ${pick(toff)} : $idxS")
            val jt = iv("stablehlo.multiply $j, ${iic(tile)} : $idxS")
            val start = iv("stablehlo.add ${pick(off)}, $jt : $idxS")
            val n = iv("stablehlo.minimum ${iic(tile)}, ${iv("stablehlo.subtract ${pick(cnt)}, $jt : $idxS")} : $idxS")
            val tT = ty(tile)
            val tTi = ty(tile, d = i32)
            val rows = iv("stablehlo.dynamic_slice $rws, $start, sizes = [$tile] : (${tPpi.toMlir()}, $idxS) -> ${tTi.toMlir()}")
            val wr = iv("stablehlo.dynamic_slice $wv, $start, sizes = [$tile] : (${tPp.toMlir()}, $idxS) -> ${tT.toMlir()}")
            val valid = iv("stablehlo.compare LT, ${iv("stablehlo.iota dim = 0 : ${tTi.toMlir()}")}, ${ibc(n, ty(d = i32), emptyList(), tTi)}, SIGNED : (${tTi.toMlir()}, ${tTi.toMlir()}) -> ${ty(tile, d = io.tlaloc.core.Bool).toMlir()}")
            val wm = iv("stablehlo.select $valid, $wr, ${ibc(iv("stablehlo.constant dense<0.0> : $fS"), ty(), emptyList(), tT)} : ${ty(tile, d = io.tlaloc.core.Bool).toMlir()}, ${tT.toMlir()}")
            val xsT = ty(tile, h, d = wdt)
            val xs = synth()
            out.appendLine(
                "$inner$xs = \"stablehlo.gather\"($xa, $rows) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], " +
                    "collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, $h>}> " +
                    ": (${xT.toMlir()}, ${tTi.toMlir()}) -> ${xsT.toMlir()}",
            )
            val z = iic(0)
            // NemoChonk's squared-ReLU experts are up-only [E, I, H]; SwiGLU's gateUp [E, 2I, H].
            val guWidth = if (p.squaredReluClamp != null) inter else 2 * inter
            val weC = ty(guWidth, h, d = cdt)
            val weT = ty(guWidth, h, d = wdt)
            var we = iv("stablehlo.reshape ${iv("stablehlo.dynamic_slice $gua, $ex, $z, $z, sizes = [1, $guWidth, $h] : (${guT.toMlir()}, $idxS, $idxS, $idxS) -> ${ty(1, guWidth, h, d = cdt).toMlir()}")} : (${ty(1, guWidth, h, d = cdt).toMlir()}) -> ${weC.toMlir()}")
            if (cdt != wdt) we = iv("stablehlo.convert $we : (${weC.toMlir()}) -> ${weT.toMlir()}")
            val tGU = ty(tile, guWidth)
            var gu = iv("stablehlo.dot_general $xs, $we, contracting_dims = [1] x [1]$dotAlg : (${xsT.toMlir()}, ${weT.toMlir()}) -> ${tGU.toMlir()}")
            if (q) gu = iv("stablehlo.multiply $gu, ${scaleRow(gusa!!, guWidth, ex)} : ${tGU.toMlir()}")
            val tI = ty(tile, inter)
            var act = if (p.squaredReluClamp != null) {
                // relu(clamp·tanh(gu/clamp))² (gu is the up projection, [tile, I]).
                fun splat(lit: String): String =
                    iv("stablehlo.broadcast_in_dim ${iv("stablehlo.constant dense<$lit> : $fS")}, dims = [] : ($fS) -> ${tI.toMlir()}")
                val cB = splat(p.squaredReluClamp!!.toFloat().toString())
                val scaled = iv("stablehlo.divide $gu, $cB : ${tI.toMlir()}")
                val th = iv("stablehlo.tanh $scaled : ${tI.toMlir()}")
                val clamped = iv("stablehlo.multiply $cB, $th : ${tI.toMlir()}")
                val relu = iv("stablehlo.maximum $clamped, ${splat("0.0")} : ${tI.toMlir()}")
                iv("stablehlo.multiply $relu, $relu : ${tI.toMlir()}")
            } else {
                val g = iv("stablehlo.slice $gu [0:$tile, 0:$inter] : (${tGU.toMlir()}) -> ${tI.toMlir()}")
                val u = iv("stablehlo.slice $gu [0:$tile, $inter:${2 * inter}] : (${tGU.toMlir()}) -> ${tI.toMlir()}")
                val silu = iv("stablehlo.multiply $g, ${iv("stablehlo.logistic $g : ${tI.toMlir()}")} : ${tI.toMlir()}")
                iv("stablehlo.multiply $silu, $u : ${tI.toMlir()}")
            }
            val actT = ty(tile, inter, d = wdt)
            if (wdt != f32) act = iv("stablehlo.convert $act : (${tI.toMlir()}) -> ${actT.toMlir()}")
            val wdC = ty(h, inter, d = cdt)
            val wdT = ty(h, inter, d = wdt)
            var wd = iv("stablehlo.reshape ${iv("stablehlo.dynamic_slice $dna, $ex, $z, $z, sizes = [1, $h, $inter] : (${dnT.toMlir()}, $idxS, $idxS, $idxS) -> ${ty(1, h, inter, d = cdt).toMlir()}")} : (${ty(1, h, inter, d = cdt).toMlir()}) -> ${wdC.toMlir()}")
            if (cdt != wdt) wd = iv("stablehlo.convert $wd : (${wdC.toMlir()}) -> ${wdT.toMlir()}")
            val tTH = ty(tile, h)
            var yt = iv("stablehlo.dot_general $act, $wd, contracting_dims = [1] x [1]$dotAlg : (${actT.toMlir()}, ${wdT.toMlir()}) -> ${tTH.toMlir()}")
            if (q) yt = iv("stablehlo.multiply $yt, ${scaleRow(dnsa!!, h, ex)} : ${tTH.toMlir()}")
            val yw = iv("stablehlo.multiply $yt, ${ibc(wm, tT, listOf(0), tTH)} : ${tTH.toMlir()}")
            val accNext = synth()
            run {
                val c0 = synth(); val c1 = synth()
                out.appendLine(
                    "$inner$accNext = \"stablehlo.scatter\"($acc, $rows, $yw) <{scatter_dimension_numbers = #stablehlo.scatter<" +
                        "update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, " +
                        "unique_indices = false}> ({",
                )
                out.appendLine("$inner ^bb0($c0: $fS, $c1: $fS):")
                val sum = synth()
                out.appendLine("$inner   $sum = stablehlo.add $c0, $c1 : $fS")
                out.appendLine("$inner   stablehlo.return $sum : $fS")
                out.appendLine("$inner }) : (${tRH.toMlir()}, ${tTi.toMlir()}, ${tTH.toMlir()}) -> ${tRH.toMlir()}")
            }
            val tNext = iv("stablehlo.add $t, ${iic(1)} : $idxS")
            out.appendLine("$inner\"stablehlo.return\"($tNext, $tot, $accNext, ${a.drop(3).joinToString(", ")}) : ($typesStr) -> ()")
        }
        out.appendLine("$step}) : ($typesStr) -> ($typesStr)")
        ssa[node.id] = listOf("$loop#2")
    }

    /**
     * MOE_EXPERTS as two `chlo.ragged_dot`s (attribute `lowering = "ragged_dot"`), the form
     * TorchTPU sends XLA:TPU for its grouped matmul. The (row, expert) pairs are sorted by
     * expert (stable), the group sizes are the pairs per expert, and the sorted rows, padded
     * with weight-0 rows to a multiple of [MoeExpertsAttrs.RAGGED_ROW_MULTIPLE], go through
     * ```
     *   gu  = ragged_dot(x[rows], gateUp)       [P, 2I]   (contract H with gateUp's dim 2)
     *   y   = ragged_dot(silu(g) * u, down)     [P, H]    (contract I with down's dim 2)
     *   out = scatter-add w * y at the rows     [R, H]
     * ```
     * Rows past the group sizes' sum come out of a ragged dot as zero. f32 weights are taken at
     * HIGHEST precision, narrower ones at DEFAULT, products summed in f32 either way.
     */
    private fun emitMoeExpertsRagged(
        step: String,
        ops: List<String>,
        node: DxirOp,
        p: MoeExpertsAttrs.Parsed,
        topi: String,
        wts: String,
    ) {
        val r = p.rows; val h = p.hidden; val e = p.experts; val inter = p.intermediate; val k = p.topK
        val pairs = r * k
        val m = MoeExpertsAttrs.RAGGED_ROW_MULTIPLE
        val padded = (pairs + m - 1) / m * m
        val xT = node.operands[0].type
        val wdt = xT.dtype
        val f32 = io.tlaloc.core.F32
        val i32 = io.tlaloc.core.I32
        val idxS = "tensor<i32>"
        val fS = "tensor<f32>"
        fun ty(vararg dims: Int, d: io.tlaloc.core.DType = f32) = DxirType(d, dims.toList())
        fun v(text: String): String = synth().also { out.appendLine("$step$it = $text") }
        fun ic(c: Int) = v("stablehlo.constant dense<$c> : $idxS")
        fun fc(c: String) = v("stablehlo.constant dense<$c> : $fS")
        fun bc(x: String, xt: DxirType, dims: List<Int>, to: DxirType) =
            v("stablehlo.broadcast_in_dim $x, dims = [${dims.joinToString(", ")}] : (${xt.toMlir()}) -> ${to.toMlir()}")
        val tRKi = ty(r, k, d = i32)
        val tRK = ty(r, k)
        val tP = ty(pairs)
        val tPi = ty(pairs, d = i32)
        val pe = v("stablehlo.reshape $topi : (${tRKi.toMlir()}) -> ${tPi.toMlir()}")
        val pw = v("stablehlo.reshape $wts : (${tRK.toMlir()}) -> ${tP.toMlir()}")
        val prow = v("stablehlo.reshape ${v("stablehlo.iota dim = 0 : ${tRKi.toMlir()}")} : (${tRKi.toMlir()}) -> ${tPi.toMlir()}")
        val ps = synth()
        run {
            val a = List(6) { synth() }
            out.appendLine("$step$ps:3 = \"stablehlo.sort\"($pe, $prow, $pw) <{dimension = 0 : i64, is_stable = true}> ({")
            out.appendLine("$step  ^bb0(${a[0]}: $idxS, ${a[1]}: $idxS, ${a[2]}: $idxS, ${a[3]}: $idxS, ${a[4]}: $fS, ${a[5]}: $fS):")
            val cmp = synth()
            out.appendLine("$step    $cmp = stablehlo.compare LT, ${a[0]}, ${a[1]}, SIGNED : ($idxS, $idxS) -> tensor<i1>")
            out.appendLine("$step    stablehlo.return $cmp : tensor<i1>")
            out.appendLine("$step}) : (${tPi.toMlir()}, ${tPi.toMlir()}, ${tP.toMlir()}) -> (${tPi.toMlir()}, ${tPi.toMlir()}, ${tP.toMlir()})")
        }
        val tEP = ty(e, pairs, d = i32)
        val tEPp = ty(e, pairs, d = io.tlaloc.core.Bool)
        val tEi = ty(e, d = i32)
        val hit = v(
            "stablehlo.compare EQ, ${bc("$ps#0", tPi, listOf(1), tEP)}, ${v("stablehlo.iota dim = 0 : ${tEP.toMlir()}")}, SIGNED : " +
                "(${tEP.toMlir()}, ${tEP.toMlir()}) -> ${tEPp.toMlir()}",
        )
        val hitI = v("stablehlo.select $hit, ${bc(ic(1), ty(d = i32), emptyList(), tEP)}, ${bc(ic(0), ty(d = i32), emptyList(), tEP)} : ${tEPp.toMlir()}, ${tEP.toMlir()}")
        val sizes = v("stablehlo.reduce($hitI init: ${ic(0)}) applies stablehlo.add across dimensions = [1] : (${tEP.toMlir()}, $idxS) -> ${tEi.toMlir()}")
        val tQ = ty(padded)
        val tQi = ty(padded, d = i32)
        val rows = v("stablehlo.pad $ps#1, ${ic(0)}, low = [0], high = [${padded - pairs}], interior = [0] : (${tPi.toMlir()}, $idxS) -> ${tQi.toMlir()}")
        val wq = v("stablehlo.pad $ps#2, ${fc("0.0")}, low = [0], high = [${padded - pairs}], interior = [0] : (${tP.toMlir()}, $fS) -> ${tQ.toMlir()}")
        val xsT = ty(padded, h, d = wdt)
        val precision = if (wdt == f32) "HIGHEST" else "DEFAULT"
        // One-hot permute: oh[q, row] = 1 where pair q (in expert order) reads row; padding pairs none.
        val oh: String? = if (p.oneHotPermute) {
            val tQR = ty(padded, r, d = i32)
            val pQR = "tensor<${padded}x${r}xi1>"
            val rowsBc = bc(rows, tQi, listOf(0), tQR)
            val isRow = v("stablehlo.compare EQ, $rowsBc, ${v("stablehlo.iota dim = 1 : ${tQR.toMlir()}")}, SIGNED : (${tQR.toMlir()}, ${tQR.toMlir()}) -> $pQR")
            val real = v("stablehlo.compare LT, ${v("stablehlo.iota dim = 0 : ${tQR.toMlir()}")}, ${bc(ic(pairs), ty(d = i32), emptyList(), tQR)}, SIGNED : (${tQR.toMlir()}, ${tQR.toMlir()}) -> $pQR")
            val both = v("stablehlo.and $isRow, $real : $pQR")
            val tQRf = ty(padded, r)
            v("stablehlo.select $both, ${bc(fc("1.0"), ty(), emptyList(), tQRf)}, ${bc(fc("0.0"), ty(), emptyList(), tQRf)} : $pQR, ${tQRf.toMlir()}")
        } else {
            null
        }
        val xs = if (oh != null) {
            val tQRf = ty(padded, r)
            val ohW = if (wdt == f32) oh else v("stablehlo.convert $oh : (${tQRf.toMlir()}) -> ${ty(padded, r, d = wdt).toMlir()}")
            val dotAlg = if (wdt == f32) F32_DOT_ALGORITHM else ""
            val xsf = v(
                "stablehlo.dot_general $ohW, ${ops[0]}, contracting_dims = [1] x [0]$dotAlg : " +
                    "(${ty(padded, r, d = wdt).toMlir()}, ${xT.toMlir()}) -> ${ty(padded, h, d = wdt).toMlir()}",
            )
            xsf
        } else {
            val g = synth()
            out.appendLine(
                "$step$g = \"stablehlo.gather\"(${ops[0]}, $rows) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], " +
                    "collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, $h>}> " +
                    ": (${xT.toMlir()}, ${tQi.toMlir()}) -> ${xsT.toMlir()}",
            )
            g
        }
        fun raggedDot(lhs: String, lhsT: DxirType, rhs: String, rhsT: DxirType, outT: DxirType): String = v(
            "\"chlo.ragged_dot\"($lhs, $rhs, $sizes) <{precision_config = [#chlo<precision $precision>, #chlo<precision $precision>], " +
                "ragged_dot_dimension_numbers = #chlo.ragged_dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [2], " +
                "lhs_ragged_dimensions = [0], rhs_group_dimensions = [0]>}> : " +
                "(${lhsT.toMlir()}, ${rhsT.toMlir()}, ${tEi.toMlir()}) -> ${outT.toMlir()}",
        )
        // NemoChonk's squared-ReLU experts are up-only [E, I, H]; SwiGLU's gateUp [E, 2I, H].
        val guWidth = if (p.squaredReluClamp != null) inter else 2 * inter
        val tGU = ty(padded, guWidth)
        val gu = raggedDot(xs, xsT, ops[2], node.operands[2].type, tGU)
        val tI = ty(padded, inter)
        var act = if (p.squaredReluClamp != null) {
            // relu(clamp·tanh(gu/clamp))² (gu is the up projection, [padded, I]).
            fun splat(lit: String): String =
                v("stablehlo.broadcast_in_dim ${v("stablehlo.constant dense<$lit> : $fS")}, dims = [] : ($fS) -> ${tI.toMlir()}")
            val cB = splat(p.squaredReluClamp!!.toFloat().toString())
            val scaled = v("stablehlo.divide $gu, $cB : ${tI.toMlir()}")
            val th = v("stablehlo.tanh $scaled : ${tI.toMlir()}")
            val clamped = v("stablehlo.multiply $cB, $th : ${tI.toMlir()}")
            val relu = v("stablehlo.maximum $clamped, ${splat("0.0")} : ${tI.toMlir()}")
            v("stablehlo.multiply $relu, $relu : ${tI.toMlir()}")
        } else {
            val g = v("stablehlo.slice $gu [0:$padded, 0:$inter] : (${tGU.toMlir()}) -> ${tI.toMlir()}")
            val u = v("stablehlo.slice $gu [0:$padded, $inter:${2 * inter}] : (${tGU.toMlir()}) -> ${tI.toMlir()}")
            val silu = v("stablehlo.multiply $g, ${v("stablehlo.logistic $g : ${tI.toMlir()}")} : ${tI.toMlir()}")
            v("stablehlo.multiply $silu, $u : ${tI.toMlir()}")
        }
        val actT = ty(padded, inter, d = wdt)
        if (wdt != f32) act = v("stablehlo.convert $act : (${tI.toMlir()}) -> ${actT.toMlir()}")
        val dnIdx = MoeExpertsAttrs.downIndex(p)
        val tQH = ty(padded, h)
        val y = raggedDot(act, actT, ops[dnIdx], node.operands[dnIdx].type, tQH)
        val yw = v("stablehlo.multiply $y, ${bc(wq, tQ, listOf(0), tQH)} : ${tQH.toMlir()}")
        val tRH = ty(r, h)
        if (oh != null) {
            // out[row] = sum_q oh[q, row] yw[q]: the weighted results back to their rows.
            val res = v(
                "stablehlo.dot_general $oh, $yw, contracting_dims = [0] x [0]$F32_DOT_ALGORITHM : " +
                    "(${ty(padded, r).toMlir()}, ${tQH.toMlir()}) -> ${tRH.toMlir()}",
            )
            ssa[node.id] = listOf(res)
            return
        }
        val out0 = bc(fc("0.0"), ty(), emptyList(), tRH)
        val res = synth()
        val c0 = synth(); val c1 = synth(); val sum = synth()
        out.appendLine(
            "$step$res = \"stablehlo.scatter\"($out0, $rows, $yw) <{scatter_dimension_numbers = #stablehlo.scatter<" +
                "update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, " +
                "unique_indices = false}> ({",
        )
        out.appendLine("$step ^bb0($c0: $fS, $c1: $fS):")
        out.appendLine("$step   $sum = stablehlo.add $c0, $c1 : $fS")
        out.appendLine("$step   stablehlo.return $sum : $fS")
        out.appendLine("$step }) : (${tRH.toMlir()}, ${tQi.toMlir()}, ${tQH.toMlir()}) -> ${tRH.toMlir()}")
        ssa[node.id] = listOf(res)
    }

    /**
     * MOE_EXPERTS for a decode-sized block (at most [MOE_GATHER_PAIRS]
     * (row, expert) pairs): no loop. Each pair's expert weights are gathered,
     * multiplied into the pair's row and reduced, which XLA fuses into one
     * kernel per projection that reads each selected expert's weights once:
     * ```
     *   gu[p]  = sum_h gateUp[e_p][:, h] * x[row_p][h]       [P, 2I]
     *   y[p]   = sum_i down[e_p][:, i] * (silu(g) * u)[p][i]  [P, H]
     *   out[r] = sum_j w[r, j] * y[(r, j)]
     * ```
     * The products of bf16 values are exact in f32, so this sums the same
     * products as the dots of the loop form, in another order.
     */
    private fun emitMoeExpertsGathered(
        step: String,
        ops: List<String>,
        node: DxirOp,
        p: MoeExpertsAttrs.Parsed,
        topi: String,
        wts: String,
    ) {
        val r = p.rows; val h = p.hidden; val e = p.experts; val inter = p.intermediate; val k = p.topK
        val pairs = r * k
        val f32 = io.tlaloc.core.F32
        val i32 = io.tlaloc.core.I32
        val xT = node.operands[0].type
        val wdt = xT.dtype
        val q = p.quantized
        val dnIdx = MoeExpertsAttrs.downIndex(p)
        val guT = node.operands[2].type
        val dnT = node.operands[dnIdx].type
        val cdt = guT.dtype
        val fS = "tensor<f32>"
        fun ty(vararg dims: Int, d: io.tlaloc.core.DType = f32) = DxirType(d, dims.toList())
        fun v(text: String): String = synth().also { out.appendLine("$step$it = $text") }
        fun gather(src: String, srcT: DxirType, idx: String, idxT: DxirType, outT: DxirType): String {
            val g = synth()
            val rest = srcT.dims.drop(1)
            emitGatherOp(
                step, g, src, idx, srcT, idxT, outT,
                offsetDims = (1 until srcT.rank).toList(), collapsedSliceDims = listOf(0), startIndexMap = listOf(0),
                indexVectorDim = 1, sliceSizes = listOf(1) + rest, indicesAreSorted = false,
            )
            return g
        }
        fun toF32(x: String, t: DxirType): String =
            if (t.dtype == f32) x else v("stablehlo.convert $x : (${t.toMlir()}) -> ${ty(*t.dims.toIntArray()).toMlir()}")
        val tPi = ty(pairs, d = i32)
        val tRKi = ty(r, k, d = i32)
        val pe = v("stablehlo.reshape $topi : (${tRKi.toMlir()}) -> ${tPi.toMlir()}")
        val prow = v("stablehlo.reshape ${v("stablehlo.iota dim = 0 : ${tRKi.toMlir()}")} : (${tRKi.toMlir()}) -> ${tPi.toMlir()}")
        // Each pair's row of x, in f32.
        val xp = toF32(gather(ops[0], xT, prow, tPi, ty(pairs, h, d = wdt)), ty(pairs, h, d = wdt))
        fun project(w: String, wT: DxirType, scale: String?, scaleT: DxirType?, inp: String, outW: Int, inW: Int): String {
            val gT = ty(pairs, outW, inW, d = cdt)
            val gf = toF32(gather(w, wT, pe, tPi, gT), gT)
            val tPOI = ty(pairs, outW, inW)
            val ib = v("stablehlo.broadcast_in_dim $inp, dims = [0, 2] : (${ty(pairs, inW).toMlir()}) -> ${tPOI.toMlir()}")
            val prod = v("stablehlo.multiply $gf, $ib : ${tPOI.toMlir()}")
            val z = v("stablehlo.constant dense<0.0> : $fS")
            var y = v("stablehlo.reduce($prod init: $z) applies stablehlo.add across dimensions = [2] : (${tPOI.toMlir()}, $fS) -> ${ty(pairs, outW).toMlir()}")
            if (scale != null) {
                val sg = gather(scale, scaleT!!, pe, tPi, ty(pairs, outW))
                y = v("stablehlo.multiply $y, $sg : ${ty(pairs, outW).toMlir()}")
            }
            return y
        }
        val tPI = ty(pairs, inter)
        var act: String
        if (p.squaredReluClamp != null) {
            // NemoChonk: up-only gateUp [E, I, H]; activation relu(clamp·tanh(x/clamp))².
            val clampVal = p.squaredReluClamp!!
            val up = project(ops[2], guT, if (q) ops[3] else null, if (q) node.operands[3].type else null, xp, inter, h)
            fun splat(c: String): String {
                val s = v("stablehlo.constant dense<$c> : $fS")
                return v("stablehlo.broadcast_in_dim $s, dims = [] : ($fS) -> ${tPI.toMlir()}")
            }
            val cB = splat(clampVal.toFloat().toString())
            val scaled = v("stablehlo.divide $up, $cB : ${tPI.toMlir()}")
            val th = v("stablehlo.tanh $scaled : ${tPI.toMlir()}")
            val clamped = v("stablehlo.multiply $cB, $th : ${tPI.toMlir()}")
            val relu = v("stablehlo.maximum $clamped, ${splat("0.0")} : ${tPI.toMlir()}")
            act = v("stablehlo.multiply $relu, $relu : ${tPI.toMlir()}")
        } else {
            val gu = project(ops[2], guT, if (q) ops[3] else null, if (q) node.operands[3].type else null, xp, 2 * inter, h)
            val g = v("stablehlo.slice $gu [0:$pairs, 0:$inter] : (${ty(pairs, 2 * inter).toMlir()}) -> ${tPI.toMlir()}")
            val u = v("stablehlo.slice $gu [0:$pairs, $inter:${2 * inter}] : (${ty(pairs, 2 * inter).toMlir()}) -> ${tPI.toMlir()}")
            act = v("stablehlo.multiply ${v("stablehlo.multiply $g, ${v("stablehlo.logistic $g : ${tPI.toMlir()}")} : ${tPI.toMlir()}")}, $u : ${tPI.toMlir()}")
        }
        if (wdt != f32) {
            // The down projection reads the activation in the compute dtype, as the loop form's dot does.
            val nar = v("stablehlo.convert $act : (${tPI.toMlir()}) -> ${ty(pairs, inter, d = wdt).toMlir()}")
            act = toF32(nar, ty(pairs, inter, d = wdt))
        }
        val y = project(ops[dnIdx], dnT, if (q) ops[5] else null, if (q) node.operands[5].type else null, act, h, inter)
        // Weight each pair, then sum each row's top_k pairs.
        val tPH = ty(pairs, h)
        val wp = v("stablehlo.reshape $wts : (${ty(r, k).toMlir()}) -> ${ty(pairs).toMlir()}")
        val yw = v("stablehlo.multiply $y, ${v("stablehlo.broadcast_in_dim $wp, dims = [0] : (${ty(pairs).toMlir()}) -> ${tPH.toMlir()}")} : ${tPH.toMlir()}")
        val y3 = v("stablehlo.reshape $yw : (${tPH.toMlir()}) -> ${ty(r, k, h).toMlir()}")
        val z = v("stablehlo.constant dense<0.0> : $fS")
        val res = v("stablehlo.reduce($y3 init: $z) applies stablehlo.add across dimensions = [1] : (${ty(r, k, h).toMlir()}, $fS) -> ${ty(r, h).toMlir()}")
        ssa[node.id] = listOf(res)
    }

    private fun emitGather(
        step: String,
        name: String,
        operand: String,
        startIndices: String,
        node: DxirOp,
        operandType: DxirType,
        indicesType: DxirType,
    ) {
        // §0.4.113 — substrate-shape detection. The autograd-emitted GATHER (§0.4.41,
        // §0.4.111) carries scalar I32 idx + no attrs and means `arr[idx]` (rank-1) or
        // `arr[idx, :]` (rank-2). Synthesize the canonical stablehlo.gather attrs for
        // those shapes; the general attr-driven path handles everything else.
        val isSubstrateShape = "offset_dims" !in node.attrs &&
            indicesType.isScalar &&
            indicesType.dtype == I32
        if (isSubstrateShape) {
            emitSubstrateGather(
                step, name, operand, startIndices,
                operandType = operandType,
                indicesType = indicesType,
                outType = node.type,
            )
            return
        }

        val offsetDims = intListAttr(node, "offset_dims")
        @Suppress("UNCHECKED_CAST")
        val collapsedSliceDims = (node.attrs["collapsed_slice_dims"] as? List<Int>) ?: emptyList()
        val startIndexMap = intListAttr(node, "start_index_map")
        val indexVectorDim = intAttr(node, "index_vector_dim")
        val sliceSizes = intListAttr(node, "slice_sizes")
        val indicesAreSorted = (node.attrs["indices_are_sorted"] as? Boolean) ?: false

        require(sliceSizes.size == operandType.rank) {
            "GATHER slice_sizes length ${sliceSizes.size} must equal operand rank ${operandType.rank}"
        }
        require(indexVectorDim in 0..indicesType.rank) {
            "GATHER index_vector_dim $indexVectorDim out of bounds for indices rank ${indicesType.rank}"
        }

        emitGatherOp(
            step = step,
            name = name,
            operand = operand,
            startIndices = startIndices,
            operandType = operandType,
            indicesType = indicesType,
            outType = node.type,
            offsetDims = offsetDims,
            collapsedSliceDims = collapsedSliceDims,
            startIndexMap = startIndexMap,
            indexVectorDim = indexVectorDim,
            sliceSizes = sliceSizes,
            indicesAreSorted = indicesAreSorted,
        )
    }

    /**
     * Lower the autograd-emitted [OpKind.GATHER] substrate shape (scalar
     * I32 idx, no attrs) to `stablehlo.gather`. Two operand ranks are supported,
     * matching the [DxirInterpreter] arms:
     *
     *  - rank-1 operand (`arr: tensor<NxF>`) → scalar result. Equivalent to `arr[idx]`.
     *    `offset_dims = []`, `collapsed_slice_dims = [0]`, `slice_sizes = [1]`.
     *  - rank-2 operand (`arr: tensor<MxNxF>`) → rank-1 result of length N.
     *    Equivalent to `arr[idx, :]`. `offset_dims = [0]` (the single offset axis is
     *    axis 0 of the rank-1 result), `collapsed_slice_dims = [0]`, `slice_sizes = [1, N]`.
     *
     * For both, `start_index_map = [0]` and `index_vector_dim = 0` (with rank-0
     * `scatter_indices`, StableHLO's spec implicitly expands by a trailing-1 dim,
     * so the effective indices rank becomes 1 — consistent with the rank arithmetic
     * used by [emitScatterAdd]).
     *
     * The general [emitGatherOp] path is reused; this method only synthesizes the
     * canonical attrs for the substrate.
     */
    private fun emitSubstrateGather(
        step: String,
        name: String,
        operand: String,
        startIndices: String,
        operandType: DxirType,
        indicesType: DxirType,
        outType: DxirType,
    ) {
        // §0.4.113 / §0.4.132 — substrate-shape GATHER for any rank ≥ 1: scalar I32
        // index selects a slice along axis 0. Output is rank-(r-1) with shape
        // `operandType.dims.drop(1)`. The canonical stablehlo.gather attrs are:
        //   - offset_dims = (0 until r-1)            (all output axes are offsets)
        //   - collapsed_slice_dims = [0]             (axis 0 is collapsed by indexing)
        //   - start_index_map = [0]                  (single index targets axis 0)
        //   - index_vector_dim = 0                   (scalar index)
        //   - slice_sizes = [1, dim_1, …, dim_{r-1}] (window of size 1 on the
        //     indexed axis, full extent on the rest)
        require(operandType.rank >= 1) {
            "substrate GATHER operand must be rank ≥ 1; got rank=${operandType.rank}"
        }
        val expectedOutDims = operandType.dims.drop(1)
        require(outType.dims == expectedOutDims) {
            "substrate GATHER output shape ${outType.dims} doesn't match expected " +
                "$expectedOutDims for rank-${operandType.rank} operand ${operandType.dims}"
        }

        val offsetDims = (0 until operandType.rank - 1).toList()
        val sliceSizes = listOf(1) + operandType.dims.drop(1)

        emitGatherOp(
            step = step,
            name = name,
            operand = operand,
            startIndices = startIndices,
            operandType = operandType,
            indicesType = indicesType,
            outType = outType,
            offsetDims = offsetDims,
            collapsedSliceDims = listOf(0),
            startIndexMap = listOf(0),
            indexVectorDim = 0,
            sliceSizes = sliceSizes,
            indicesAreSorted = false,
        )
    }

    private fun emitEmbedding(
        step: String,
        name: String,
        table: String,
        indices: String,
        node: DxirOp,
        tableType: DxirType,
        indicesType: DxirType,
        outType: DxirType,
    ) {
        require(tableType.rank == 2) {
            "EMBEDDING table must be rank-2 (vocab, dim); got ${tableType.dims}"
        }
        require(indicesType.dtype is I32 || indicesType.dtype is I64) {
            "EMBEDDING indices must be integer (I32 or I64); got ${indicesType.dtype}"
        }
        val embedDim = tableType.dims[1]
        val expectedOutDims = indicesType.dims + listOf(embedDim)
        require(outType.dims == expectedOutDims) {
            "EMBEDDING output shape ${outType.dims} does not match expected $expectedOutDims " +
                "(indices ${indicesType.dims} ++ [$embedDim])"
        }

        // §0.4.409 — optional `padding_index` attr: gather to a temp, then zero
        // the padded positions' rows with compare + select. XLA clamps
        // out-of-bounds gather indices, so a paddingIndex outside the vocab
        // still gathers SOMETHING — the select is what makes the row zero.
        val paddingIndex = (node.attrs["padding_index"] as? Int) ?: -1
        val gathered = if (paddingIndex >= 0) synth() else name

        // Canonical embedding-as-gather attrs.
        emitGatherOp(
            step = step,
            name = gathered,
            operand = table,
            startIndices = indices,
            operandType = tableType,
            indicesType = indicesType,
            outType = outType,
            offsetDims = listOf(indicesType.rank),  // single offset after all index dims
            collapsedSliceDims = listOf(0),         // collapse vocab axis
            startIndexMap = listOf(0),              // indices select from dim 0
            indexVectorDim = indicesType.rank,      // scalar index per position
            sliceSizes = listOf(1, embedDim),
            indicesAreSorted = false,
        )
        if (paddingIndex >= 0) {
            emitPaddingRowMask(
                step, name,
                indices = indices, indicesType = indicesType,
                masked = gathered, maskedType = outType,
                paddingIndex = paddingIndex,
            )
        }
    }

    /**
     * The shared padding mask: `select(indices == paddingIndex, 0, x)`
     * with the predicate broadcast from the indices' shape onto [maskedType]
     * (whose leading axes ARE the index axes — both EMBEDDING's output and
     * EMBEDDING_GRAD's upstream have shape `indices.dims ++ [D]`). Writes the
     * masked value to [name].
     */
    private fun emitPaddingRowMask(
        step: String,
        name: String,
        indices: String,
        indicesType: DxirType,
        masked: String,
        maskedType: DxirType,
        paddingIndex: Int,
    ) {
        val idxMlir = indicesType.toMlir()
        val boolIdxMlir = DxirType(Bool, indicesType.dims).toMlir()
        val boolOutMlir = DxirType(Bool, maskedType.dims).toMlir()
        val outMlir = maskedType.toMlir()
        val bcastDims = (0 until indicesType.rank).joinToString(", ")
        val padC = synth(); val pred = synth(); val predB = synth(); val zeros = synth()
        out.appendLine("$step$padC = stablehlo.constant dense<$paddingIndex> : $idxMlir")
        out.appendLine(
            "$step$pred = stablehlo.compare  EQ, $indices, $padC,  SIGNED : ($idxMlir, $idxMlir) -> $boolIdxMlir",
        )
        out.appendLine(
            "$step$predB = stablehlo.broadcast_in_dim $pred, dims = [$bcastDims] : ($boolIdxMlir) -> $boolOutMlir",
        )
        out.appendLine("$step$zeros = stablehlo.constant dense<0.0> : $outMlir")
        out.appendLine("$step$name = stablehlo.select $predB, $zeros, $masked : $boolOutMlir, $outMlir")
    }

    /**
     * EMBEDDING's fused scatter-add adjoint: `stablehlo.scatter` with an ADD computation region
     * over a splat-zero `[V, D]` base. Rank-r indices with `index_vector_dim = r` (== indices
     * rank, the implicit trailing-1 form the SCATTER_ADD arm already uses for its scalar index;
     * any r ≥ 1); each `[…, D]` upstream row is a window over operand axis 1
     * (`update_window_dims = [r]`) landing at the vocab slot its index selects
     * (`inserted_window_dims = [0]`, `scatter_dims_to_operand_dims = [0]`). Collisions are the
     * POINT — the same vocab row embedded at several positions must accumulate — so
     * `unique_indices` is left unset and the region body is a real add, never the
     * scatter-into-zeros return-upd peephole (which is only sound for unique indices).
     */
    private fun emitEmbeddingGrad(
        step: String,
        name: String,
        indices: String,
        upstream: String,
        node: DxirOp,
        indicesType: DxirType,
        upstreamType: DxirType,
    ) {
        val outType = node.type
        require(outType.rank == 2) {
            "EMBEDDING_GRAD result must be rank-2 (vocab, dim); got ${outType.dims}"
        }
        require(indicesType.dtype is I32 || indicesType.dtype is I64) {
            "EMBEDDING_GRAD indices must be integer (I32 or I64); got ${indicesType.dtype}"
        }
        // §0.4.409 — indices rank generalised from the v1 rank-1 contract to any
        // rank r ≥ 1 (the host surface ships rank-1 and rank-2): every index
        // axis is a scatter dim, the trailing upstream axis is the window.
        val idxRank = indicesType.rank
        require(idxRank >= 1) {
            "EMBEDDING_GRAD indices must be at least rank-1; got ${indicesType.dims}"
        }
        val embedDim = outType.dims[1]
        require(upstreamType.dims == indicesType.dims + listOf(embedDim)) {
            "EMBEDDING_GRAD upstream shape ${upstreamType.dims} does not match expected " +
                "${indicesType.dims + listOf(embedDim)} (indices ${indicesType.dims} ++ [$embedDim])"
        }

        // §0.4.409 — optional `padding_index` attr: zero the padded positions'
        // upstream rows BEFORE the scatter. Scatter-adding a zero row is a
        // numeric no-op (in-bounds paddingIndex), and XLA drops out-of-bounds
        // scatter updates (out-of-vocab paddingIndex) — either way the padded
        // vocab row's gradient stays exactly zero over the splat-zero base.
        val paddingIndex = (node.attrs["padding_index"] as? Int) ?: -1
        val scatterUpstream = if (paddingIndex >= 0) {
            val masked = synth()
            emitPaddingRowMask(
                step, masked,
                indices = indices, indicesType = indicesType,
                masked = upstream, maskedType = upstreamType,
                paddingIndex = paddingIndex,
            )
            masked
        } else {
            upstream
        }

        val zeros = synth()
        out.appendLine("$step$zeros = stablehlo.constant dense<0.0> : ${outType.toMlir()}")

        val scalarT = "tensor<${mlirElementType(outType.dtype)}>"
        val dimNumbers = "#stablehlo.scatter<update_window_dims = [$idxRank], inserted_window_dims = [0], " +
            "scatter_dims_to_operand_dims = [0], index_vector_dim = $idxRank>"
        val cur = synth(); val upd = synth(); val sum = synth()
        out.appendLine(
            """$step$name = "stablehlo.scatter"($zeros, $indices, $scatterUpstream) <{scatter_dimension_numbers = $dimNumbers}> ({""",
        )
        out.appendLine("$step ^bb0($cur: $scalarT, $upd: $scalarT):")
        out.appendLine("$step   $sum = stablehlo.add $cur, $upd : $scalarT")
        out.appendLine("$step   stablehlo.return $sum : $scalarT")
        out.appendLine(
            "$step }) : (${outType.toMlir()}, ${indicesType.toMlir()}, ${upstreamType.toMlir()}) -> ${outType.toMlir()}",
        )
    }

    private fun emitGatherOp(
        step: String,
        name: String,
        operand: String,
        startIndices: String,
        operandType: DxirType,
        indicesType: DxirType,
        outType: DxirType,
        offsetDims: List<Int>,
        collapsedSliceDims: List<Int>,
        startIndexMap: List<Int>,
        indexVectorDim: Int,
        sliceSizes: List<Int>,
        indicesAreSorted: Boolean,
    ) {
        val dimNumbers = buildString {
            append("#stablehlo.gather<")
            append("offset_dims = [${offsetDims.joinToString(", ")}]")
            append(", collapsed_slice_dims = [${collapsedSliceDims.joinToString(", ")}]")
            append(", start_index_map = [${startIndexMap.joinToString(", ")}]")
            append(", index_vector_dim = $indexVectorDim")
            append(">")
        }
        val sortedPart = if (indicesAreSorted) ", indices_are_sorted = true" else ""
        out.appendLine(
            """$step$name = "stablehlo.gather"($operand, $startIndices) <{dimension_numbers = $dimNumbers, slice_sizes = array<i64: ${sliceSizes.joinToString(", ")}>$sortedPart}> : (${operandType.toMlir()}, ${indicesType.toMlir()}) -> ${outType.toMlir()}""",
        )
    }

    private fun emitDot(
        step: String,
        name: String,
        a: String,
        b: String,
        aType: DxirType,
        bType: DxirType,
        outType: DxirType,
    ) {
        require(aType.rank == 1 && bType.rank == 1) {
            "DOT lowering requires rank-1 inputs; got ${aType.dims} x ${bType.dims}"
        }
        out.appendLine(
            "$step$name = stablehlo.dot_general $a, $b, contracting_dims = [0] x [0] " +
                ": (${aType.toMlir()}, ${bType.toMlir()}) -> ${outType.toMlir()}",
        )
    }

    private fun emitCast(
        step: String,
        name: String,
        x: String,
        inputType: DxirType,
        outputType: DxirType,
    ) {
        require(inputType.dims == outputType.dims) {
            "CAST preserves shape; got input=${inputType.dims} output=${outputType.dims}"
        }
        out.appendLine(
            "$step$name = stablehlo.convert $x : (${inputType.toMlir()}) -> ${outputType.toMlir()}",
        )
    }

    private fun emitReshape(
        step: String,
        name: String,
        x: String,
        inputType: DxirType,
        outputType: DxirType,
    ) {
        require(inputType.elementCount == outputType.elementCount) {
            "RESHAPE requires matching element count; got input=${inputType.elementCount}, output=${outputType.elementCount}"
        }
        out.appendLine(
            "$step$name = stablehlo.reshape $x : (${inputType.toMlir()}) -> ${outputType.toMlir()}",
        )
    }

    private fun linalgScale(node: DxirOp, key: String): Double =
        (node.attrs[key] as? Number)?.toDouble()
            ?: error("op ${node.op} missing numeric attr '$key'; got attrs=${node.attrs}")

    private fun linalgFlag(node: DxirOp, key: String): Boolean =
        node.attrs[key] as? Boolean
            ?: error("op ${node.op} missing Boolean attr '$key'; got attrs=${node.attrs}")

    /** A matrix, or matrices along leading batch axes (StableHLO's batched linalg form). */
    private fun requireLinalgBatchedMatrix(node: DxirOp, t: DxirType) {
        require(t.rank >= 2 && t.dims.all { it >= 0 }) {
            "${node.op} lowers operands of rank 2 or more (leading batch axes) with known dims only; got ${t.dims}"
        }
    }

    private fun requireLinalgMatrix(node: DxirOp, t: DxirType) {
        require(t.rank == 2 && t.dims.all { it >= 0 }) {
            "${node.op} lowers rank-2 operands with known dims only; got ${t.dims}"
        }
    }

    /**
     * TRIANGLE → two `iota`s, `compare GT` / `compare EQ` of row against column,
     * and two `select`s choosing, per entry, its lower / diagonal / upper value. A
     * scale of 1 selects the entry itself and a scale of 0 an exact zero (matching
     * [io.tlaloc.core.LinalgKernels.triangle]); any other scale multiplies.
     */
    private fun emitTriangle(
        step: String,
        name: String,
        x: String,
        type: DxirType,
        lower: Double,
        diagonal: Double,
        upper: Double,
    ) {
        require(type.rank >= 2 && type.dims.all { it >= 0 }) {
            "TRIANGLE lowers operands of rank 2 or more (leading batch axes) with known dims only; got ${type.dims}"
        }
        val t = type.toMlir()
        val idxT = "tensor<${type.dims.joinToString("x")}xi32>"
        val predT = "tensor<${type.dims.joinToString("x")}xi1>"
        val rowDim = type.rank - 2
        val colDim = type.rank - 1
        var zero: String? = null
        fun part(scale: Double): String = when (scale) {
            1.0 -> x
            0.0 -> zero ?: synth().also {
                zero = it
                out.appendLine("$step$it = stablehlo.constant dense<0.0> : $t")
            }
            else -> {
                val c = synth()
                val m = synth()
                out.appendLine("$step$c = stablehlo.constant dense<${mlirFloatLiteral(scale.toString())}> : $t")
                out.appendLine("$step$m = stablehlo.multiply $x, $c : $t")
                m
            }
        }
        val lo = part(lower)
        val di = part(diagonal)
        val up = part(upper)
        val row = synth()
        val col = synth()
        val gt = synth()
        val eq = synth()
        val diagOrUp = synth()
        out.appendLine("$step$row = stablehlo.iota dim = $rowDim : $idxT")
        out.appendLine("$step$col = stablehlo.iota dim = $colDim : $idxT")
        out.appendLine("$step$gt = stablehlo.compare  GT, $row, $col,  SIGNED : ($idxT, $idxT) -> $predT")
        out.appendLine("$step$eq = stablehlo.compare  EQ, $row, $col,  SIGNED : ($idxT, $idxT) -> $predT")
        out.appendLine("$step$diagOrUp = stablehlo.select $eq, $di, $up : $predT, $t")
        out.appendLine("$step$name = stablehlo.select $gt, $lo, $diagOrUp : $predT, $t")
    }

    /**
     * CHOLESKY → `(a + aᵀ) · 0.5`, `stablehlo.cholesky` with `lower = true`, and a
     * TRIANGLE mask that zeroes the upper triangle, which StableHLO leaves
     * implementation-defined. XLA writes NaN when the matrix is not positive
     * definite, so the result is NaN on and below the diagonal, as the interpreter's.
     */
    private fun emitCholesky(step: String, name: String, a: String, node: DxirOp) {
        val type = node.operands[0].type
        requireLinalgBatchedMatrix(node, type)
        val r = type.rank
        require(type.dims[r - 2] == type.dims[r - 1]) { "CHOLESKY needs square matrices; got ${type.dims}" }
        val t = type.toMlir()
        val at = synth()
        val sum = synth()
        val half = synth()
        val sym = synth()
        val raw = synth()
        val swapLast = ((0 until r - 2).toList() + listOf(r - 1, r - 2)).joinToString(", ")
        out.appendLine("$step$at = stablehlo.transpose $a, dims = [$swapLast] : ($t) -> $t")
        out.appendLine("$step$sum = stablehlo.add $a, $at : $t")
        out.appendLine("$step$half = stablehlo.constant dense<5.0e-01> : $t")
        out.appendLine("$step$sym = stablehlo.multiply $sum, $half : $t")
        out.appendLine("$step$raw = \"stablehlo.cholesky\"($sym) {lower = true} : ($t) -> $t")
        emitTriangle(step, name, raw, type, 1.0, 1.0, 0.0)
    }

    /**
     * TRIANGULAR_SOLVE → `stablehlo.triangular_solve` with `left_side = true`. XLA
     * reads only the named triangle of `a` (and not its diagonal when
     * `unit_diagonal`), as the interpreter does.
     */
    private fun emitTriangularSolve(step: String, name: String, a: String, b: String, node: DxirOp) {
        val aType = node.operands[0].type
        val bType = node.operands[1].type
        requireLinalgBatchedMatrix(node, aType)
        requireLinalgBatchedMatrix(node, bType)
        val transpose = if (linalgFlag(node, "transpose_a")) "TRANSPOSE" else "NO_TRANSPOSE"
        out.appendLine(
            "$step$name = \"stablehlo.triangular_solve\"($a, $b) {left_side = true, " +
                "lower = ${linalgFlag(node, "lower")}, unit_diagonal = ${linalgFlag(node, "unit_diagonal")}, " +
                "transpose_a = #stablehlo<transpose $transpose>} : " +
                "(${aType.toMlir()}, ${bType.toMlir()}) -> ${node.type.toMlir()}",
        )
    }

    /** The packed LU factor, the row permutation and the swap count of [emitLu]. */
    private data class LuValues(val lu: String, val perm: String, val swaps: String)

    /**
     * LU with partial pivoting of the `n×n` value [a], as a `stablehlo.while` over the
     * columns `k = 0 … n−1` carrying `(k, A, perm, swaps)`. Each iteration picks the
     * first row `i ≥ k` of largest `|A[i][k]|` (a max reduction, then a min reduction
     * over the rows attaining it), swaps it with row `k` in `A` and `perm`, and
     * eliminates below the pivot, storing the multipliers in column `k`; a zero pivot
     * leaves them zero. The same algorithm as [io.tlaloc.core.LinalgKernels.lu].
     */
    private fun emitLu(step: String, a: String, type: DxirType): LuValues {
        val n = type.dims[0]
        val f = mlirElementType(type.dtype)
        val t = type.toMlir()
        val idxS = "tensor<i32>"
        val permT = "tensor<${n}xi32>"
        val vecT = "tensor<${n}x$f>"
        val colT = "tensor<${n}x1x$f>"
        val rowT = "tensor<1x${n}x$f>"
        val scalarT = "tensor<$f>"
        val predVec = "tensor<${n}xi1>"
        val idxMat = "tensor<${n}x${n}xi32>"
        val predMat = "tensor<${n}x${n}xi1>"
        val k0 = synth(); val perm0 = synth(); val sw0 = synth()
        out.appendLine("$step$k0 = stablehlo.constant dense<0> : $idxS")
        out.appendLine("$step$perm0 = stablehlo.iota dim = 0 : $permT")
        out.appendLine("$step$sw0 = stablehlo.constant dense<0> : $idxS")
        val carried = listOf(idxS, t, permT, idxS)
        val types = carried.joinToString(", ")
        val loop = synth()
        out.appendLine("$step$loop:4 = \"stablehlo.while\"($k0, $a, $perm0, $sw0) ({")
        val inner = "$step    "
        run {
            val args = List(4) { synth() }
            out.appendLine("$step  ^bb0(${args.indices.joinToString(", ") { "${args[it]}: ${carried[it]}" }}):")
            val nC = synth(); val c = synth()
            out.appendLine("$inner$nC = stablehlo.constant dense<$n> : $idxS")
            out.appendLine("$inner$c = stablehlo.compare LT, ${args[0]}, $nC, SIGNED : ($idxS, $idxS) -> tensor<i1>")
            out.appendLine("$inner\"stablehlo.return\"($c) : (tensor<i1>) -> ()")
        }
        out.appendLine("$step}, {")
        run {
            val args = List(4) { synth() }
            val (k, m, perm, swaps) = args
            out.appendLine("$step  ^bb0(${args.indices.joinToString(", ") { "${args[it]}: ${carried[it]}" }}):")
            fun v(line: String): String = synth().also { out.appendLine("$inner$it = $line") }
            val zero = v("stablehlo.constant dense<0> : $idxS")
            val one = v("stablehlo.constant dense<1> : $idxS")
            val nC = v("stablehlo.constant dense<$n> : $idxS")
            val iv = v("stablehlo.iota dim = 0 : $permT")
            val kb = v("stablehlo.broadcast_in_dim $k, dims = [] : ($idxS) -> $permT")
            // Pivot row: the first i ≥ k with the largest |A[i][k]|.
            val col = v("stablehlo.dynamic_slice $m, $zero, $k, sizes = [$n, 1] : ($t, $idxS, $idxS) -> $colT")
            val colV = v("stablehlo.reshape $col : ($colT) -> $vecT")
            val absC = v("stablehlo.abs $colV : $vecT")
            val above = v("stablehlo.compare LT, $iv, $kb, SIGNED : ($permT, $permT) -> $predVec")
            val negOne = v("stablehlo.constant dense<-1.0> : $vecT")
            // A NaN entry is never chosen (as the kernel's `v > best` skips it)…
            val isNan = v("stablehlo.compare NE, $absC, $absC, FLOAT : ($vecT, $vecT) -> $predVec")
            val noNan = v("stablehlo.select $isNan, $negOne, $absC : $predVec, $vecT")
            val masked = v("stablehlo.select $above, $negOne, $noNan : $predVec, $vecT")
            val maxInit = v("stablehlo.constant dense<-1.0> : $scalarT")
            val mx = v(
                "stablehlo.reduce($masked init: $maxInit) applies stablehlo.maximum across dimensions = [0] " +
                    ": ($vecT, $scalarT) -> $scalarT",
            )
            val mxB = v("stablehlo.broadcast_in_dim $mx, dims = [] : ($scalarT) -> $vecT")
            val atMax = v("stablehlo.compare EQ, $masked, $mxB, FLOAT : ($vecT, $vecT) -> $predVec")
            val nV = v("stablehlo.constant dense<$n> : $permT")
            val cand = v("stablehlo.select $atMax, $iv, $nV : $predVec, $permT")
            val p0 = v(
                "stablehlo.reduce($cand init: $nC) applies stablehlo.minimum across dimensions = [0] " +
                    ": ($permT, $idxS) -> $idxS",
            )
            // …and a NaN on the diagonal keeps row k (the kernel's `best` is then NaN,
            // which no entry exceeds).
            val dk = v("stablehlo.dynamic_slice $m, $k, $k, sizes = [1, 1] : ($t, $idxS, $idxS) -> tensor<1x1x$f>")
            val dkS = v("stablehlo.reshape $dk : (tensor<1x1x$f>) -> $scalarT")
            val dkNan = v("stablehlo.compare NE, $dkS, $dkS, FLOAT : ($scalarT, $scalarT) -> tensor<i1>")
            val p = v("stablehlo.select $dkNan, $k, $p0 : tensor<i1>, $idxS")
            // Swap rows k and p of A and of perm.
            val rk = v("stablehlo.dynamic_slice $m, $k, $zero, sizes = [1, $n] : ($t, $idxS, $idxS) -> $rowT")
            val rp = v("stablehlo.dynamic_slice $m, $p, $zero, sizes = [1, $n] : ($t, $idxS, $idxS) -> $rowT")
            val m1 = v("stablehlo.dynamic_update_slice $m, $rk, $p, $zero : ($t, $rowT, $idxS, $idxS) -> $t")
            val m2 = v("stablehlo.dynamic_update_slice $m1, $rp, $k, $zero : ($t, $rowT, $idxS, $idxS) -> $t")
            val pk = v("stablehlo.dynamic_slice $perm, $k, sizes = [1] : ($permT, $idxS) -> tensor<1xi32>")
            val pp = v("stablehlo.dynamic_slice $perm, $p, sizes = [1] : ($permT, $idxS) -> tensor<1xi32>")
            val perm1 = v("stablehlo.dynamic_update_slice $perm, $pk, $p : ($permT, tensor<1xi32>, $idxS) -> $permT")
            val perm2 = v("stablehlo.dynamic_update_slice $perm1, $pp, $k : ($permT, tensor<1xi32>, $idxS) -> $permT")
            val moved = v("stablehlo.compare NE, $p, $k, SIGNED : ($idxS, $idxS) -> tensor<i1>")
            val movedI = v("stablehlo.convert $moved : (tensor<i1>) -> $idxS")
            val swaps1 = v("stablehlo.add $swaps, $movedI : $idxS")
            // Eliminate below the pivot.
            val pv = v("stablehlo.dynamic_slice $m2, $k, $k, sizes = [1, 1] : ($t, $idxS, $idxS) -> tensor<1x1x$f>")
            val piv = v("stablehlo.reshape $pv : (tensor<1x1x$f>) -> $scalarT")
            val col2 = v("stablehlo.dynamic_slice $m2, $zero, $k, sizes = [$n, 1] : ($t, $idxS, $idxS) -> $colT")
            val col2V = v("stablehlo.reshape $col2 : ($colT) -> $vecT")
            val row2 = v("stablehlo.dynamic_slice $m2, $k, $zero, sizes = [1, $n] : ($t, $idxS, $idxS) -> $rowT")
            val row2V = v("stablehlo.reshape $row2 : ($rowT) -> $vecT")
            val pivB = v("stablehlo.broadcast_in_dim $piv, dims = [] : ($scalarT) -> $vecT")
            val l0 = v("stablehlo.divide $col2V, $pivB : $vecT")
            val zeroF = v("stablehlo.constant dense<0.0> : $scalarT")
            val pivZero = v("stablehlo.compare EQ, $piv, $zeroF, FLOAT : ($scalarT, $scalarT) -> tensor<i1>")
            val zeroV = v("stablehlo.constant dense<0.0> : $vecT")
            val l1 = v("stablehlo.select $pivZero, $zeroV, $l0 : tensor<i1>, $vecT")
            val below = v("stablehlo.compare GT, $iv, $kb, SIGNED : ($permT, $permT) -> $predVec")
            val l = v("stablehlo.select $below, $l1, $zeroV : $predVec, $vecT")
            val lM = v("stablehlo.broadcast_in_dim $l, dims = [0] : ($vecT) -> $t")
            val rM = v("stablehlo.broadcast_in_dim $row2V, dims = [1] : ($vecT) -> $t")
            val outer = v("stablehlo.multiply $lM, $rM : $t")
            val sub = v("stablehlo.subtract $m2, $outer : $t")
            val ri = v("stablehlo.iota dim = 0 : $idxMat")
            val ci = v("stablehlo.iota dim = 1 : $idxMat")
            val kM = v("stablehlo.broadcast_in_dim $k, dims = [] : ($idxS) -> $idxMat")
            val rowBelow = v("stablehlo.compare GT, $ri, $kM, SIGNED : ($idxMat, $idxMat) -> $predMat")
            val colRight = v("stablehlo.compare GT, $ci, $kM, SIGNED : ($idxMat, $idxMat) -> $predMat")
            val colK = v("stablehlo.compare EQ, $ci, $kM, SIGNED : ($idxMat, $idxMat) -> $predMat")
            val trailing = v("stablehlo.and $rowBelow, $colRight : $predMat")
            val m3 = v("stablehlo.select $trailing, $sub, $m2 : $predMat, $t")
            val multipliers = v("stablehlo.and $rowBelow, $colK : $predMat")
            val m4 = v("stablehlo.select $multipliers, $lM, $m3 : $predMat, $t")
            val k1 = v("stablehlo.add $k, $one : $idxS")
            out.appendLine("$inner\"stablehlo.return\"($k1, $m4, $perm2, $swaps1) : ($types) -> ()")
        }
        out.appendLine("$step}) : ($types) -> ($types)")
        return LuValues("$loop#1", "$loop#2", "$loop#3")
    }

    /**
     * SOLVE → [emitLu], then `stablehlo.triangular_solve` on the packed factor
     * (unit-lower `L`, upper `U`). The permutation is applied as a 0/1 matrix product
     * at `HIGHEST` precision, which is exact (one nonzero term per entry).
     */
    private fun emitSolve(step: String, name: String, a: String, b: String, node: DxirOp) {
        val aType = node.operands[0].type
        val bType = node.operands[1].type
        if (aType.rank > 2) return emitSolveBatched(step, name, a, b, node)
        requireLinalgMatrix(node, aType)
        requireLinalgMatrix(node, bType)
        require(aType.dims[0] == aType.dims[1]) { "SOLVE needs a square A; got ${aType.dims}" }
        val n = aType.dims[0]
        val t = aType.toMlir()
        val bt = bType.toMlir()
        val lu = emitLu(step, a, aType)
        fun v(line: String): String = synth().also { out.appendLine("$step$it = $line") }
        val idxMat = "tensor<${n}x${n}xi32>"
        val predMat = "tensor<${n}x${n}xi1>"
        val pb = v("stablehlo.broadcast_in_dim ${lu.perm}, dims = [0] : (tensor<${n}xi32>) -> $idxMat")
        val ci = v("stablehlo.iota dim = 1 : $idxMat")
        val eq = v("stablehlo.compare EQ, $pb, $ci, SIGNED : ($idxMat, $idxMat) -> $predMat")
        val pMat = v("stablehlo.convert $eq : ($predMat) -> $t")
        fun trsm(rhs: String, lower: Boolean, unit: Boolean, transpose: Boolean) = v(
            "\"stablehlo.triangular_solve\"(${lu.lu}, $rhs) {left_side = true, lower = $lower, " +
                "unit_diagonal = $unit, transpose_a = #stablehlo<transpose ${if (transpose) "TRANSPOSE" else "NO_TRANSPOSE"}>} " +
                ": ($t, $bt) -> $bt",
        )
        if (!linalgFlag(node, "transpose_a")) {
            val permuted = v(
                "stablehlo.dot_general $pMat, $b, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] " +
                    ": ($t, $bt) -> $bt",
            )
            val y = trsm(permuted, lower = true, unit = true, transpose = false)
            out.appendLine(
                "$step$name = \"stablehlo.triangular_solve\"(${lu.lu}, $y) {left_side = true, lower = false, " +
                    "unit_diagonal = false, transpose_a = #stablehlo<transpose NO_TRANSPOSE>} : ($t, $bt) -> $bt",
            )
        } else {
            val y = trsm(b, lower = false, unit = false, transpose = true)
            val z = trsm(y, lower = true, unit = true, transpose = true)
            out.appendLine(
                "$step$name = stablehlo.dot_general $pMat, $z, contracting_dims = [0] x [0], precision = [HIGHEST, HIGHEST] " +
                    ": ($t, $bt) -> $bt",
            )
        }
    }

    /**
     * QR_Q / QR_R → a `stablehlo.while` over the columns `k = 0 … n−1` carrying
     * `(k, W, Q)`, `W` the `m×n` matrix being reduced and `Q` the `m×m` product of the
     * reflections so far: the Householder vector of column `k` below the diagonal in
     * LAPACK's convention (skipped when that part is zero), `W ← W − τ·v·(vᵀW)` with
     * column `k` then set to `(…, β, 0, …)`, `Q ← Q − τ·(Qv)·vᵀ`. The result is `Q`'s
     * first `n` columns, or the upper triangle of `W`'s first `n` rows. The same
     * algorithm as [io.tlaloc.core.LinalgKernels.qr]; the products are `HIGHEST`
     * precision dots.
     */
    private fun emitQr(step: String, name: String, a: String, node: DxirOp) {
        val aType = node.operands[0].type
        if (aType.rank > 2) return emitQrBatched(step, name, a, node)
        requireLinalgMatrix(node, aType)
        val (m, n) = aType.dims
        require(m >= n) { "${node.op} needs rows ≥ columns; got ${aType.dims}" }
        val f = mlirElementType(aType.dtype)
        val wT = aType.toMlir()
        val qT = "tensor<${m}x${m}x$f>"
        val idxS = "tensor<i32>"
        val vecM = "tensor<${m}x$f>"
        val vecN = "tensor<${n}x$f>"
        val scalarT = "tensor<$f>"
        val idxM = "tensor<${m}xi32>"
        val predM = "tensor<${m}xi1>"
        val idxW = "tensor<${m}x${n}xi32>"
        val predW = "tensor<${m}x${n}xi1>"
        val hp = "precision = [HIGHEST, HIGHEST]"
        val k0 = synth(); val q0 = synth()
        out.appendLine("$step$k0 = stablehlo.constant dense<0> : $idxS")
        run {
            val ri = synth(); val ci = synth(); val eq = synth()
            out.appendLine("$step$ri = stablehlo.iota dim = 0 : tensor<${m}x${m}xi32>")
            out.appendLine("$step$ci = stablehlo.iota dim = 1 : tensor<${m}x${m}xi32>")
            out.appendLine("$step$eq = stablehlo.compare EQ, $ri, $ci, SIGNED : (tensor<${m}x${m}xi32>, tensor<${m}x${m}xi32>) -> tensor<${m}x${m}xi1>")
            out.appendLine("$step$q0 = stablehlo.convert $eq : (tensor<${m}x${m}xi1>) -> $qT")
        }
        val carried = listOf(idxS, wT, qT)
        val types = carried.joinToString(", ")
        val loop = synth()
        out.appendLine("$step$loop:3 = \"stablehlo.while\"($k0, $a, $q0) ({")
        val inner = "$step    "
        run {
            val args = List(3) { synth() }
            out.appendLine("$step  ^bb0(${args.indices.joinToString(", ") { "${args[it]}: ${carried[it]}" }}):")
            val nC = synth(); val c = synth()
            out.appendLine("$inner$nC = stablehlo.constant dense<$n> : $idxS")
            out.appendLine("$inner$c = stablehlo.compare LT, ${args[0]}, $nC, SIGNED : ($idxS, $idxS) -> tensor<i1>")
            out.appendLine("$inner\"stablehlo.return\"($c) : (tensor<i1>) -> ()")
        }
        out.appendLine("$step}, {")
        run {
            val args = List(3) { synth() }
            val (k, w, q) = args
            out.appendLine("$step  ^bb0(${args.indices.joinToString(", ") { "${args[it]}: ${carried[it]}" }}):")
            fun v(line: String): String = synth().also { out.appendLine("$inner$it = $line") }
            val zero = v("stablehlo.constant dense<0> : $idxS")
            val one = v("stablehlo.constant dense<1> : $idxS")
            val iv = v("stablehlo.iota dim = 0 : $idxM")
            val kb = v("stablehlo.broadcast_in_dim $k, dims = [] : ($idxS) -> $idxM")
            val col = v("stablehlo.dynamic_slice $w, $zero, $k, sizes = [$m, 1] : ($wT, $idxS, $idxS) -> tensor<${m}x1x$f>")
            val x = v("stablehlo.reshape $col : (tensor<${m}x1x$f>) -> $vecM")
            val ak = v("stablehlo.dynamic_slice $w, $k, $k, sizes = [1, 1] : ($wT, $idxS, $idxS) -> tensor<1x1x$f>")
            val alpha = v("stablehlo.reshape $ak : (tensor<1x1x$f>) -> $scalarT")
            val below = v("stablehlo.compare GT, $iv, $kb, SIGNED : ($idxM, $idxM) -> $predM")
            val atK = v("stablehlo.compare EQ, $iv, $kb, SIGNED : ($idxM, $idxM) -> $predM")
            val zeroV = v("stablehlo.constant dense<0.0> : $vecM")
            val xb = v("stablehlo.select $below, $x, $zeroV : $predM, $vecM")
            val sq = v("stablehlo.multiply $xb, $xb : $vecM")
            val zeroS = v("stablehlo.constant dense<0.0> : $scalarT")
            val xn2 = v("stablehlo.reduce($sq init: $zeroS) applies stablehlo.add across dimensions = [0] : ($vecM, $scalarT) -> $scalarT")
            val live = v("stablehlo.compare GT, $xn2, $zeroS, FLOAT : ($scalarT, $scalarT) -> tensor<i1>")
            val nonNeg = v("stablehlo.compare GE, $alpha, $zeroS, FLOAT : ($scalarT, $scalarT) -> tensor<i1>")
            val oneS = v("stablehlo.constant dense<1.0> : $scalarT")
            val minusOne = v("stablehlo.constant dense<-1.0> : $scalarT")
            val sgn = v("stablehlo.select $nonNeg, $oneS, $minusOne : tensor<i1>, $scalarT")
            val a2 = v("stablehlo.multiply $alpha, $alpha : $scalarT")
            val nrm2 = v("stablehlo.add $a2, $xn2 : $scalarT")
            val nrm = v("stablehlo.sqrt $nrm2 : $scalarT")
            val negSgn = v("stablehlo.negate $sgn : $scalarT")
            val beta = v("stablehlo.multiply $negSgn, $nrm : $scalarT")
            val bma = v("stablehlo.subtract $beta, $alpha : $scalarT")
            val tau0 = v("stablehlo.divide $bma, $beta : $scalarT")
            val tau = v("stablehlo.select $live, $tau0, $zeroS : tensor<i1>, $scalarT")
            val amb = v("stablehlo.subtract $alpha, $beta : $scalarT")
            val ambB = v("stablehlo.broadcast_in_dim $amb, dims = [] : ($scalarT) -> $vecM")
            val vb = v("stablehlo.divide $xb, $ambB : $vecM")
            val onesV = v("stablehlo.constant dense<1.0> : $vecM")
            val v1 = v("stablehlo.select $atK, $onesV, $vb : $predM, $vecM")
            val liveB = v("stablehlo.broadcast_in_dim $live, dims = [] : (tensor<i1>) -> $predM")
            val hv = v("stablehlo.select $liveB, $v1, $zeroV : $predM, $vecM")
            // W ← W − τ·v·(vᵀW).
            val vw = v("stablehlo.dot_general $hv, $w, contracting_dims = [0] x [0], $hp : ($vecM, $wT) -> $vecN")
            val vM = v("stablehlo.broadcast_in_dim $hv, dims = [0] : ($vecM) -> $wT")
            val vwM = v("stablehlo.broadcast_in_dim $vw, dims = [1] : ($vecN) -> $wT")
            val outer = v("stablehlo.multiply $vM, $vwM : $wT")
            val tauW = v("stablehlo.broadcast_in_dim $tau, dims = [] : ($scalarT) -> $wT")
            val scaled = v("stablehlo.multiply $tauW, $outer : $wT")
            val w1 = v("stablehlo.subtract $w, $scaled : $wT")
            // Column k becomes (…, β, 0, …) exactly.
            val ri = v("stablehlo.iota dim = 0 : $idxW")
            val ci = v("stablehlo.iota dim = 1 : $idxW")
            val kW = v("stablehlo.broadcast_in_dim $k, dims = [] : ($idxS) -> $idxW")
            val colK = v("stablehlo.compare EQ, $ci, $kW, SIGNED : ($idxW, $idxW) -> $predW")
            val rowBelow = v("stablehlo.compare GT, $ri, $kW, SIGNED : ($idxW, $idxW) -> $predW")
            val rowK = v("stablehlo.compare EQ, $ri, $kW, SIGNED : ($idxW, $idxW) -> $predW")
            val liveW = v("stablehlo.broadcast_in_dim $live, dims = [] : (tensor<i1>) -> $predW")
            val zCell = v("stablehlo.and $colK, $rowBelow : $predW")
            val zLive = v("stablehlo.and $zCell, $liveW : $predW")
            val zeroW = v("stablehlo.constant dense<0.0> : $wT")
            val w2 = v("stablehlo.select $zLive, $zeroW, $w1 : $predW, $wT")
            val bCell = v("stablehlo.and $colK, $rowK : $predW")
            val bLive = v("stablehlo.and $bCell, $liveW : $predW")
            val betaW = v("stablehlo.broadcast_in_dim $beta, dims = [] : ($scalarT) -> $wT")
            val w3 = v("stablehlo.select $bLive, $betaW, $w2 : $predW, $wT")
            // Q ← Q − τ·(Qv)·vᵀ.
            val qv = v("stablehlo.dot_general $q, $hv, contracting_dims = [1] x [0], $hp : ($qT, $vecM) -> $vecM")
            val qvM = v("stablehlo.broadcast_in_dim $qv, dims = [0] : ($vecM) -> $qT")
            val vRow = v("stablehlo.broadcast_in_dim $hv, dims = [1] : ($vecM) -> $qT")
            val qOuter = v("stablehlo.multiply $qvM, $vRow : $qT")
            val tauQ = v("stablehlo.broadcast_in_dim $tau, dims = [] : ($scalarT) -> $qT")
            val qScaled = v("stablehlo.multiply $tauQ, $qOuter : $qT")
            val q1 = v("stablehlo.subtract $q, $qScaled : $qT")
            val k1 = v("stablehlo.add $k, $one : $idxS")
            out.appendLine("$inner\"stablehlo.return\"($k1, $w3, $q1) : ($types) -> ()")
        }
        out.appendLine("$step}) : ($types) -> ($types)")
        if (node.op == OpKind.QR_Q) {
            out.appendLine("$step$name = stablehlo.slice $loop#2 [0:$m, 0:$n] : ($qT) -> ${node.type.toMlir()}")
        } else {
            val top = synth()
            out.appendLine("$step$top = stablehlo.slice $loop#1 [0:$n, 0:$n] : ($wT) -> ${node.type.toMlir()}")
            emitTriangle(step, name, top, node.type, 0.0, 1.0, 1.0)
        }
    }

    /**
     * EIGH_W / EIGH_V → [io.tlaloc.core.LinalgKernels.eigh] in StableHLO: `sym(A)`,
     * then one flat `stablehlo.while` over all `EIGH_SWEEPS · n(n−1)/2` Jacobi
     * rotations (the pair `(p, q)` of step `t` read from two constant tables), each
     * rotating two columns and two rows of `A` and two columns of `V` with
     * `dynamic_slice`/`dynamic_update_slice`; then the diagonal, a stable ascending
     * `stablehlo.sort` carrying the column indices, the columns of `V` reordered by a
     * 0/1 matrix product at `HIGHEST` precision, and each column signed so its
     * largest-magnitude entry (the first on ties) is positive.
     */
    private fun emitEigh(step: String, name: String, a: String, node: DxirOp) {
        val aType = node.operands[0].type
        if (aType.rank > 2) return emitEighBatched(step, name, a, node)
        requireLinalgMatrix(node, aType)
        val n = aType.dims[0]
        require(aType.dims[1] == n) { "${node.op} needs a square operand; got ${aType.dims}" }
        val f = mlirElementType(aType.dtype)
        val t = aType.toMlir()
        val idxS = "tensor<i32>"
        val scalarT = "tensor<$f>"
        val colT = "tensor<${n}x1x$f>"
        val rowT = "tensor<1x${n}x$f>"
        val vecT = "tensor<${n}x$f>"
        val idxV = "tensor<${n}xi32>"
        val idxMat = "tensor<${n}x${n}xi32>"
        val predMat = "tensor<${n}x${n}xi1>"
        val hp = "precision = [HIGHEST, HIGHEST]"
        fun v(line: String, indent: String = step): String = synth().also { out.appendLine("$indent$it = $line") }
        val at = v("stablehlo.transpose $a, dims = [1, 0] : ($t) -> $t")
        val sum = v("stablehlo.add $a, $at : $t")
        val half = v("stablehlo.constant dense<5.0e-01> : $t")
        val sym = v("stablehlo.multiply $sum, $half : $t")
        val ri = v("stablehlo.iota dim = 0 : $idxMat")
        val ci = v("stablehlo.iota dim = 1 : $idxMat")
        val onDiag = v("stablehlo.compare EQ, $ri, $ci, SIGNED : ($idxMat, $idxMat) -> $predMat")
        val eye = v("stablehlo.convert $onDiag : ($predMat) -> $t")
        val pairs = (0 until n).flatMap { p -> (p + 1 until n).map { q -> p to q } }
        var diagonalized = sym
        var vectors = eye
        if (pairs.isNotEmpty()) {
            val total = io.tlaloc.core.LinalgKernels.EIGH_SWEEPS * pairs.size
            val pairT = "tensor<${pairs.size}xi32>"
            val pTab = v("stablehlo.constant dense<[${pairs.joinToString(", ") { it.first.toString() }}]> : $pairT")
            val qTab = v("stablehlo.constant dense<[${pairs.joinToString(", ") { it.second.toString() }}]> : $pairT")
            val t0 = v("stablehlo.constant dense<0> : $idxS")
            val carried = listOf(idxS, t, t)
            val types = carried.joinToString(", ")
            val loop = synth()
            out.appendLine("$step$loop:3 = \"stablehlo.while\"($t0, $sym, $eye) ({")
            val inner = "$step    "
            run {
                val args = List(3) { synth() }
                out.appendLine("$step  ^bb0(${args.indices.joinToString(", ") { "${args[it]}: ${carried[it]}" }}):")
                val lim = v("stablehlo.constant dense<$total> : $idxS", inner)
                val c = v("stablehlo.compare LT, ${args[0]}, $lim, SIGNED : ($idxS, $idxS) -> tensor<i1>", inner)
                out.appendLine("$inner\"stablehlo.return\"($c) : (tensor<i1>) -> ()")
            }
            out.appendLine("$step}, {")
            run {
                val args = List(3) { synth() }
                val (it0, m, vec) = args
                out.appendLine("$step  ^bb0(${args.indices.joinToString(", ") { "${args[it]}: ${carried[it]}" }}):")
                fun w(line: String) = v(line, inner)
                val zero = w("stablehlo.constant dense<0> : $idxS")
                val one = w("stablehlo.constant dense<1> : $idxS")
                val np = w("stablehlo.constant dense<${pairs.size}> : $idxS")
                val slot = w("stablehlo.remainder $it0, $np : $idxS")
                val p1 = w("stablehlo.dynamic_slice $pTab, $slot, sizes = [1] : ($pairT, $idxS) -> tensor<1xi32>")
                val p = w("stablehlo.reshape $p1 : (tensor<1xi32>) -> $idxS")
                val q1 = w("stablehlo.dynamic_slice $qTab, $slot, sizes = [1] : ($pairT, $idxS) -> tensor<1xi32>")
                val q = w("stablehlo.reshape $q1 : (tensor<1xi32>) -> $idxS")
                fun entry(i: String, j: String): String {
                    val e = w("stablehlo.dynamic_slice $m, $i, $j, sizes = [1, 1] : ($t, $idxS, $idxS) -> tensor<1x1x$f>")
                    return w("stablehlo.reshape $e : (tensor<1x1x$f>) -> $scalarT")
                }
                val app = entry(p, p)
                val aqq = entry(q, q)
                val apq = entry(p, q)
                val zeroS = w("stablehlo.constant dense<0.0> : $scalarT")
                val oneS = w("stablehlo.constant dense<1.0> : $scalarT")
                val twoS = w("stablehlo.constant dense<2.0> : $scalarT")
                val isZero = w("stablehlo.compare EQ, $apq, $zeroS, FLOAT : ($scalarT, $scalarT) -> tensor<i1>")
                val diff = w("stablehlo.subtract $aqq, $app : $scalarT")
                val twoApq = w("stablehlo.multiply $twoS, $apq : $scalarT")
                val tau = w("stablehlo.divide $diff, $twoApq : $scalarT")
                val nonNeg = w("stablehlo.compare GE, $tau, $zeroS, FLOAT : ($scalarT, $scalarT) -> tensor<i1>")
                val minusOne = w("stablehlo.constant dense<-1.0> : $scalarT")
                val sg = w("stablehlo.select $nonNeg, $oneS, $minusOne : tensor<i1>, $scalarT")
                val absTau = w("stablehlo.abs $tau : $scalarT")
                val tau2 = w("stablehlo.multiply $tau, $tau : $scalarT")
                val onePlus = w("stablehlo.add $oneS, $tau2 : $scalarT")
                val root = w("stablehlo.sqrt $onePlus : $scalarT")
                val den = w("stablehlo.add $absTau, $root : $scalarT")
                val tt = w("stablehlo.divide $sg, $den : $scalarT")
                val tt2 = w("stablehlo.multiply $tt, $tt : $scalarT")
                val onePlusT = w("stablehlo.add $oneS, $tt2 : $scalarT")
                val rootT = w("stablehlo.sqrt $onePlusT : $scalarT")
                val c0 = w("stablehlo.divide $oneS, $rootT : $scalarT")
                val s0 = w("stablehlo.multiply $tt, $c0 : $scalarT")
                val c = w("stablehlo.select $isZero, $oneS, $c0 : tensor<i1>, $scalarT")
                val sn = w("stablehlo.select $isZero, $zeroS, $s0 : tensor<i1>, $scalarT")
                // (x, y) ↦ (c·x − s·y, s·x + c·y) on two slices of type [sliceT].
                fun rotate(x: String, y: String, sliceT: String): Pair<String, String> {
                    val cB = w("stablehlo.broadcast_in_dim $c, dims = [] : ($scalarT) -> $sliceT")
                    val sB = w("stablehlo.broadcast_in_dim $sn, dims = [] : ($scalarT) -> $sliceT")
                    val cx = w("stablehlo.multiply $cB, $x : $sliceT")
                    val sy = w("stablehlo.multiply $sB, $y : $sliceT")
                    val sx = w("stablehlo.multiply $sB, $x : $sliceT")
                    val cy = w("stablehlo.multiply $cB, $y : $sliceT")
                    return w("stablehlo.subtract $cx, $sy : $sliceT") to w("stablehlo.add $sx, $cy : $sliceT")
                }
                fun rotateColumns(mat: String): String {
                    val cp = w("stablehlo.dynamic_slice $mat, $zero, $p, sizes = [$n, 1] : ($t, $idxS, $idxS) -> $colT")
                    val cq = w("stablehlo.dynamic_slice $mat, $zero, $q, sizes = [$n, 1] : ($t, $idxS, $idxS) -> $colT")
                    val (np1, nq1) = rotate(cp, cq, colT)
                    val m1 = w("stablehlo.dynamic_update_slice $mat, $np1, $zero, $p : ($t, $colT, $idxS, $idxS) -> $t")
                    return w("stablehlo.dynamic_update_slice $m1, $nq1, $zero, $q : ($t, $colT, $idxS, $idxS) -> $t")
                }
                val m2 = rotateColumns(m)
                val rp = w("stablehlo.dynamic_slice $m2, $p, $zero, sizes = [1, $n] : ($t, $idxS, $idxS) -> $rowT")
                val rq = w("stablehlo.dynamic_slice $m2, $q, $zero, sizes = [1, $n] : ($t, $idxS, $idxS) -> $rowT")
                val (nrp, nrq) = rotate(rp, rq, rowT)
                val m3 = w("stablehlo.dynamic_update_slice $m2, $nrp, $p, $zero : ($t, $rowT, $idxS, $idxS) -> $t")
                val m4 = w("stablehlo.dynamic_update_slice $m3, $nrq, $q, $zero : ($t, $rowT, $idxS, $idxS) -> $t")
                val z = w("stablehlo.constant dense<0.0> : tensor<1x1x$f>")
                val m5 = w("stablehlo.dynamic_update_slice $m4, $z, $p, $q : ($t, tensor<1x1x$f>, $idxS, $idxS) -> $t")
                val m6 = w("stablehlo.dynamic_update_slice $m5, $z, $q, $p : ($t, tensor<1x1x$f>, $idxS, $idxS) -> $t")
                val vec2 = rotateColumns(vec)
                val next = w("stablehlo.add $it0, $one : $idxS")
                out.appendLine("$inner\"stablehlo.return\"($next, $m6, $vec2) : ($types) -> ()")
            }
            out.appendLine("$step}) : ($types) -> ($types)")
            diagonalized = "$loop#1"
            vectors = "$loop#2"
        }
        // The diagonal, sorted ascending with its column indices.
        val zeros = v("stablehlo.constant dense<0.0> : $t")
        val diagM = v("stablehlo.select $onDiag, $diagonalized, $zeros : $predMat, $t")
        val zeroS = v("stablehlo.constant dense<0.0> : $scalarT")
        val w0 = v("stablehlo.reduce($diagM init: $zeroS) applies stablehlo.add across dimensions = [1] : ($t, $scalarT) -> $vecT")
        val iv = v("stablehlo.iota dim = 0 : $idxV")
        val sorted = synth()
        out.appendLine("$step$sorted:2 = \"stablehlo.sort\"($w0, $iv) ({")
        run {
            val x = synth(); val y = synth(); val i = synth(); val j = synth(); val lt = synth()
            out.appendLine("$step  ^bb0($x: $scalarT, $y: $scalarT, $i: tensor<i32>, $j: tensor<i32>):")
            out.appendLine("$step    $lt = stablehlo.compare LT, $x, $y, FLOAT : ($scalarT, $scalarT) -> tensor<i1>")
            out.appendLine("$step    \"stablehlo.return\"($lt) : (tensor<i1>) -> ()")
        }
        out.appendLine("$step}) {dimension = 0 : i64, is_stable = true} : ($vecT, $idxV) -> ($vecT, $idxV)")
        if (node.op == OpKind.EIGH_W) {
            out.appendLine("$step$name = stablehlo.add $sorted#0, ${v("stablehlo.constant dense<0.0> : $vecT")} : $vecT")
            return
        }
        // V's columns in sorted order: V·P with P[i][j] = (order[j] == i).
        val orderB = v("stablehlo.broadcast_in_dim $sorted#1, dims = [1] : ($idxV) -> $idxMat")
        val pick = v("stablehlo.compare EQ, $ri, $orderB, SIGNED : ($idxMat, $idxMat) -> $predMat")
        val pMat = v("stablehlo.convert $pick : ($predMat) -> $t")
        val vs = v("stablehlo.dot_general $vectors, $pMat, contracting_dims = [1] x [0], $hp : ($t, $t) -> $t")
        // Sign: the first largest-magnitude entry of each column positive.
        val absV = v("stablehlo.abs $vs : $t")
        val negOne = v("stablehlo.constant dense<-1.0> : $scalarT")
        val colMax = v("stablehlo.reduce($absV init: $negOne) applies stablehlo.maximum across dimensions = [0] : ($t, $scalarT) -> $vecT")
        val colMaxB = v("stablehlo.broadcast_in_dim $colMax, dims = [1] : ($vecT) -> $t")
        val atMax = v("stablehlo.compare EQ, $absV, $colMaxB, FLOAT : ($t, $t) -> $predMat")
        val nM = v("stablehlo.constant dense<$n> : $idxMat")
        val rowIfMax = v("stablehlo.select $atMax, $ri, $nM : $predMat, $idxMat")
        val nS = v("stablehlo.constant dense<$n> : tensor<i32>")
        val firstRow = v("stablehlo.reduce($rowIfMax init: $nS) applies stablehlo.minimum across dimensions = [0] : ($idxMat, tensor<i32>) -> $idxV")
        val firstB = v("stablehlo.broadcast_in_dim $firstRow, dims = [1] : ($idxV) -> $idxMat")
        val isFirst = v("stablehlo.compare EQ, $ri, $firstB, SIGNED : ($idxMat, $idxMat) -> $predMat")
        val lead = v("stablehlo.select $isFirst, $vs, $zeros : $predMat, $t")
        val leadV = v("stablehlo.reduce($lead init: $zeroS) applies stablehlo.add across dimensions = [0] : ($t, $scalarT) -> $vecT")
        val zeroV = v("stablehlo.constant dense<0.0> : $vecT")
        val neg = v("stablehlo.compare LT, $leadV, $zeroV, FLOAT : ($vecT, $vecT) -> tensor<${n}xi1>")
        val onesV = v("stablehlo.constant dense<1.0> : $vecT")
        val minusV = v("stablehlo.constant dense<-1.0> : $vecT")
        val sign = v("stablehlo.select $neg, $minusV, $onesV : tensor<${n}xi1>, $vecT")
        val signB = v("stablehlo.broadcast_in_dim $sign, dims = [1] : ($vecT) -> $t")
        out.appendLine("$step$name = stablehlo.multiply $vs, $signB : $t")
    }

    /**
     * QR_Q / QR_R over matrices along leading batch axes: [emitQr]'s Householder loop on
     * `[N, m, n]` (leading axes flattened to one and restored). The column `k` is shared;
     * each matrix has its own reflection (its scalars are `[N]` vectors).
     */
    private fun emitQrBatched(step: String, name: String, a: String, node: DxirOp) {
        val aType = node.operands[0].type
        requireLinalgBatchedMatrix(node, aType)
        val r = aType.rank
        val m = aType.dims[r - 2]
        val n = aType.dims[r - 1]
        require(m >= n) { "${node.op} needs rows ≥ columns; got ${aType.dims}" }
        val nb = aType.dims.take(r - 2).fold(1) { x, y -> x * y }
        val f = mlirElementType(aType.dtype)
        val a3 = DxirType(aType.dtype, listOf(nb, m, n))
        val wT = a3.toMlir()
        val qT = "tensor<${nb}x${m}x${m}x$f>"
        val idxS = "tensor<i32>"
        val bT = "tensor<${nb}x$f>"
        val predB = "tensor<${nb}xi1>"
        val vecM = "tensor<${nb}x${m}x$f>"
        val vecN = "tensor<${nb}x${n}x$f>"
        val scalarT = "tensor<$f>"
        val idxM = "tensor<${nb}x${m}xi32>"
        val predM = "tensor<${nb}x${m}xi1>"
        val idxW = "tensor<${nb}x${m}x${n}xi32>"
        val predW = "tensor<${nb}x${m}x${n}xi1>"
        val idxQ = "tensor<${nb}x${m}x${m}xi32>"
        val predQ = "tensor<${nb}x${m}x${m}xi1>"
        val hp = "precision = [HIGHEST, HIGHEST]"
        val a0 = reshapeTo(step, a, aType, a3.dims)
        val k0 = synth(); val q0 = synth()
        out.appendLine("$step$k0 = stablehlo.constant dense<0> : $idxS")
        run {
            val ri = synth(); val ci = synth(); val eq = synth()
            out.appendLine("$step$ri = stablehlo.iota dim = 1 : $idxQ")
            out.appendLine("$step$ci = stablehlo.iota dim = 2 : $idxQ")
            out.appendLine("$step$eq = stablehlo.compare EQ, $ri, $ci, SIGNED : ($idxQ, $idxQ) -> $predQ")
            out.appendLine("$step$q0 = stablehlo.convert $eq : ($predQ) -> $qT")
        }
        val carried = listOf(idxS, wT, qT)
        val types = carried.joinToString(", ")
        val loop = synth()
        out.appendLine("$step$loop:3 = \"stablehlo.while\"($k0, $a0, $q0) ({")
        val inner = "$step    "
        run {
            val args = List(3) { synth() }
            out.appendLine("$step  ^bb0(${args.indices.joinToString(", ") { "${args[it]}: ${carried[it]}" }}):")
            val nC = synth(); val c = synth()
            out.appendLine("$inner$nC = stablehlo.constant dense<$n> : $idxS")
            out.appendLine("$inner$c = stablehlo.compare LT, ${args[0]}, $nC, SIGNED : ($idxS, $idxS) -> tensor<i1>")
            out.appendLine("$inner\"stablehlo.return\"($c) : (tensor<i1>) -> ()")
        }
        out.appendLine("$step}, {")
        run {
            val args = List(3) { synth() }
            val (k, w, q) = args
            out.appendLine("$step  ^bb0(${args.indices.joinToString(", ") { "${args[it]}: ${carried[it]}" }}):")
            fun v(line: String): String = synth().also { out.appendLine("$inner$it = $line") }
            fun bB(x: String, from: String, to: String) = v("stablehlo.broadcast_in_dim $x, dims = [0] : ($from) -> $to")
            val zero = v("stablehlo.constant dense<0> : $idxS")
            val one = v("stablehlo.constant dense<1> : $idxS")
            val iv = v("stablehlo.iota dim = 1 : $idxM")
            val kb = v("stablehlo.broadcast_in_dim $k, dims = [] : ($idxS) -> $idxM")
            val col = v("stablehlo.dynamic_slice $w, $zero, $zero, $k, sizes = [$nb, $m, 1] : ($wT, $idxS, $idxS, $idxS) -> tensor<${nb}x${m}x1x$f>")
            val x = v("stablehlo.reshape $col : (tensor<${nb}x${m}x1x$f>) -> $vecM")
            val ak = v("stablehlo.dynamic_slice $w, $zero, $k, $k, sizes = [$nb, 1, 1] : ($wT, $idxS, $idxS, $idxS) -> tensor<${nb}x1x1x$f>")
            val alpha = v("stablehlo.reshape $ak : (tensor<${nb}x1x1x$f>) -> $bT")
            val below = v("stablehlo.compare GT, $iv, $kb, SIGNED : ($idxM, $idxM) -> $predM")
            val atK = v("stablehlo.compare EQ, $iv, $kb, SIGNED : ($idxM, $idxM) -> $predM")
            val zeroV = v("stablehlo.constant dense<0.0> : $vecM")
            val xb = v("stablehlo.select $below, $x, $zeroV : $predM, $vecM")
            val sq = v("stablehlo.multiply $xb, $xb : $vecM")
            val zeroS = v("stablehlo.constant dense<0.0> : $scalarT")
            val xn2 = v("stablehlo.reduce($sq init: $zeroS) applies stablehlo.add across dimensions = [1] : ($vecM, $scalarT) -> $bT")
            val zeroBv = v("stablehlo.constant dense<0.0> : $bT")
            val live = v("stablehlo.compare GT, $xn2, $zeroBv, FLOAT : ($bT, $bT) -> $predB")
            val nonNeg = v("stablehlo.compare GE, $alpha, $zeroBv, FLOAT : ($bT, $bT) -> $predB")
            val oneB = v("stablehlo.constant dense<1.0> : $bT")
            val minusOneB = v("stablehlo.constant dense<-1.0> : $bT")
            val sgn = v("stablehlo.select $nonNeg, $oneB, $minusOneB : $predB, $bT")
            val a2 = v("stablehlo.multiply $alpha, $alpha : $bT")
            val nrm2 = v("stablehlo.add $a2, $xn2 : $bT")
            val nrm = v("stablehlo.sqrt $nrm2 : $bT")
            val negSgn = v("stablehlo.negate $sgn : $bT")
            val beta = v("stablehlo.multiply $negSgn, $nrm : $bT")
            val bma = v("stablehlo.subtract $beta, $alpha : $bT")
            val tau0 = v("stablehlo.divide $bma, $beta : $bT")
            val tau = v("stablehlo.select $live, $tau0, $zeroBv : $predB, $bT")
            val amb = v("stablehlo.subtract $alpha, $beta : $bT")
            val ambB = bB(amb, bT, vecM)
            val vb = v("stablehlo.divide $xb, $ambB : $vecM")
            val onesV = v("stablehlo.constant dense<1.0> : $vecM")
            val v1 = v("stablehlo.select $atK, $onesV, $vb : $predM, $vecM")
            val liveB = bB(live, predB, predM)
            val hv = v("stablehlo.select $liveB, $v1, $zeroV : $predM, $vecM")
            // W ← W − τ·v·(vᵀW), per matrix.
            val vw = v("stablehlo.dot_general $hv, $w, batching_dims = [0] x [0], contracting_dims = [1] x [1], $hp : ($vecM, $wT) -> $vecN")
            val vM = v("stablehlo.broadcast_in_dim $hv, dims = [0, 1] : ($vecM) -> $wT")
            val vwM = v("stablehlo.broadcast_in_dim $vw, dims = [0, 2] : ($vecN) -> $wT")
            val outer = v("stablehlo.multiply $vM, $vwM : $wT")
            val tauW = bB(tau, bT, wT)
            val scaled = v("stablehlo.multiply $tauW, $outer : $wT")
            val w1 = v("stablehlo.subtract $w, $scaled : $wT")
            // Column k becomes (…, β, 0, …) exactly.
            val ri = v("stablehlo.iota dim = 1 : $idxW")
            val ci = v("stablehlo.iota dim = 2 : $idxW")
            val kW = v("stablehlo.broadcast_in_dim $k, dims = [] : ($idxS) -> $idxW")
            val colK = v("stablehlo.compare EQ, $ci, $kW, SIGNED : ($idxW, $idxW) -> $predW")
            val rowBelow = v("stablehlo.compare GT, $ri, $kW, SIGNED : ($idxW, $idxW) -> $predW")
            val rowK = v("stablehlo.compare EQ, $ri, $kW, SIGNED : ($idxW, $idxW) -> $predW")
            val liveW = bB(live, predB, predW)
            val zCell = v("stablehlo.and $colK, $rowBelow : $predW")
            val zLive = v("stablehlo.and $zCell, $liveW : $predW")
            val zeroW = v("stablehlo.constant dense<0.0> : $wT")
            val w2 = v("stablehlo.select $zLive, $zeroW, $w1 : $predW, $wT")
            val bCell = v("stablehlo.and $colK, $rowK : $predW")
            val bLive = v("stablehlo.and $bCell, $liveW : $predW")
            val betaW = bB(beta, bT, wT)
            val w3 = v("stablehlo.select $bLive, $betaW, $w2 : $predW, $wT")
            // Q ← Q − τ·(Qv)·vᵀ, per matrix.
            val qv = v("stablehlo.dot_general $q, $hv, batching_dims = [0] x [0], contracting_dims = [2] x [1], $hp : ($qT, $vecM) -> $vecM")
            val qvM = v("stablehlo.broadcast_in_dim $qv, dims = [0, 1] : ($vecM) -> $qT")
            val vRow = v("stablehlo.broadcast_in_dim $hv, dims = [0, 2] : ($vecM) -> $qT")
            val qOuter = v("stablehlo.multiply $qvM, $vRow : $qT")
            val tauQ = bB(tau, bT, qT)
            val qScaled = v("stablehlo.multiply $tauQ, $qOuter : $qT")
            val q1 = v("stablehlo.subtract $q, $qScaled : $qT")
            val k1 = v("stablehlo.add $k, $one : $idxS")
            out.appendLine("$inner\"stablehlo.return\"($k1, $w3, $q1) : ($types) -> ()")
        }
        out.appendLine("$step}) : ($types) -> ($types)")
        val lead = aType.dims.take(r - 2)
        if (node.op == OpKind.QR_Q) {
            val q3 = DxirType(aType.dtype, listOf(nb, m, n))
            val sl = synth()
            out.appendLine("$step$sl = stablehlo.slice $loop#2 [0:$nb, 0:$m, 0:$n] : ($qT) -> ${q3.toMlir()}")
            out.appendLine("$step$name = stablehlo.reshape $sl : (${q3.toMlir()}) -> ${node.type.toMlir()}")
        } else {
            val r3 = DxirType(aType.dtype, listOf(nb, n, n))
            val top = synth()
            out.appendLine("$step$top = stablehlo.slice $loop#1 [0:$nb, 0:$n, 0:$n] : ($wT) -> ${r3.toMlir()}")
            val upper = synth()
            emitTriangle(step, upper, top, r3, 0.0, 1.0, 1.0)
            out.appendLine("$step$name = stablehlo.reshape $upper : (${r3.toMlir()}) -> ${DxirType(aType.dtype, lead + listOf(n, n)).toMlir()}")
        }
    }

    /**
     * EIGH_W / EIGH_V over matrices along leading batch axes: [emitEigh]'s Jacobi loop on
     * `[N, n, n]` (leading axes flattened to one and restored). The pair `(p, q)` of each
     * step is shared; each matrix has its own rotation (`c`, `s` are `[N]` vectors).
     */
    private fun emitEighBatched(step: String, name: String, a: String, node: DxirOp) {
        val aType = node.operands[0].type
        requireLinalgBatchedMatrix(node, aType)
        val r = aType.rank
        val n = aType.dims[r - 1]
        require(aType.dims[r - 2] == n) { "${node.op} needs square matrices; got ${aType.dims}" }
        val nb = aType.dims.take(r - 2).fold(1) { x, y -> x * y }
        val lead = aType.dims.take(r - 2)
        val f = mlirElementType(aType.dtype)
        val a3 = DxirType(aType.dtype, listOf(nb, n, n))
        val t = a3.toMlir()
        val idxS = "tensor<i32>"
        val scalarT = "tensor<$f>"
        val bT = "tensor<${nb}x$f>"
        val predB = "tensor<${nb}xi1>"
        val colT = "tensor<${nb}x${n}x1x$f>"
        val rowT = "tensor<${nb}x1x${n}x$f>"
        val vecT = "tensor<${nb}x${n}x$f>"
        val idxV = "tensor<${nb}x${n}xi32>"
        val predV = "tensor<${nb}x${n}xi1>"
        val idxMat = "tensor<${nb}x${n}x${n}xi32>"
        val predMat = "tensor<${nb}x${n}x${n}xi1>"
        val hp = "precision = [HIGHEST, HIGHEST]"
        fun v(line: String, indent: String = step): String = synth().also { out.appendLine("$indent$it = $line") }
        val a0 = reshapeTo(step, a, aType, a3.dims)
        val at = v("stablehlo.transpose $a0, dims = [0, 2, 1] : ($t) -> $t")
        val sum = v("stablehlo.add $a0, $at : $t")
        val half = v("stablehlo.constant dense<5.0e-01> : $t")
        val sym = v("stablehlo.multiply $sum, $half : $t")
        val ri = v("stablehlo.iota dim = 1 : $idxMat")
        val ci = v("stablehlo.iota dim = 2 : $idxMat")
        val onDiag = v("stablehlo.compare EQ, $ri, $ci, SIGNED : ($idxMat, $idxMat) -> $predMat")
        val eye = v("stablehlo.convert $onDiag : ($predMat) -> $t")
        val pairs = (0 until n).flatMap { p -> (p + 1 until n).map { q -> p to q } }
        var diagonalized = sym
        var vectors = eye
        if (pairs.isNotEmpty()) {
            val total = io.tlaloc.core.LinalgKernels.EIGH_SWEEPS * pairs.size
            val pairT = "tensor<${pairs.size}xi32>"
            val pTab = v("stablehlo.constant dense<[${pairs.joinToString(", ") { it.first.toString() }}]> : $pairT")
            val qTab = v("stablehlo.constant dense<[${pairs.joinToString(", ") { it.second.toString() }}]> : $pairT")
            val t0 = v("stablehlo.constant dense<0> : $idxS")
            val carried = listOf(idxS, t, t)
            val types = carried.joinToString(", ")
            val loop = synth()
            out.appendLine("$step$loop:3 = \"stablehlo.while\"($t0, $sym, $eye) ({")
            val inner = "$step    "
            run {
                val args = List(3) { synth() }
                out.appendLine("$step  ^bb0(${args.indices.joinToString(", ") { "${args[it]}: ${carried[it]}" }}):")
                val lim = v("stablehlo.constant dense<$total> : $idxS", inner)
                val c = v("stablehlo.compare LT, ${args[0]}, $lim, SIGNED : ($idxS, $idxS) -> tensor<i1>", inner)
                out.appendLine("$inner\"stablehlo.return\"($c) : (tensor<i1>) -> ()")
            }
            out.appendLine("$step}, {")
            run {
                val args = List(3) { synth() }
                val (it0, m, vec) = args
                out.appendLine("$step  ^bb0(${args.indices.joinToString(", ") { "${args[it]}: ${carried[it]}" }}):")
                fun w(line: String) = v(line, inner)
                val zero = w("stablehlo.constant dense<0> : $idxS")
                val one = w("stablehlo.constant dense<1> : $idxS")
                val np = w("stablehlo.constant dense<${pairs.size}> : $idxS")
                val slot = w("stablehlo.remainder $it0, $np : $idxS")
                val p1 = w("stablehlo.dynamic_slice $pTab, $slot, sizes = [1] : ($pairT, $idxS) -> tensor<1xi32>")
                val p = w("stablehlo.reshape $p1 : (tensor<1xi32>) -> $idxS")
                val q1 = w("stablehlo.dynamic_slice $qTab, $slot, sizes = [1] : ($pairT, $idxS) -> tensor<1xi32>")
                val q = w("stablehlo.reshape $q1 : (tensor<1xi32>) -> $idxS")
                fun entry(i: String, j: String): String {
                    val e = w("stablehlo.dynamic_slice $m, $zero, $i, $j, sizes = [$nb, 1, 1] : ($t, $idxS, $idxS, $idxS) -> tensor<${nb}x1x1x$f>")
                    return w("stablehlo.reshape $e : (tensor<${nb}x1x1x$f>) -> $bT")
                }
                val app = entry(p, p)
                val aqq = entry(q, q)
                val apq = entry(p, q)
                val zeroS = w("stablehlo.constant dense<0.0> : $bT")
                val oneS = w("stablehlo.constant dense<1.0> : $bT")
                val twoS = w("stablehlo.constant dense<2.0> : $bT")
                val isZero = w("stablehlo.compare EQ, $apq, $zeroS, FLOAT : ($bT, $bT) -> $predB")
                val diff = w("stablehlo.subtract $aqq, $app : $bT")
                val twoApq = w("stablehlo.multiply $twoS, $apq : $bT")
                val tau = w("stablehlo.divide $diff, $twoApq : $bT")
                val nonNeg = w("stablehlo.compare GE, $tau, $zeroS, FLOAT : ($bT, $bT) -> $predB")
                val minusOne = w("stablehlo.constant dense<-1.0> : $bT")
                val sg = w("stablehlo.select $nonNeg, $oneS, $minusOne : $predB, $bT")
                val absTau = w("stablehlo.abs $tau : $bT")
                val tau2 = w("stablehlo.multiply $tau, $tau : $bT")
                val onePlus = w("stablehlo.add $oneS, $tau2 : $bT")
                val root = w("stablehlo.sqrt $onePlus : $bT")
                val den = w("stablehlo.add $absTau, $root : $bT")
                val tt = w("stablehlo.divide $sg, $den : $bT")
                val tt2 = w("stablehlo.multiply $tt, $tt : $bT")
                val onePlusT = w("stablehlo.add $oneS, $tt2 : $bT")
                val rootT = w("stablehlo.sqrt $onePlusT : $bT")
                val c0 = w("stablehlo.divide $oneS, $rootT : $bT")
                val s0 = w("stablehlo.multiply $tt, $c0 : $bT")
                val c = w("stablehlo.select $isZero, $oneS, $c0 : $predB, $bT")
                val sn = w("stablehlo.select $isZero, $zeroS, $s0 : $predB, $bT")
                fun rotate(x: String, y: String, sliceT: String): Pair<String, String> {
                    val cB = w("stablehlo.broadcast_in_dim $c, dims = [0] : ($bT) -> $sliceT")
                    val sB = w("stablehlo.broadcast_in_dim $sn, dims = [0] : ($bT) -> $sliceT")
                    val cx = w("stablehlo.multiply $cB, $x : $sliceT")
                    val sy = w("stablehlo.multiply $sB, $y : $sliceT")
                    val sx = w("stablehlo.multiply $sB, $x : $sliceT")
                    val cy = w("stablehlo.multiply $cB, $y : $sliceT")
                    return w("stablehlo.subtract $cx, $sy : $sliceT") to w("stablehlo.add $sx, $cy : $sliceT")
                }
                fun rotateColumns(mat: String): String {
                    val cp = w("stablehlo.dynamic_slice $mat, $zero, $zero, $p, sizes = [$nb, $n, 1] : ($t, $idxS, $idxS, $idxS) -> $colT")
                    val cq = w("stablehlo.dynamic_slice $mat, $zero, $zero, $q, sizes = [$nb, $n, 1] : ($t, $idxS, $idxS, $idxS) -> $colT")
                    val (np1, nq1) = rotate(cp, cq, colT)
                    val m1 = w("stablehlo.dynamic_update_slice $mat, $np1, $zero, $zero, $p : ($t, $colT, $idxS, $idxS, $idxS) -> $t")
                    return w("stablehlo.dynamic_update_slice $m1, $nq1, $zero, $zero, $q : ($t, $colT, $idxS, $idxS, $idxS) -> $t")
                }
                val m2 = rotateColumns(m)
                val rp = w("stablehlo.dynamic_slice $m2, $zero, $p, $zero, sizes = [$nb, 1, $n] : ($t, $idxS, $idxS, $idxS) -> $rowT")
                val rq = w("stablehlo.dynamic_slice $m2, $zero, $q, $zero, sizes = [$nb, 1, $n] : ($t, $idxS, $idxS, $idxS) -> $rowT")
                val (nrp, nrq) = rotate(rp, rq, rowT)
                val m3 = w("stablehlo.dynamic_update_slice $m2, $nrp, $zero, $p, $zero : ($t, $rowT, $idxS, $idxS, $idxS) -> $t")
                val m4 = w("stablehlo.dynamic_update_slice $m3, $nrq, $zero, $q, $zero : ($t, $rowT, $idxS, $idxS, $idxS) -> $t")
                val z = w("stablehlo.constant dense<0.0> : tensor<${nb}x1x1x$f>")
                val m5 = w("stablehlo.dynamic_update_slice $m4, $z, $zero, $p, $q : ($t, tensor<${nb}x1x1x$f>, $idxS, $idxS, $idxS) -> $t")
                val m6 = w("stablehlo.dynamic_update_slice $m5, $z, $zero, $q, $p : ($t, tensor<${nb}x1x1x$f>, $idxS, $idxS, $idxS) -> $t")
                val vec2 = rotateColumns(vec)
                val next = w("stablehlo.add $it0, $one : $idxS")
                out.appendLine("$inner\"stablehlo.return\"($next, $m6, $vec2) : ($types) -> ()")
            }
            out.appendLine("$step}) : ($types) -> ($types)")
            diagonalized = "$loop#1"
            vectors = "$loop#2"
        }
        // Each matrix's diagonal, sorted ascending with its column indices.
        val zeros = v("stablehlo.constant dense<0.0> : $t")
        val diagM = v("stablehlo.select $onDiag, $diagonalized, $zeros : $predMat, $t")
        val zeroS = v("stablehlo.constant dense<0.0> : $scalarT")
        val w0 = v("stablehlo.reduce($diagM init: $zeroS) applies stablehlo.add across dimensions = [2] : ($t, $scalarT) -> $vecT")
        val iv = v("stablehlo.iota dim = 1 : $idxV")
        val sorted = synth()
        out.appendLine("$step$sorted:2 = \"stablehlo.sort\"($w0, $iv) ({")
        run {
            val x = synth(); val y = synth(); val i = synth(); val j = synth(); val lt = synth()
            out.appendLine("$step  ^bb0($x: $scalarT, $y: $scalarT, $i: tensor<i32>, $j: tensor<i32>):")
            out.appendLine("$step    $lt = stablehlo.compare LT, $x, $y, FLOAT : ($scalarT, $scalarT) -> tensor<i1>")
            out.appendLine("$step    \"stablehlo.return\"($lt) : (tensor<i1>) -> ()")
        }
        out.appendLine("$step}) {dimension = 1 : i64, is_stable = true} : ($vecT, $idxV) -> ($vecT, $idxV)")
        if (node.op == OpKind.EIGH_W) {
            out.appendLine("$step$name = stablehlo.reshape $sorted#0 : ($vecT) -> ${node.type.toMlir()}")
            return
        }
        // Each matrix's V with columns in sorted order: V·P, P[i][j] = (order[j] == i).
        val orderB = v("stablehlo.broadcast_in_dim $sorted#1, dims = [0, 2] : ($idxV) -> $idxMat")
        val pick = v("stablehlo.compare EQ, $ri, $orderB, SIGNED : ($idxMat, $idxMat) -> $predMat")
        val pMat = v("stablehlo.convert $pick : ($predMat) -> $t")
        val vs = v("stablehlo.dot_general $vectors, $pMat, batching_dims = [0] x [0], contracting_dims = [2] x [1], $hp : ($t, $t) -> $t")
        // Sign: the first largest-magnitude entry of each column positive.
        val absV = v("stablehlo.abs $vs : $t")
        val negOne = v("stablehlo.constant dense<-1.0> : $scalarT")
        val colMax = v("stablehlo.reduce($absV init: $negOne) applies stablehlo.maximum across dimensions = [1] : ($t, $scalarT) -> $vecT")
        val colMaxB = v("stablehlo.broadcast_in_dim $colMax, dims = [0, 2] : ($vecT) -> $t")
        val atMax = v("stablehlo.compare EQ, $absV, $colMaxB, FLOAT : ($t, $t) -> $predMat")
        val nM = v("stablehlo.constant dense<$n> : $idxMat")
        val rowIfMax = v("stablehlo.select $atMax, $ri, $nM : $predMat, $idxMat")
        val nS = v("stablehlo.constant dense<$n> : tensor<i32>")
        val firstRow = v("stablehlo.reduce($rowIfMax init: $nS) applies stablehlo.minimum across dimensions = [1] : ($idxMat, tensor<i32>) -> $idxV")
        val firstB = v("stablehlo.broadcast_in_dim $firstRow, dims = [0, 2] : ($idxV) -> $idxMat")
        val isFirst = v("stablehlo.compare EQ, $ri, $firstB, SIGNED : ($idxMat, $idxMat) -> $predMat")
        val leadM = v("stablehlo.select $isFirst, $vs, $zeros : $predMat, $t")
        val leadV = v("stablehlo.reduce($leadM init: $zeroS) applies stablehlo.add across dimensions = [1] : ($t, $scalarT) -> $vecT")
        val zeroV = v("stablehlo.constant dense<0.0> : $vecT")
        val neg = v("stablehlo.compare LT, $leadV, $zeroV, FLOAT : ($vecT, $vecT) -> $predV")
        val onesV = v("stablehlo.constant dense<1.0> : $vecT")
        val minusV = v("stablehlo.constant dense<-1.0> : $vecT")
        val sign = v("stablehlo.select $neg, $minusV, $onesV : $predV, $vecT")
        val signB = v("stablehlo.broadcast_in_dim $sign, dims = [0, 2] : ($vecT) -> $t")
        val signed = v("stablehlo.multiply $vs, $signB : $t")
        out.appendLine("$step$name = stablehlo.reshape $signed : ($t) -> ${DxirType(aType.dtype, lead + listOf(n, n)).toMlir()}")
    }

    /** DET → [emitLu], the product of the factor's diagonal, negated for an odd swap count. */
    private fun emitDet(step: String, name: String, a: String, node: DxirOp) {
        val aType = node.operands[0].type
        if (aType.rank > 2) return emitDetBatched(step, name, a, node)
        requireLinalgMatrix(node, aType)
        require(aType.dims[0] == aType.dims[1]) { "DET needs a square A; got ${aType.dims}" }
        val n = aType.dims[0]
        val t = aType.toMlir()
        val scalarT = node.type.toMlir()
        val lu = emitLu(step, a, aType)
        fun v(line: String): String = synth().also { out.appendLine("$step$it = $line") }
        val idxMat = "tensor<${n}x${n}xi32>"
        val predMat = "tensor<${n}x${n}xi1>"
        val ri = v("stablehlo.iota dim = 0 : $idxMat")
        val ci = v("stablehlo.iota dim = 1 : $idxMat")
        val onDiag = v("stablehlo.compare EQ, $ri, $ci, SIGNED : ($idxMat, $idxMat) -> $predMat")
        val ones = v("stablehlo.constant dense<1.0> : $t")
        val diag = v("stablehlo.select $onDiag, ${lu.lu}, $ones : $predMat, $t")
        val oneS = v("stablehlo.constant dense<1.0> : $scalarT")
        val prod = v(
            "stablehlo.reduce($diag init: $oneS) applies stablehlo.multiply across dimensions = [0, 1] " +
                ": ($t, $scalarT) -> $scalarT",
        )
        val two = v("stablehlo.constant dense<2> : tensor<i32>")
        val odd = v("stablehlo.remainder ${lu.swaps}, $two : tensor<i32>")
        val oddF = v("stablehlo.convert $odd : (tensor<i32>) -> $scalarT")
        val twoF = v("stablehlo.constant dense<2.0> : $scalarT")
        val twice = v("stablehlo.multiply $oddF, $twoF : $scalarT")
        val sign = v("stablehlo.subtract $oneS, $twice : $scalarT")
        out.appendLine("$step$name = stablehlo.multiply $sign, $prod : $scalarT")
    }

    // ---- LU with leading batch axes (vmap). The rank-2 functions above are unchanged; these
    // flatten the leading axes to one batch axis N, run the same algorithm on all N matrices
    // at once (the column k is shared; the pivot row is per matrix, so rows move by one-hot
    // selects instead of dynamic slices), and restore the leading axes.

    /** [x] of type [from] reshaped to [toDims] (no-op when equal). */
    private fun reshapeTo(step: String, x: String, from: DxirType, toDims: List<Int>): String {
        if (from.dims == toDims) return x
        val to = DxirType(from.dtype, toDims)
        val r = synth()
        out.appendLine("$step$r = stablehlo.reshape $x : (${from.toMlir()}) -> ${to.toMlir()}")
        return r
    }

    /** [emitLu] over `N` matrices `[N, n, n]`: packed factors `[N, n, n]`, permutations `[N, n]`, swap counts `[N]`. */
    private fun emitLuBatched(step: String, a: String, type: DxirType): LuValues {
        val (nb, n) = type.dims[0] to type.dims[1]
        val f = mlirElementType(type.dtype)
        val t = type.toMlir()
        val idxS = "tensor<i32>"
        val idxB = "tensor<${nb}xi32>"
        val permT = "tensor<${nb}x${n}xi32>"
        val vecT = "tensor<${nb}x${n}x$f>"
        val bT = "tensor<${nb}x$f>"
        val predB = "tensor<${nb}xi1>"
        val predV = "tensor<${nb}x${n}xi1>"
        val idxM = "tensor<${nb}x${n}x${n}xi32>"
        val predM = "tensor<${nb}x${n}x${n}xi1>"
        val scalarT = "tensor<$f>"
        val k0 = synth(); val perm0 = synth(); val sw0 = synth()
        out.appendLine("$step$k0 = stablehlo.constant dense<0> : $idxS")
        out.appendLine("$step$perm0 = stablehlo.iota dim = 1 : $permT")
        out.appendLine("$step$sw0 = stablehlo.constant dense<0> : $idxB")
        val carried = listOf(idxS, t, permT, idxB)
        val types = carried.joinToString(", ")
        val loop = synth()
        out.appendLine("$step$loop:4 = \"stablehlo.while\"($k0, $a, $perm0, $sw0) ({")
        val inner = "$step    "
        run {
            val args = List(4) { synth() }
            out.appendLine("$step  ^bb0(${args.indices.joinToString(", ") { "${args[it]}: ${carried[it]}" }}):")
            val nC = synth(); val c = synth()
            out.appendLine("$inner$nC = stablehlo.constant dense<$n> : $idxS")
            out.appendLine("$inner$c = stablehlo.compare LT, ${args[0]}, $nC, SIGNED : ($idxS, $idxS) -> tensor<i1>")
            out.appendLine("$inner\"stablehlo.return\"($c) : (tensor<i1>) -> ()")
        }
        out.appendLine("$step}, {")
        run {
            val args = List(4) { synth() }
            val (k, m, perm, swaps) = args
            out.appendLine("$step  ^bb0(${args.indices.joinToString(", ") { "${args[it]}: ${carried[it]}" }}):")
            fun v(line: String): String = synth().also { out.appendLine("$inner$it = $line") }
            val zero = v("stablehlo.constant dense<0> : $idxS")
            val one = v("stablehlo.constant dense<1> : $idxS")
            val nC = v("stablehlo.constant dense<$n> : $idxS")
            val iv = v("stablehlo.iota dim = 1 : $permT")
            val kb = v("stablehlo.broadcast_in_dim $k, dims = [] : ($idxS) -> $permT")
            val kN = v("stablehlo.broadcast_in_dim $k, dims = [] : ($idxS) -> $idxB")
            // Pivot row per matrix: the first i ≥ k with the largest |A[i][k]|, a NaN never chosen.
            val col = v("stablehlo.dynamic_slice $m, $zero, $zero, $k, sizes = [$nb, $n, 1] : ($t, $idxS, $idxS, $idxS) -> tensor<${nb}x${n}x1x$f>")
            val colV = v("stablehlo.reshape $col : (tensor<${nb}x${n}x1x$f>) -> $vecT")
            val absC = v("stablehlo.abs $colV : $vecT")
            val above = v("stablehlo.compare LT, $iv, $kb, SIGNED : ($permT, $permT) -> $predV")
            val negOne = v("stablehlo.constant dense<-1.0> : $vecT")
            val isNan = v("stablehlo.compare NE, $absC, $absC, FLOAT : ($vecT, $vecT) -> $predV")
            val noNan = v("stablehlo.select $isNan, $negOne, $absC : $predV, $vecT")
            val masked = v("stablehlo.select $above, $negOne, $noNan : $predV, $vecT")
            val maxInit = v("stablehlo.constant dense<-1.0> : $scalarT")
            val mx = v(
                "stablehlo.reduce($masked init: $maxInit) applies stablehlo.maximum across dimensions = [1] " +
                    ": ($vecT, $scalarT) -> $bT",
            )
            val mxB = v("stablehlo.broadcast_in_dim $mx, dims = [0] : ($bT) -> $vecT")
            val atMax = v("stablehlo.compare EQ, $masked, $mxB, FLOAT : ($vecT, $vecT) -> $predV")
            val nV = v("stablehlo.constant dense<$n> : $permT")
            val cand = v("stablehlo.select $atMax, $iv, $nV : $predV, $permT")
            val p0 = v(
                "stablehlo.reduce($cand init: $nC) applies stablehlo.minimum across dimensions = [1] " +
                    ": ($permT, $idxS) -> $idxB",
            )
            // A NaN on the diagonal keeps row k.
            val dk = v("stablehlo.dynamic_slice $m, $zero, $k, $k, sizes = [$nb, 1, 1] : ($t, $idxS, $idxS, $idxS) -> tensor<${nb}x1x1x$f>")
            val dkV = v("stablehlo.reshape $dk : (tensor<${nb}x1x1x$f>) -> $bT")
            val dkNan = v("stablehlo.compare NE, $dkV, $dkV, FLOAT : ($bT, $bT) -> $predB")
            val p = v("stablehlo.select $dkNan, $kN, $p0 : $predB, $idxB")
            // Swap rows k and p of each matrix and of each permutation.
            val pB = v("stablehlo.broadcast_in_dim $p, dims = [0] : ($idxB) -> $permT")
            val isP = v("stablehlo.compare EQ, $iv, $pB, SIGNED : ($permT, $permT) -> $predV")
            val isK = v("stablehlo.compare EQ, $iv, $kb, SIGNED : ($permT, $permT) -> $predV")
            val isP3 = v("stablehlo.broadcast_in_dim $isP, dims = [0, 1] : ($predV) -> $predM")
            val isK3 = v("stablehlo.broadcast_in_dim $isK, dims = [0, 1] : ($predV) -> $predM")
            // Row p gathered as a sum with −0.0 everywhere else: x + (−0.0) = x for every x,
            // −0.0 included, so the row keeps its bits (the rank-2 loop's dynamic_slice does).
            val zeroM = v("stablehlo.constant dense<-0.0> : $t")
            val selP = v("stablehlo.select $isP3, $m, $zeroM : $predM, $t")
            val rowP = v("stablehlo.reduce($selP init: ${v("stablehlo.constant dense<-0.0> : $scalarT")}) applies stablehlo.add across dimensions = [1] : ($t, $scalarT) -> $vecT")
            val rk = v("stablehlo.dynamic_slice $m, $zero, $k, $zero, sizes = [$nb, 1, $n] : ($t, $idxS, $idxS, $idxS) -> tensor<${nb}x1x${n}x$f>")
            val rowK = v("stablehlo.reshape $rk : (tensor<${nb}x1x${n}x$f>) -> $vecT")
            val rowP3 = v("stablehlo.broadcast_in_dim $rowP, dims = [0, 2] : ($vecT) -> $t")
            val rowK3 = v("stablehlo.broadcast_in_dim $rowK, dims = [0, 2] : ($vecT) -> $t")
            val m1 = v("stablehlo.select $isP3, $rowK3, $m : $predM, $t")
            val m2 = v("stablehlo.select $isK3, $rowP3, $m1 : $predM, $t")
            val zeroP = v("stablehlo.constant dense<0> : $permT")
            val selPerm = v("stablehlo.select $isP, $perm, $zeroP : $predV, $permT")
            val permP = v("stablehlo.reduce($selPerm init: $zero) applies stablehlo.add across dimensions = [1] : ($permT, $idxS) -> $idxB")
            val pk = v("stablehlo.dynamic_slice $perm, $zero, $k, sizes = [$nb, 1] : ($permT, $idxS, $idxS) -> tensor<${nb}x1xi32>")
            val permK = v("stablehlo.reshape $pk : (tensor<${nb}x1xi32>) -> $idxB")
            val permKB = v("stablehlo.broadcast_in_dim $permK, dims = [0] : ($idxB) -> $permT")
            val permPB = v("stablehlo.broadcast_in_dim $permP, dims = [0] : ($idxB) -> $permT")
            val perm1 = v("stablehlo.select $isP, $permKB, $perm : $predV, $permT")
            val perm2 = v("stablehlo.select $isK, $permPB, $perm1 : $predV, $permT")
            val moved = v("stablehlo.compare NE, $p, $kN, SIGNED : ($idxB, $idxB) -> $predB")
            val movedI = v("stablehlo.convert $moved : ($predB) -> $idxB")
            val swaps1 = v("stablehlo.add $swaps, $movedI : $idxB")
            // Eliminate below the pivot, every matrix at once.
            val pv = v("stablehlo.dynamic_slice $m2, $zero, $k, $k, sizes = [$nb, 1, 1] : ($t, $idxS, $idxS, $idxS) -> tensor<${nb}x1x1x$f>")
            val piv = v("stablehlo.reshape $pv : (tensor<${nb}x1x1x$f>) -> $bT")
            val c2 = v("stablehlo.dynamic_slice $m2, $zero, $zero, $k, sizes = [$nb, $n, 1] : ($t, $idxS, $idxS, $idxS) -> tensor<${nb}x${n}x1x$f>")
            val col2V = v("stablehlo.reshape $c2 : (tensor<${nb}x${n}x1x$f>) -> $vecT")
            val r2 = v("stablehlo.dynamic_slice $m2, $zero, $k, $zero, sizes = [$nb, 1, $n] : ($t, $idxS, $idxS, $idxS) -> tensor<${nb}x1x${n}x$f>")
            val row2V = v("stablehlo.reshape $r2 : (tensor<${nb}x1x${n}x$f>) -> $vecT")
            val pivB = v("stablehlo.broadcast_in_dim $piv, dims = [0] : ($bT) -> $vecT")
            val l0 = v("stablehlo.divide $col2V, $pivB : $vecT")
            val zeroB = v("stablehlo.constant dense<0.0> : $bT")
            val pivZero = v("stablehlo.compare EQ, $piv, $zeroB, FLOAT : ($bT, $bT) -> $predB")
            val pivZeroV = v("stablehlo.broadcast_in_dim $pivZero, dims = [0] : ($predB) -> $predV")
            val zeroV = v("stablehlo.constant dense<0.0> : $vecT")
            val l1 = v("stablehlo.select $pivZeroV, $zeroV, $l0 : $predV, $vecT")
            val below = v("stablehlo.compare GT, $iv, $kb, SIGNED : ($permT, $permT) -> $predV")
            val l = v("stablehlo.select $below, $l1, $zeroV : $predV, $vecT")
            val lM = v("stablehlo.broadcast_in_dim $l, dims = [0, 1] : ($vecT) -> $t")
            val rM = v("stablehlo.broadcast_in_dim $row2V, dims = [0, 2] : ($vecT) -> $t")
            val outer = v("stablehlo.multiply $lM, $rM : $t")
            val sub = v("stablehlo.subtract $m2, $outer : $t")
            val ri = v("stablehlo.iota dim = 1 : $idxM")
            val ci = v("stablehlo.iota dim = 2 : $idxM")
            val kM = v("stablehlo.broadcast_in_dim $k, dims = [] : ($idxS) -> $idxM")
            val rowBelow = v("stablehlo.compare GT, $ri, $kM, SIGNED : ($idxM, $idxM) -> $predM")
            val colRight = v("stablehlo.compare GT, $ci, $kM, SIGNED : ($idxM, $idxM) -> $predM")
            val colK = v("stablehlo.compare EQ, $ci, $kM, SIGNED : ($idxM, $idxM) -> $predM")
            val trailing = v("stablehlo.and $rowBelow, $colRight : $predM")
            val m3 = v("stablehlo.select $trailing, $sub, $m2 : $predM, $t")
            val multipliers = v("stablehlo.and $rowBelow, $colK : $predM")
            val m4 = v("stablehlo.select $multipliers, $lM, $m3 : $predM, $t")
            val k1 = v("stablehlo.add $k, $one : $idxS")
            out.appendLine("$inner\"stablehlo.return\"($k1, $m4, $perm2, $swaps1) : ($types) -> ()")
        }
        out.appendLine("$step}) : ($types) -> ($types)")
        return LuValues("$loop#1", "$loop#2", "$loop#3")
    }

    /** SOLVE over matrices along leading batch axes: [emitSolve]'s algorithm on `[N, n, n]`. */
    private fun emitSolveBatched(step: String, name: String, a: String, b: String, node: DxirOp) {
        val aType = node.operands[0].type
        val bType = node.operands[1].type
        requireLinalgBatchedMatrix(node, aType)
        requireLinalgBatchedMatrix(node, bType)
        val r = aType.rank
        val n = aType.dims[r - 1]
        require(aType.dims[r - 2] == n && bType.rank == r && bType.dims[r - 2] == n) {
            "SOLVE needs square A and B of shape [..., $n, k]; got ${aType.dims} and ${bType.dims}"
        }
        val nb = aType.dims.take(r - 2).fold(1) { x, y -> x * y }
        val kk = bType.dims[r - 1]
        val a3 = DxirType(aType.dtype, listOf(nb, n, n))
        val b3 = DxirType(bType.dtype, listOf(nb, n, kk))
        val t = a3.toMlir()
        val bt = b3.toMlir()
        val lu = emitLuBatched(step, reshapeTo(step, a, aType, a3.dims), a3)
        val bIn = reshapeTo(step, b, bType, b3.dims)
        fun v(line: String): String = synth().also { out.appendLine("$step$it = $line") }
        val idxM = "tensor<${nb}x${n}x${n}xi32>"
        val predM = "tensor<${nb}x${n}x${n}xi1>"
        val pb = v("stablehlo.broadcast_in_dim ${lu.perm}, dims = [0, 1] : (tensor<${nb}x${n}xi32>) -> $idxM")
        val ci = v("stablehlo.iota dim = 2 : $idxM")
        val eq = v("stablehlo.compare EQ, $pb, $ci, SIGNED : ($idxM, $idxM) -> $predM")
        val pMat = v("stablehlo.convert $eq : ($predM) -> $t")
        fun trsm(rhs: String, lower: Boolean, unit: Boolean, transpose: Boolean) = v(
            "\"stablehlo.triangular_solve\"(${lu.lu}, $rhs) {left_side = true, lower = $lower, " +
                "unit_diagonal = $unit, transpose_a = #stablehlo<transpose ${if (transpose) "TRANSPOSE" else "NO_TRANSPOSE"}>} " +
                ": ($t, $bt) -> $bt",
        )
        val x3 = if (!linalgFlag(node, "transpose_a")) {
            val permuted = v(
                "stablehlo.dot_general $pMat, $bIn, batching_dims = [0] x [0], contracting_dims = [2] x [1], " +
                    "precision = [HIGHEST, HIGHEST] : ($t, $bt) -> $bt",
            )
            trsm(trsm(permuted, lower = true, unit = true, transpose = false), lower = false, unit = false, transpose = false)
        } else {
            val z = trsm(trsm(bIn, lower = false, unit = false, transpose = true), lower = true, unit = true, transpose = true)
            v(
                "stablehlo.dot_general $pMat, $z, batching_dims = [0] x [0], contracting_dims = [1] x [1], " +
                    "precision = [HIGHEST, HIGHEST] : ($t, $bt) -> $bt",
            )
        }
        out.appendLine("$step$name = stablehlo.reshape $x3 : ($bt) -> ${node.type.toMlir()}")
    }

    /** DET over matrices along leading batch axes: [emitDet]'s algorithm on `[N, n, n]`. */
    private fun emitDetBatched(step: String, name: String, a: String, node: DxirOp) {
        val aType = node.operands[0].type
        requireLinalgBatchedMatrix(node, aType)
        val r = aType.rank
        val n = aType.dims[r - 1]
        require(aType.dims[r - 2] == n) { "DET needs square matrices; got ${aType.dims}" }
        val nb = aType.dims.take(r - 2).fold(1) { x, y -> x * y }
        val a3 = DxirType(aType.dtype, listOf(nb, n, n))
        val t = a3.toMlir()
        val f = mlirElementType(aType.dtype)
        val bT = "tensor<${nb}x$f>"
        val lu = emitLuBatched(step, reshapeTo(step, a, aType, a3.dims), a3)
        fun v(line: String): String = synth().also { out.appendLine("$step$it = $line") }
        val idxM = "tensor<${nb}x${n}x${n}xi32>"
        val predM = "tensor<${nb}x${n}x${n}xi1>"
        val ri = v("stablehlo.iota dim = 1 : $idxM")
        val ci = v("stablehlo.iota dim = 2 : $idxM")
        val onDiag = v("stablehlo.compare EQ, $ri, $ci, SIGNED : ($idxM, $idxM) -> $predM")
        val ones = v("stablehlo.constant dense<1.0> : $t")
        val diag = v("stablehlo.select $onDiag, ${lu.lu}, $ones : $predM, $t")
        val oneS = v("stablehlo.constant dense<1.0> : tensor<$f>")
        val prod = v(
            "stablehlo.reduce($diag init: $oneS) applies stablehlo.multiply across dimensions = [1, 2] " +
                ": ($t, tensor<$f>) -> $bT",
        )
        val two = v("stablehlo.constant dense<2> : tensor<${nb}xi32>")
        val odd = v("stablehlo.remainder ${lu.swaps}, $two : tensor<${nb}xi32>")
        val oddF = v("stablehlo.convert $odd : (tensor<${nb}xi32>) -> $bT")
        val twoF = v("stablehlo.constant dense<2.0> : $bT")
        val twice = v("stablehlo.multiply $oddF, $twoF : $bT")
        val oneB = v("stablehlo.constant dense<1.0> : $bT")
        val sign = v("stablehlo.subtract $oneB, $twice : $bT")
        val det = v("stablehlo.multiply $sign, $prod : $bT")
        out.appendLine("$step$name = stablehlo.reshape $det : ($bT) -> ${node.type.toMlir()}")
    }

    private fun emitTranspose(
        step: String,
        name: String,
        x: String,
        node: DxirOp,
        inputType: DxirType,
    ) {
        val perm = intListAttr(node, "permutation")
        require(perm.size == inputType.rank) {
            "TRANSPOSE permutation length ${perm.size} must equal input rank ${inputType.rank}"
        }
        require(perm.toSet() == (0 until inputType.rank).toSet()) {
            "TRANSPOSE permutation $perm is not a valid permutation of [0..${inputType.rank - 1}]"
        }
        out.appendLine(
            "$step$name = stablehlo.transpose $x, dims = [${perm.joinToString(", ")}] " +
                ": (${inputType.toMlir()}) -> ${node.type.toMlir()}",
        )
    }

    /**
     * REVERSE → `stablehlo.reverse %x, dims = […]`. The
     * `dimensions` attr carries the user's literal axis positions; the op is
     * shape-preserving, so operand and result types coincide and the pretty
     * form's functional type spells both.
     */
    private fun emitReverse(
        step: String,
        name: String,
        x: String,
        node: DxirOp,
        inputType: DxirType,
    ) {
        val axes = intListAttr(node, "dimensions")
        require(axes.isNotEmpty()) { "REVERSE requires at least one axis in 'dimensions'" }
        require(axes.toSet().size == axes.size) { "REVERSE axes $axes must be distinct" }
        for (ax in axes) {
            require(ax in 0 until inputType.rank) {
                "REVERSE axis $ax out of range for rank ${inputType.rank}"
            }
        }
        require(node.type.dims == inputType.dims) {
            "REVERSE is shape-preserving; got ${inputType.dims} -> ${node.type.dims}"
        }
        out.appendLine(
            "$step$name = stablehlo.reverse $x, dims = [${axes.joinToString(", ")}] " +
                ": (${inputType.toMlir()}) -> ${node.type.toMlir()}",
        )
    }

    private fun emitBroadcast(
        step: String,
        name: String,
        x: String,
        node: DxirOp,
        inputType: DxirType,
    ) {
        val bcastDims = intListAttr(node, "broadcast_dimensions")
        // §0.4.393 — honour §0.4.359's polymorphic EMPTY form, which the interpreter
        // implements and whose comment already claimed this function matched it. It
        // did not: empty dims + equal rank + non-scalar input is the reduction
        // adjoints' "un-reduce stretch" ([N,1] → [N,K], emitted by the Max/Min/Tanh/
        // Softmax rules via `broadcastTo`), and the length check below rejected it,
        // so none of those gradients could be emitted at all. Mirroring the
        // interpreter's rule exactly — identity mapping in that case, empty
        // otherwise — keeps the two engines in agreement instead of one silently
        // supporting a form the other refuses.
        val inDims = inputType.dims
        val outDims = node.type.dims
        val inSize = if (inDims.isEmpty()) 1 else inDims.reduce(Int::times)
        // A one-element input of rank ≥ 1 under the empty form is a splat, as in the
        // interpreter: stretched by the identity mapping at equal rank ([1, 1] → [1, 10], the
        // softmax adjoint's un-reduce for a single row), reshaped to a scalar otherwise.
        if (bcastDims.isEmpty() && inSize == 1 && inDims.isNotEmpty() && inDims.size != outDims.size) {
            val scalar = synth()
            val scalarType = DxirType(inputType.dtype, emptyList())
            out.appendLine("$step$scalar = stablehlo.reshape $x : (${inputType.toMlir()}) -> ${scalarType.toMlir()}")
            out.appendLine(
                "$step$name = stablehlo.broadcast_in_dim $scalar, dims = [] : (${scalarType.toMlir()}) -> ${node.type.toMlir()}",
            )
            return
        }
        val effectiveDims = if (bcastDims.isEmpty() && inDims.size == outDims.size && inDims.isNotEmpty()) {
            inDims.indices.toList()
        } else {
            bcastDims
        }
        require(effectiveDims.size == inputType.rank) {
            "BROADCAST broadcast_dimensions length ${effectiveDims.size} must equal input rank " +
                "${inputType.rank} (shape ${inputType.dims} -> ${node.type.dims}); the empty form " +
                "requires a scalar input or an equal-rank keepdims input"
        }
        // §0.4.283 — StableHLO requires each broadcast_dimensions entry
        // in [0, output rank) and the entries to be unique. Without these
        // guards a malformed dxir silently emits invalid MLIR.
        val outputRank = node.type.rank
        effectiveDims.forEach {
            require(it in 0 until outputRank) {
                "BROADCAST broadcast_dimensions entry $it out of range [0, $outputRank); got $effectiveDims"
            }
        }
        require(effectiveDims.toSet().size == effectiveDims.size) {
            "BROADCAST broadcast_dimensions must be unique; got $effectiveDims"
        }
        out.appendLine(
            "$step$name = stablehlo.broadcast_in_dim $x, dims = [${effectiveDims.joinToString(", ")}] " +
                ": (${inputType.toMlir()}) -> ${node.type.toMlir()}",
        )
    }

    /** `stablehlo.select` over a Bool predicate tensor. */
    private fun emitWhere(step: String, name: String, ops: List<String>, node: DxirOp) {
        val predMlir = node.operands[0].type.toMlir()
        out.appendLine(
            "$step$name = stablehlo.select ${ops[0]}, ${ops[1]}, ${ops[2]} : $predMlir, ${node.type.toMlir()}",
        )
    }

    /** `stablehlo.compare` with the `direction` attr
     * (EQ/NE/LT/LE/GT/GE); FLOAT vs SIGNED comparison type from the
     * operand dtype (the emitStep spelling). Result is a Bool tensor. */
    private fun emitCompare(step: String, name: String, ops: List<String>, node: DxirOp) {
        val dir = node.attrs["direction"] as? String
            ?: error("COMPARE requires a `direction` attr (EQ/NE/LT/LE/GT/GE)")
        require(dir in setOf("EQ", "NE", "LT", "LE", "GT", "GE")) {
            "COMPARE: unknown direction `$dir`"
        }
        val inType = node.operands[0].type
        val cmpSuffix = when (inType.dtype) {
            is io.tlaloc.core.F32, is io.tlaloc.core.F64 -> "FLOAT"
            else -> "SIGNED"
        }
        out.appendLine(
            "$step$name = stablehlo.compare  $dir, ${ops[0]}, ${ops[1]},  $cmpSuffix : " +
                "(${inType.toMlir()}, ${node.operands[1].type.toMlir()}) -> ${node.type.toMlir()}",
        )
    }

    /** `stablehlo.pad` with zero padding value, edge-only
     * (`low`/`high` List<Int> attrs; interior fixed at 0). */
    private fun emitPad(step: String, name: String, x: String, node: DxirOp, inputType: DxirType) {
        val low = intListAttr(node, "low")
        val high = intListAttr(node, "high")
        require(low.size == inputType.rank && high.size == inputType.rank) {
            "PAD attr lengths must match input rank ${inputType.rank}"
        }
        emitPadLine(step, name, x, inputType, node.type, low, high, List(inputType.rank) { 0 })
    }

    /**
     * One `stablehlo.pad`, with the syntax in a single place: [emitPad] (outer
     * padding only, interior fixed at 0) and the transposed-conv adjoints
     * (which need a genuine INTERIOR pad to dilate `x` by `lhs_dilation`) both go
     * through here.
     */
    private fun emitPadLine(
        step: String,
        name: String,
        x: String,
        inType: DxirType,
        outType: DxirType,
        low: List<Int>,
        high: List<Int>,
        interior: List<Int>,
    ) {
        val scalarMlir = "tensor<${mlirElementType(inType.dtype)}>"
        val zero = synth()
        out.appendLine("$step$zero = stablehlo.constant dense<0.0> : $scalarMlir")
        out.appendLine(
            "$step$name = stablehlo.pad $x, $zero, low = [${low.joinToString(", ")}], " +
                "high = [${high.joinToString(", ")}], interior = [${interior.joinToString(", ")}] : " +
                "(${inType.toMlir()}, $scalarMlir) -> ${outType.toMlir()}",
        )
    }

    // §0.4.374 — PAD_TO: zero-pad `value` (inputType) into the template shape
    // (node.type) at offset `low`; the trailing pad is derived from the concrete
    // template dims (`high[i] = node.type.dim[i] − low[i] − value.dim[i]`) — at
    // emit time dims are concrete, never sentinels.
    private fun emitPadTo(step: String, name: String, x: String, node: DxirOp, inputType: DxirType) {
        val low = intListAttr(node, "low")
        val rank = inputType.rank
        require(low.size == rank && node.type.rank == rank) {
            "PAD_TO attr/rank mismatch: low=${low.size}, value rank=$rank, template rank=${node.type.rank}"
        }
        val high = (0 until rank).map { i ->
            val h = node.type.dims[i] - low[i] - inputType.dims[i]
            require(h >= 0) {
                "PAD_TO axis $i: low ${low[i]} + value ${inputType.dims[i]} exceeds template ${node.type.dims[i]}"
            }
            h
        }
        val scalarMlir = "tensor<${mlirElementType(inputType.dtype)}>"
        val zero = synth()
        out.appendLine("$step$zero = stablehlo.constant dense<0.0> : $scalarMlir")
        out.appendLine(
            "$step$name = stablehlo.pad $x, $zero, low = [${low.joinToString(", ")}], " +
                "high = [${high.joinToString(", ")}], interior = [${List(rank) { 0 }.joinToString(", ")}] : " +
                "(${inputType.toMlir()}, $scalarMlir) -> ${node.type.toMlir()}",
        )
    }

    private fun emitConcat(
        step: String,
        name: String,
        operandNames: List<String>,
        node: DxirOp,
    ) {
        val dim = intAttr(node, "dimension")
        require(operandNames.size >= 2) {
            "CONCAT requires at least 2 operands; got ${operandNames.size}"
        }
        val operandList = operandNames.joinToString(", ")
        val inputTypes = node.operands.joinToString(", ") { it.type.toMlir() }
        out.appendLine(
            "$step$name = stablehlo.concatenate $operandList, dim = $dim " +
                ": ($inputTypes) -> ${node.type.toMlir()}",
        )
    }

    private fun emitSlice(
        step: String,
        name: String,
        x: String,
        node: DxirOp,
        inputType: DxirType,
    ) {
        val starts = intListAttr(node, "start_indices")
        val limits = intListAttr(node, "limit_indices")
        val strides = intListAttr(node, "strides")
        require(starts.size == inputType.rank && limits.size == inputType.rank && strides.size == inputType.rank) {
            "SLICE attr lengths must match input rank ${inputType.rank}"
        }
        out.appendLine(
            "$step$name = stablehlo.slice $x [" +
                starts.indices.joinToString(", ") { i ->
                    val stride = strides[i]
                    if (stride == 1) "${starts[i]}:${limits[i]}" else "${starts[i]}:${limits[i]}:$stride"
                } +
                "] : (${inputType.toMlir()}) -> ${node.type.toMlir()}",
        )
    }

    /**
     * `SLICE_LIKE(value, thisTemplate, priorTemplate…)`, the CONCAT
     * adjoint: the window along attr `axis` starts at the sum of the prior
     * templates' axis extents and runs for `thisTemplate`'s, with every other axis
     * taken whole. Emit-time dims are always concrete, so both bounds fold to
     * literals and this is the same static `stablehlo.slice` [emitSlice] emits —
     * the templates exist for the host path, where the extents are only known at
     * runtime.
     */
    private fun emitSliceLike(
        step: String,
        name: String,
        x: String,
        node: DxirOp,
    ) {
        val inputType = node.operands[0].type
        val thisType = node.operands[1].type
        val axis = intAttr(node, "axis")
        require(axis in inputType.dims.indices) {
            "SLICE_LIKE axis $axis outside the value's rank ${inputType.rank}"
        }
        require(thisType.rank == inputType.rank) {
            "SLICE_LIKE template rank ${thisType.rank} must equal the value's ${inputType.rank}"
        }
        val start = node.operands.drop(2).sumOf { it.type.dims[axis] }
        val len = thisType.dims[axis]
        require(start >= 0 && start + len <= inputType.dims[axis]) {
            "SLICE_LIKE window [$start, ${start + len}) exceeds the value's axis-$axis extent ${inputType.dims[axis]}"
        }
        out.appendLine(
            "$step$name = stablehlo.slice $x [" +
                inputType.dims.indices.joinToString(", ") { i ->
                    if (i == axis) "$start:${start + len}" else "0:${inputType.dims[i]}"
                } +
                "] : (${inputType.toMlir()}) -> ${node.type.toMlir()}",
        )
    }

    /**
     * `PAD_LIKE(value, outTemplate, priorTemplate…)` + attr `axis`,
     * SLICE_LIKE's transpose and VJP: place `value` into a zero tensor of the
     * outTemplate's shape at the window along `axis` that starts after the
     * prior templates' extents. Emit-time dims are always concrete, so the
     * offset (`low[axis]` = Σ priors' axis extents, 0 elsewhere) and trailing
     * pad (`high[i] = outTemplate.dim[i] − low[i] − value.dim[i]`) fold to
     * literals and this is the same static `stablehlo.pad` [emitPadTo] emits —
     * the templates exist for the host path, where the extents are only known
     * at runtime, and their SSA values go unreferenced here (MLIR-legal,
     * DCE'd, as in [emitSliceLike]).
     */
    private fun emitPadLike(
        step: String,
        name: String,
        x: String,
        node: DxirOp,
    ) {
        val inputType = node.operands[0].type
        val outType = node.operands[1].type
        val axis = intAttr(node, "axis")
        val rank = inputType.rank
        require(axis in 0 until rank) {
            "PAD_LIKE axis $axis outside the value's rank $rank"
        }
        require(outType.rank == rank) {
            "PAD_LIKE outTemplate rank ${outType.rank} must equal the value's $rank"
        }
        val start = node.operands.drop(2).sumOf { it.type.dims[axis] }
        require(start >= 0 && start + inputType.dims[axis] <= outType.dims[axis]) {
            "PAD_LIKE window [$start, ${start + inputType.dims[axis]}) exceeds the outTemplate's " +
                "axis-$axis extent ${outType.dims[axis]}"
        }
        for (i in 0 until rank) {
            require(i == axis || outType.dims[i] == inputType.dims[i]) {
                "PAD_LIKE non-axis $i outTemplate ${outType.dims[i]} != value ${inputType.dims[i]}"
            }
        }
        val low = (0 until rank).map { i -> if (i == axis) start else 0 }
        val high = (0 until rank).map { i ->
            val h = node.type.dims[i] - low[i] - inputType.dims[i]
            require(h >= 0) {
                "PAD_LIKE axis $i: low ${low[i]} + value ${inputType.dims[i]} exceeds outTemplate ${node.type.dims[i]}"
            }
            h
        }
        val scalarMlir = "tensor<${mlirElementType(inputType.dtype)}>"
        val zero = synth()
        out.appendLine("$step$zero = stablehlo.constant dense<0.0> : $scalarMlir")
        out.appendLine(
            "$step$name = stablehlo.pad $x, $zero, low = [${low.joinToString(", ")}], " +
                "high = [${high.joinToString(", ")}], interior = [${List(rank) { 0 }.joinToString(", ")}] : " +
                "(${inputType.toMlir()}, $scalarMlir) -> ${node.type.toMlir()}",
        )
    }

    /**
     * `BROADCAST_LIKE(value, template)`, SUM_TO's forward twin and
     * VJP: broadcast `value` up to the template's shape under NumPy
     * right-alignment. Emit-time dims are always concrete, so it folds to a
     * static `stablehlo.broadcast_in_dim` with the identity right-aligned axis
     * map (value axis j → output axis `offset + j`) — the template's SSA value
     * goes unreferenced (it exists for the host path's runtime extents),
     * MLIR-legal and DCE'd downstream, as in [emitSliceLike].
     */
    private fun emitBroadcastLike(
        step: String,
        name: String,
        x: String,
        node: DxirOp,
    ) {
        val u = node.operands[0].type.dims
        val t = node.type.dims
        val ru = u.size
        val rt = t.size
        require(ru <= rt) { "BROADCAST_LIKE value rank $ru exceeds template rank $rt" }
        val offset = rt - ru
        for (i in 0 until ru) {
            require(u[i] == t[offset + i] || u[i] == 1) {
                "BROADCAST_LIKE value dim $i = ${u[i]} incompatible with template axis ${offset + i} = ${t[offset + i]}"
            }
        }
        val dims = (0 until ru).map { it + offset }
        out.appendLine(
            "$step$name = stablehlo.broadcast_in_dim $x, dims = [${dims.joinToString(", ")}] " +
                ": (${node.operands[0].type.toMlir()}) -> ${node.type.toMlir()}",
        )
    }

    /**
     * `SLICE_AT(value, template)` + attr `low`, PAD_TO's reverse
     * mirror and VJP: the window of the template's shape at literal offset
     * `low` per axis. Emit-time dims are always concrete, so the bounds fold to
     * literals and this is the same static `stablehlo.slice` [emitSlice] emits —
     * the template's SSA value goes unreferenced, as with [emitSliceLike].
     */
    private fun emitSliceAt(
        step: String,
        name: String,
        x: String,
        node: DxirOp,
    ) {
        val inputType = node.operands[0].type
        val low = intListAttr(node, "low")
        val rank = inputType.rank
        require(low.size == rank && node.type.rank == rank) {
            "SLICE_AT attr/rank mismatch: low=${low.size}, value rank=$rank, template rank=${node.type.rank}"
        }
        for (i in 0 until rank) {
            require(low[i] >= 0 && low[i] + node.type.dims[i] <= inputType.dims[i]) {
                "SLICE_AT axis $i: low ${low[i]} + template ${node.type.dims[i]} exceeds value ${inputType.dims[i]}"
            }
        }
        out.appendLine(
            "$step$name = stablehlo.slice $x [" +
                (0 until rank).joinToString(", ") { i ->
                    "${low[i]}:${low[i] + node.type.dims[i]}"
                } +
                "] : (${inputType.toMlir()}) -> ${node.type.toMlir()}",
        )
    }

    private fun synth(): String = "%s${nextSynth++}"
}
