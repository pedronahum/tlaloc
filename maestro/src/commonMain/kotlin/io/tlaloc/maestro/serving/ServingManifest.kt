package io.tlaloc.maestro.serving

import io.tlaloc.core.io.JsonArray
import io.tlaloc.core.io.JsonException
import io.tlaloc.core.io.JsonNumber
import io.tlaloc.core.io.JsonObject
import io.tlaloc.core.io.parseJson
import io.tlaloc.ir.inference.DecodeGraphKind
import io.tlaloc.ir.inference.DecodeGraphSpec
import io.tlaloc.ir.inference.DecodeSlot
import io.tlaloc.ir.inference.DecodeSlotRole
import io.tlaloc.maestro.ProgramManifest
import io.tlaloc.maestro.TypeDescriptor

/**
 * The **serving artifact's** top-level manifest.
 *
 * The serving design rests on one property —
 * **no JVM in the serving path**. That property is a claim about an
 * ARTIFACT: Tlaloc AOT-compiles a family of decode/prefill graphs and hands
 * a directory to a Python process, which loads it through jaxlib/PJRT and
 * never calls back. This type is what that directory says about itself.
 *
 * ## What this is NOT
 *
 * It is **not an extension of [ProgramManifest]**, and that is a decision
 * rather than an omission. [ProgramManifest] describes ONE program: its
 * boundary types, its mesh requirement, the content address of its
 * StableHLO bytes, and the backend matrix. A serving artifact is a
 * DEPLOYMENT of a *family* of programs — one per (kind, batch, context)
 * ladder point — that share a model shape, a bucket ladder and a weights
 * pointer, and whose slots additionally carry a serving ROLE (which
 * operand is the block table, which pair of buffers is layer 7's KV pool).
 *
 * [ProgramManifest] gets **no serving fields**, for one reason: `bucket`, `donationPairs`,
 * `role`, `bucketLadder`, `weights` are meaningless to a `program { }`
 * step that resizes an image or runs a training epoch, and a schema that
 * carries fields most of its instances must leave null is a schema that has
 * stopped describing anything. REJECTED, concretely: putting
 * `DecodeSlotRole` on [TypeDescriptor] — it would make `:maestro`'s
 * boundary-type vocabulary depend on the inference vocabulary for every
 * caller. The composition runs the other way: a [ServingEntry] POINTS AT a
 * `ProgramManifest`, by path, and the writer cross-checks that the two
 * agree about the program's boundary types and its content address.
 *
 * ## The directory
 *
 * ```
 *   <artifact>/
 *     tlaloc-serving.json          this manifest
 *     bodies/<bodyHash>.mlir       StableHLO+SDY, content-addressed
 *     programs/<entryId>.json      one ProgramManifest per entry
 *     weights/…                    pointed at, not necessarily present
 * ```
 *
 * Bodies are named by their own SHA-256, so two ladder points that lower to
 * the same program — which happens the moment a model has one layer and two
 * buckets differ only in a dimension the graph does not use — share one
 * file, and a corrupted body is detectable without trusting the manifest.
 *
 * ## Why a JSON schema and not a serialized protobuf / StableHLO bytecode
 *
 * REJECTED: `stablehlo` bytecode for the bodies. It is the better transport
 * (smaller, version-stable) and is not supported yet; textual MLIR is
 * what `jaxlib.mlir.ir.Module.parse` takes directly, jaxlib consumes it
 * verbatim, and a serving artifact a human can `grep` is easier to debug
 * at the boundary between the two runtimes.
 *
 * REJECTED: protobuf / kotlinx-serialization for the manifest. `:core`'s
 * strict [parseJson] (written because a checkpoint is untrusted
 * input) already exists and is strict in exactly the ways that matter here
 * — duplicate keys refused, `4.0` is not an extent of 4 — so the artifact
 * and the checkpoint are read by the same discipline.
 */
data class ServingManifest(
    /** Model identity, for humans and for logs. */
    val modelName: String,
    /**
     * The content address of weights+architecture that
     * [DecodeGraphSpec.executableCacheKey] keys on. Two deployments of the
     * same architecture with different weights are different artifacts, and
     * this is the field that says so.
     */
    val modelHash: String,
    val model: ServingModelShape,
    val bucketLadder: ServingBucketLadder,
    val weights: ServingWeightsPointer,
    /** One per compiled ladder point. Order is the writer's; lookup is by
     *  (kind, batch, context) — see [entryFor]. */
    val entries: List<ServingEntry>,
    val schemaVersion: String = when {
        model.mtpDraftTokens > 0 -> SCHEMA_VERSION_5
        model.linearState != null -> SCHEMA_VERSION_4
        model.windowedKv != null -> SCHEMA_VERSION_3
        else -> SCHEMA_VERSION
    },
) {
    init {
        require(schemaVersion in READABLE_VERSIONS) {
            "ServingManifest: schemaVersion '$schemaVersion' is not one of $READABLE_VERSIONS — a " +
                "loader must refuse an artifact it does not know the shape of rather than " +
                "read the fields it recognises and guess at the rest"
        }
        require(schemaVersion != SCHEMA_VERSION_1 || entries.none { it.kind == DecodeGraphKind.PREFILL }) {
            "ServingManifest: a $SCHEMA_VERSION_1 artifact with prefill entries — prefill " +
                "entries are defined from $SCHEMA_VERSION on (right-aligned chunk, last-position " +
                "logits), so this artifact claims a contract its version does not have"
        }
        require((schemaVersion == SCHEMA_VERSION_5) == (model.mtpDraftTokens > 0)) {
            "ServingManifest: a $schemaVersion artifact " +
                (if (model.mtpDraftTokens > 0) "with" else "without") + " speculative entries (model.mtpDraftTokens) — " +
                "they are defined in $SCHEMA_VERSION_5 and only there, so an older reader refuses such an artifact"
        }
        // A v5 artifact without linear state is a speculative one whose draft keeps only KV pools (DFlash2).
        require(
            if (model.linearState != null) schemaVersion == SCHEMA_VERSION_4 || schemaVersion == SCHEMA_VERSION_5
            else schemaVersion != SCHEMA_VERSION_4,
        ) {
            "ServingManifest: a $schemaVersion artifact " +
                (if (model.linearState == null) "without" else "with") + " linear-attention state pools — " +
                "state pools are defined in $SCHEMA_VERSION_4 and only there, so an older reader " +
                "refuses such an artifact instead of binding its pools as KV pages"
        }
        require(
            schemaVersion == SCHEMA_VERSION_4 || schemaVersion == SCHEMA_VERSION_5 ||
                (schemaVersion == SCHEMA_VERSION_3) == (model.windowedKv != null),
        ) {
            "ServingManifest: a $schemaVersion artifact " +
                (if (model.windowedKv == null) "without" else "with") + " a windowed KV pool — " +
                "windowed pools are defined in $SCHEMA_VERSION_3 and only there, so a reader of " +
                "an older version refuses such an artifact instead of binding its pools wrong"
        }
        val w = model.windowedKv
        val ls = model.linearState
        for (e in entries) {
            val stateRoles = setOf(DecodeSlotRole.STATE_SLOTS, DecodeSlotRole.STATE_POOL_IN, DecodeSlotRole.STATE_POOL_OUT)
            val has = e.inputs.map { it.role }.toSet() + e.outputs.map { it.role }
            require(if (ls == null) has.none { it in stateRoles } else has.containsAll(stateRoles)) {
                "ServingManifest: entry ${e.entryId} " +
                    (if (ls == null) "has state slots but the model has no linear-attention state" else "lacks one of $stateRoles")
            }
            val speculative = model.mtpDraftTokens > 0
            // A verify entry checks the model's drafts, or fewer (verifyDrafts): one artifact can verify
            // several draft counts, sharing the pools sized for the most.
            require(e.verifyDrafts == null || (speculative && e.verifyDrafts < model.mtpDraftTokens)) {
                "ServingManifest: entry ${e.entryId} verifies ${e.verifyDrafts} drafts; a speculative model's verify " +
                    "entries of fewer drafts than its ${model.mtpDraftTokens} name theirs, and no other entry does"
            }
            require(!speculative || e.kind != DecodeGraphKind.DECODE || e.tokensPerSeq == 1 + (e.verifyDrafts ?: model.mtpDraftTokens)) {
                "ServingManifest: entry ${e.entryId} verifies ${e.tokensPerSeq} tokens per sequence, not 1 + its " +
                    "${e.verifyDrafts ?: model.mtpDraftTokens} drafts"
            }
            // The chained inputs (DecodeGraphSpec.chainRoles) are optional: an artifact exported before them has none.
            // The state commit (DecodeGraphSpec.stateCommitType) is optional too: an artifact exported
            // before it writes every state per token, one exported with the delta rule's commit only
            // writes the other states per token (STATE_WRITE_SLOTS), and a current one writes none.
            val committed = DecodeSlotRole.STATE_COMMIT in has
            val perToken = DecodeSlotRole.STATE_WRITE_SLOTS in has
            require(speculative || !committed) { "ServingManifest: entry ${e.entryId} has STATE_COMMIT without being speculative" }
            require(!speculative || ls == null || committed || perToken) {
                "ServingManifest: entry ${e.entryId} is speculative and takes neither STATE_WRITE_SLOTS nor STATE_COMMIT"
            }
            val specRoles = setOf(DecodeSlotRole.NEXT_TOKENS, DecodeSlotRole.ACCEPTED, DecodeSlotRole.DRAFTS)
            val chainRoles = setOf(
                DecodeSlotRole.NEXT_TOKEN_IDS, DecodeSlotRole.NEXT_POSITIONS, DecodeSlotRole.NEXT_SEQ_LENS,
                DecodeSlotRole.NEXT_SLOT_MAPPING,
            ) + (if (ls != null) setOf(DecodeSlotRole.NEXT_STATE_SLOTS) else emptySet()) + (if (perToken) setOf(DecodeSlotRole.NEXT_STATE_WRITE_SLOTS) else emptySet()) +
                (if (committed) setOf(DecodeSlotRole.NEXT_STATE_COMMIT) else emptySet())
            require(if (speculative) has.containsAll(chainRoles) || has.none { it in chainRoles } else has.none { it in chainRoles }) {
                "ServingManifest: entry ${e.entryId} has some but not all of $chainRoles, or has them without being speculative"
            }
            require(committed || DecodeSlotRole.NEXT_STATE_COMMIT !in has) {
                "ServingManifest: entry ${e.entryId} chains a state commit it does not take"
            }
            require(perToken || DecodeSlotRole.NEXT_STATE_WRITE_SLOTS !in has) {
                "ServingManifest: entry ${e.entryId} chains state write slots it does not take"
            }
            require(if (speculative) has.containsAll(specRoles) && DecodeSlotRole.LOGITS !in has else has.none { it in specRoles } && !perToken) {
                "ServingManifest: entry ${e.entryId} " +
                    (if (speculative) "lacks one of $specRoles or returns logits, but the model is speculative" else "has speculative slots but the model is not speculative")
            }
            if (ls != null) {
                // An n-gram memory's history and conv states (and their records) are state pools of
                // their own, one row per state slot.
                val (ple, linear) = e.inputs.filter { it.role == DecodeSlotRole.STATE_POOL_IN }.partition { it.name.startsWith("ple") }
                require(ple.all { it.type.dims.firstOrNull() == ls.numSlots }) {
                    "ServingManifest: entry ${e.entryId} has n-gram state pools ${ple.map { it.type.dims }}, not one row per state slot (${ls.numSlots})"
                }
                val pools = linear.map { it.type.dims }
                // The head's carried hidden state: the hidden size, or one per residual stream.
                val headWidth = linear.firstOrNull { it.name == "mtpHidden" }?.type?.dims?.last()
                    ?.takeIf { it % model.hiddenSize == 0 } ?: model.hiddenSize
                val (_, hv, dk, dv) = ls.recurrentStateDims
                val records = 1 + model.mtpDraftTokens
                val full = committed && !perToken
                val dflash = e.inputs.any { it.name.startsWith("draftKeyCache") }
                val want = ls.poolDims ?: buildList {
                    addAll(ls.layers.flatMap { listOf(ls.convStateDims, ls.recurrentStateDims) })
                    // A committed delta rule's records, then a committed conv's, in pool order.
                    if (committed) addAll(ls.layers.map { listOf(ls.numSlots, records, hv, dk + dv + 4) })
                    if (full) addAll(ls.layers.map { listOf(ls.numSlots, records, ls.convStateDims[2]) })
                    // LoopRes's extra passes: each core linear layer's own pools again,
                    // with its own commit records under speculation, in pool order.
                    model.loopRes?.let { lr ->
                        for (r in 2..lr.numLoops) {
                            for (l in ls.layers.filter { it in lr.loopStart until lr.loopEnd }) {
                                add(ls.convStateDims)
                                add(ls.recurrentStateDims)
                                if (committed) add(listOf(ls.numSlots, records, hv, dk + dv + 4))
                                if (full) add(listOf(ls.numSlots, records, ls.convStateDims[2]))
                            }
                        }
                    }
                    // The MTP head's carried hidden states; a DFlash2 draft (its layers keep
                    // draftKeyCache pools) reads the target's tapped layers instead and carries none.
                    if (speculative && !dflash) add(listOf(ls.numSlots, 1, 1, headWidth))
                    if (full && !dflash) add(listOf(ls.numSlots, records, 1, headWidth))
                }
                require(pools == want) {
                    "ServingManifest: entry ${e.entryId} has STATE_POOL_IN slots $pools; the linear layers " +
                        "${ls.layers} have $want"
                }
            }
            val roles = e.inputs.map { it.role }.toSet() + e.outputs.map { it.role }
            val windowRoles = setOf(
                DecodeSlotRole.WINDOW_BLOCK_TABLES, DecodeSlotRole.WINDOW_SLOT_MAPPING,
                DecodeSlotRole.WINDOW_KV_POOL_IN, DecodeSlotRole.WINDOW_KV_POOL_OUT,
            )
            val classes = model.windowClasses
            require(if (classes.isEmpty()) roles.none { it in windowRoles } else roles.containsAll(windowRoles)) {
                "ServingManifest: entry ${e.entryId} " +
                    (if (classes.isEmpty()) "has window slots but the model has no windowed KV pool"
                    else "lacks one of ${windowRoles.joinToString()} but the model has a windowed KV pool")
            }
            val slots = e.inputs + e.outputs
            require(slots.all { it.windowClass == 0 || (it.role in windowRoles && it.windowClass in classes.indices) }) {
                "ServingManifest: entry ${e.entryId} names a window class outside 0..${classes.size - 1}, or on a slot of another role"
            }
            for ((c, wc) in classes.withIndex()) {
                val what = if (c == 0 && w != null) "the windowed pool class of layers ${wc.layers}" else "the draft's ring of layers ${wc.layers}"
                for (role in listOf(DecodeSlotRole.WINDOW_BLOCK_TABLES, DecodeSlotRole.WINDOW_SLOT_MAPPING)) {
                    require(e.inputs.count { it.role == role && it.windowClass == c } == 1) {
                        "ServingManifest: entry ${e.entryId} has no single $role input for $what (window class $c)"
                    }
                }
                val pools = e.inputs.filter { it.role == DecodeSlotRole.WINDOW_KV_POOL_IN && it.windowClass == c }
                require(pools.size == 2 * wc.layers.size && pools.all { it.type.dims == wc.kvPoolDims(model) }) {
                    "ServingManifest: entry ${e.entryId} has ${pools.size} WINDOW_KV_POOL_IN slots of window class $c; " +
                        "$what has ${2 * wc.layers.size} of dims ${wc.kvPoolDims(model)}"
                }
            }
        }
        require(modelName.isNotBlank()) { "ServingManifest: modelName must not be blank" }
        require(modelHash.isNotBlank()) {
            "ServingManifest: modelHash must not be blank — it is the executable-cache key's " +
                "model component and two weight sets must not share a compiled step"
        }
        require(entries.isNotEmpty()) {
            "ServingManifest: an artifact with no entries compiles nothing; export refused " +
                "rather than shipping a directory a loader can only fail on"
        }
        // Prefill entries of one bucket may differ in tokens per call (a
        // smaller chunk for short requests); nothing else may repeat.
        val dup = entries.groupBy { it.entryId }.filterValues { it.size > 1 }
        require(dup.isEmpty()) {
            "ServingManifest: duplicate ladder points ${dup.keys} — a serving loop selecting by " +
                "(kind, batch, context, tokens per call) would have to pick one silently"
        }
        for (e in entries) {
            require(bucketLadder.batch.contains(e.batch) && bucketLadder.context.contains(e.context)) {
                "ServingManifest: entry ${e.entryId} is at (batch=${e.batch}, context=${e.context}) " +
                    "which is not a point of the declared ladder ${bucketLadder.batch} × " +
                    "${bucketLadder.context} — the ladder is what the plugin rounds a request UP to, " +
                    "so a compiled shape outside it is unreachable and an advertised shape with no " +
                    "entry is a runtime failure at request time"
            }
        }
    }

    /** Exact lookup. Bucket SELECTION (rounding a request up) is the
     *  plugin's, against [bucketLadder]; this is the last step of it. */
    /** The entry of a bucket; for a prefill bucket with several chunk sizes, the largest. */
    fun entryFor(kind: DecodeGraphKind, batch: Int, context: Int): ServingEntry =
        entries.filter { it.kind == kind && it.batch == batch && it.context == context }.maxByOrNull { it.tokensPerSeq }
            ?: throw IllegalArgumentException(
                "ServingManifest '$modelName': no ${kind.name.lowercase()} entry for " +
                    "(batch=$batch, context=$context); compiled points are " +
                    entries.filter { it.kind == kind }.joinToString { "(${it.batch},${it.context})" },
            )

    fun toJson(): String = buildString {
        append("{")
        append("\"schemaVersion\":").append(jsonStr(schemaVersion)).append(',')
        append("\"modelName\":").append(jsonStr(modelName)).append(',')
        append("\"modelHash\":").append(jsonStr(modelHash)).append(',')
        append("\"model\":").append(model.toJson()).append(',')
        append("\"bucketLadder\":").append(bucketLadder.toJson()).append(',')
        append("\"weights\":").append(weights.toJson()).append(',')
        append("\"entries\":").append(entries.joinToString(",", "[", "]") { it.toJson() })
        append("}")
    }

    companion object {
        /**
         * The version this writer produces.
         *
         * - `tlaloc-serving-v1`: decode entries only.
         * - `tlaloc-serving-v2`: adds PREFILL entries. A prefill entry takes a
         *   chunk of `tokensPerSeq` tokens per sequence, right-aligned
         *   (padding first, slot -1), and returns `[batch, 1, vocab]`: the
         *   logits of each sequence's last token. Its signature is the decode
         *   entries' signature with the longer token axis, so a loader binds
         *   both kinds the same way. Decode entries are unchanged.
         *
         * A v1 artifact is still read.
         *
         * This is the version of an artifact without a windowed KV pool; one
         * with a windowed pool is [SCHEMA_VERSION_3].
         */
        const val SCHEMA_VERSION: String = "tlaloc-serving-v2"

        /**
         * `tlaloc-serving-v3`: v2 plus a WINDOWED KV POOL class
         * ([ServingModelShape.windowedKv]): the sliding-window layers it
         * lists keep their KV in pools of their own, which a runtime fills
         * through a ring of pages per sequence, with the window block tables
         * and slot mapping as two more request tensors. Written only for an
         * artifact that has such a pool, so that a v2 reader refuses it.
         */
        const val SCHEMA_VERSION_3: String = "tlaloc-serving-v3"

        /**
         * `tlaloc-serving-v4`: v2 plus LINEAR-ATTENTION STATE POOLS
         * ([ServingModelShape.linearState]): the layers it lists keep a conv
         * and a recurrent state per sequence slot instead of KV pages, and a
         * request carries each row's state slot (`STATE_SLOTS`). Written only
         * for an artifact that has such pools, so that older readers refuse it.
         */
        const val SCHEMA_VERSION_4: String = "tlaloc-serving-v4"

        /** The first version, decode entries only. */
        /**
         * Speculative entries with an MTP head ([ServingModelShape.mtpDraftTokens]):
         * a decode entry verifies `1 + k` tokens per sequence (the pending
         * token and the drafts), reads its state slot (`STATE_SLOTS`) and
         * writes the state after each token to `STATE_WRITE_SLOTS`, and returns
         * `NEXT_TOKENS`, `ACCEPTED` and `DRAFTS` instead of logits; a prefill
         * entry returns its last token's greedy choice and the drafts. The
         * state slots also carry the head's hidden state (`mtpHidden`), and the
         * head has its own KV pools (`mtpKeyCache`, `mtpValueCache`). Implies
         * the linear-attention state of [SCHEMA_VERSION_4].
         */
        const val SCHEMA_VERSION_5: String = "tlaloc-serving-v5"

        const val SCHEMA_VERSION_1: String = "tlaloc-serving-v1"

        /** Every version [fromJson] accepts. */
        val READABLE_VERSIONS: List<String> = listOf(SCHEMA_VERSION_1, SCHEMA_VERSION, SCHEMA_VERSION_3, SCHEMA_VERSION_4, SCHEMA_VERSION_5)

        /** The manifest's filename inside the artifact directory. */
        const val FILE_NAME: String = "tlaloc-serving.json"

        fun fromJson(text: String): ServingManifest {
            val o = parseJson(text) as? JsonObject
                ?: throw JsonException("ServingManifest: top level is not a JSON object")
            if ((o["schemaVersion"] as? io.tlaloc.core.io.JsonString)?.value == BoundedManifest.SCHEMA_VERSION) {
                throw JsonException(
                    "ServingManifest: this is a ${BoundedManifest.SCHEMA_VERSION} manifest " +
                        "(${BoundedManifest.FILE_NAME}), a bounded-program artifact, not a language-model " +
                        "serving artifact; read it with BoundedManifest",
                )
            }
            return ServingManifest(
                schemaVersion = o.str("schemaVersion"),
                modelName = o.str("modelName"),
                modelHash = o.str("modelHash"),
                model = ServingModelShape.fromJson(o.obj("model")),
                bucketLadder = ServingBucketLadder.fromJson(o.obj("bucketLadder")),
                weights = ServingWeightsPointer.fromJson(o.obj("weights")),
                entries = o.arr("entries").elements.map {
                    ServingEntry.fromJson(it as? JsonObject ?: throw JsonException("entries[] element is not an object"))
                },
            )
        }
    }
}

/**
 * How a server chooses a verify step's draft count among the artifact's verify entries: a step
 * of k drafts costs `1 + stepCost (k - fewest)` steps of the fewest, and a count above the fewest
 * is chosen only while the step's rows, sequences times `1 + k`, are at most [maxVerifyRows]. The
 * exporter knows these for its kind of draft; a server's own settings take precedence.
 */
data class ServingDraftPolicy(val stepCost: Double, val maxVerifyRows: Int) {
    init {
        require(stepCost >= 0 && stepCost.isFinite()) { "ServingDraftPolicy: stepCost $stepCost" }
        require(maxVerifyRows >= 1) { "ServingDraftPolicy: maxVerifyRows $maxVerifyRows" }
    }

    fun toJson(): String = "{\"stepCost\":$stepCost,\"maxVerifyRows\":$maxVerifyRows}"

    companion object {
        fun fromJson(o: JsonObject): ServingDraftPolicy = ServingDraftPolicy(
            (o["stepCost"] as? io.tlaloc.core.io.JsonNumber)?.value ?: throw JsonException("draftPolicy.stepCost is not a number"),
            (o["maxVerifyRows"] as? io.tlaloc.core.io.JsonNumber)?.value?.toInt() ?: throw JsonException("draftPolicy.maxVerifyRows is not a number"),
        )
    }
}

/**
 * The model-side constants, transport-shaped. A structural mirror of
 * `io.tlaloc.ir.inference.DecodeModelShape` rather than that type itself:
 * the manifest is a wire format that a Python process parses, and pinning
 * a wire format to a Kotlin data class's field set is how a refactor
 * becomes a breaking change to an artifact already on disk.
 *
 * [kvPoolAxisOrder] is stated rather than implied. The pool is
 * `[numBlocks, blockSize, numKvHeads, headDim]` (PAGED_ATTENTION's operand contract),
 * and a loader that has to infer which axis is which from four integers
 * will get it right until the day two of them are equal.
 */
data class ServingModelShape(
    val vocabSize: Int,
    val hiddenSize: Int,
    val numHeads: Int,
    val numKvHeads: Int,
    val headDim: Int,
    val numLayers: Int,
    val numBlocks: Int,
    val blockSize: Int,
    /** Activation/logits dtype, as a `io.tlaloc.core.DType` name. */
    val dtype: String,
    /** KV-pool dtype as the graph boundary carries it. Under [kvQuant] this is
     *  the CODES' integer dtype, not the quantized format — the format is
     *  [kvQuant]'s business, and the two are deliberately separate fields. */
    val kvDtype: String,
    /**
     * The KV-quant format, or null for a float pool.
     *
     * A consumer reads this to learn something no tensor type tells it: that
     * the buffers behind the KV-pool slots are integer CODES read against a
     * scale vector, and which code range they live in.
     */
    val kvQuant: ServingKvQuant? = null,
    /** The windowed KV pool class, or null when every layer keeps full-history pages. */
    val windowedKv: ServingWindowedKv? = null,
    /**
     * Rings of a DFlash2 draft's layers (their [ServingWindowedKv.layers] are draft layer indices,
     * [ServingWindowedKv.trailingRows] its query rows), after [windowedKv] in [windowClasses].
     * Written only when there are some.
     */
    val draftWindowedKv: List<ServingWindowedKv> = emptyList(),
    /**
     * Token ids a server must refuse, by id, with the config key that names
     * each: a multimodal checkpoint's image and video placeholders, which the
     * text-only graph would embed as ordinary rows where the full model puts
     * vision features. Written only when there are some.
     */
    val refusedTokens: List<ServingRefusedToken> = emptyList(),
    /** The linear-attention layers' state pools, or null when every layer is attention. */
    val linearState: ServingLinearState? = null,
    /**
     * The LoopRes recurrent core, or null for a single-pass backbone: layers
     * [loopStart, loopEnd) run [numLoops] passes, each pass after the first
     * with its own pools — the core layers' `convState`/`recurrentState` or
     * `keyCache`/`valueCache` suffixed `P$r`. A runtime allocates them as it
     * does the first pass's, indexed by the same slots and pages.
     */
    val loopRes: ServingLoopRes? = null,
    /** Tokens the MTP head drafts per speculative step; 0 when the entries are not speculative ([ServingManifest.SCHEMA_VERSION_5]). */
    val mtpDraftTokens: Int = 0,
    /** How a server picks the draft count of a verify step; null leaves it to the server's defaults. */
    val draftPolicy: ServingDraftPolicy? = null,
    /**
     * The entries call Tlaloc's CUDA kernels (attention, the Gated DeltaNet
     * recurrence): a server registers libtlaloc_kernels.so with its PJRT
     * plugin before compiling them. Written only when true.
     */
    val cudaKernels: Boolean = false,
) {
    init {
        require(mtpDraftTokens >= 0) { "ServingModelShape: mtpDraftTokens $mtpDraftTokens" }
        require(draftPolicy == null || mtpDraftTokens > 0) { "ServingModelShape: a draftPolicy without speculative entries" }
        require(draftWindowedKv.isEmpty() || mtpDraftTokens > 0) { "ServingModelShape: draft rings without speculative entries" }
        val dup = refusedTokens.groupBy { it.id }.filterValues { it.size > 1 }.keys
        require(dup.isEmpty()) { "ServingModelShape: refused token ids listed twice: $dup" }
        for (t in refusedTokens) {
            require(t.id in 0 until vocabSize) {
                "ServingModelShape: refused token ${t.id} (${t.configKey}) is outside the vocabulary [0, $vocabSize)"
            }
        }
    }

    /** [windowedKv] then [draftWindowedKv]: what a slot's [ServingSlot.windowClass] indexes. */
    val windowClasses: List<ServingWindowedKv> get() = listOfNotNull(windowedKv) + draftWindowedKv

    val kvPoolAxisOrder: List<String> = listOf("numBlocks", "blockSize", "numKvHeads", "headDim")
    val kvPoolDims: List<Int> = listOf(numBlocks, blockSize, numKvHeads, headDim)

    fun toJson(): String = buildString {
        append("{")
        append("\"vocabSize\":").append(vocabSize).append(',')
        append("\"hiddenSize\":").append(hiddenSize).append(',')
        append("\"numHeads\":").append(numHeads).append(',')
        append("\"numKvHeads\":").append(numKvHeads).append(',')
        append("\"headDim\":").append(headDim).append(',')
        append("\"numLayers\":").append(numLayers).append(',')
        append("\"numBlocks\":").append(numBlocks).append(',')
        append("\"blockSize\":").append(blockSize).append(',')
        append("\"dtype\":").append(jsonStr(dtype)).append(',')
        append("\"kvDtype\":").append(jsonStr(kvDtype)).append(',')
        append("\"kvQuant\":").append(kvQuant?.toJson() ?: "null").append(',')
        append("\"kvPoolAxisOrder\":").append(kvPoolAxisOrder.joinToString(",", "[", "]") { jsonStr(it) }).append(',')
        append("\"kvPoolDims\":").append(kvPoolDims.joinToString(",", "[", "]"))
        if (windowedKv != null) append(",\"windowedKv\":").append(windowedKv.toJson(this@ServingModelShape))
        if (draftWindowedKv.isNotEmpty()) {
            append(",\"draftWindowedKv\":").append(draftWindowedKv.joinToString(",", "[", "]") { it.toJson(this@ServingModelShape) })
        }
        if (refusedTokens.isNotEmpty()) {
            append(",\"refusedTokens\":").append(refusedTokens.joinToString(",", "[", "]") { it.toJson() })
        }
        if (linearState != null) append(",\"linearState\":").append(linearState.toJson())
        if (loopRes != null) append(",\"loopRes\":").append(loopRes.toJson())
        if (mtpDraftTokens > 0) append(",\"mtpDraftTokens\":").append(mtpDraftTokens)
        if (draftPolicy != null) append(",\"draftPolicy\":").append(draftPolicy.toJson())
        if (cudaKernels) append(",\"cudaKernels\":true")
        append("}")
    }

    companion object {
        fun fromJson(o: JsonObject): ServingModelShape = ServingModelShape(
            vocabSize = o.int("vocabSize"), hiddenSize = o.int("hiddenSize"),
            numHeads = o.int("numHeads"), numKvHeads = o.int("numKvHeads"),
            headDim = o.int("headDim"), numLayers = o.int("numLayers"),
            numBlocks = o.int("numBlocks"), blockSize = o.int("blockSize"),
            dtype = o.str("dtype"), kvDtype = o.str("kvDtype"),
            // Absent OR null both read as "no KV-quant": an artifact written
            // before this slice is still a legal artifact, and the reader says
            // so instead of failing on a field it did not have.
            kvQuant = (o["kvQuant"] as? JsonObject)?.let { ServingKvQuant.fromJson(it) },
            windowedKv = (o["windowedKv"] as? JsonObject)?.let { ServingWindowedKv.fromJson(it) },
            draftWindowedKv = (o["draftWindowedKv"] as? JsonArray)?.elements?.map { v ->
                ServingWindowedKv.fromJson(v as? JsonObject ?: throw JsonException("ServingModelShape: a draftWindowedKv entry is not an object"))
            } ?: emptyList(),
            refusedTokens = (o["refusedTokens"] as? JsonArray)?.elements?.map { v ->
                ServingRefusedToken.fromJson(
                    v as? JsonObject ?: throw JsonException("ServingModelShape: a refusedTokens entry is not an object"),
                )
            } ?: emptyList(),
            linearState = (o["linearState"] as? JsonObject)?.let { ServingLinearState.fromJson(it) },
            loopRes = (o["loopRes"] as? JsonObject)?.let { ServingLoopRes.fromJson(it) },
            mtpDraftTokens = (o["mtpDraftTokens"] as? io.tlaloc.core.io.JsonNumber)?.value?.toInt() ?: 0,
            draftPolicy = (o["draftPolicy"] as? JsonObject)?.let { ServingDraftPolicy.fromJson(it) },
            cudaKernels = (o["cudaKernels"] as? io.tlaloc.core.io.JsonBool)?.value ?: false,
        )
    }
}

/**
 * The linear-attention (Gated DeltaNet) state pools, as the artifact
 * publishes them (see `io.tlaloc.ir.inference.LinearStatePool`).
 *
 * Each layer in [layers] has two f32 pools instead of KV pools, both indexed
 * by a sequence's state slot: [convStateDims] `[numSlots, K-1, channels]` and
 * [recurrentStateDims] `[numSlots, valueHeads, keyDim, valueDim]`. A runtime
 * gives each live sequence one slot in `[0, numSlots)` for its whole life and
 * passes it in the `STATE_SLOTS` input (any slot for a padding row). A
 * sequence whose first token is at position 0 starts from zero state, so a
 * freed slot needs no clearing; the pools start zero-filled.
 *
 * A model whose state pools have other shapes (Inkling 2: dense K/V caches and
 * convolution histories per layer application) lists them in [poolDims], two
 * per entry of [layers], each leading with [numSlots]; the conv and recurrent
 * dims then describe nothing and are not checked against the pools.
 */
data class ServingLinearState(
    val layers: List<Int>,
    val numSlots: Int,
    val convStateDims: List<Int>,
    val recurrentStateDims: List<Int>,
    val poolDims: List<List<Int>>? = null,
) {
    init {
        require(layers.isNotEmpty() && numSlots >= 1) { "ServingLinearState: layers $layers, numSlots $numSlots" }
        require(poolDims == null || (poolDims.size == 2 * layers.size && poolDims.all { it.firstOrNull() == numSlots })) {
            "ServingLinearState: ${poolDims?.size} pool dims for ${layers.size} layers, each must lead with numSlots $numSlots"
        }
        require(convStateDims.size == 3 && convStateDims[0] == numSlots && recurrentStateDims.size == 4 && recurrentStateDims[0] == numSlots) {
            "ServingLinearState: convStateDims $convStateDims and recurrentStateDims $recurrentStateDims must lead with numSlots $numSlots"
        }
    }

    fun toJson(): String =
        "{\"layers\":${layers.joinToString(",", "[", "]")},\"numSlots\":$numSlots," +
            "\"convStateDims\":${convStateDims.joinToString(",", "[", "]")}," +
            "\"recurrentStateDims\":${recurrentStateDims.joinToString(",", "[", "]")}" +
            (poolDims?.let { d -> ",\"poolDims\":" + d.joinToString(",", "[", "]") { it.joinToString(",", "[", "]") } } ?: "") + "}"

    companion object {
        fun fromJson(o: JsonObject): ServingLinearState = ServingLinearState(
            layers = o.arr("layers").asIntList("linearState.layers"),
            numSlots = o.int("numSlots"),
            convStateDims = o.arr("convStateDims").asIntList("linearState.convStateDims"),
            recurrentStateDims = o.arr("recurrentStateDims").asIntList("linearState.recurrentStateDims"),
            poolDims = (o.fields["poolDims"] as? JsonArray)?.elements?.mapIndexed { i, d -> (d as JsonArray).asIntList("linearState.poolDims[$i]") },
        )
    }
}

/** A token id a server refuses, and the config key that names it (`image_token_id`). */
data class ServingRefusedToken(val id: Int, val configKey: String) {
    fun toJson(): String = "{\"id\":$id,\"configKey\":${jsonStr(configKey)}}"

    companion object {
        fun fromJson(o: JsonObject): ServingRefusedToken = ServingRefusedToken(o.int("id"), o.str("configKey"))
    }
}

/**
 * The LoopRes recurrent core as the artifact publishes it (see
 * `io.tlaloc.ir.inference.LoopResConfig`): the layers that run [numLoops]
 * passes and the router's head count and query rank. The extra passes' pools
 * are ordinary slots suffixed `P$r`; this field tells a runtime how many to
 * expect beyond the per-layer ones.
 */
data class ServingLoopRes(
    val loopStart: Int,
    val loopEnd: Int,
    val numLoops: Int,
    val numHeads: Int,
    val queryRank: Int,
) {
    init {
        require(loopStart >= 0 && loopEnd > loopStart && numLoops >= 2 && numHeads >= 1 && queryRank >= 0) {
            "ServingLoopRes: loop [$loopStart, $loopEnd), numLoops $numLoops, heads $numHeads, rank $queryRank"
        }
    }

    fun toJson(): String =
        "{\"loopStart\":$loopStart,\"loopEnd\":$loopEnd,\"numLoops\":$numLoops," +
            "\"numHeads\":$numHeads,\"queryRank\":$queryRank}"

    companion object {
        fun fromJson(o: JsonObject): ServingLoopRes = ServingLoopRes(
            o.int("loopStart"), o.int("loopEnd"), o.int("numLoops"), o.int("numHeads"), o.int("queryRank"),
        )
    }
}

/**
 * The windowed KV pool class, as the artifact publishes it: the
 * sliding-window layers whose pools hold a ring of [ringPages] pages per
 * sequence (see `io.tlaloc.ir.inference.WindowedKvPool`).
 *
 * A runtime keeps, per sequence, a ring of at most [ringPages] pages of this
 * class, gives logical block `b` the ring's page `b % ringPages`, fills the
 * WINDOW_BLOCK_TABLES and WINDOW_SLOT_MAPPING inputs from it, and splits a
 * request so that no call writes more than
 * `ringPages * blockSize - min(start, window - 1) - trailingRows` tokens.
 */
data class ServingWindowedKv(
    /** The largest sliding window of [layers]. */
    val window: Int,
    /** The layers whose pools are of this class, ascending. */
    val layers: List<Int>,
    /** Pages in each pool of this class; page 0 is the padding page. */
    val numBlocks: Int,
    /** The most pages one sequence holds in this class. */
    val ringPages: Int,
    /** Positions a call writes after its tokens: a DFlash2 draft's query rows, 0 for the target's layers. */
    val trailingRows: Int = 0,
    /** KV heads per pool row, or 0 for the target model's [ServingModelShape.numKvHeads]. A DFlash2
     *  draft's ring carries the draft's own count, which need not equal the target's. */
    val numKvHeads: Int = 0,
    /** Head width, or 0 for the target model's [ServingModelShape.headDim]. */
    val headDim: Int = 0,
) {
    init {
        require(window >= 1 && ringPages >= 1 && numBlocks >= 1 + ringPages && layers.isNotEmpty() && trailingRows >= 0) {
            "ServingWindowedKv: window $window, ringPages $ringPages, numBlocks $numBlocks, layers $layers, trailingRows $trailingRows"
        }
        require(numKvHeads >= 0 && headDim >= 0) {
            "ServingWindowedKv: numKvHeads $numKvHeads, headDim $headDim"
        }
    }

    /** The dims of one pool of this class. */
    fun kvPoolDims(model: ServingModelShape): List<Int> =
        listOf(
            numBlocks, model.blockSize,
            if (numKvHeads > 0) numKvHeads else model.numKvHeads,
            if (headDim > 0) headDim else model.headDim,
        )

    fun toJson(model: ServingModelShape): String =
        "{\"window\":$window,\"layers\":${layers.joinToString(",", "[", "]")},\"numBlocks\":$numBlocks," +
            "\"ringPages\":$ringPages," + (if (trailingRows > 0) "\"trailingRows\":$trailingRows," else "") +
            (if (numKvHeads > 0) "\"numKvHeads\":$numKvHeads," else "") +
            (if (headDim > 0) "\"headDim\":$headDim," else "") +
            "\"kvPoolDims\":${kvPoolDims(model).joinToString(",", "[", "]")}}"

    companion object {
        fun fromJson(o: JsonObject): ServingWindowedKv = ServingWindowedKv(
            window = o.int("window"),
            layers = o.arr("layers").asIntList("windowedKv.layers"),
            numBlocks = o.int("numBlocks"),
            ringPages = o.int("ringPages"),
            trailingRows = (o["trailingRows"] as? JsonNumber)?.asInt("trailingRows") ?: 0,
            numKvHeads = (o["numKvHeads"] as? JsonNumber)?.asInt("numKvHeads") ?: 0,
            headDim = (o["headDim"] as? JsonNumber)?.asInt("headDim") ?: 0,
        )
    }
}

/**
 * The KV-quant format, as the artifact publishes it.
 *
 * Four fields, and the fourth is the interesting one:
 *
 * - [dtype] — the format tag (`"int8"`, `"int4"`), i.e. what the codes MEAN.
 * - [scaleStrategy] — `"PER_HEAD"` or `"PER_TENSOR"`, the shape of the scale
 *   vector a loader must supply: `[numKvHeads]` or `[1]`.
 * - [codeMax] — the symmetric code bound (127 / 7). Redundant with [dtype] and
 *   stated anyway, because a Python consumer should not have to keep a table
 *   of this house's conventions to validate a pool it is handed.
 * - [codeDtype] — the dtype the codes actually ride at the graph boundary,
 *   `"i32"` today. The artifact states this where a deployment can see it:
 *   the contract is quantized but the BYTES are not yet narrow, because
 *   there is no I8 [io.tlaloc.core.DType]. A serving stack sizing a KV
 *   pool reads [codeDtype] for its byte budget and [dtype] for its accuracy
 *   story, and today those two disagree — which is exactly the fact a manifest
 *   exists to carry.
 */
data class ServingKvQuant(
    val dtype: String,
    val scaleStrategy: String,
    val codeMax: Int,
    val codeDtype: String,
) {
    /** Scale-vector length for a pool of [numKvHeads] kv heads. */
    fun scaleCount(numKvHeads: Int): Int = if (scaleStrategy == PER_HEAD) numKvHeads else 1

    fun toJson(): String = buildString {
        append("{")
        append("\"dtype\":").append(jsonStr(dtype)).append(',')
        append("\"scaleStrategy\":").append(jsonStr(scaleStrategy)).append(',')
        append("\"codeMax\":").append(codeMax).append(',')
        append("\"codeDtype\":").append(jsonStr(codeDtype))
        append("}")
    }

    companion object {
        const val PER_HEAD: String = "PER_HEAD"
        const val PER_TENSOR: String = "PER_TENSOR"

        fun fromJson(o: JsonObject): ServingKvQuant = ServingKvQuant(
            dtype = o.str("dtype"),
            scaleStrategy = o.str("scaleStrategy"),
            codeMax = o.int("codeMax"),
            codeDtype = o.str("codeDtype"),
        )
    }
}

/**
 * The compiled ladder, as the artifact advertises it. A deployment
 * states its own bucket ladder, so the Python side
 * performs bucket SELECTION — round the request up, refuse over-cap — with
 * no access to `DecodeBucketPolicy` and no second copy of the policy's
 * arithmetic hard-coded in Python.
 */
data class ServingBucketLadder(
    val blockSize: Int,
    val batch: List<Int>,
    val context: List<Int>,
) {
    init {
        require(batch.isNotEmpty() && context.isNotEmpty()) {
            "ServingBucketLadder: both ladders must be non-empty"
        }
        require(batch == batch.sorted() && batch.distinct() == batch) {
            "ServingBucketLadder: batch ladder must be strictly ascending, got $batch"
        }
        require(context == context.sorted() && context.distinct() == context) {
            "ServingBucketLadder: context ladder must be strictly ascending, got $context"
        }
        require(context.all { it % blockSize == 0 }) {
            "ServingBucketLadder: every context bucket must be a whole number of pages of " +
                "blockSize $blockSize, got $context (DecodeBucketPolicy's alignment rule, " +
                "restated on the wire so a loader cannot re-derive it differently)"
        }
    }

    val maxBatch: Int get() = batch.last()
    val maxContext: Int get() = context.last()

    fun toJson(): String =
        "{\"blockSize\":$blockSize,\"batch\":${batch.joinToString(",", "[", "]")}," +
            "\"context\":${context.joinToString(",", "[", "]")}}"

    companion object {
        fun fromJson(o: JsonObject): ServingBucketLadder = ServingBucketLadder(
            blockSize = o.int("blockSize"),
            batch = o.arr("batch").asIntList("bucketLadder.batch"),
            context = o.arr("context").asIntList("bucketLadder.context"),
        )
    }
}

/**
 * Where the weights are. A POINTER, and optionally a
 * TABLE naming the file behind each staged weight slot.
 *
 * Small graphs can carry their weights as StableHLO `constant`s
 * inside the body, which is why [embedded] exists. A real checkpoint
 * cannot do that (`DecodeGraphSpec.weightSlots`:
 * TinyLlama-1.1B as `dense<[...]>` literals is tens of gigabytes of TEXT,
 * in the file whose whole premise is that it *is* the deployment), so for
 * those [embedded] is false,
 * [path] names an artifact-relative directory, and [table] names one file
 * per `WEIGHT` slot **in the spec's own slot order**.
 *
 * ## Why STAGED-LAYOUT FILES and not the checkpoint
 *
 * The artifact does not copy the checkpoint in. What [table] carries is
 * not the checkpoint: it is the checkpoint **after** the host-side
 * transpose, widened to the graph's dtype, one file per operand, in call
 * order. The difference is load-bearing in exactly one place — the loader
 * is `tlaloc_serve.py`, which has no framework under it, and
 * asking it to transpose 1.1e9 floats or to widen bf16 in pure Python is
 * asking for minutes per process start. The JVM already did that work once,
 * at export, where the code that knows the layout fact lives.
 *
 * So the rule the two branches divide on is: **an artifact points at a
 * checkpoint it did not have to change, and carries the bytes it did.** A
 * `"safetensors"` [format] with an empty [table] — the loader staging from
 * an unmodified checkpoint — remains legal in the schema but is not
 * implemented by the loader; it needs a stdlib safetensors reader and a
 * transpose budget nobody has measured.
 *
 * REJECTED: one concatenated blob with offsets. It saves inodes and costs
 * the property that `ls -l weights/` is a shape report and that a single
 * corrupt tensor is identifiable by name. REJECTED: `.npy`. It is a numpy
 * format, and the loader's whole claim is that numpy is not there.
 */
data class ServingWeightsPointer(
    /** `"staged"`, `"safetensors"`, or `"embedded"` when the bodies fold them in. */
    val format: String,
    /** Artifact-relative or absolute path; null while [embedded]. */
    val path: String?,
    val embedded: Boolean,
    /**
     * One entry per `WEIGHT` slot of the entries' shared signature, in that
     * exact order — a loader binds by index, so the order is the contract and
     * not a convenience. Empty when [embedded], or when [format] points at a
     * checkpoint the loader is expected to read itself.
     */
    val table: List<ServingWeightFile> = emptyList(),
) {
    init {
        require(embedded == (path == null)) {
            "ServingWeightsPointer: embedded=$embedded with path=$path — weights are either " +
                "folded into the bodies (embedded, no path) or staged from a checkpoint " +
                "(a path); an artifact that claims both has not decided"
        }
        require(!(embedded && table.isNotEmpty())) {
            "ServingWeightsPointer: embedded weights with a ${table.size}-entry staging table — " +
                "the bodies would carry the constants AND the loader would bind operands for " +
                "them, and exactly one of those two descriptions is wrong"
        }
        val dup = table.groupBy { it.name }.filterValues { it.size > 1 }.keys
        require(dup.isEmpty()) {
            "ServingWeightsPointer: duplicate weight slot names $dup — a loader resolving a " +
                "slot by name would have to pick one silently"
        }
    }

    fun toJson(): String =
        "{\"format\":${jsonStr(format)},\"path\":${path?.let { jsonStr(it) } ?: "null"}," +
            "\"embedded\":$embedded,\"table\":" +
            table.joinToString(",", "[", "]") { it.toJson() } + "}"

    companion object {
        /** The v1 shape: constants live in the StableHLO body. */
        fun embedded(): ServingWeightsPointer = ServingWeightsPointer("embedded", null, true)

        /** One raw little-endian file per staged operand. */
        const val STAGED_FORMAT: String = "staged"

        /** The artifact-relative directory [STAGED_FORMAT] writes into. */
        const val STAGED_DIR: String = "weights"

        fun fromJson(o: JsonObject): ServingWeightsPointer = ServingWeightsPointer(
            format = o.str("format"),
            path = (o["path"] as? io.tlaloc.core.io.JsonString)?.value,
            embedded = (o["embedded"] as? io.tlaloc.core.io.JsonBool)?.value
                ?: throw JsonException("weights.embedded is not a boolean"),
            // Absent reads as empty: an artifact written before this slice is
            // still a legal artifact (the ServingModelShape.kvQuant precedent).
            table = (o["table"] as? JsonArray)?.elements?.map {
                ServingWeightFile.fromJson(
                    it as? JsonObject ?: throw JsonException("weights.table[] element is not an object"),
                )
            } ?: emptyList(),
        )
    }
}

/**
 * One staged weight operand: the slot it binds to, the file that holds it,
 * and enough to check the file before believing it.
 *
 * [byteLength] is stated rather than left to `dtype × dims`, and [sha256] is
 * carried even though the file is not named after it — the two properties
 * the bodies get for free from content addressing, bought back explicitly
 * here. The reason bodies are content-addressed and weights are not is
 * de-duplication: two ladder points share a body, and no two weight slots
 * share a tensor (a tied `lm_head` resolves to the embedding table in
 * the checkpoint reader, so it is staged twice, deliberately — the alternative
 * is a loader that has to know about aliasing to bind an operand list).
 */
data class ServingWeightFile(
    /** The `WEIGHT` slot's name, verbatim. */
    val name: String,
    /** Artifact-relative path of the raw little-endian bytes. */
    val path: String,
    /** `io.tlaloc.core.DType.name`, matching the slot's type. */
    val dtype: String,
    val dims: List<Int>,
    val byteLength: Long,
    /** SHA-256 hex of the file's bytes. Checked on demand, not on load —
     *  re-hashing gigabytes at every process start is a cost a deployment
     *  should choose, so `verify_weights()` is a separate call Python-side. */
    val sha256: String,
) {
    val count: Long get() = dims.fold(1L) { a, b -> a * b }

    fun toJson(): String =
        "{\"name\":${jsonStr(name)},\"path\":${jsonStr(path)},\"dtype\":${jsonStr(dtype)}," +
            "\"dims\":${dims.joinToString(",", "[", "]")},\"byteLength\":$byteLength," +
            "\"sha256\":${jsonStr(sha256)}}"

    companion object {
        fun fromJson(o: JsonObject): ServingWeightFile = ServingWeightFile(
            name = o.str("name"),
            path = o.str("path"),
            dtype = o.str("dtype"),
            dims = o.arr("dims").asIntList("weights.table[].dims"),
            byteLength = (o["byteLength"] as? JsonNumber)?.asLong("byteLength")
                ?: throw JsonException("weights.table[].byteLength is not a number"),
            sha256 = o.str("sha256"),
        )
    }
}

/** One compiled ladder point: a program, its shape, and how to call it. */
data class ServingEntry(
    val kind: DecodeGraphKind,
    val batch: Int,
    val context: Int,
    /** 1 for decode, the context width for prefill (the token axis). */
    val tokensPerSeq: Int,
    val maxBlocksPerSeq: Int,
    /** [DecodeGraphSpec.executableCacheKey] — the string a serving process
     *  looks a compiled step up by, written down so the loader's cache and
     *  the JVM's agree by construction rather than by coincidence. */
    val cacheKey: String,
    /** MLIR symbol to invoke. */
    val entryPoint: String,
    /** Artifact-relative path of the StableHLO body. */
    val bodyPath: String,
    /** SHA-256 hex of the body bytes; [bodyPath] is named by it. */
    val bodyHash: String,
    /** Artifact-relative path of this entry's [ProgramManifest]. */
    val programPath: String,
    val inputs: List<ServingSlot>,
    val outputs: List<ServingSlot>,
    /** `(inputIndex, outputIndex)` pairs a runtime may donate, as [DecodeGraphSpec] lists them. */
    val donationPairs: List<List<Int>>,
    /** A packed prefill entry's rows ([DecodeGraphSpec.packedTokens]): the most live tokens of a call; null otherwise. */
    val packedTokens: Int? = null,
    /**
     * A verify entry that checks fewer drafts than [ServingModelShape.mtpDraftTokens]
     * ([DecodeGraphSpec.verifyDrafts]): its drafts per step; null for the model's own count.
     */
    val verifyDrafts: Int? = null,
) {
    /** Stable id: what the program-manifest file is named after. */
    /**
     * `decode_b4_c64`, `prefill_b1_c2048`; a prefill entry that takes fewer
     * tokens per call than its context adds them (`prefill_b1_c32768_t2048`),
     * so that entries of one bucket with different chunks have their own ids.
     */
    val entryId: String
        get() = "${kind.name.lowercase()}_b${batch}_c$context" +
            (if (kind == DecodeGraphKind.PREFILL && tokensPerSeq < context) "_t$tokensPerSeq" else "") +
            (packedTokens?.let { "_p$it" } ?: "") +
            (verifyDrafts?.let { "_k$it" } ?: "")

    init {
        require(verifyDrafts == null || (kind == DecodeGraphKind.DECODE && verifyDrafts >= 1 && tokensPerSeq == 1 + verifyDrafts)) {
            "ServingEntry $entryId: verifyDrafts $verifyDrafts is a decode entry's, which verifies 1 + verifyDrafts tokens per sequence"
        }
        require(inputs.isNotEmpty() && outputs.isNotEmpty()) {
            "ServingEntry $entryId: a decode entry has at least tokenIds in and logits out"
        }
        require(donationPairs.all { it.size == 2 }) {
            "ServingEntry $entryId: donationPairs entries must be [inputIndex, outputIndex] pairs"
        }
        for ((i, o) in donationPairs.map { it[0] to it[1] }) {
            require(i in inputs.indices && o in outputs.indices) {
                "ServingEntry $entryId: donation pair ($i -> $o) is out of range for " +
                    "${inputs.size} inputs / ${outputs.size} outputs"
            }
            require(inputs[i].type == outputs[o].type) {
                "ServingEntry $entryId: donation pair ($i -> $o) aliases ${inputs[i].type} onto " +
                    "${outputs[o].type} — a donated buffer is written IN PLACE, so the two must " +
                    "be the same shape and dtype or XLA is being told to overwrite the wrong bytes"
            }
        }
    }

    fun toJson(): String = buildString {
        append("{")
        append("\"kind\":").append(jsonStr(kind.name.lowercase())).append(',')
        append("\"batch\":").append(batch).append(',')
        append("\"context\":").append(context).append(',')
        append("\"tokensPerSeq\":").append(tokensPerSeq).append(',')
        append("\"maxBlocksPerSeq\":").append(maxBlocksPerSeq).append(',')
        append("\"cacheKey\":").append(jsonStr(cacheKey)).append(',')
        append("\"entryPoint\":").append(jsonStr(entryPoint)).append(',')
        append("\"bodyPath\":").append(jsonStr(bodyPath)).append(',')
        append("\"bodyHash\":").append(jsonStr(bodyHash)).append(',')
        append("\"programPath\":").append(jsonStr(programPath)).append(',')
        append("\"inputs\":").append(inputs.joinToString(",", "[", "]") { it.toJson() }).append(',')
        append("\"outputs\":").append(outputs.joinToString(",", "[", "]") { it.toJson() }).append(',')
        append("\"donationPairs\":")
        append(donationPairs.joinToString(",", "[", "]") { "[${it[0]},${it[1]}]" })
        if (packedTokens != null) append(",\"packedTokens\":").append(packedTokens)
        if (verifyDrafts != null) append(",\"verifyDrafts\":").append(verifyDrafts)
        append("}")
    }

    companion object {
        fun fromJson(o: JsonObject): ServingEntry = ServingEntry(
            kind = when (val k = o.str("kind")) {
                "decode" -> DecodeGraphKind.DECODE
                "prefill" -> DecodeGraphKind.PREFILL
                else -> throw JsonException(
                    "ServingEntry.kind '$k' is neither 'decode' nor 'prefill'",
                )
            },
            batch = o.int("batch"), context = o.int("context"),
            tokensPerSeq = o.int("tokensPerSeq"), maxBlocksPerSeq = o.int("maxBlocksPerSeq"),
            cacheKey = o.str("cacheKey"), entryPoint = o.str("entryPoint"),
            bodyPath = o.str("bodyPath"), bodyHash = o.str("bodyHash"),
            programPath = o.str("programPath"),
            inputs = o.arr("inputs").elements.map { ServingSlot.fromJson(it.asObj("inputs[]")) },
            outputs = o.arr("outputs").elements.map { ServingSlot.fromJson(it.asObj("outputs[]")) },
            donationPairs = o.arr("donationPairs").elements.map {
                it.asArr("donationPairs[]").asIntList("donationPairs[]")
            },
            packedTokens = (o["packedTokens"] as? io.tlaloc.core.io.JsonNumber)?.value?.toInt(),
            verifyDrafts = (o["verifyDrafts"] as? io.tlaloc.core.io.JsonNumber)?.value?.toInt(),
        )
    }
}

/**
 * A named, ROLE-tagged position in a compiled entry's signature. The role
 * is what lets a plugin bind by meaning — "hand me the block tables" —
 * rather than by an index it would have to keep in sync with [DecodeGraphSpec] by hand.
 */
data class ServingSlot(
    val name: String,
    val role: DecodeSlotRole,
    val type: TypeDescriptor,
    /** A window slot's class in [ServingModelShape.windowClasses]; written only when not 0. */
    val windowClass: Int = 0,
) {
    fun toJson(): String =
        "{\"name\":${jsonStr(name)},\"role\":${jsonStr(role.name)}," +
            (if (windowClass != 0) "\"windowClass\":$windowClass," else "") + "\"type\":${type.toJson()}}"

    companion object {
        fun fromSlot(s: DecodeSlot): ServingSlot =
            ServingSlot(s.name, s.role, TypeDescriptor.fromDxirType(s.type), s.windowClass)

        fun fromJson(o: JsonObject): ServingSlot {
            val roleName = o.str("role")
            val role = DecodeSlotRole.entries.firstOrNull { it.name == roleName }
                ?: throw JsonException(
                    "ServingSlot.role '$roleName' is not a DecodeSlotRole (one of " +
                        DecodeSlotRole.entries.joinToString { it.name } + ")",
                )
            val t = o.obj("type")
            return ServingSlot(
                name = o.str("name"),
                role = role,
                type = TypeDescriptor(
                    dtype = t.str("dtype"),
                    dims = t.arr("dims").asIntList("type.dims"),
                    axisNames = t.arr("axisNames").elements.map {
                        (it as? io.tlaloc.core.io.JsonString)?.value
                    },
                ),
                windowClass = (o["windowClass"] as? JsonNumber)?.asInt("windowClass") ?: 0,
            )
        }
    }
}

// --- small local JSON helpers ------------------------------------------
//
// `:maestro` already hand-rolls its writer side (ProgramManifest), and the
// reader side is `:core`'s strict parser. These are the two adapters in
// between; there is deliberately no third JSON library in the build.

private fun JsonObject.int(key: String): Int =
    (this[key] as? JsonNumber)?.asInt(key) ?: throw JsonException("field '$key' is not a number")

private fun io.tlaloc.core.io.JsonValue.asObj(what: String): JsonObject =
    this as? JsonObject ?: throw JsonException("$what is not a JSON object")

private fun io.tlaloc.core.io.JsonValue.asArr(what: String): JsonArray =
    this as? JsonArray ?: throw JsonException("$what is not a JSON array")

internal fun jsonStr(s: String): String = buildString {
    append('"')
    for (c in s) {
        when (c) {
            '"' -> append("\\\"")
            '\\' -> append("\\\\")
            '\n' -> append("\\n")
            '\r' -> append("\\r")
            '\t' -> append("\\t")
            else -> if (c.code < 0x20) append("\\u").append(c.code.toString(16).padStart(4, '0')) else append(c)
        }
    }
    append('"')
}
