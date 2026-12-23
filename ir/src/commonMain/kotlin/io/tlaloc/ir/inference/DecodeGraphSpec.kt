package io.tlaloc.ir.inference

import io.tlaloc.core.DType
import io.tlaloc.core.F32
import io.tlaloc.core.I32
import io.tlaloc.core.I64
import io.tlaloc.ir.DxirFunction
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.recognizer.quant.KvQuantConfig

/**
 * The DECODE-GRAPH SHAPE CONTRACT.
 *
 * [io.tlaloc.ir.OpKind.PAGED_ATTENTION] and [io.tlaloc.ir.OpKind.KV_CACHE_WRITE]
 * supply the attention and the cache write; this contract is the *signature*
 * a serving loop calls: which tensors cross the host/device boundary, in what
 * order, at what static shapes, and how a batch of 3 runs in a graph compiled
 * for 4.
 *
 * ## Placement
 *
 * `:ir`, not `:runtime-pjrt`. The contract is expressed in [DxirType], it is
 * consumed by graph construction (`:nn`), by the emitter's shape checks, by
 * the `:maestro` `ProgramManifest` that IS the deployment artifact, and by
 * `:runtime-pjrt`'s executable cache — all of which already depend on `:ir`,
 * and only the last of which is JVM-only. REJECTED: a new `:inference` module
 * (three files and a circular pull on `:ir` for no isolation), and `:core`
 * (no [DxirType] there).
 *
 * ## The signature
 *
 * ```
 *   inputs
 *     0            tokenIds     [B, T]                                   I32
 *     1            positions    [B, T]                                   I32
 *     2            blockTables  [B, maxBlocksPerSeq]                     I32
 *     3            seqLens      [B]                                      I32
 *     4            slotMapping  [B * T]                                  I32
 *     5 .. 5+2L-1  kv pools     [numBlocks, blockSize, numKvHeads, headDim] × 2L
 *   outputs
 *     0            logits       [B, 1, vocabSize]      the last token of each sequence
 *     1 .. 2L      kv pools     the SAME shapes, updated
 * ```
 *
 * A model with a [WindowedKvPool] (sliding-window layers whose KV pages are
 * recycled) has two more scheduler inputs after `slotMapping`:
 * `windowBlockTables` `[B, maxBlocksPerSeq]` and `windowSlotMapping`
 * `[B * T]`, which the windowed layers read instead of `blockTables` and
 * `slotMapping`. Its windowed layers' pools are
 * `[windowedKv.numBlocks, blockSize, numKvHeads, headDim]`, with the roles
 * [DecodeSlotRole.WINDOW_KV_POOL_IN] and [DecodeSlotRole.WINDOW_KV_POOL_OUT];
 * the pools stay in layer order, so the pools start at input 7
 * ([kvPoolInputBase]).
 *
 * A model with a [LinearStatePool] (linear-attention layers) has one more
 * scheduler input after those: `stateSlots` `[B]`, each row's state slot
 * (0 for a padding row, whose tokens are dead through `slotMapping`). Each
 * linear layer's two pools are its `convState` and `recurrentState`
 * ([LinearStatePool]), roles [DecodeSlotRole.STATE_POOL_IN] and
 * [DecodeSlotRole.STATE_POOL_OUT], in the place of that layer's K/V pools.
 *
 * `T` is the token axis: **1 for decode**, the bucket's context width for
 * **prefill**. That is the whole difference — which is why this is one
 * contract with a [DecodeGraphKind] and not two.
 *
 * A prefill chunk is RIGHT-ALIGNED on the token axis: padding tokens first
 * (slot -1, position 0), then the real tokens, so the last real token of
 * every sequence is at `T - 1`, and the logits are that position's. A caller
 * samples from them; the other positions' logits are never needed, so they
 * are never computed or copied. The prefill graph derives each token's
 * causal context length from its position (`position + 1`) and does not
 * read `seqLens`, which stays in the signature so both kinds share one.
 *
 * Every shape is static per bucket. Nothing in the signature is derived from a
 * *value*: `seqLens` and `blockTables` are runtime tensors and the graph never
 * reads them at compile time, which is the sentinel-dims rule stated
 * from the serving side.
 *
 * ### Decisions
 *
 * - **Token IDs, not embeddings.** REJECTED: taking `[B, T, hiddenSize]`
 *   embeddings and leaving the embedding lookup host-side — it moves
 *   `B*T*hiddenSize` floats across PCIe every step instead of `B*T` ints, and
 *   the embedding table is already a device weight. Speculative decoding and
 *   multimodal prefixes do want an embedding entry point; that is not
 *   supported (it would be a second, sibling spec — not a mode flag on this one).
 * - **The KV pools cross the boundary as ordinary in/out operands**, two per
 *   layer, in `(key, value)` order per layer, layers ascending. This is what
 *   makes the graph FUNCTIONAL end to end (as [io.tlaloc.ir.OpKind.KV_CACHE_WRITE] is) and it is what
 *   XLA's buffer donation then makes free. REJECTED: hiding the pools in a
 *   side-channel resource the way a stateful runtime would — it buys nothing
 *   here and costs every pass a memory model.
 * - **Sampling is NOT in the graph.** The graph returns logits; the plugin
 *   samples host-side.
 *   REJECTED: fusing top-k/top-p/temperature in, because each sampling
 *   config would fork the executable cache on an axis that has nothing to do
 *   with shape.
 * - **`positions` is an operand, not derived from `seqLens`.** RoPE needs the
 *   absolute position of each token, and for a padded row there is no correct
 *   one to derive; making it an operand lets the padding convention state a
 *   value ([DecodePadding.PADDING_POSITION]) instead of computing a lie.
 *
 * ## The padding invariant
 *
 * See [DecodePadding]. In short: **a batch of 3 run in a bucket-4 graph
 * produces bit-identical logits for rows 0–2 against the same batch run in a
 * bucket-3 graph** — in the reference interpreter, pinned by
 * `DecodeGraphPaddingInvariantTest`. On device the same claim holds only to a
 * float tolerance, and [DecodePadding] says exactly why.
 */
data class DecodeGraphSpec(
    val model: DecodeModelShape,
    val bucket: DecodeBucket,
    val kind: DecodeGraphKind = DecodeGraphKind.DECODE,
    /**
     * STAGED WEIGHTS, appended to the signature after
     * the KV pools. Empty (the default) means the graph carries its weights as
     * body constants, as the small reference graphs do.
     *
     * A real checkpoint cannot do that. TinyLlama-1.1B is 1.1e9 parameters;
     * rendered as StableHLO `dense<[...]>` literals that is **tens of
     * gigabytes of TEXT** in a file whose whole premise is that it is
     * the deployment. So a real model's weights cross the boundary the same
     * way its KV pools do — as ordinary operands, staged once and reused
     * across every decode step.
     *
     * Three further reasons this is the right shape and not merely the
     * feasible one:
     *
     * - **One copy per model, not per bucket.** The ladder compiles six or
     *   more executables; constants would put a private copy of every weight
     *   in each one. Staged, the six executables share one set of device
     *   buffers.
     * - **It is what the checkpoint already is.** The weights are bytes in a
     *   safetensors file; staging is a read and an upload, and there is no
     *   step where they become program text at all.
     * - **`modelHash` keeps its meaning.** The executable stops depending on
     *   the weight VALUES, so two checkpoints of one architecture share a
     *   compile — and the cache key keeps the hash anyway, because the
     *   *artifact* is still per-checkpoint.
     *
     * The ORDER is fixed by whoever builds the graph (for Llama:
     * [HfDecoderGraph.weightSlots]) and is part of the contract, because a
     * loader binds by index.
     *
     * The serving artifact writes one file per slot, in this order, and
     * names them in its manifest's weight table.
     */
    val weightSlots: List<DecodeSlot> = emptyList(),
    /**
     * PREFILL only: the most tokens per sequence one call takes, when fewer
     * than the context. Null (the default) takes the whole context. A call
     * computes attention over the whole context for each of its tokens, so
     * its memory grows with `tokens * context`; a long context needs a
     * shorter chunk, and a longer prompt is prefilled in several calls.
     */
    val prefillChunk: Int? = null,
    /**
     * PREFILL only: a packed entry. Its rows (projections, norms, MLPs, experts, the head) are
     * the [packedTokens] live tokens of all its sequences, not B x T rows of which a short
     * prompt's are mostly padding; attention and the linear-attention steps still see each
     * sequence as a right-aligned row of T (inputs [DecodeSlotRole.PACK_INDEX] and
     * [DecodeSlotRole.UNPACK_INDEX] map between the two). Four prompts of 40 to 120 tokens,
     * padded to 4 x 128 rows, take 256 packed rows.
     */
    val packedTokens: Int? = null,
    /**
     * DECODE of a speculative model only: the drafts this verify entry checks per step, when
     * fewer than [DecodeModelShape.mtpDraftTokens]. Null (the default) verifies all of them.
     * One artifact can then carry verify entries of several draft counts that share the pools:
     * the records pools hold `1 + mtpDraftTokens` records per slot, and an entry of `k` drafts
     * writes the first `1 + k`, takes `1 + k` tokens per sequence and returns `k` drafts. Prefill
     * entries always draft [DecodeModelShape.mtpDraftTokens].
     */
    val verifyDrafts: Int? = null,
    /**
     * PREFILL of a model without drafts only: a scoring entry. Every row of the chunk goes
     * through the final norm and the head, and the entry returns each row's [scoreTopK] most
     * likely next tokens (`scoreIds`, `[B, T, k]` I32) and their log-probabilities under the
     * full softmax (`scoreLogprobs`, `[B, T, k]` F32) instead of the last row's logits: what a
     * distillation teacher hands its student, without moving `T x vocab` logits to the host.
     */
    val scoreTopK: Int? = null,
    /**
     * Debug only: layers whose widened gated-residual streams the graph returns as extra
     * outputs (`tapEnter$l` entering the layer, `tapAfter$l` after it, each `[rows, streams,
     * hidden]` F32), for settling a DFlash2 draft's tap reduction offline. Empty in serving.
     */
    val tapLayers: List<Int> = emptyList(),
) {
    init {
        require(scoreTopK == null || (kind == DecodeGraphKind.PREFILL && scoreTopK >= 1 && model.mtpDraftTokens == 0 && packedTokens == null)) {
            "DecodeGraphSpec: scoreTopK $scoreTopK applies to an unpacked prefill entry of a model without drafts and must be >= 1"
        }
        require(verifyDrafts == null || (kind == DecodeGraphKind.DECODE && verifyDrafts in 1..model.mtpDraftTokens)) {
            "DecodeGraphSpec: verifyDrafts $verifyDrafts applies to a decode entry of a speculative model and is " +
                "between 1 and its ${model.mtpDraftTokens} drafts (this is a ${kind.name.lowercase()} entry)"
        }
        require(packedTokens == null || (kind == DecodeGraphKind.PREFILL && packedTokens >= 1 && packedTokens < bucket.batch * tokensPerSeqOf(kind, bucket, prefillChunk, model))) {
            "DecodeGraphSpec: packedTokens $packedTokens applies to a prefill entry and is fewer than its B x T rows"
        }
        require(prefillChunk == null || (kind == DecodeGraphKind.PREFILL && prefillChunk >= 1)) {
            "DecodeGraphSpec: prefillChunk $prefillChunk applies to a prefill entry and must be >= 1 " +
                "(this is a ${kind.name.lowercase()} entry)"
        }
    }

    /** The token axis: 1 for decode; for prefill the context width, or [prefillChunk] when smaller. */
    val tokensPerSeq: Int = tokensPerSeqOf(kind, bucket, prefillChunk, model, verifyDrafts)

    /** The rows of the row-wise ops: [packedTokens], or B x T. */
    val rows: Int get() = packedTokens ?: totalTokens

    /** `[packedTokens]` I32: each packed row's index in the B x T token rows, -1 for padding. */
    val packIndexType: DxirType get() = DxirType(I32, listOf(packedTokens ?: 0))

    /** `[B * T]` I32: each token row's packed row, -1 for padding. */
    val unpackIndexType: DxirType get() = DxirType(I32, listOf(totalTokens))

    /** Block-table width, exact because context buckets are page-aligned. */
    val maxBlocksPerSeq: Int = bucket.maxBlocksPerSeq(model.blockSize)

    /** Tokens written to the pools this step: one slot each. */
    val totalTokens: Int = bucket.batch * tokensPerSeq

    val poolType: DxirType =
        DxirType(model.kvDtype, listOf(model.numBlocks, model.blockSize, model.numKvHeads, model.headDim))

    /** The type of a windowed layer's pool, or null without a [WindowedKvPool]. */
    val windowPoolType: DxirType? = model.windowedKv?.let {
        DxirType(model.kvDtype, listOf(it.numBlocks, model.blockSize, model.numKvHeads, model.headDim))
    }

    /** The pool type of window class [c] ([DecodeModelShape.windowClasses]). */
    fun windowClassPoolType(c: Int): DxirType =
        DxirType(model.kvDtype, listOf(model.windowClasses[c].numBlocks, model.blockSize, model.numKvHeads, model.headDim))

    /** Draft layer [i]'s pool type: its ring class's, or [poolType]. */
    fun draftPoolTypeOf(i: Int): DxirType {
        val hd = if (model.draftHeadDim > 0) model.draftHeadDim else model.headDim
        val blocks = model.draftWindowClass(i)?.let { model.windowClasses[it].numBlocks } ?: model.numBlocks
        val nkv = if (model.draftNumKvHeads > 0) model.draftNumKvHeads else model.numKvHeads
        return DxirType(model.kvDtype, listOf(blocks, model.blockSize, nkv, hd))
    }

    /** Whether layer [l] keeps its KV in the windowed pool class. */
    fun isWindowed(l: Int): Boolean = model.windowedKv?.layers?.contains(l) == true

    /** Whether layer [l] is a linear-attention layer, keeping state pools instead of KV pools. */
    fun isLinear(l: Int): Boolean = model.linearState?.layers?.contains(l) == true

    /** The KV pool type of attention layer [l]: [windowPoolType] for a windowed layer, else [poolType]. */
    fun poolTypeOf(l: Int): DxirType {
        require(!isLinear(l)) { "DecodeGraphSpec.poolTypeOf: layer $l is a linear-attention layer; see poolTypesOf" }
        return if (isWindowed(l)) windowPoolType!! else poolType
    }

    /** Whether layer [l] keeps pools at all ([DecodeModelShape.poollessLayers] keep none). */
    fun hasPools(l: Int): Boolean = l !in model.poollessLayers

    /** The two pool types of layer [l]: key and value, or a linear layer's conv and recurrent state. */
    fun poolTypesOf(l: Int): Pair<DxirType, DxirType> {
        val ls = model.linearState
        return if (ls != null && l in ls.layers) {
            ls.convStateType to ls.recurrentStateType
        } else {
            poolTypeOf(l) to poolTypeOf(l)
        }
    }

    /**
     * Index of the first pool input: after the five scheduler tensors, two
     * more with a windowed pool, and `stateSlots` with linear-state pools.
     */
    val kvPoolInputBase: Int = KV_POOL_INPUT_BASE +
        2 * model.windowClasses.size + (if (model.linearState == null) 0 else 1) +
        (if (model.mtpDraftTokens > 0 && model.linearState != null) 1 else 0) + (if (model.sampling) 1 else 0) + (if (packedTokens != null) 2 else 0)

    /** `[B, 4]` I32: each row's sampling parameters ([DecodeSlotRole.SAMPLING]). */
    val samplingType: DxirType get() = DxirType(I32, listOf(bucket.batch, 4))

    /** `[B]` I32: each row's state slot. Present only with a [LinearStatePool]. */
    val stateSlotsType: DxirType = DxirType(I32, listOf(bucket.batch))

    /**
     * Tokens the MTP head drafts per step: [verifyDrafts] for a verify entry of fewer drafts, else
     * [DecodeModelShape.mtpDraftTokens]; 0 without speculative decoding.
     */
    val draftTokens: Int get() = verifyDrafts ?: model.mtpDraftTokens

    /** Whether the entry is a speculative one: verify (decode) or prefill with the MTP head or a DFlash2 draft. */
    val speculative: Boolean get() = model.mtpDraftTokens > 0

    /** Whether a speculative entry has states to commit: a model without any has only its KV pools, which rejected drafts cannot harm. */
    val commitsState: Boolean get() = speculative && model.linearState != null

    /**
     * `[B, 3]` I32, speculative entries only: each row's state commit (base slot,
     * target slot, records to apply; [io.tlaloc.ir.GatedDeltaRuleAttrs.Commit]). No
     * state is written per token: a verify step writes its starting states (the Gated
     * DeltaNet's, the convs' and the n-gram memory's, the head's carried hidden state)
     * at the target with a record per token, and the next call applies the accepted
     * records from there (base = this step's target, count = accepted + 1). A prefill
     * call applies them at the base and leaves its last states there. A sequence holds
     * two state slots; `stateSlots` is its base.
     *
     * A Gated DeltaProduct layer's recurrent records span its sub-steps
     * ([LinearStatePool.numHouseholder]): its `count` is `(accepted + 1) * numHouseholder`
     * (the conv records stay per token, their count `accepted + 1`).
     */
    val stateCommitType: DxirType get() = DxirType(I32, listOf(bucket.batch, 3))

    /**
     * Records per slot of a speculative entry: one per verified token of the widest verify step,
     * `1 + mtpDraftTokens`. An entry of fewer drafts ([verifyDrafts]) writes the first `1 + k`.
     */
    val recordTokens: Int get() = 1 + model.mtpDraftTokens

    /** `[numSlots, 1 + mtpDraftTokens, C]` f32: each slot's conv inputs ([io.tlaloc.ir.CausalConv1dAttrs.COMMIT]), for a conv pool [convType] `[numSlots, K-1, C]`. */
    fun convRecordsType(convType: DxirType): DxirType = DxirType(convType.dtype, listOf(convType.dims[0], recordTokens, convType.dims[2]))

    /** `[numSlots, 1 + mtpDraftTokens, 1, streams * hidden]` f32: each slot's target hidden state after each verified token. */
    val mtpHiddenRecordsType: DxirType
        get() = DxirType(F32, listOf(model.linearState!!.numSlots, recordTokens, 1, model.residualStreams * model.hiddenSize))

    /**
     * `[numSlots, (1 + mtpDraftTokens) * numHouseholder, valueHeads, keyDim + valueDim + 4]`
     * f32: each slot's Gated DeltaNet records. A Gated DeltaProduct layer
     * ([LinearStatePool.numHouseholder] > 1) runs the rule per sub-step, so its records
     * span `numHouseholder` rows per verified token; the commit `count` is in sub-steps.
     */
    val recurrentRecordsType: DxirType
        get() = model.linearState!!.let { ls ->
            DxirType(F32, listOf(ls.numSlots, recordTokens * ls.numHouseholder, ls.valueHeads, io.tlaloc.ir.GatedDeltaRuleAttrs.recordWidth(ls.keyDim, ls.valueDim)))
        }

    /**
     * `[numSlots, 1, 1, streams * hidden]` f32: each state slot's last target hidden state
     * for the MTP head: after the final norm, or the residual streams before their last mix.
     */
    val mtpHiddenType: DxirType
        get() = DxirType(F32, listOf(model.linearState!!.numSlots, 1, 1, model.residualStreams * model.hiddenSize))

    /** `[B, 1 + k]` I32: the target's greedy token at each verified position (prefill: column 0 only). */
    val nextTokensType: DxirType get() = DxirType(I32, listOf(bucket.batch, 1 + draftTokens))

    /** `[B]` I32: how many drafts each row accepted (prefill: 0). */
    val acceptedType: DxirType get() = DxirType(I32, listOf(bucket.batch))

    /** `[B, k]` I32: the MTP head's drafts for the next step. */
    val draftsType: DxirType get() = DxirType(I32, listOf(bucket.batch, draftTokens))

    /**
     * The MTP head's pools after the layers' own: its layer's key and value pools, the carried
     * hidden states and their records, and with [DecodeModelShape.indexerKeys] its layer's indexer keys and chunk keys.
     */
    val mtpPools: List<Pair<String, DxirType>>
        get() = if (!speculative) {
            emptyList()
        } else if (model.draftLayers > 0) {
            // A DFlash2 draft's layers keep a KV pool each, paged as the target's are, and no state.
            (0 until model.draftLayers).flatMap { listOf("draftKeyCache$it" to draftPoolTypeOf(it), "draftValueCache$it" to draftPoolTypeOf(it)) }
        } else {
            buildList {
                add("mtpKeyCache" to poolType)
                add("mtpValueCache" to poolType)
                add("mtpHidden" to mtpHiddenType)
                add("mtpHiddenRecords" to mtpHiddenRecordsType)
                model.indexerKeys?.let { ix ->
                    val t = DxirType(ix.dtype, listOf(model.numBlocks, model.blockSize, 1, ix.dim))
                    add("mtpIndexKeys" to t)
                    add("mtpChunkKeys" to t)
                }
            }
        }

    /**
     * The pools some layers keep beyond their two, after every layer's two and
     * before [mtpPools]: each n-gram memory layer's token history and conv
     * state ([PleStatePool], slot-indexed state pools, then in a speculative
     * entry their records), then each indexed
     * attention layer's keys and chunk keys ([IndexerKeyPool], paged as the KV
     * pools are). Each is (name, type, whether a state pool).
     */
    val extraPools: List<Triple<String, DxirType, Boolean>>
        get() = buildList {
            model.pleState?.let { p ->
                for (l in p.layers) {
                    add(Triple("pleHistory$l", p.historyType, true))
                    add(Triple("pleConv$l", p.convType, true))
                }
                if (speculative) {
                    for (l in p.layers) {
                        add(Triple("pleHistoryRecords$l", convRecordsType(p.historyType), true))
                        add(Triple("pleConvRecords$l", convRecordsType(p.convType), true))
                    }
                }
            }
            model.indexerKeys?.let { ix ->
                val t = DxirType(ix.dtype, listOf(model.numBlocks, model.blockSize, 1, ix.dim))
                for (l in ix.layers) {
                    add(Triple("indexKeys$l", t, false))
                    // Token-level selection (DSA) keeps no pooled chunk keys.
                    if (l !in ix.tokenLevel) add(Triple("chunkKeys$l", t, false))
                }
            }
            if (speculative && model.linearState != null) {
                val ls = model.linearState
                for (l in ls.layers) add(Triple("recurrentRecords$l", recurrentRecordsType, true))
                for (l in ls.layers) add(Triple("convRecords$l", convRecordsType(ls.convStateType), true))
            }
            // LoopRes: every pass after the first keeps its own copy of each core
            // layer's two pools, same geometry, same pages and slots as pass 1's.
            // Under speculation each extra pass's linear layers also need their
            // own commit records, so a rejected draft rolls back every pass.
            model.loopRes?.let { lr ->
                for (r in 2..lr.numLoops) {
                    for (l in lr.loopStart until lr.loopEnd) {
                        val (na, nb) = poolNames(l)
                        val (ta, tb) = poolTypesOf(l)
                        add(Triple("${na}P$r", ta, isLinear(l)))
                        add(Triple("${nb}P$r", tb, isLinear(l)))
                        if (speculative && isLinear(l)) {
                            add(Triple("recurrentRecords${l}P$r", recurrentRecordsType, true))
                            add(Triple("convRecords${l}P$r", convRecordsType(ta), true))
                        }
                    }
                }
            }
        }

    /** All pools in call order: two per layer with pools, then [extraPools], then [mtpPools]. */
    val numPools: Int get() = 2 * (model.numLayers - model.poollessLayers.size) + extraPools.size + mtpPools.size

    /**
     * A speculative entry's inputs for the step after a verify step, by [DecodeSlotRole]:
     * a runtime can pass them to the next decode call without reading them (`[B, k + 1]`
     * tokens and positions, `[B]` lengths and state slots, `[B (k + 1)]` slot mapping, `[B, 3]`
     * the state commit). A prefill entry returns its inputs' padding values.
     */
    val chainRoles: List<DecodeSlotRole>
        get() = if (!speculative) {
            emptyList()
        } else {
            listOf(DecodeSlotRole.NEXT_TOKEN_IDS, DecodeSlotRole.NEXT_POSITIONS, DecodeSlotRole.NEXT_SEQ_LENS, DecodeSlotRole.NEXT_SLOT_MAPPING) +
                if (commitsState) listOf(DecodeSlotRole.NEXT_STATE_SLOTS, DecodeSlotRole.NEXT_STATE_COMMIT) else emptyList()
        }

    /** The type of the chained input [role] returns. */
    fun chainType(role: DecodeSlotRole): DxirType {
        val b = bucket.batch
        val t = draftTokens + 1
        return when (role) {
            DecodeSlotRole.NEXT_TOKEN_IDS, DecodeSlotRole.NEXT_POSITIONS -> DxirType(I32, listOf(b, t))
            DecodeSlotRole.NEXT_SEQ_LENS, DecodeSlotRole.NEXT_STATE_SLOTS -> DxirType(I32, listOf(b))
            DecodeSlotRole.NEXT_SLOT_MAPPING -> DxirType(I32, listOf(b * t))
            DecodeSlotRole.NEXT_STATE_COMMIT -> stateCommitType
            else -> throw IllegalArgumentException("DecodeGraphSpec.chainType: $role is not a chained input")
        }
    }

    /** Outputs before the pools: the logits, or a speculative entry's tokens, accepted counts, drafts and [chainRoles]. */
    val leadingOutputs: Int get() = if (speculative) 3 + chainRoles.size else if (scoreTopK != null) 2 else 1

    init {
        for (w in model.windowClasses) {
            // A decode or verify step writes all its tokens (and a draft's query rows after them) past the window;
            // a runtime splits a prompt into calls that fit (WindowedKvPool.maxTokensPerCall).
            val step = if (kind == DecodeGraphKind.DECODE) w.window - 1 + tokensPerSeq + w.trailingRows else w.window + w.trailingRows
            val need = minOf(WindowedKvPool.minRingPages(step, model.blockSize), maxBlocksPerSeq)
            require(w.ringPages >= need) {
                "DecodeGraphSpec: a windowed ring of ${w.ringPages} pages cannot hold a window of " +
                    "${w.window} positions" + (if (w.trailingRows > 0) " and ${w.trailingRows} query rows" else "") +
                    " in pages of ${model.blockSize} at context ${bucket.maxContext}; a ${kind.name.lowercase()} step needs $need"
            }
        }
    }

    val tokenIdsType: DxirType = DxirType(I32, listOf(bucket.batch, tokensPerSeq))
    val positionsType: DxirType = DxirType(I32, listOf(bucket.batch, tokensPerSeq))
    val blockTablesType: DxirType = DxirType(I32, listOf(bucket.batch, maxBlocksPerSeq))
    val seqLensType: DxirType = DxirType(I32, listOf(bucket.batch))
    val slotMappingType: DxirType = DxirType(I32, listOf(totalTokens))
    /** `[B, 1, vocab]` for both kinds: the logits of each sequence's last token. */
    val logitsType: DxirType = DxirType(model.dtype, listOf(bucket.batch, 1, model.vocabSize))

    /** A scoring entry's `[B, T, k]` I32 top-k token ids per row. */
    val scoreIdsType: DxirType get() = DxirType(I32, listOf(bucket.batch, tokensPerSeq, scoreTopK ?: 0))

    /** A scoring entry's `[B, T, k]` F32 log-probabilities of [scoreIdsType]'s tokens. */
    val scoreLogprobsType: DxirType get() = DxirType(F32, listOf(bucket.batch, tokensPerSeq, scoreTopK ?: 0))

    /** The full input signature, in call order. */
    val inputs: List<DecodeSlot> = buildList {
        add(DecodeSlot("tokenIds", tokenIdsType, DecodeSlotRole.TOKEN_IDS))
        add(DecodeSlot("positions", positionsType, DecodeSlotRole.POSITIONS))
        add(DecodeSlot("blockTables", blockTablesType, DecodeSlotRole.BLOCK_TABLES))
        add(DecodeSlot("seqLens", seqLensType, DecodeSlotRole.SEQ_LENS))
        add(DecodeSlot("slotMapping", slotMappingType, DecodeSlotRole.SLOT_MAPPING))
        if (model.windowedKv != null) {
            add(DecodeSlot("windowBlockTables", blockTablesType, DecodeSlotRole.WINDOW_BLOCK_TABLES))
            add(DecodeSlot("windowSlotMapping", slotMappingType, DecodeSlotRole.WINDOW_SLOT_MAPPING))
        }
        for (c in model.draftWindowedKv.indices) {
            val wc = c + (if (model.windowedKv == null) 0 else 1)
            add(DecodeSlot("draftWindowBlockTables$c", blockTablesType, DecodeSlotRole.WINDOW_BLOCK_TABLES, wc))
            add(DecodeSlot("draftWindowSlotMapping$c", slotMappingType, DecodeSlotRole.WINDOW_SLOT_MAPPING, wc))
        }
        if (model.linearState != null) add(DecodeSlot("stateSlots", stateSlotsType, DecodeSlotRole.STATE_SLOTS))
        if (commitsState) add(DecodeSlot("stateCommit", stateCommitType, DecodeSlotRole.STATE_COMMIT))
        if (model.sampling) add(DecodeSlot("sampling", samplingType, DecodeSlotRole.SAMPLING))
        if (packedTokens != null) {
            add(DecodeSlot("packIndex", packIndexType, DecodeSlotRole.PACK_INDEX))
            add(DecodeSlot("unpackIndex", unpackIndexType, DecodeSlotRole.UNPACK_INDEX))
        }
        for (l in 0 until model.numLayers) {
            if (!hasPools(l)) continue
            val (a, b) = poolNames(l)
            val (ta, tb) = poolTypesOf(l)
            val role = when {
                isLinear(l) -> DecodeSlotRole.STATE_POOL_IN
                isWindowed(l) -> DecodeSlotRole.WINDOW_KV_POOL_IN
                else -> DecodeSlotRole.KV_POOL_IN
            }
            add(DecodeSlot(a, ta, role))
            add(DecodeSlot(b, tb, role))
        }
        for ((name, t, state) in extraPools) {
            add(DecodeSlot(name, t, if (state) DecodeSlotRole.STATE_POOL_IN else DecodeSlotRole.KV_POOL_IN))
        }
        for ((name, t) in mtpPools) add(mtpPoolSlot(name, t, false))
        addAll(weightSlots)
    }

    /** The full result signature, in return order. */
    val outputs: List<DecodeSlot> = buildList {
        if (speculative) {
            add(DecodeSlot("nextTokens", nextTokensType, DecodeSlotRole.NEXT_TOKENS))
            add(DecodeSlot("accepted", acceptedType, DecodeSlotRole.ACCEPTED))
            add(DecodeSlot("drafts", draftsType, DecodeSlotRole.DRAFTS))
            for (role in chainRoles) add(DecodeSlot(CHAIN_NAMES.getValue(role), chainType(role), role))
        } else if (scoreTopK != null) {
            add(DecodeSlot("scoreIds", scoreIdsType, DecodeSlotRole.SCORE_IDS))
            add(DecodeSlot("scoreLogprobs", scoreLogprobsType, DecodeSlotRole.SCORE_LOGPROBS))
        } else {
            add(DecodeSlot("logits", logitsType, DecodeSlotRole.LOGITS))
        }
        for (l in 0 until model.numLayers) {
            if (!hasPools(l)) continue
            val (a, b) = poolNames(l)
            val (ta, tb) = poolTypesOf(l)
            val role = when {
                isLinear(l) -> DecodeSlotRole.STATE_POOL_OUT
                isWindowed(l) -> DecodeSlotRole.WINDOW_KV_POOL_OUT
                else -> DecodeSlotRole.KV_POOL_OUT
            }
            add(DecodeSlot("${a}Out", ta, role))
            add(DecodeSlot("${b}Out", tb, role))
        }
        for ((name, t, state) in extraPools) {
            add(DecodeSlot("${name}Out", t, if (state) DecodeSlotRole.STATE_POOL_OUT else DecodeSlotRole.KV_POOL_OUT))
        }
        for ((name, t) in mtpPools) add(mtpPoolSlot(name, t, true))
        if (tapLayers.isNotEmpty()) {
            val tapType = DxirType(F32, listOf(rows, model.residualStreams, model.hiddenSize))
            for (l in tapLayers) {
                add(DecodeSlot("tapEnter$l", tapType, DecodeSlotRole.LOGITS))
                add(DecodeSlot("tapAfter$l", tapType, DecodeSlotRole.LOGITS))
            }
        }
    }

    /** An [mtpPools] slot: a draft layer's ring pool is a window pool of its class. */
    private fun mtpPoolSlot(name: String, t: DxirType, out: Boolean): DecodeSlot {
        val draft = Regex("draft(Key|Value)Cache(\\d+)").matchEntire(name)?.groupValues?.get(2)?.toInt()
        val wc = draft?.let { model.draftWindowClass(it) }
        val role = when {
            name.startsWith("mtpHidden") -> if (out) DecodeSlotRole.STATE_POOL_OUT else DecodeSlotRole.STATE_POOL_IN
            wc != null -> if (out) DecodeSlotRole.WINDOW_KV_POOL_OUT else DecodeSlotRole.WINDOW_KV_POOL_IN
            else -> if (out) DecodeSlotRole.KV_POOL_OUT else DecodeSlotRole.KV_POOL_IN
        }
        return DecodeSlot(if (out) "${name}Out" else name, t, role, wc ?: 0)
    }

    /** The names of layer [l]'s two pools: `keyCache$l`/`valueCache$l`, or `convState$l`/`recurrentState$l`. */
    fun poolNames(l: Int): Pair<String, String> =
        if (isLinear(l)) "convState$l" to "recurrentState$l" else "keyCache$l" to "valueCache$l"

    /**
     * Input index ↔ output index for every pool, the pairs a runtime hands to
     * XLA as donated buffers. Input `i`
     * aliases output `o`; the pool is written in place and nothing is copied.
     */
    val donationPairs: List<Pair<Int, Int>>
        get() = (0 until numPools).map { p -> Pair(kvPoolInputBase + p, leadingOutputs + p) }

    /**
     * The executable-cache key: what a serving process looks a compiled decode
     * step up by. Everything that changes the *program* is in here and nothing
     * that does not.
     *
     * [modelHash] is the content address of the weights+graph the manifest
     * already carries (`:maestro`'s `ProgramManifest` is content-addressed, so
     * this is a field it has, not one we invent). Two deployments of the same
     * architecture with different weights must not share a compiled step.
     *
     * REJECTED: keying on the emitted StableHLO text, which is what
     * `PjrtSession` does today. It is CORRECT — structurally identical graphs
     * hash together — but it costs a full re-emission of the program on every
     * lookup, which at decode rates is the one thing a cache is supposed to
     * avoid. This key is the cheap front door; the MLIR text stays the
     * back-stop.
     *
     * REJECTED: object identity of the [DxirFunction]. A plugin that rebuilds
     * the graph per request (the obvious thing to write) would miss every time
     * while holding a cache full of structurally identical entries.
     */
    fun executableCacheKey(modelHash: String): String {
        require(modelHash.isNotBlank()) {
            "DecodeGraphSpec.executableCacheKey: modelHash must not be blank — two deployments " +
                "of the same architecture with different weights must not share an executable"
        }
        return listOf(
            "tlaloc-decode-v1",
            modelHash,
            kind.name.lowercase(),
            "b${bucket.batch}",
            "c${bucket.maxContext}",
            "t$tokensPerSeq",
            "dt${model.dtype.name}",
            "kv${model.kvDtype.name}",
        ).plus(
            // A windowed pool changes the signature; artifacts without one keep their keys.
            listOfNotNull(
                model.windowedKv?.let { "w${it.window}r${it.ringPages}n${it.numBlocks}" },
                model.draftWindowedKv.takeIf { it.isNotEmpty() }?.joinToString("") { "dw${it.window}r${it.ringPages}n${it.numBlocks}" },
                // State pools change the signature; artifacts without them keep their keys.
                model.linearState?.let { "ls${it.layers.size}n${it.numSlots}" },
                model.mtpDraftTokens.takeIf { it > 0 }?.let { "mtp$it" },
                // A verify entry of fewer drafts than the model's; the others keep their keys.
                verifyDrafts?.takeIf { it < model.mtpDraftTokens }?.let { "k$it" },
                model.pleState?.let { "ple${it.layers.size}c${it.convKernel}" },
                model.indexerKeys?.let { "idx${it.layers.size}d${it.dim}${it.dtype.name}" },
                model.loopRes?.let { "lr${it.loopStart}-${it.loopEnd}x${it.numLoops}h${it.numHeads}q${it.queryRank}" },
                model.residualStreams.takeIf { it > 1 }?.let { "hs$it" },
                "cuda".takeIf { model.cudaKernels },
                // Only prefill programs change; decode keys stay.
                "pa4".takeIf { model.prefillExpertActFp4 && kind == DecodeGraphKind.PREFILL },
                "pd4".takeIf { model.prefillDenseActFp4 && kind == DecodeGraphKind.PREFILL },
                "smp".takeIf { model.sampling },
                packedTokens?.let { "p$it" },
            ),
        ).joinToString("/")
    }

    /**
     * Check that a built [fn] actually matches this contract. The graph
     * builder is free code; this is the gate that says it produced the
     * signature the plugin will call. Refuses by name, naming the slot.
     */
    fun verifySignature(fn: DxirFunction, layer: String) {
        require(fn.params.size == inputs.size) {
            "$layer: decode graph '${fn.name}' has ${fn.params.size} params but the contract " +
                "for $this declares ${inputs.size} (${inputs.joinToString { it.name }})"
        }
        for ((i, slot) in inputs.withIndex()) {
            val p = fn.params[i]
            require(p.type.dtype == slot.type.dtype && p.type.dims == slot.type.dims) {
                "$layer: decode graph '${fn.name}' param $i ('${p.name}') has type ${p.type}, " +
                    "but the contract's slot '${slot.name}' is ${slot.type}"
            }
        }
        require(fn.returns.size == outputs.size) {
            "$layer: decode graph '${fn.name}' returns ${fn.returns.size} values but the " +
                "contract declares ${outputs.size} ($leadingOutputs leading outputs + $numPools pools)"
        }
        for ((i, slot) in outputs.withIndex()) {
            val r = fn.returns[i]
            require(r.type.dtype == slot.type.dtype && r.type.dims == slot.type.dims) {
                "$layer: decode graph '${fn.name}' return $i has type ${r.type}, but the " +
                    "contract's slot '${slot.name}' is ${slot.type}"
            }
        }
    }

    override fun toString(): String =
        "DecodeGraphSpec(${kind.name.lowercase()}, $bucket, T=$tokensPerSeq, " +
            (verifyDrafts?.let { "drafts=$it, " } ?: "") +
            "layers=${model.numLayers}, dtype=${model.dtype.name})"

    companion object {
        /** First input index of the KV pools without a windowed pool — the five
         *  scheduler tensors come first, then `2 * numLayers` pools. With one,
         *  see [kvPoolInputBase]. */
        const val KV_POOL_INPUT_BASE: Int = 5

        /** The result names of [chainRoles]. */
        val CHAIN_NAMES: Map<DecodeSlotRole, String> = mapOf(
            DecodeSlotRole.NEXT_TOKEN_IDS to "nextTokenIds",
            DecodeSlotRole.NEXT_POSITIONS to "nextPositions",
            DecodeSlotRole.NEXT_SEQ_LENS to "nextSeqLens",
            DecodeSlotRole.NEXT_SLOT_MAPPING to "nextSlotMapping",
            DecodeSlotRole.NEXT_STATE_SLOTS to "nextStateSlots",
            DecodeSlotRole.NEXT_STATE_COMMIT to "nextStateCommit",
        )
    }
}

/** The token axis of an entry of [kind] at [bucket]: [DecodeGraphSpec.tokensPerSeq]. */
internal fun tokensPerSeqOf(
    kind: DecodeGraphKind,
    bucket: DecodeBucket,
    prefillChunk: Int?,
    model: DecodeModelShape,
    verifyDrafts: Int? = null,
): Int = when (kind) {
    DecodeGraphKind.DECODE -> 1 + (verifyDrafts ?: model.mtpDraftTokens)
    DecodeGraphKind.PREFILL -> minOf(bucket.maxContext, prefillChunk ?: bucket.maxContext)
}

/** DECODE runs one token per sequence; PREFILL runs the bucket's full token
 *  axis. Same contract, longer `T`. */
enum class DecodeGraphKind { DECODE, PREFILL }

/** One typed, named position in the decode graph's signature. */
data class DecodeSlot(
    val name: String,
    val type: DxirType,
    val role: DecodeSlotRole,
    /** For the window roles: the index of the slot's class in [DecodeModelShape.windowClasses]. */
    val windowClass: Int = 0,
)

/** What a slot MEANS, so a plugin can bind by role rather than by index. */
enum class DecodeSlotRole {
    TOKEN_IDS, POSITIONS, BLOCK_TABLES, SEQ_LENS, SLOT_MAPPING,
    KV_POOL_IN, KV_POOL_OUT, LOGITS,

    /** The block tables of the [WindowedKvPool] layers: entry `b` is the ring page of logical block `b`. */
    WINDOW_BLOCK_TABLES,

    /** The slot mapping of the [WindowedKvPool] layers: each token's slot on its ring page. */
    WINDOW_SLOT_MAPPING,

    /** A [WindowedKvPool] layer's pool, as [KV_POOL_IN] is a full-history layer's. */
    WINDOW_KV_POOL_IN,

    /** A [WindowedKvPool] layer's updated pool, aliased to its [WINDOW_KV_POOL_IN]. */
    WINDOW_KV_POOL_OUT,

    /** Each row's state slot in the [LinearStatePool]s, `[B]`. */
    STATE_SLOTS,

    /**
     * A speculative entry's per-token state write slots, `[B, T]`: artifacts exported before
     * every state was committed ([STATE_COMMIT]) take them; a current export does not.
     */
    STATE_WRITE_SLOTS,

    /** A speculative entry's state commit per row, `[B, 3]` ([DecodeGraphSpec.stateCommitType]). */
    STATE_COMMIT,

    /**
     * Each row's sampling parameters, `[B, 4]` I32 ([DecodeModelShape.sampling]): temperature
     * times 2^16 (0: greedy), top-p times 2^24 (2^24: off), top-k (0: off) and a seed below 2^24.
     */
    SAMPLING,

    /** A packed prefill entry's packed rows: each one's index in the B x T token rows, -1 for padding. */
    PACK_INDEX,

    /** A packed prefill entry's token rows: each one's packed row, -1 for padding. */
    UNPACK_INDEX,

    /** A speculative entry's greedy tokens, `[B, 1 + k]`. */
    NEXT_TOKENS,

    /** A scoring entry's top-k next-token ids per row, `[B, T, k]` (see [DecodeGraphSpec.scoreTopK]). */
    SCORE_IDS,

    /** A scoring entry's log-probabilities of [SCORE_IDS], `[B, T, k]`. */
    SCORE_LOGPROBS,

    /** A speculative entry's accepted draft counts, `[B]`. */
    ACCEPTED,

    /** A speculative entry's drafts for the next step, `[B, k]`. */
    DRAFTS,

    /** The next verify step's [TOKEN_IDS] after this one: the token after the accepted drafts, then the new drafts. */
    NEXT_TOKEN_IDS,

    /** The next verify step's [POSITIONS]. */
    NEXT_POSITIONS,

    /** The next verify step's [SEQ_LENS]. */
    NEXT_SEQ_LENS,

    /** The next verify step's [SLOT_MAPPING], through this step's block tables. */
    NEXT_SLOT_MAPPING,

    /** The next verify step's [STATE_SLOTS]: this step's commit target (the next base). */
    NEXT_STATE_SLOTS,

    /** The next verify step's [STATE_WRITE_SLOTS] (artifacts exported before [STATE_COMMIT] covered every state). */
    NEXT_STATE_WRITE_SLOTS,

    /** The next verify step's [STATE_COMMIT]: base this step's target, target its base, count accepted + 1. */
    NEXT_STATE_COMMIT,

    /** A linear-attention layer's conv or recurrent state pool ([LinearStatePool]). */
    STATE_POOL_IN,

    /** A linear-attention layer's updated state pool, aliased to its [STATE_POOL_IN]. */
    STATE_POOL_OUT,

    /**
     * A model weight staged as an operand rather than baked in as a
     * body constant. See [DecodeGraphSpec.weightSlots] for why a real
     * checkpoint has no other option.
     */
    WEIGHT,
}

/**
 * The model-side constants of a decode step: everything that does NOT vary
 * with the bucket. Two specs that differ only in [DecodeBucket] describe the
 * same model at two compiled shapes.
 */
data class DecodeModelShape(
    val vocabSize: Int,
    val hiddenSize: Int,
    val numHeads: Int,
    val numKvHeads: Int,
    val headDim: Int,
    /** The DFlash2 draft's own head dim, or 0 when it shares the target's. */
    val draftHeadDim: Int = 0,
    val draftNumHeads: Int = 0,
    val draftNumKvHeads: Int = 0,
    val numLayers: Int,
    val numBlocks: Int,
    val blockSize: Int,
    val dtype: DType = F32,
    /** The KV pools' dtype as the decode graph's boundary carries it. Equal to
     *  [dtype] for an unquantized pool, or F8E4M3FN for an e4m3fn pool: keys
     *  and values written clamped to ±448 and rounded, widened to [dtype]
     *  when attention reads them. Under [kvQuant] it is the CODES' integer
     *  dtype (I32 in v1 — see [kvQuant]). */
    val kvDtype: DType = dtype,
    /**
     * The KV-quant format, or null for a float pool.
     *
     * Non-null means the pools this model's graphs read are
     * [io.tlaloc.ir.inference.KvQuantPool]-quantized: integer codes in
     * [kvDtype] plus a per-head (or per-tensor) scale vector, read back
     * through [io.tlaloc.ir.OpKind.DEQUANTIZE_KV]. This is the field the
     * serving manifest's `kvQuantDtype` slot is fed
     * from, and the one an artifact consumer reads to know that a pool buffer
     * is codes and not values — a distinction no tensor type carries.
     *
     * Only the INTEGER-CODED formats are admitted (int8/int4); fp8 is refused
     * by name here for the same reason it is refused in the codec and the op.
     */
    val kvQuant: KvQuantConfig? = null,
    /**
     * The sliding-window layers whose KV pages are recycled, or null when
     * every layer keeps full-history pages. See [WindowedKvPool].
     */
    val windowedKv: WindowedKvPool? = null,
    /**
     * The linear-attention layers' state pools, or null when every layer is
     * attention. See [LinearStatePool].
     */
    val linearState: LinearStatePool? = null,
    /**
     * Tokens the MTP head drafts per speculative step, or 0. With it a decode
     * entry verifies `1 + mtpDraftTokens` tokens per sequence and every entry
     * runs the head ([DecodeGraphSpec.speculative]).
     */
    val mtpDraftTokens: Int = 0,
    /** A DFlash2 draft's layers, whose KV pools take the MTP head's place; 0 without one. */
    val draftLayers: Int = 0,
    /** The n-gram memory layers' per-sequence states, indexed by [linearState]'s slots, or null. */
    val pleState: PleStatePool? = null,
    /** The indexed attention layers' key pools, or null. */
    val indexerKeys: IndexerKeyPool? = null,
    /**
     * Layers with no token mixer and no recurrent state (NemoChonk's dense-FFN-only
     * layers): they keep no KV or state pools, so the signature carries none for them.
     */
    val poollessLayers: Set<Int> = emptySet(),
    /** The residual streams a hidden state carries ([GatedResidualConfig.streams]), 1 for a plain residual. */
    val residualStreams: Int = 1,
    /**
     * Attention and the Gated DeltaNet recurrence as Tlaloc's CUDA kernels
     * (`tlaloc_paged_attention`, `tlaloc_gated_delta`; their ops marked
     * `fused_kernel`) where they apply. The runtime must register
     * libtlaloc_kernels.so with its PJRT plugin.
     */
    val cudaKernels: Boolean = false,
    /**
     * NVFP4 experts in prefill entries quantize their activations to NVFP4 as well (W4A4,
     * [io.tlaloc.ir.MoeExpertsAttrs.ACT_QUANT]) and run on the block-scaled FP4 instruction.
     * Decode and verify entries keep W4A16. Needs [cudaKernels].
     */
    val prefillExpertActFp4: Boolean = false,
    /**
     * NVFP4 projections of more than 16 rows in prefill entries quantize their rows to NVFP4
     * (W4A4, [io.tlaloc.ir.Nvfp4MatmulAttrs.ACT_QUANT]) where the kernel's tiles fit; the LM
     * head's few rows and every decode and verify entry keep W4A16. Needs [cudaKernels].
     */
    val prefillDenseActFp4: Boolean = false,
    /**
     * Speculative entries draw their tokens with each row's temperature, top-p, top-k and seed
     * ([DecodeSlotRole.SAMPLING], [io.tlaloc.ir.OpKind.SAMPLE_TOKENS]) instead of the argmax;
     * the drafts stay greedy and are accepted by speculative sampling. With [cudaKernels] the
     * draw is the CUDA kernel `tlaloc_sample`, otherwise StableHLO any XLA backend runs.
     */
    val sampling: Boolean = false,
    /**
     * Rings for the DFlash2 draft's layers, one class per window ([WindowedKvPool.layers] are
     * draft layer indices, [WindowedKvPool.trailingRows] its query rows); a draft layer in none
     * keeps full-history pages. Empty without a draft or without rings.
     */
    val draftWindowedKv: List<WindowedKvPool> = emptyList(),
    /**
     * The LoopRes recurrent core, or null for a single-pass backbone. With it
     * the core layers run [LoopResConfig.numLoops] passes; every pass after
     * the first keeps its own pools ([DecodeGraphSpec.extraPools]:
     * `convState$l`/`recurrentState$l` or `keyCache$l`/`valueCache$l suffixed
     * `P$r`), paged and slotted exactly as the first pass's are.
     */
    val loopRes: LoopResConfig? = null,
) {
    /** [windowedKv] then [draftWindowedKv]: what [DecodeSlot.windowClass] indexes. */
    val windowClasses: List<WindowedKvPool> get() = listOfNotNull(windowedKv) + draftWindowedKv

    /** The index in [windowClasses] of draft layer [i]'s ring, or null when it keeps full-history pages. */
    fun draftWindowClass(i: Int): Int? =
        draftWindowedKv.indexOfFirst { i in it.layers }.takeIf { it >= 0 }?.let { it + (if (windowedKv == null) 0 else 1) }

    init {
        if (draftWindowedKv.isNotEmpty()) {
            require(draftLayers > 0) { "DecodeModelShape: draftWindowedKv without a DFlash2 draft (draftLayers)" }
            val all = draftWindowedKv.flatMap { it.layers }
            require(all.size == all.toSet().size && all.all { it in 0 until draftLayers }) {
                "DecodeModelShape: draftWindowedKv layers ${draftWindowedKv.map { it.layers }} must be distinct draft layers 0..${draftLayers - 1}"
            }
            require(draftWindowedKv.all { it.trailingRows >= mtpDraftTokens + 1 }) {
                "DecodeModelShape: a draft ring writes its ${mtpDraftTokens + 1} query rows after each call's tokens (trailingRows)"
            }
        }
        require(!sampling || mtpDraftTokens > 0) {
            "DecodeModelShape: sampling needs a speculative model (mtpDraftTokens)"
        }
        require(!prefillExpertActFp4 || cudaKernels) { "DecodeModelShape: prefillExpertActFp4 runs in the CUDA kernels (cudaKernels)" }
        require(!prefillDenseActFp4 || cudaKernels) { "DecodeModelShape: prefillDenseActFp4 runs in the CUDA kernels (cudaKernels)" }
        require(vocabSize >= 1 && hiddenSize >= 1 && headDim >= 1) {
            "DecodeModelShape: vocabSize/hiddenSize/headDim must be >= 1, got " +
                "$vocabSize/$hiddenSize/$headDim"
        }
        require(numKvHeads >= 1 && numHeads >= 1 && numHeads % numKvHeads == 0) {
            "DecodeModelShape: numHeads $numHeads must be a positive multiple of numKvHeads " +
                "$numKvHeads (the GQA grouping PAGED_ATTENTION derives from operand shapes)"
        }
        require(numLayers >= 1) { "DecodeModelShape: numLayers must be >= 1, got $numLayers" }
        require(numBlocks >= 1 && blockSize >= 1) {
            "DecodeModelShape: numBlocks/blockSize must be >= 1, got $numBlocks/$blockSize"
        }
        windowedKv?.let { w ->
            require(w.layers.last() < numLayers) {
                "DecodeModelShape: windowed layers ${w.layers} name a layer outside 0..${numLayers - 1}"
            }
        }
        require(mtpDraftTokens >= 0 && (mtpDraftTokens == 0 || linearState != null || draftLayers > 0)) {
            "DecodeModelShape: mtpDraftTokens $mtpDraftTokens with an MTP head needs state slots (a LinearStatePool) to carry the " +
                "hidden state and the per-token states"
        }
        require(pleState == null || (linearState != null && pleState.numSlots == linearState.numSlots)) {
            "DecodeModelShape: the n-gram memory's states use the linear state's slots"
        }
        loopRes?.let { lr ->
            require(lr.loopEnd <= numLayers) {
                "DecodeModelShape: loop_end ${lr.loopEnd} is past $numLayers layers"
            }
            // Under speculation each extra pass's linear layers carry their own
            // commit records (extraPools), so a rejected draft rolls back every pass.
        }
        linearState?.let { ls ->
            require(ls.layers.last() < numLayers) {
                "DecodeModelShape: linear-attention layers ${ls.layers} name a layer outside 0..${numLayers - 1}"
            }
            val both = ls.layers.intersect(windowedKv?.layers?.toSet() ?: emptySet())
            require(both.isEmpty()) {
                "DecodeModelShape: layers $both are both linear-attention and windowed; a linear layer has no KV pool"
            }
        }
        val q = kvQuant
        if (q != null) {
            require(q.dtype.isIntegerCoded) {
                "DecodeModelShape: kvQuant ${q.dtype.nameTag} is refused BY NAME — the KV-quant " +
                    "contract (KvQuantPool, DEQUANTIZE_KV) is integer-coded " +
                    "(value = code * scale), and a float format's code is a bit pattern; an fp8 " +
                    "pool is kvDtype = F8E4M3FN with no kvQuant"
            }
            require(kvDtype == I32 || kvDtype == I64) {
                "DecodeModelShape: a ${q.dtype.nameTag}-quantized pool carries integer CODES, so " +
                    "kvDtype must be an integer dtype, got $kvDtype (v1 rides I32 — there is no " +
                    "I8 DType yet, which is why the artifact states the code dtype explicitly " +
                    "instead of letting a reader assume the pool is byte-narrow)"
            }
        } else {
            require(kvDtype != I32 && kvDtype != I64) {
                "DecodeModelShape: kvDtype $kvDtype is an integer dtype but kvQuant is null — an " +
                    "integer KV pool with no quantization format is a pool nobody can read " +
                    "(the scales and the code range are exactly what kvQuant carries)"
            }
        }
    }

    /** The format tag the serving manifest publishes, or null for a float pool. */
    val kvQuantDtypeTag: String? get() = kvQuant?.dtype?.nameTag

    /** GQA grouping: query heads per kv head. */
    val group: Int get() = numHeads / numKvHeads
}

/**
 * The PADDING AND MASKING CONVENTION, and the invariant it buys.
 *
 * A bucket-4 graph running a batch of 3 has one slack row. The convention says
 * what goes in it, and the invariant says what that costs the three real rows:
 * **nothing at all.**
 *
 * | tensor | padding row value | why |
 * |---|---|---|
 * | `tokenIds` | [PADDING_TOKEN_ID] = 0 | any in-vocab id; the row is discarded |
 * | `positions` | [PADDING_POSITION] = 0 | a legal RoPE position; no NaN from a rotation |
 * | `blockTables` | [PADDING_BLOCK] = 0 | must be an ALLOCATED page: the gather is in-bounds or XLA's behaviour is on us |
 * | `seqLens` | [PADDING_SEQ_LEN] = 1 | **not 0** — see below |
 * | `slotMapping` | [PADDING_SLOT] = -1 | the KV_CACHE_WRITE convention: the write is dropped |
 *
 * ### Why `seqLens = 1` and never 0
 *
 * This is the one genuinely load-bearing choice. `seqLens[s] = 0` masks every
 * context lane of sequence `s` to −Inf, and a softmax whose every term is
 * `exp(-Inf - (-Inf))` is `0/0` — **NaN**. The reference interpreter takes a
 * `len == 0` early-out and leaves that row zero; the gather-composed emission
 * has no such arm and produces NaN. The PAGED_ATTENTION emitter documents this as the
 * single degenerate case where the two disagree. A padding convention that
 * routed through it would make every padded batch differ between the oracle
 * and the device, and would put NaN in a device buffer that any later fused
 * cross-row reduction (a batched layernorm, a top-k over the batch) would
 * spread into the real rows.
 *
 * `seqLens = 1` instead: the padded row attends to exactly one KV position,
 * reads whatever page 0 holds, and produces finite garbage that is discarded.
 * REJECTED: making the emission match the interpreter's zero arm with a
 * `select` on `seqLens == 0` — it puts a branch in the hot path of every
 * sequence to serve a row whose output is thrown away.
 *
 * Page 0 is the conventional scratch page, and vLLM reserves a null block for
 * the same reason. Correctness here does not DEPEND on the reservation (the
 * row is discarded either way) — but a deployment that reserves it gets a
 * padded row that reads nothing live, which is worth having when profiling.
 *
 * ### The invariant
 *
 * Every op in the decode contract is **row-independent along the batch axis**:
 * the embedding lookup is a per-position gather, RoPE is per-position,
 * `PAGED_ATTENTION` walks each sequence with its own `seqLens`/`blockTables`
 * row, `KV_CACHE_WRITE` writes disjoint slots (and none at all for `-1`), and
 * the logits projection contracts the hidden axis, never the batch. So row `r`
 * of the output is a function of row `r` of the input and of the weights —
 * and of nothing else, in particular not of `B`.
 *
 * Therefore, in the reference interpreter, rows 0..n-1 of a batch of `n` run
 * in a bucket-`B` graph are **BIT-IDENTICAL** to the same rows run in a
 * bucket-`n` graph, and the updated pools are bit-identical too. This is
 * pinned elementwise with `==` in `DecodeGraphPaddingInvariantTest`.
 *
 * ### What is NOT claimed on device
 *
 * Bit-identity is an *interpreter* claim. Two buckets are two compiled
 * executables, and XLA is free to tile a `[4, H] × [H, V]` matmul differently
 * from a `[3, H] × [H, V]` one — a different tiling is a different
 * accumulation order, and floating-point addition is not associative. The
 * device claim is agreement to the GPU-vs-host floor, **~4e-5,
 * never pinned tighter than 1e-4**.
 */
object DecodePadding {
    /** `slotMapping` for a padding token: KV_CACHE_WRITE drops the write. */
    const val PADDING_SLOT: Int = -1

    /** `seqLens` for a padding row. NOT 0 — see the object doc. */
    const val PADDING_SEQ_LEN: Int = 1

    /** `blockTables` for a padding row: page 0, the conventional scratch page.
     *  Must be an allocated page so the gather stays in bounds. */
    const val PADDING_BLOCK: Int = 0

    /** `tokenIds` for a padding token: any in-vocab id. */
    const val PADDING_TOKEN_ID: Int = 0

    /** `positions` for a padding token: a legal RoPE position. */
    const val PADDING_POSITION: Int = 0

    /**
     * Pad [real] out to [width] with [pad]. Refuses BY NAME when the request
     * does not fit — a batch larger than its bucket is a bucket-selection bug
     * upstream, and silently truncating it would drop a user's sequence.
     */
    fun padTo(real: IntArray, width: Int, pad: Int, what: String): IntArray {
        require(real.size <= width) {
            "DecodePadding.padTo: $what has ${real.size} entries but the bucket is $width wide — " +
                "the bucket must be chosen to COVER the request (DecodeBucketPolicy.bucketFor)"
        }
        return IntArray(width) { if (it < real.size) real[it] else pad }
    }

    /** Float twin of [padTo]; the pad value is 0f because every float tensor
     *  in the contract is a discarded row, never a masked one. */
    fun padTo(real: FloatArray, width: Int, what: String): FloatArray {
        require(real.size <= width) {
            "DecodePadding.padTo: $what has ${real.size} entries but the bucket is $width wide"
        }
        return FloatArray(width) { if (it < real.size) real[it] else 0f }
    }
}

/**
 * The per-sequence states of the n-gram memory layers ([PleConfig]), indexed
 * by the [LinearStatePool]'s slots and carried by [io.tlaloc.ir.OpKind.CAUSAL_CONV1D]:
 *
 * - `pleHistory$l` `[numSlots, ngram - 1, ngram - 1]` f32: the last `ngram - 1`
 *   token ids less the eos id (so a fresh state, zeros, is a history of eos);
 * - `pleConv$l` `[numSlots, convKernel - 1, channels]` f32: the last inputs of
 *   the layer's dilated conv, run as an undilated one ([convKernel] taps).
 */
data class PleStatePool(
    val layers: List<Int>,
    val numSlots: Int,
    val ngramSize: Int,
    val channels: Int,
    val convKernel: Int,
) {
    val historyType: DxirType get() = DxirType(F32, listOf(numSlots, ngramSize - 1, ngramSize - 1))
    val convType: DxirType get() = DxirType(F32, listOf(numSlots, convKernel - 1, channels))
}

/**
 * The key pools of the indexed attention layers ([IndexerConfig]), paged by
 * the KV pools' block tables: `indexKeys$l` holds each position's indexer key,
 * `chunkKeys$l` each complete chunk's pooled key at the slot of the chunk's
 * last position. `[numBlocks, blockSize, 1, dim]` each.
 *
 * [tokenLevel] layers (NemoChonk's DSA, [DsaConfig]) select per TOKEN
 * (`INDEXER_TOPK` at chunk = 1): they keep `indexKeys$l` only, no `chunkKeys$l`.
 */
data class IndexerKeyPool(
    val layers: List<Int>,
    val dim: Int,
    val dtype: DType = F32,
    val tokenLevel: List<Int> = emptyList(),
)
