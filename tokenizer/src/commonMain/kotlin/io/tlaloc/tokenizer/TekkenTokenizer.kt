package io.tlaloc.tokenizer

/**
 * Mistral's tekken tokenizer (v15), the byte-level BPE of `mistralai/NemoChonk-Nano`
 * and the Mistral Large / Medium family. A tiktoken-style rank BPE: the vocab's first
 * 256 ranks are the raw bytes, higher ranks are merges whose `token_bytes` is the
 * concatenation; a chunk is split by [pattern] and each piece merged lowest-rank-first.
 *
 * Id layout (verified against `mistral_common`): the [numSpecial] special tokens occupy
 * ids `0 until numSpecial` (id = their rank: `<unk>`=0, `<s>`=1, `</s>`=2), and a regular
 * vocab token of rank `r` has id `numSpecial + r`. So byte `b` is `numSpecial + b`.
 *
 * This is the plain-text encode core (BPE + bos/eos); special tokens embedded in the
 * input text and the chat template are layered on separately.
 */
class TekkenTokenizer internal constructor(
    /** bytes-key (one char per byte, see [bytesKey]) -> vocab rank. Includes the 256 bytes. */
    private val vocab: HashMap<String, Int>,
    private val split: SplitRegex,
    private val numSpecial: Int,
    val bosId: Int,
    val eosId: Int,
    /** Control special tokens (string -> id), matched literally in the input before BPE. */
    private val specialTokens: Map<String, Int> = emptyMap(),
) {
    /** Control tokens grouped by first char, longest first, for the literal scan. */
    private val specialByFirst: Map<Char, List<Pair<String, Int>>> =
        specialTokens.entries.groupBy({ it.key[0] }, { it.key to it.value })
            .mapValues { (_, v) -> v.sortedByDescending { it.first.length } }

    /** The id of a control special token by its string, or null. */
    fun specialTokenId(token: String): Int? = specialTokens[token]

    /** Encode [text] to ids, optionally framing with bos/eos. Control special tokens in
     *  [text] are emitted as their ids; the rest is pretokenized and BPE'd. */
    fun encode(text: String, bos: Boolean = true, eos: Boolean = false): IntArray {
        val out = IntList(16)
        if (bos) out.add(bosId)
        encodeBody(text, out)
        if (eos) out.add(eosId)
        return out.toIntArray()
    }

    private fun encodeBody(text: String, out: IntList) {
        var i = 0
        var segStart = 0
        while (i < text.length) {
            val sp = matchSpecial(text, i)
            if (sp != null) {
                if (i > segStart) bpeSegment(text.substring(segStart, i), out)
                out.add(sp.second)
                i += sp.first.length
                segStart = i
            } else {
                i++
            }
        }
        if (segStart < text.length) bpeSegment(text.substring(segStart), out)
    }

    /** The longest control special token starting at [at], or null. */
    private fun matchSpecial(text: String, at: Int): Pair<String, Int>? {
        val candidates = specialByFirst[text[at]] ?: return null
        for ((tok, id) in candidates) {
            if (text.regionMatches(at, tok, 0, tok.length)) return tok to id
        }
        return null
    }

    private fun bpeSegment(piece: String, out: IntList) {
        if (piece.isEmpty()) return
        val ranges = split.matches(piece)
        var i = 0
        while (i < ranges.size) {
            val part = piece.substring(ranges[i], ranges[i + 1])
            i += 2
            if (part.isNotEmpty()) bpe(part.encodeToByteArray(), out)
        }
    }

    /**
     * tiktoken's byte-pair merge over one pre-tokenized piece: parts are byte ranges,
     * repeatedly merge the adjacent pair whose concatenation has the lowest vocab rank
     * (leftmost on ties), until no adjacent pair is mergeable.
     */
    private fun bpe(bytes: ByteArray, out: IntList) {
        val n = bytes.size
        if (n == 0) return
        if (n == 1) { out.add(numSpecial + (bytes[0].toInt() and 0xFF)); return }
        // boundaries[k]..boundaries[k+1] is part k; starts as one part per byte.
        val boundaries = ArrayList<Int>(n + 1)
        for (i in 0..n) boundaries.add(i)
        while (boundaries.size > 2) {
            var minRank = Int.MAX_VALUE
            var minIdx = -1
            for (i in 0 until boundaries.size - 2) {
                val r = vocab[bytesKey(bytes, boundaries[i], boundaries[i + 2])] ?: continue
                if (r < minRank) { minRank = r; minIdx = i }
            }
            if (minIdx < 0) break
            boundaries.removeAt(minIdx + 1)
        }
        for (i in 0 until boundaries.size - 1) {
            val r = vocab[bytesKey(bytes, boundaries[i], boundaries[i + 1])]
                ?: error("tekken: byte piece absent from the vocab")
            out.add(numSpecial + r)
        }
    }

    companion object {
        /** A bytes range as a string of one char per byte (a Latin-1 bijection), the vocab key. */
        fun bytesKey(bytes: ByteArray, start: Int, end: Int): String {
            val sb = StringBuilder(end - start)
            for (i in start until end) sb.append((bytes[i].toInt() and 0xFF).toChar())
            return sb.toString()
        }

        /**
         * Build from the decoded tekken vocab: [entries] is `(tokenBytes, rank)` for every
         * regular token (the 256 bytes first), [pattern] the pretokenize regex, [numSpecial]
         * the special-token count (1000), and [bosId]/[eosId] the framing ids.
         */
        fun fromVocab(
            entries: List<Pair<ByteArray, Int>>,
            pattern: String,
            numSpecial: Int,
            bosId: Int,
            eosId: Int,
            specialTokens: Map<String, Int> = emptyMap(),
        ): TekkenTokenizer {
            val vocab = HashMap<String, Int>(entries.size * 2)
            for ((bytes, rank) in entries) vocab[bytesKey(bytes, 0, bytes.size)] = rank
            return TekkenTokenizer(vocab, compileSplitRegex(pattern), numSpecial, bosId, eosId, specialTokens)
        }
    }
}