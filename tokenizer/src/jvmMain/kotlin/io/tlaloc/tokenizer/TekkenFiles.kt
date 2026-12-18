package io.tlaloc.tokenizer

import io.tlaloc.core.io.JsonNumber
import io.tlaloc.core.io.JsonObject
import io.tlaloc.core.io.parseJson
import java.nio.file.Path
import java.util.Base64

/** Loads Mistral's `tekken.json` (the v15 byte-level BPE) into a [TekkenTokenizer]. */
object TekkenFiles {
    fun load(path: Path): TekkenTokenizer {
        val root = parseJson(path.toFile().readText()) as? JsonObject
            ?: error("tekken: $path is not a JSON object")
        val vocabArr = root.arr("vocab")
        val entries = ArrayList<Pair<ByteArray, Int>>(vocabArr.size)
        val decoder = Base64.getDecoder()
        for (i in 0 until vocabArr.size) {
            val e = vocabArr[i] as? JsonObject ?: error("tekken: vocab[$i] is not an object")
            val rank = (e["rank"] as? JsonNumber)?.asInt("tekken vocab[$i].rank")
                ?: error("tekken: vocab[$i].rank missing")
            entries.add(decoder.decode(e.str("token_bytes")) to rank)
        }
        val config = root.obj("config")
        val pattern = config.str("pattern")
        val numSpecial = (config["default_num_special_tokens"] as? JsonNumber)
            ?.asInt("tekken config.default_num_special_tokens")
            ?: error("tekken: config.default_num_special_tokens missing")
        var bos = -1
        var eos = -1
        val controlTokens = HashMap<String, Int>()
        val special = root.arr("special_tokens")
        for (i in 0 until special.size) {
            val s = special[i] as? JsonObject ?: error("tekken: special_tokens[$i] is not an object")
            val rank = (s["rank"] as? JsonNumber)?.asInt("tekken special_tokens[$i].rank")
                ?: error("tekken: special_tokens[$i].rank missing")
            val str = s.str("token_str")
            // Control tokens (incl. <s>/</s>/<unk>) are matched literally in chat prompts;
            // their id is their rank (the special block sits at ids 0 until numSpecial).
            val isControl = (s["is_control"] as? io.tlaloc.core.io.JsonBool)?.value ?: false
            if (isControl) controlTokens[str] = rank
            when (str) {
                "<s>" -> bos = rank
                "</s>" -> eos = rank
            }
        }
        require(bos >= 0 && eos >= 0) { "tekken: <s>/</s> not found among the special tokens" }
        return TekkenTokenizer.fromVocab(entries, pattern, numSpecial, bos, eos, controlTokens)
    }
}