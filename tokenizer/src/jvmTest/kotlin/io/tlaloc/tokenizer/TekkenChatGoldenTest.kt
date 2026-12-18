package io.tlaloc.tokenizer

import io.tlaloc.core.io.JsonArray
import io.tlaloc.core.io.JsonObject
import io.tlaloc.core.io.JsonString
import io.tlaloc.core.io.parseJson
import org.junit.jupiter.api.Assumptions.assumeTrue
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertContentEquals

/**
 * Mistral tekken v15 chat rendering parity: [renderMistral] + [TekkenTokenizer.encode]
 * must reproduce `mistral_common` 2.0.0rc1's `encode_chat_completion` token-for-token
 * (system/tools/settings prefix, [INST] turns, assistant content + [TOOL_CALLS]/[ARGS],
 * [TOOL_RESULTS]). Skips when the 33 MB tekken.json is absent; `-Dtlaloc.tekken=<path>`.
 */
class TekkenChatGoldenTest {
    private fun locate(): Path? {
        System.getProperty("tlaloc.tekken")?.let { return Path.of(it).takeIf { p -> Files.isRegularFile(p) } }
        val rel = "harness/python/nemochonk/tekken.json"
        var dir: Path? = Path.of(System.getProperty("user.dir")).toAbsolutePath()
        while (dir != null) {
            val hit = dir.resolve(rel)
            if (Files.isRegularFile(hit)) return hit
            dir = dir.parent
        }
        return null
    }

    @Test
    fun rendersLikeMistralCommon() {
        val golden = parseJson(
            TekkenChatGoldenTest::class.java.getResource("/io/tlaloc/tokenizer/tekken_chat_golden.json")!!.readText(),
        ) as JsonObject
        val path = locate()
        assumeTrue(path != null, "tekken.json not present (fetch into harness/python/nemochonk/ or set -Dtlaloc.tekken)")
        val tokenizer = TekkenFiles.load(path!!)
        val cases = golden.arr("cases")
        for (i in 0 until cases.size) {
            val case = cases[i] as JsonObject
            val name = case.str("name")
            val msgs = (case["messages"] as JsonArray).let { arr ->
                (0 until arr.size).map { j ->
                    val m = arr[j] as JsonObject
                    val calls = (m["toolCalls"] as? JsonArray)?.let { ca ->
                        (0 until ca.size).map { k ->
                            val c = ca[k] as JsonObject
                            ChatToolCall(c.str("name"), c.str("argumentsJson"))
                        }
                    } ?: emptyList()
                    ChatMessage(m.str("role"), m.str("content"), toolCalls = calls)
                }
            }
            val effort = (case["effort"] as? JsonString)?.value
            val tools = (case["tools"] as? JsonArray)?.let { ta -> (0 until ta.size).map { (ta[it] as JsonString).value } } ?: emptyList()
            val options = ChatOptions(reasoningEffort = effort, tools = tools)
            val prompt = renderMistral(msgs, options)
            val actual = tokenizer.encode(prompt, bos = true, eos = false)
            val expected = (case["tokens"] as JsonArray).asIntList("$name.tokens").toIntArray()
            assertContentEquals(expected, actual, "Mistral chat case '$name'")
        }
    }
}