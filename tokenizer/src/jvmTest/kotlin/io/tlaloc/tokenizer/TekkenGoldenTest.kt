package io.tlaloc.tokenizer

import io.tlaloc.core.io.JsonArray
import io.tlaloc.core.io.JsonNumber
import io.tlaloc.core.io.JsonObject
import io.tlaloc.core.io.parseJson
import org.junit.jupiter.api.Assumptions.assumeTrue
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertContentEquals

/**
 * tekken (Mistral 5 / NemoChonk) plain-text encode parity with `mistral_common`'s
 * Tekkenizer. The golden ids were generated from the real `tekken.json`; the file
 * itself (33 MB) is fetched on demand and gitignored, so this test skips when it is
 * absent. Override its location with `-Dtlaloc.tekken=<path>`.
 */
class TekkenGoldenTest {
    private fun locate(): Path? {
        System.getProperty("tlaloc.tekken")?.let { return Path.of(it).takeIf { p -> Files.isRegularFile(p) } }
        val rel = "harness/python/nemochonk/tekken.json"
        // The test working dir may be the module dir; walk up to the repo root.
        var dir: Path? = Path.of(System.getProperty("user.dir")).toAbsolutePath()
        while (dir != null) {
            val hit = dir.resolve(rel)
            if (Files.isRegularFile(hit)) return hit
            dir = dir.parent
        }
        val cache = Path.of(System.getProperty("user.home"), ".cache/tlaloc-checkpoints/nemochonk/tekken.json")
        return cache.takeIf { Files.isRegularFile(it) }
    }

    @Test
    fun encodesLikeMistralCommon() {
        val golden = parseJson(
            TekkenGoldenTest::class.java.getResource("/io/tlaloc/tokenizer/tekken_golden.json")!!.readText(),
        ) as JsonObject
        val path = locate()
        assumeTrue(path != null, "tekken.json not present (fetch into harness/python/nemochonk/ or set -Dtlaloc.tekken)")
        val tokenizer = TekkenFiles.load(path!!)
        val cases = golden.arr("cases")
        for (i in 0 until cases.size) {
            val case = cases[i] as JsonObject
            val text = case.str("text")
            val expected = (case["ids"] as JsonArray).asIntList("tekken_golden.cases[$i].ids").toIntArray()
            val actual = tokenizer.encode(text, bos = true, eos = false)
            assertContentEquals(expected, actual, "tekken encode of ${text.replace("\n", "\\n")}")
        }
    }
}