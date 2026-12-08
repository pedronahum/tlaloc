package io.tlaloc.maestro.serving

import io.tlaloc.endpoint.TritonClient
import io.tlaloc.endpoint.TritonParameter
import io.tlaloc.tokenizer.ChatMessage
import io.tlaloc.tokenizer.ChatOptions
import io.tlaloc.tokenizer.HfTokenizer
import io.tlaloc.tokenizer.load
import java.nio.file.Path
import java.util.concurrent.CyclicBarrier
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.max

/**
 * `:maestro:qwen4Bench` — native Kotlin benchmark for Qwen4 served by Triton (decoupled
 * sequence mode) over [TritonClient] and [HfTokenizer] + `ChatTemplate.QWEN4`.
 *
 *     ./gradlew :maestro:qwen4Bench --args="localhost:8001 qwen4-dflash2 \
 *         tokenizer=/path/to/tokenizer-compat suite=prose,code,math tokens=256 \
 *         concurrency=1 effort=high [temperature=0.7 topK=20] [preview=true]"
 *
 * Sends `start=true, end=false` and calls [TritonClient.end] after the stream closes so the
 * backend's speculative step chaining (`TLALOC_CHAIN_STEPS=1`) is active, matching the OpenAI
 * serving endpoint.
 */
private data class BenchPrompt(val category: String, val label: String, val text: String, val ids: IntArray)

private data class RunResult(
    val prompt: BenchPrompt,
    val ttftMs: Double,
    val totalWallMs: Double,
    val decodeWallMs: Double,
    val generatedTokens: Int,
    val verifySteps: Int,
    val tokens: IntArray,
) {
    val decodeTokPerSec: Double get() = if (decodeWallMs > 0.0 && generatedTokens > 1) (generatedTokens - 1) * 1000.0 / decodeWallMs else 0.0
    val tokensPerStep: Double get() = if (verifySteps > 0) (generatedTokens - 1).toDouble() / verifySteps else 0.0
    val msPerStep: Double get() = if (verifySteps > 0) decodeWallMs / verifySteps else 0.0
}

private val PROSE_PROMPTS = listOf(
    "sea" to "Write a short essay about the sea.",
    "bicycle" to "Explain how a bicycle stays upright.",
    "city" to "Describe a morning in a city.",
    "story" to "What makes a good story?",
)

private val CODE_PROMPTS = listOf(
    "lru" to "Implement a thread-safe LRU cache in Kotlin with O(1) get and put operations, including unit tests.",
    "dijkstra" to "Write a clean Kotlin implementation of Dijkstra's shortest-path algorithm with a binary heap priority queue and path reconstruction.",
    "json" to "Write a recursive-descent JSON parser in Kotlin that handles objects, arrays, strings with escapes, numbers, booleans, and null.",
    "ringbuf" to "Implement a lock-free single-producer single-consumer ring buffer in C++20 using std::atomic with acquire/release semantics.",
)

private val MATH_PROMPTS = listOf(
    "trains" to "Two trains start 300 miles apart and travel toward each other at 55 mph and 65 mph. A bird flies back and forth between them at 90 mph until they meet. How far does the bird fly? Show all steps.",
    "primes" to "Prove that there are infinitely many prime numbers of the form 4k + 3.",
    "integral" to "Evaluate the definite integral of x^2 * exp(-x) from 0 to infinity, showing each integration by parts step clearly.",
    "combo" to "How many distinct 5-card hands from a standard 52-card deck contain at least three cards of the same rank? Compute the exact integer.",
)

fun main(args: Array<String>) {
    require(args.size >= 2) {
        "usage: <host:port> <model> tokenizer=<dir> [suite=prose,code,math] [tokens=256] [concurrency=1] [effort=high] [temperature=0] [topK=20] [topP=0.95] [warmup=1] [preview=false]"
    }
    val endpoint = args[0]
    val colon = endpoint.lastIndexOf(':')
    require(colon > 0) { "expected host:port, got '$endpoint'" }
    val host = endpoint.substring(0, colon)
    val port = endpoint.substring(colon + 1).toInt()
    val model = args[1]
    val kv = args.drop(2).associate { a ->
        val i = a.indexOf('=')
        require(i > 0) { "option '$a' is not key=value" }
        a.substring(0, i) to a.substring(i + 1)
    }
    val tokDir = Path.of(kv["tokenizer"] ?: error("tokenizer=<dir> is required"))
    val suites = (kv["suite"] ?: "prose,code,math").split(",").map { it.trim() }.filter { it.isNotEmpty() }
    val maxTokens = kv["tokens"]?.toInt() ?: 256
    val concurrencies = (kv["concurrency"] ?: "1").split(",").map { it.trim().toInt() }
    val effort = kv["effort"] ?: "high"
    val temp = kv["temperature"]?.toDouble() ?: 0.0
    val topK = kv["topK"]?.toInt() ?: 20
    val topP = kv["topP"]?.toDouble() ?: 0.95
    val warmup = kv["warmup"]?.toInt() ?: 1
    val preview = kv["preview"]?.toBooleanStrict() ?: false
    val seedBase = kv["seed"]?.toLong() ?: 42L
    val prefillLens = kv["prefill"]?.split(",")?.mapNotNull { it.trim().takeIf { s -> s.isNotEmpty() }?.toInt() } ?: emptyList()
    val needleLens = kv["needle"]?.split(",")?.mapNotNull { it.trim().takeIf { s -> s.isNotEmpty() }?.toInt() } ?: emptyList()
    val qualityGate = kv["quality"]?.toBooleanStrict() ?: false

    val tok = HfTokenizer.load(tokDir)
    val chatOpts = ChatOptions(addGenerationPrompt = true, reasoningEffort = effort)
    fun encodePrompt(category: String, label: String, text: String): BenchPrompt {
        val rendered = tok.applyChatTemplate(listOf(ChatMessage("user", text)), chatOpts)
        val ids = tok.encode(rendered, addSpecialTokens = false)
        return BenchPrompt(category, label, text, ids)
    }

    val bySuite = linkedMapOf<String, List<BenchPrompt>>()
    for (s in suites) {
        val list = when (s) {
            "prose" -> PROSE_PROMPTS
            "code" -> CODE_PROMPTS
            "math" -> MATH_PROMPTS
            else -> error("unknown suite '$s' (use prose, code, math)")
        }
        bySuite[s] = list.map { (label, text) -> encodePrompt(s, label, text) }
    }

    val nextSeqId = AtomicLong(50_000L)
    val stopIds = listOfNotNull(tok.eosTokenId).joinToString(",")

    fun runOne(client: TritonClient, prompt: BenchPrompt, tokens: Int, seed: Long): RunResult {
        val seqId = nextSeqId.incrementAndGet()
        val params = buildMap<String, TritonParameter> {
            put("max_tokens", TritonParameter.Int64(tokens.toLong()))
            if (stopIds.isNotEmpty()) put("end_tokens", TritonParameter.Text(stopIds))
            if (temp > 0.0) {
                put("temperature", TritonParameter.Real(temp))
                put("top_k", TritonParameter.Int64(topK.toLong()))
                put("top_p", TritonParameter.Real(topP))
                put("seed", TritonParameter.Int64(seed))
            }
        }
        val emitted = ArrayList<Int>(tokens + 16)
        var tFirst = 0L
        var steps = 0
        val t0 = System.nanoTime()
        try {
            client.generate(seqId, prompt.ids, start = true, end = false, parameters = params).use { stream ->
                while (true) {
                    val chunk = stream.next(180_000L) ?: break
                    val now = System.nanoTime()
                    if (tFirst == 0L) {
                        tFirst = now
                    } else {
                        steps += 1
                    }
                    for (id in chunk) emitted.add(id)
                }
            }
        } finally {
            runCatching { client.end(seqId) }
        }
        val tEnd = System.nanoTime()
        if (tFirst == 0L) tFirst = tEnd
        return RunResult(
            prompt = prompt,
            ttftMs = (tFirst - t0) / 1e6,
            totalWallMs = (tEnd - t0) / 1e6,
            decodeWallMs = max(0.0, (tEnd - tFirst) / 1e6),
            generatedTokens = emitted.size,
            verifySteps = steps,
            tokens = emitted.toIntArray(),
        )
    }

    TritonClient(host, port, model).use { client ->
        bySuite.values.firstOrNull()?.firstOrNull()?.let { firstPrompt ->
            repeat(warmup) {
                val w = runOne(client, firstPrompt, 24, seedBase)
                println("warmup: ${w.generatedTokens} tok in ${"%.0f".format(w.totalWallMs)} ms (TTFT ${"%.0f".format(w.ttftMs)} ms, ${w.verifySteps} steps, ${"%.2f".format(w.tokensPerStep)} tok/step)")
            }
        }

        for (conc in concurrencies) {
            for ((suite, prompts) in bySuite) {
                println("\n=== suite=$suite concurrency=x$conc tokens=$maxTokens effort=$effort temp=$temp ===")
                if (conc == 1) {
                    val results = prompts.mapIndexed { idx, p ->
                        val r = runOne(client, p, maxTokens, seedBase + idx)
                        println(
                            "  %-10s (%3d in): TTFT %5.0f ms | %3d tok | %3d steps | AL %4.2f tok/step | %5.1f ms/step | %6.1f tok/s"
                                .format(p.label, p.ids.size, r.ttftMs, r.generatedTokens, r.verifySteps, r.tokensPerStep, r.msPerStep, r.decodeTokPerSec),
                        )
                        if (preview) {
                            val text = tok.decode(r.tokens).replace("\n", "\\n")
                            println("    preview: ${text.take(180)}")
                        }
                        r
                    }
                    val meanRate = results.map { it.decodeTokPerSec }.average()
                    val totalDecTok = results.sumOf { max(0, it.generatedTokens - 1) }
                    val totalSteps = results.sumOf { it.verifySteps }
                    val totalDecMs = results.sumOf { it.decodeWallMs }
                    val pooledAl = if (totalSteps > 0) totalDecTok.toDouble() / totalSteps else 0.0
                    val pooledStepMs = if (totalSteps > 0) totalDecMs / totalSteps else 0.0
                    val meanTtft = results.map { it.ttftMs }.average()
                    println(
                        "  SUMMARY %-6s x1: mean %6.1f tok/s | pooled AL %4.2f tok/step | step %5.1f ms | mean TTFT %5.0f ms"
                            .format(suite, meanRate, pooledAl, pooledStepMs, meanTtft),
                    )
                } else {
                    val pool = Executors.newFixedThreadPool(conc)
                    val barrier = CyclicBarrier(conc)
                    val tStartAll = AtomicLong(0L)
                    val futures = (0 until conc).map { i ->
                        val p = prompts[i % prompts.size]
                        pool.submit<RunResult> {
                            barrier.await()
                            tStartAll.compareAndSet(0L, System.nanoTime())
                            runOne(client, p, maxTokens, seedBase + i)
                        }
                    }
                    val results = futures.map { it.get() }
                    val wallAllMs = (System.nanoTime() - tStartAll.get()) / 1e6
                    pool.shutdown()
                    val perStreamRate = results.map { it.decodeTokPerSec }.average()
                    val totalTok = results.sumOf { it.generatedTokens }
                    val totalDecTok = results.sumOf { max(0, it.generatedTokens - 1) }
                    val totalSteps = results.sumOf { it.verifySteps }
                    val aggRate = totalTok * 1000.0 / max(1.0, wallAllMs)
                    val meanTtft = results.map { it.ttftMs }.average()
                    val pooledAl = if (totalSteps > 0) totalDecTok.toDouble() / totalSteps else 0.0
                    println(
                        "  SUMMARY %-6s x%-2d: agg %6.1f tok/s | per-stream %5.1f tok/s | AL %4.2f tok/step | mean TTFT %5.0f ms | wall %.2f s"
                            .format(suite, conc, aggRate, perStreamRate, pooledAl, meanTtft, wallAllMs / 1000.0),
                    )
                }
            }
        }
        if (prefillLens.isNotEmpty()) {
            val base = bySuite.values.firstOrNull()?.firstOrNull()?.ids ?: IntArray(0)
            val filler = tok.encode(" The quick brown fox jumps over the lazy dog in the quiet coastal town while waves roll onto the shore.", addSpecialTokens = false)
            fun makePrefill(plen: Int) = BenchPrompt(
                "prefill", "p$plen", "prefill-$plen",
                IntArray(plen) { i -> if (i < base.size) base[i] else filler[(i - base.size) % filler.size] },
            )
            // Warm up largest prefill bucket once so first-call CUDA graph capture is not counted in 4K TTFT.
            if (warmup > 0) {
                val pw = runOne(client, makePrefill(prefillLens.first()), 1, seedBase + 999)
                println("  PREFILL warmup %6d tok: TTFT %7.1f ms".format(prefillLens.first(), pw.ttftMs))
            }
            for (plen in prefillLens) {
                val r = runOne(client, makePrefill(plen), 1, seedBase + plen)
                val tokPerSec = if (r.ttftMs > 0.0) plen * 1000.0 / r.ttftMs else 0.0
                println("  PREFILL %6d tok: TTFT %7.1f ms | %8.1f tok/s".format(plen, r.ttftMs, tokPerSec))
            }
        }

        if (needleLens.isNotEmpty()) {
            println("\n=== NEEDLE-IN-A-HAYSTACK RECALL ===")
            val fillerSentence = "The harbor clock struck noon as fishing boats returned along the stone pier with nets folded neatly on deck. "
            var passed = 0
            var total = 0
            for (nlen in needleLens) {
                for (depthPct in listOf(20, 50, 85)) {
                    total += 1
                    val code = "ORCHARD-${nlen}-${depthPct}47"
                    val needle = "\n[RECORD] The secret vault passphrase is $code. Remember it verbatim.\n"
                    val fillerTokens = tok.encode(fillerSentence, addSpecialTokens = false).size
                    val reps = max(4, (nlen - 120) / max(1, fillerTokens))
                    val before = reps * depthPct / 100
                    val after = reps - before
                    val doc = fillerSentence.repeat(before) + needle + fillerSentence.repeat(after)
                    val userText = "$doc\nQuestion: What is the exact secret vault passphrase mentioned in the text above? Reply with only the passphrase."
                    val rendered = tok.applyChatTemplate(listOf(ChatMessage("user", userText)), ChatOptions(addGenerationPrompt = true, reasoningEffort = "low"))
                    val ids = tok.encode(rendered, addSpecialTokens = false)
                    val p = BenchPrompt("needle", "n${nlen}_d$depthPct", userText, ids)
                    val r = runOne(client, p, 256, seedBase + nlen + depthPct)
                    val decoded = tok.decode(r.tokens)
                    val ok = code in decoded
                    if (ok) passed += 1
                    println("  needle %5d tok @ %2d%% (%5d actual in): TTFT %6.1f ms | %s | expected=%s".format(nlen, depthPct, ids.size, r.ttftMs, if (ok) "PASS" else "FAIL", code))
                    if (!ok) println("    got: ${decoded.replace("\n", "\\n").take(220)}")
                }
            }
            println("  NEEDLE SUMMARY: $passed/$total passed")
        }

        if (qualityGate) {
            println("\n=== QUALITY GATE (10 GSM8K/MATH-style problems, greedy, effort=high) ===")
            val qa = listOf(
                "A bakery sells muffins in boxes of 6 for \$9 and single muffins for \$2. If Maya buys 3 boxes and 4 single muffins, how much does she spend in dollars? Put your final integer answer inside \\boxed{}." to "35",
                "A rectangular garden is 18 meters long and 7 meters wide. If fencing costs \$12 per meter, how much does it cost to fence the entire perimeter? Put your final integer answer inside \\boxed{}." to "600",
                "Compute 17 * 23 + 19 * 11. Put your final integer answer inside \\boxed{}." to "600",
                "A train travels at 72 km/h for 2 hours and 30 minutes, then at 90 km/h for 1 hour and 20 minutes. What is the total distance traveled in km? Put your final integer answer inside \\boxed{}." to "300",
                "If 3x + 7 = 52, what is the value of 2x^2 - 5x? Put your final integer answer inside \\boxed{}." to "375",
                "How many integers between 1 and 200 inclusive are divisible by 3 or 5? Put your final integer answer inside \\boxed{}." to "93",
                "A store discounts a \$240 jacket by 25%, then applies an 8% sales tax to the discounted price. What is the final price in dollars (as a decimal or integer)? Put your final answer inside \\boxed{}." to "194.4",
                "The sum of five consecutive even integers is 130. What is the largest of the five integers? Put your final integer answer inside \\boxed{}." to "30",
                "A jar contains 5 red, 7 blue, and 8 green marbles. How many distinct pairs of marbles of the same color can be chosen? Put your final integer answer inside \\boxed{}." to "59",
                "What is the remainder when 2^20 is divided by 7? Put your final integer answer inside \\boxed{}." to "4",
            )
            val boxed = Regex("""\\boxed\{([^}]+)\}""")
            var right = 0
            for ((idx, pair) in qa.withIndex()) {
                val (question, want) = pair
                val rendered = tok.applyChatTemplate(listOf(ChatMessage("user", question)), ChatOptions(addGenerationPrompt = true, reasoningEffort = "low"))
                val ids = tok.encode(rendered, addSpecialTokens = false)
                val p = BenchPrompt("quality", "q$idx", question, ids)
                val r = runOne(client, p, 1024, seedBase + idx)
                val decoded = tok.decode(r.tokens)
                val got = boxed.findAll(decoded).lastOrNull()?.groupValues?.get(1)?.replace("$", "")?.replace(",", "")?.trim()?.removeSuffix(".0") ?: "?"
                val gotNum = got.toDoubleOrNull()
                val wantNum = want.toDoubleOrNull()
                val ok = got == want || (gotNum != null && wantNum != null && kotlin.math.abs(gotNum - wantNum) < 1e-6)
                if (ok) right += 1
                println("  Q%02d: %s (got=%-8s want=%-8s | %4d tok | AL %4.2f | %6.1f tok/s)".format(idx + 1, if (ok) "PASS" else "FAIL", got, want, r.generatedTokens, r.tokensPerStep, r.decodeTokPerSec))
            }
            println("  QUALITY SUMMARY: $right/${qa.size} correct")
        }
    }
}
