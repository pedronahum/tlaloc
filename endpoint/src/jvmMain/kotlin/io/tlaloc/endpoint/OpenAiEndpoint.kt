package io.tlaloc.endpoint

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import io.tlaloc.core.io.JsonArray
import io.tlaloc.core.io.JsonBool
import io.tlaloc.core.io.JsonException
import io.tlaloc.core.io.JsonNull
import io.tlaloc.core.io.JsonNumber
import io.tlaloc.core.io.JsonObject
import io.tlaloc.core.io.JsonString
import io.tlaloc.core.io.JsonValue
import io.tlaloc.core.io.parseJson
import io.tlaloc.tokenizer.ChatMessage
import io.tlaloc.tokenizer.ChatOptions
import io.tlaloc.tokenizer.ChatTemplate
import io.tlaloc.tokenizer.ChatToolCall
import io.tlaloc.tokenizer.HfTokenizer
import io.tlaloc.tokenizer.ChatOutputEvent
import io.tlaloc.tokenizer.ChatOutputParser
import java.io.IOException
import java.io.OutputStream
import java.net.InetSocketAddress
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.nio.file.Path
import java.security.SecureRandom
import java.time.Duration
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong

/** The tenant of an open endpoint, or of the single [EndpointConfig.apiKey]: every caller shares
 *  it, so reuse is scoped only by the `user` field, which is today's behaviour. */
private const val DEFAULT_TENANT = "default"

/** How [OpenAiEndpoint] serves. */
data class EndpointConfig(
    /** The model's name in Triton. */
    val model: String,
    /**
     * Triton's HTTP address (`host:port`), which `/health` asks whether the model is ready.
     * Null leaves `/health` reporting `backend: "unchecked"` — it will not claim a backend is
     * healthy that it never asked (the audit's SV-12: a constant "ok" through a GPU fault).
     */
    val tritonHttp: String? = null,
    /** The OpenAI model id clients send; the Triton name by default. */
    val servedName: String = model,
    val host: String = "127.0.0.1",
    val port: Int = 8100,
    /** Live sequences kept for prefix reuse: the model's `max_candidate_sequences`. */
    val maxSequences: Int,
    val maxModelLen: Int = 131_072,
    /**
     * Positions a speculative step writes BEYOND its tokens, from the artifact's
     * `speculative_reach` parameter. The backend refuses a request whose sequence would reach
     * `length + tokens + reach` past `max_context`, so a request at exactly the limit fails
     * mid-generation (the audit's SV-8). Reserving it up front turns that into a clean refusal
     * before any work. 0 for a non-speculative artifact, and for one exported before the
     * parameter existed.
     */
    val speculativeReach: Int = 0,
    val defaultMaxTokens: Int = 1024,
    /** Where the live sequences' ids are kept, for the next endpoint to end. */
    val stateFile: Path,
    /** Ids that end a generation; the checkpoint's end tokens. */
    val endTokens: List<Int>,
    /** Serve `temperature > 0` greedily instead of refusing it. */
    val allowSampling: Boolean = false,
    /** The artifact samples (`-Psampling=true`): temperature, top_p, top_k and seed reach the backend. */
    val sampling: Boolean = false,
    val verbose: Boolean = false,
    /** When set, every route but `/health` needs `Authorization: Bearer <apiKey>`. */
    val apiKey: String? = null,
    /**
     * Key → tenant. When non-empty, the bearer key selects an authenticated tenant and KV reuse
     * is scoped to it, so a caller cannot read another tenant's context even by claiming its
     * `user` field — the stronger boundary the audit's SV-9 names. A key equal to [apiKey] (if
     * set) maps to the default tenant. With neither this nor [apiKey], the endpoint is open and
     * every caller shares the default tenant, which is today's behaviour. The owner of a
     * sequence is `<tenant>/<user>`, so the `user` field still sub-scopes within a tenant.
     */
    val apiKeys: Map<String, String> = emptyMap(),
    /** A larger request body is refused (413). */
    val maxBodyBytes: Long = 64L shl 20,
    /** Requests that may wait for a free sequence; one more is refused (429). */
    val maxWaiting: Int = 256,
    /** How long a request may wait for a free sequence before it is refused (429). */
    val queueTimeoutMillis: Long = 600_000,
    /** A client that takes longer to accept one streamed chunk is dropped and its sequence freed. */
    val writeTimeoutMillis: Long = 60_000,
    /** The longest the backend may take to produce a step, a long prefill included. */
    val stepTimeoutMillis: Long = 3_600_000,
    /**
     * After this long the server closes a response's connection, which ends a write a stalled
     * client has left blocked. The JDK reads it once per process: the first endpoint's applies.
     */
    val maxResponseSeconds: Long = 7_200,
)

/** A chat message as a request gives it. */
internal data class RequestMessage(
    val role: String,
    val content: String,
    val reasoning: String?,
    val toolCalls: List<ChatToolCall>,
    val toolCallId: String?,
) {
    fun forTemplate() = ChatMessage(role, content, reasoning, toolCalls)

    /** Equal as a turn of the conversation, reasoning aside. */
    fun sameTurn(o: RequestMessage) = role == o.role && content == o.content && toolCalls == o.toolCalls
}

private class BadRequest(message: String, val code: Int = 400) : Exception(message)

/**
 * An OpenAI-compatible endpoint in front of a decoupled speculative Tlaloc model served by
 * Triton, so that clients and benchmark harnesses written for vLLM run against it unchanged:
 *
 * - `POST /v1/chat/completions`: messages rendered by the checkpoint's chat template in Kotlin
 *   ([ChatTemplate]); tools, assistant tool calls and tool results for templates that render them;
 *   `chat_template_kwargs`. Ripple's and TwIL's output is split into `reasoning_content`,
 *   `content` and `tool_calls` ([ChatTemplate.outputParser]).
 * - `POST /v1/completions`: a prompt string or ids.
 * - `GET /v1/models`, `/health`, `/stats`, `/metrics`.
 *
 * Both POST routes take `max_tokens` (or `max_completion_tokens`), `stream`,
 * `stream_options.include_usage`, `stop` (strings), `stop_token_ids`, `ignore_eos`, `user`
 * (which scopes KV reuse to the caller), and with a sampling artifact `temperature`, `top_p`,
 * `top_k` and `seed`. `response_format`, `frequency_penalty` and `presence_penalty` are accepted
 * at their defaults and refused when they ask for something this endpoint does not implement.
 *
 * The backend keeps a sequence's KV between requests: a request whose tokens start with what a
 * live sequence holds sends only the rest, and a chat that extends a live conversation sends
 * the template's text after the reply as it was generated. A new sequence the backend refuses
 * for want of KV pages ends idle sequences and starts again. A stop string cancels its
 * generation in the backend.
 *
 * A client that goes away is noticed when a write to it fails, which for a streamed response is
 * the next chunk and for a `stream:false` response is the single write at its end: until then
 * nothing is written, so an abandoned non-streamed request runs to `max_tokens` (bounded by
 * [EndpointConfig.stepTimeoutMillis] per step). `HttpExchange` exposes no liveness probe, so
 * cancelling it earlier would mean committing to a chunked body before the answer exists. The
 * audit's SV-10 was this paragraph claiming cancellation it did not have.
 */
class OpenAiEndpoint(
    private val config: EndpointConfig,
    private val tokenizer: HfTokenizer,
    private val triton: SequenceBackend,
    /** The chat template requests are rendered with: the checkpoint's by default. */
    private val template: ChatTemplate? = tokenizer.chatTemplate,
) : AutoCloseable {
    private val sequences = Sequences(triton, config.maxSequences, config.stateFile, config.maxWaiting, config.queueTimeoutMillis)
    private val writers = Executors.newVirtualThreadPerTaskExecutor()
    private val apiKeyBytes = config.apiKey?.toByteArray()
    private val random = SecureRandom()
    private val stats = Stats()
    private val server: HttpServer

    init {
        // Each streamed chunk is a small write; without TCP_NODELAY one can wait for the client's
        // delayed ACK (40 ms on Linux).
        System.setProperty("sun.net.httpserver.nodelay", "true")
        System.setProperty("sun.net.httpserver.maxRspTime", config.maxResponseSeconds.toString())
        server = HttpServer.create(InetSocketAddress(config.host, config.port), 256)
        server.executor = Executors.newVirtualThreadPerTaskExecutor()
        server.createContext("/") { ex ->
            try {
                handle(ex)
            } catch (e: IOException) {
                // the client went away
            } catch (e: Exception) {
                System.err.println("request failed: ${e::class.simpleName}: ${e.message}")
                runCatching { error(ex, 500, "internal error") }
            } finally {
                ex.close()
            }
        }
    }

    val port: Int get() = server.address.port

    fun start() = server.start()

    /** Stops serving and ends the live sequences. */
    override fun close() {
        server.stop(0)
        writers.shutdownNow()
        sequences.endAll()
    }

    private class Stats {
        val requests = AtomicLong()
        val reusedRequests = AtomicLong()
        val promptTokens = AtomicLong()
        val reusedTokens = AtomicLong()
        val completionTokens = AtomicLong()
        val steps = AtomicLong()
        val cancelled = AtomicLong()
        val evictions = AtomicLong()
    }

    private val healthHttp: HttpClient by lazy {
        HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2)).build()
    }

    /**
     * `/health` answers from the backend, not from a constant. The audit's SV-12: a GPU fault
     * left this replying "ok" while every generation failed. With [EndpointConfig.tritonHttp]
     * set it asks Triton whether the model is ready and replies 503 when it is not, or when the
     * question cannot be answered; without it, it says the backend was UNCHECKED rather than
     * implying it is well. Unauthenticated, like the rest of `/health`, and bounded at 2 s so a
     * hung backend cannot hang the probe.
     */
    private fun health(ex: HttpExchange) {
        val addr = config.tritonHttp
            ?: return reply(ex, 200, jsonObject("status" to "ok", "backend" to "unchecked"))
        val (code, body) = try {
            val r = healthHttp.send(
                HttpRequest.newBuilder(URI.create("http://$addr/v2/models/${config.model}/ready"))
                    .timeout(Duration.ofSeconds(2)).GET().build(),
                HttpResponse.BodyHandlers.ofString(),
            )
            if (r.statusCode() == 200) {
                200 to jsonObject("status" to "ok", "model" to config.model)
            } else {
                503 to jsonObject(
                    "status" to "unavailable", "model" to config.model,
                    "detail" to "Triton at $addr: HTTP ${r.statusCode()}",
                )
            }
        } catch (e: Exception) {
            503 to jsonObject(
                "status" to "unavailable", "model" to config.model,
                "detail" to "Triton at $addr: ${e::class.simpleName}: ${e.message?.take(160)}",
            )
        }
        reply(ex, code, body)
    }

    private fun handle(ex: HttpExchange) {
        val path = ex.requestURI.path
        val isHealth = ex.requestMethod == "GET" && (path == "/health" || path == "/v1/health")
        val tenant = if (isHealth) null else authenticate(ex)
        if (!isHealth && tenant == null) {
            ex.responseHeaders.add("WWW-Authenticate", "Bearer")
            return error(ex, 401, "a valid API key is required")
        }
        when {
            ex.requestMethod == "GET" && path == "/v1/models" -> reply(
                ex, 200,
                jsonObject(
                    "object" to "list",
                    "data" to listOf(
                        jsonObject("id" to config.servedName, "object" to "model", "owned_by" to "tlaloc", "max_model_len" to config.maxModelLen),
                    ),
                ),
            )
            isHealth -> health(ex)
            ex.requestMethod == "GET" && path == "/stats" -> reply(ex, 200, statsJson())
            ex.requestMethod == "GET" && path == "/metrics" -> metrics(ex)
            ex.requestMethod == "POST" && (path == "/v1/chat/completions" || path == "/v1/completions") -> {
                // A web page can send a cross-origin POST of another type without a preflight.
                if (ex.requestHeaders.getFirst("Content-Type")?.startsWith("application/json", ignoreCase = true) != true) {
                    return error(ex, 415, "Content-Type must be application/json")
                }
                val bytes = ex.requestBody.readNBytes(minOf(config.maxBodyBytes + 1, Int.MAX_VALUE.toLong() - 8).toInt())
                if (bytes.size > config.maxBodyBytes) return error(ex, 413, "the body is larger than ${config.maxBodyBytes} bytes")
                val body = try {
                    parseJson(bytes.toString(Charsets.UTF_8).ifBlank { "{}" }) as? JsonObject
                        ?: throw BadRequest("the body is not a JSON object")
                } catch (e: JsonException) {
                    return error(ex, 400, "the body is not JSON: ${e.message}")
                }
                try {
                    val t = tenant ?: DEFAULT_TENANT
                    if (path == "/v1/chat/completions") chat(ex, body, t) else completion(ex, body, t)
                } catch (e: BadRequest) {
                    error(ex, e.code, e.message ?: "bad request")
                }
            }
            else -> error(ex, 404, "no route ${ex.requestMethod} $path")
        }
    }

    /**
     * The authenticated tenant for a request, or null when it is not authorized. With
     * [EndpointConfig.apiKeys] set, the bearer key selects a tenant a caller cannot claim
     * without holding its key; with only [EndpointConfig.apiKey], one default tenant; with
     * neither, the endpoint is open and every caller shares the default tenant.
     */
    private fun authenticate(ex: HttpExchange): String? {
        val keys = config.apiKeys
        val single = apiKeyBytes
        if (keys.isEmpty() && single == null) return DEFAULT_TENANT
        val header = ex.requestHeaders.getFirst("Authorization") ?: return null
        if (!header.startsWith("Bearer ")) return null
        val presented = header.removePrefix("Bearer ").toByteArray()
        for ((key, tenant) in keys) {
            if (java.security.MessageDigest.isEqual(presented, key.toByteArray())) return tenant
        }
        if (single != null && java.security.MessageDigest.isEqual(presented, single)) return DEFAULT_TENANT
        return null
    }

    private fun statsJson(): Map<String, Any?> {
        val c = stats.completionTokens.get()
        val s = stats.steps.get()
        return jsonObject(
            "requests" to stats.requests.get(), "reused_requests" to stats.reusedRequests.get(),
            "prompt_tokens" to stats.promptTokens.get(), "reused_tokens" to stats.reusedTokens.get(),
            "completion_tokens" to c, "steps" to s, "tokens_per_step" to if (s > 0) c.toDouble() / s else null,
            "cancelled" to stats.cancelled.get(), "evictions" to stats.evictions.get(), "live_sequences" to sequences.size,
        )
    }

    private fun metrics(ex: HttpExchange) {
        val m = statsJson()
        val text = buildString {
            for ((k, v) in m) if (v is Number) append("tlaloc_endpoint_").append(k).append(' ').append(v).append('\n')
        }
        val bytes = text.toByteArray()
        ex.responseHeaders.add("Content-Type", "text/plain; version=0.0.4")
        ex.sendResponseHeaders(200, bytes.size.toLong())
        ex.responseBody.write(bytes)
    }

    private fun reply(ex: HttpExchange, code: Int, obj: Any?) {
        val bytes = json(obj).toByteArray()
        ex.responseHeaders.add("Content-Type", "application/json")
        ex.sendResponseHeaders(code, bytes.size.toLong())
        ex.responseBody.write(bytes)
    }

    private fun error(ex: HttpExchange, code: Int, message: String) =
        reply(ex, code, jsonObject("error" to jsonObject("message" to message, "type" to "invalid_request_error", "code" to code)))

    // ---- requests ----

    private fun JsonObject.opt(key: String): JsonValue? = fields[key]?.takeIf { it != JsonNull }

    private fun JsonObject.intOpt(key: String): Int? = when (val v = opt(key)) {
        null -> null
        // A value that is an integer but not an Int (a seed over 2^31) is a BAD REQUEST, not
        // a server error: JsonException would escape the BadRequest catch and become a 500
        // (the audit's SV-12).
        is JsonNumber -> try { v.asInt(key) } catch (e: JsonException) { throw BadRequest("$key: ${e.message}") }
        else -> throw BadRequest("$key must be an integer")
    }

    private fun JsonObject.longOpt(key: String): Long? = when (val v = opt(key)) {
        null -> null
        is JsonNumber -> try { v.asLong(key) } catch (e: JsonException) { throw BadRequest("$key: ${e.message}") }
        else -> throw BadRequest("$key must be an integer")
    }

    private fun JsonObject.doubleOpt(key: String): Double? = when (val v = opt(key)) {
        null -> null
        is JsonNumber -> v.value
        else -> throw BadRequest("$key must be a number")
    }

    private fun JsonObject.boolOpt(key: String): Boolean? = when (val v = opt(key)) {
        null -> null
        is JsonBool -> v.value
        else -> throw BadRequest("$key must be a boolean")
    }

    private fun JsonObject.stringOpt(key: String): String? = when (val v = opt(key)) {
        null -> null
        is JsonString -> v.value
        else -> throw BadRequest("$key must be a string")
    }

    private fun text(v: JsonValue?, what: String): String = when (v) {
        null -> ""
        is JsonString -> v.value
        is JsonArray -> v.elements.joinToString("") { part ->
            val p = part as? JsonObject ?: throw BadRequest("$what: each content part is an object")
            when (p.stringOpt("type")) {
                "text" -> p.stringOpt("text") ?: throw BadRequest("$what: a text part needs text")
                else -> throw BadRequest("$what: only text content parts are served, not '${p.stringOpt("type")}'")
            }
        }
        else -> throw BadRequest("$what: content is a string or a list of text parts")
    }

    /** A tool call's arguments as the template writes them: the JSON object, by `json.dumps`. */
    private fun arguments(v: JsonValue?, what: String): String {
        val parsed = when (v) {
            is JsonString -> try {
                parseJson(v.value)
            } catch (e: JsonException) {
                throw BadRequest("$what: arguments are not JSON: ${e.message}")
            }
            is JsonObject -> v
            null -> JsonObject(emptyMap())
            else -> throw BadRequest("$what: arguments are a JSON object or its text")
        }
        if (parsed !is JsonObject) throw BadRequest("$what: arguments must be a JSON object")
        return pythonJson(parsed)
    }

    private fun messages(body: JsonObject): List<RequestMessage> {
        val list = body.opt("messages") as? JsonArray ?: throw BadRequest("messages is a list of messages")
        if (list.elements.isEmpty()) throw BadRequest("messages is empty")
        return list.elements.mapIndexed { i, e ->
            val m = e as? JsonObject ?: throw BadRequest("messages[$i] is not an object")
            val role = m.stringOpt("role") ?: throw BadRequest("messages[$i] has no role")
            val calls = (m.opt("tool_calls") as? JsonArray)?.elements.orEmpty().mapIndexed { j, c ->
                val co = c as? JsonObject ?: throw BadRequest("messages[$i].tool_calls[$j] is not an object")
                val f = co.opt("function") as? JsonObject ?: throw BadRequest("messages[$i].tool_calls[$j] has no function")
                ChatToolCall(
                    f.stringOpt("name") ?: throw BadRequest("messages[$i].tool_calls[$j] has no name"),
                    arguments(f.opt("arguments"), "messages[$i].tool_calls[$j]"),
                )
            }
            RequestMessage(
                if (role == "developer") "system" else role,
                text(m.opt("content"), "messages[$i]"),
                m.stringOpt("reasoning_content") ?: m.stringOpt("reasoning"),
                calls,
                m.stringOpt("tool_call_id"),
            )
        }
    }

    private fun options(body: JsonObject, tools: List<String>): ChatOptions {
        val kw = body.opt("chat_template_kwargs")?.let { it as? JsonObject ?: throw BadRequest("chat_template_kwargs is an object") }
            ?: JsonObject(emptyMap())
        val known = setOf(
            "enable_thinking", "clear_thinking", "current_date", "reasoning_strength", "knowledge_cutoff",
            "reasoning_effort", "low_effort", "truncate_history_thinking", "preserve_thinking",
        )
        kw.fields.keys.firstOrNull { it !in known }?.let {
            throw BadRequest("chat_template_kwargs.$it is not a variable the Kotlin templates read (${known.joinToString()})")
        }
        return ChatOptions(
            addGenerationPrompt = true,
            enableThinking = kw.boolOpt("enable_thinking"),
            currentDate = kw.stringOpt("current_date"),
            reasoningStrength = kw.stringOpt("reasoning_strength") ?: body.stringOpt("reasoning_effort"),
            reasoningEffort = kw.stringOpt("reasoning_effort") ?: (if (kw.boolOpt("low_effort") == true) "low" else null)
                ?: body.stringOpt("reasoning_effort"),
            truncateHistoryThinking = kw.boolOpt("truncate_history_thinking"),
            preserveThinking = kw.boolOpt("preserve_thinking"),
            knowledgeCutoff = kw.stringOpt("knowledge_cutoff"),
            tools = tools,
            clearThinking = kw.boolOpt("clear_thinking") ?: false,
        )
    }

    private fun tools(body: JsonObject): List<String> {
        val tools = (body.opt("tools") as? JsonArray)?.elements.orEmpty()
        when (val choice = body.opt("tool_choice")) {
            null -> {}
            is JsonString -> when (choice.value) {
                "auto" -> {}
                "none" -> return emptyList()
                else -> throw BadRequest("tool_choice '${choice.value}' needs constrained decoding, which this endpoint does not do; send auto or none")
            }
            else -> throw BadRequest("tool_choice naming a function needs constrained decoding, which this endpoint does not do; send auto or none")
        }
        if (tools.isNotEmpty() && template?.rendersTools != true) {
            throw BadRequest("this model's chat template (${template ?: "none"}) does not render tools")
        }
        return tools.mapIndexed { i, t ->
            val o = t as? JsonObject ?: throw BadRequest("tools[$i] is not an object")
            if (o.stringOpt("type") != "function" || o.opt("function") !is JsonObject) throw BadRequest("tools[$i] is not a function tool")
            pythonJson(o)
        }
    }

    private fun render(messages: List<RequestMessage>, options: ChatOptions): String = try {
        tokenizer.applyChatTemplate(
            messages.map { it.forTemplate() }, options,
            template ?: throw BadRequest("this checkpoint's chat template is not one Tlaloc renders: serve /v1/completions"),
        )
    } catch (e: IllegalArgumentException) {
        throw BadRequest("chat template: ${e.message}")
    } catch (e: IllegalStateException) {
        throw BadRequest("chat template: ${e.message}")
    }

    private fun encode(text: String) = tokenizer.encode(text, addSpecialTokens = false)

    private fun chat(ex: HttpExchange, body: JsonObject, tenant: String) {
        val msgs = messages(body)
        val tools = tools(body)
        val options = options(body, tools)
        val ids = encode(render(msgs, options))
        // A chat whose messages extend a live conversation's (its reply included) sends the
        // template's text for the new messages after the reply as it was generated: a template
        // need not render an earlier turn as it rendered the last, so the tokens would not match.
        val extend = { s: Live ->
            val c = s.chat
            val n = c?.messages?.size ?: 0
            if (c == null || c.options != options || msgs.size <= n || s.pending == null ||
                !(0 until n - 1).all { msgs[it] == c.messages[it] } || !msgs[n - 1].sameTurn(c.messages[n - 1])
            ) {
                null
            } else {
                val reply = c.reply.trim()
                val text = render(msgs, options)
                val head = if (n > 1) render(msgs.subList(0, n - 1), options) else ""
                val k = if (reply.isEmpty()) -1 else text.indexOf(reply, if (text.startsWith(head)) head.length else 0)
                var after = if (k < 0) null else text.substring(k + reply.length)
                if (after != null && c.endText != null) after = if (after.startsWith(c.endText)) after.removePrefix(c.endText) else null
                after?.let { intArrayOf(s.pending!!) + encode(it) }
            }
        }
        // A new chat's leading system messages end at a checkpoint: with the backend's prefix
        // cache, other chats with the same system prompt start after it.
        val nSystem = msgs.indexOfFirst { it.role != "system" }.let { if (it < 0) msgs.size else it }
        val checkpoint = if (nSystem in 1 until msgs.size) {
            runCatching { encode(render(msgs.subList(0, nSystem), options.copy(addGenerationPrompt = false))) }.getOrNull()
                ?.takeIf { it.isNotEmpty() && it.size < ids.size && ids.copyOfRange(0, it.size).contentEquals(it) }?.size
        } else {
            null
        }
        generate(ex, body, tenant, ids, Chat(msgs, options), extend, checkpoint)
    }

    private fun completion(ex: HttpExchange, body: JsonObject, tenant: String) {
        val ids = when (val p = body.opt("prompt")) {
            is JsonString -> encode(p.value)
            is JsonArray -> if (p.elements.all { it is JsonNumber }) {
                p.asIntList("prompt").toIntArray()
            } else {
                throw BadRequest("prompt is one string or one list of token ids")
            }
            else -> throw BadRequest("prompt is one string or one list of token ids")
        }
        if (body.boolOpt("echo") == true) throw BadRequest("echo is not served")
        generate(ex, body, tenant, ids, null, null, null)
    }

    private class Chat(val messages: List<RequestMessage>, val options: ChatOptions)

    // ---- generation ----

    private fun generate(
        ex: HttpExchange,
        body: JsonObject,
        tenant: String,
        prompt: IntArray,
        chat: Chat?,
        extend: ((Live) -> IntArray?)?,
        checkpoint: Int?,
    ) {
        if (prompt.isEmpty()) throw BadRequest("the prompt has no tokens")
        if ((body.intOpt("n") ?: 1) != 1) throw BadRequest("n must be 1")
        if (body.opt("logprobs").let { it != null && it != JsonBool(false) } || body.opt("top_logprobs") != null) {
            throw BadRequest("logprobs are not served")
        }
        val temperature = body.doubleOpt("temperature") ?: 0.0
        if (temperature > 0 && !(config.allowSampling || config.sampling)) {
            throw BadRequest("this server decodes greedily; send temperature 0")
        }
        val asked = body.intOpt("max_completion_tokens") ?: body.intOpt("max_tokens")
        if (asked != null && asked < 1) throw BadRequest("max_tokens must be at least 1")
        val reach = config.speculativeReach
        val usable = config.maxModelLen - reach
        val because = if (reach > 0) " (less the $reach positions a speculative step writes beyond its tokens)" else ""
        if (prompt.size >= usable) {
            throw BadRequest("${prompt.size} prompt tokens reach the model's ${config.maxModelLen}$because")
        }
        val maxTokens = asked ?: minOf(config.defaultMaxTokens, usable - prompt.size)
        if (prompt.size + maxTokens > usable) {
            throw BadRequest("${prompt.size} prompt tokens and max_tokens $maxTokens pass the model's ${config.maxModelLen}$because")
        }
        val stopIds = if (body.boolOpt("ignore_eos") == true) emptyList() else config.endTokens
        val endIds = (stopIds + (body.opt("stop_token_ids") as? JsonArray)?.asIntList("stop_token_ids").orEmpty()).distinct()
        val stopStrings = when (val s = body.opt("stop")) {
            null -> emptyList()
            is JsonString -> listOf(s.value)
            is JsonArray -> s.elements.map { (it as? JsonString)?.value ?: throw BadRequest("stop is a string or a list of strings") }
            else -> throw BadRequest("stop is a string or a list of strings")
        }.filter { it.isNotEmpty() }
        if (stopStrings.size > 16) throw BadRequest("at most 16 stop strings")
        val stream = body.boolOpt("stream") == true
        val usageInStream = (body.opt("stream_options") as? JsonObject)?.boolOpt("include_usage") == true
        val params = LinkedHashMap<String, TritonParameter>()
        params["max_tokens"] = TritonParameter.Int64(maxTokens.toLong())
        if (endIds.isNotEmpty()) params["end_tokens"] = TritonParameter.Text(endIds.joinToString(","))
        if (config.sampling) {
            params["temperature"] = TritonParameter.Real(temperature)
            body.doubleOpt("top_p")?.let {
                if (it <= 0.0 || it > 1.0) throw BadRequest("top_p must be in (0, 1], got $it")
                params["top_p"] = TritonParameter.Real(it)
            }
            body.intOpt("top_k")?.let {
                if (it < 1) throw BadRequest("top_k must be at least 1, got $it")
                params["top_k"] = TritonParameter.Int64(it.toLong())
            }
            // A seed is a Long on the wire; the backend takes 24 bits of it. Reading it as an
            // Int refused a legitimate seed over 2^31 with a 500 (SV-12).
            val seed = body.longOpt("seed") ?: random.nextInt(1 shl 24).toLong()
            params["seed"] = TritonParameter.Int64(seed and 0xFFFFFF)
        }
        // What this endpoint does not implement is refused when it asks for something, rather
        // than silently ignored: a client that asked for JSON or a penalty must not be told it
        // succeeded (SV-12). A default value is a no-op and is accepted, so a client that sends
        // the whole OpenAI surface still works.
        (body.opt("response_format") as? JsonObject)?.stringOpt("type")?.let {
            if (it != "text") throw BadRequest("response_format type '$it' is not supported; this endpoint returns text")
        }
        for (k in listOf("frequency_penalty", "presence_penalty")) {
            body.doubleOpt(k)?.let { if (it != 0.0) throw BadRequest("$k is not supported; send 0 or omit it") }
        }

        val rid = (if (chat != null) "chatcmpl-" else "cmpl-") + UUID.randomUUID().toString().replace("-", "")
        val created = System.currentTimeMillis() / 1000
        val out = Output(ex, stream, chat != null, rid, created)
        val parser = chat?.let { template?.outputParser(it.options) }
        val stops = StopStrings(stopStrings)
        val t0 = System.nanoTime()

        var attempt = 0
        // Reuse is scoped to the authenticated tenant AND the caller's `user` field. The tenant
        // comes from the bearer key (EndpointConfig.apiKeys), so a caller cannot claim another
        // tenant's sequences without holding its key — the stronger SV-9 boundary. Within a
        // tenant the `user` field still sub-scopes cooperating callers. With one shared key every
        // caller is the default tenant, which is today's behaviour.
        val owner = tenant + "/" + (body.stringOpt("user") ?: "")
        // What the client has been sent survives a retry: a generation the backend stops for want of KV
        // pages goes on in a new sequence from the prompt and the tokens generated so far.
        val generated = ArrayList<Int>()
        // A chat whose parser reads special tokens (Inkling's part markers) is decoded with them;
        // the parser turns them into reasoning, answer and tool calls, and none reaches the client.
        val decoder = tokenizer.decodeStream(skipSpecialTokens = !(parser != null && template?.parsesSpecialTokens == true))
        var steps = 0
        var finish = "length"
        var stoppedByString = false
        var overran = false
        var promptIds: IntArray? = null
        var reused = 0
        while (true) {
            val acquired = try {
                sequences.acquire(promptIds?.let { it + generated.toIntArray() } ?: prompt, owner, if (promptIds == null) extend else null)
            } catch (e: Sequences.Busy) {
                return out.fail(429, e.message ?: "busy")
            }
            val s = acquired.live
            val full = if (acquired.start) acquired.send else s.kv + acquired.send
            if (promptIds == null) {
                promptIds = full
                reused = if (acquired.start) 0 else s.kv.size
            }
            val from = generated.size
            val p = LinkedHashMap(params)
            p["max_tokens"] = TritonParameter.Int64((maxTokens - from).toLong())
            if (acquired.start && checkpoint != null && from == 0) p["checkpoints"] = TritonParameter.Text(checkpoint.toString())
            var g: TokenStream? = null
            try {
                g = triton.generate(s.id, acquired.send, start = acquired.start, parameters = p)
                while (true) {
                    val step = g.next(config.stepTimeoutMillis) ?: break
                    steps++
                    if (steps == 1) out.begin()
                    for ((i, t) in step.withIndex()) {
                        if (generated.size >= maxTokens) break
                        generated += t
                        if (t in endIds) {
                            finish = "stop"
                            // A chained step's KV holds the tokens it accepted past this one.
                            overran = i < step.lastIndex
                            break
                        }
                        val piece = decoder.step(t) ?: continue
                        val visible = stops.feed(piece)
                        if (visible.isNotEmpty()) out.text(visible, parser)
                        if (stops.matched) {
                            finish = "stop"
                            stoppedByString = true
                            break
                        }
                    }
                    if (finish == "stop" || generated.size >= maxTokens) break
                }
            } catch (e: TritonException) {
                g?.close()
                sequences.drop(s)
                val pages = "KV page pool exhausted" in (e.message ?: "")
                if (pages && (acquired.start || generated.size > from) && generated.size < maxTokens && attempt < config.maxSequences) {
                    // A new sequence the pages could not hold, or a generation that ran out of them part way:
                    // idle sequences end for it (one for a new sequence, half of them for a generation, which
                    // starts again from its prompt and what it has generated).
                    val evicted = sequences.evictIdle(s, if (generated.size > from) maxOf(1, sequences.idle / 2) else 1)
                    if (evicted > 0) {
                        stats.evictions.addAndGet(evicted.toLong())
                        attempt++
                        continue
                    }
                }
                // The backend's messages name other sequences.
                System.err.println("${rid.take(16)} backend: ${e.message?.take(400)}")
                if ("START flag" in (e.message ?: "") && attempt < config.maxSequences) {
                    // Triton's idle timeout ended the sequence this request reused. It is
                    // already dropped, so the next acquire starts a new one from the prompt
                    // and what has been generated: the client keeps what it was sent and the
                    // new sequence prefills the rest. Without this, a conversation that
                    // outlives max_sequence_idle_microseconds gets a 500 (the audit's SV-7).
                    attempt++
                    continue
                }
                return out.fail(if (pages) 503 else 500, if (pages) "no KV pages are free" else "the backend failed")
            } catch (e: IOException) {
                // The client went away: the generation is cancelled with the stream.
                g?.close()
                stats.cancelled.incrementAndGet()
                sequences.drop(s)
                return
            } catch (e: RuntimeException) {
                // Whatever happened, the sequence must not stay busy.
                g?.close()
                sequences.drop(s)
                throw e
            }
            val complete = (finish == "stop" && !stoppedByString || generated.size >= maxTokens) && !overran
            g.close() // a generation stopped early (a stop string) is cancelled
            if (!stoppedByString) {
                val rest = stops.finish()
                if (rest.isNotEmpty()) out.text(rest, parser)
            }
            val calls = out.finishText(parser)
            if (calls > 0) finish = "tool_calls"
            val usage = jsonObject(
                "prompt_tokens" to promptIds.size, "completion_tokens" to generated.size, "total_tokens" to promptIds.size + generated.size,
                "prompt_tokens_details" to jsonObject("cached_tokens" to reused),
            )
            stats.requests.incrementAndGet()
            if (reused > 0) stats.reusedRequests.incrementAndGet()
            stats.promptTokens.addAndGet(promptIds.size.toLong())
            stats.reusedTokens.addAndGet(reused.toLong())
            stats.completionTokens.addAndGet(generated.size.toLong())
            stats.steps.addAndGet(steps.toLong())
            // The KV holds the prompt and every generated token but the last, unless the
            // generation was cancelled part way (then what it holds is not known: ended).
            if (complete && generated.isNotEmpty()) {
                val chatState = chat?.let {
                    ChatState(it.messages + out.message(), it.options, out.raw.toString(), if (finish != "length") tokenizer.decode(intArrayOf(generated.last())) else null)
                }
                sequences.release(s, full + generated.subList(from, generated.size - 1).toIntArray(), generated.last(), chatState)
            } else {
                sequences.drop(s)
            }
            if (config.verbose) {
                System.err.println(
                    "${rid.take(16)} seq ${s.id} prompt ${promptIds.size} reused $reused sent ${acquired.send.size} out ${generated.size} " +
                        "steps $steps ${(System.nanoTime() - t0) / 1_000_000} ms finish $finish",
                )
            }
            try {
                out.end(finish, usage, usageInStream)
            } catch (_: IOException) {
            }
            return
        }
    }

    /** What a request writes: the streamed chunks, or the whole response at the end. */
    private inner class Output(
        private val ex: HttpExchange,
        private val stream: Boolean,
        private val chat: Boolean,
        private val rid: String,
        private val created: Long,
    ) {
        private var body: OutputStream? = null
        private var stalled = false
        val raw = StringBuilder() // the generated text
        private val reasoning = StringBuilder()
        private val content = StringBuilder()
        private val calls = ArrayList<Pair<String, ChatToolCall>>()

        fun begin() {
            if (!stream || body != null) return
            ex.responseHeaders.add("Content-Type", "text/event-stream")
            ex.responseHeaders.add("Cache-Control", "no-cache")
            ex.sendResponseHeaders(200, 0)
            body = ex.responseBody
            if (chat) chunk(jsonObject("role" to "assistant", "content" to ""), null)
        }

        /** Generated text; true when something was written to the client. */
        fun text(t: String, parser: ChatOutputParser?): Boolean {
            raw.append(t)
            if (parser == null) {
                content.append(t)
                if (stream) {
                    if (chat) chunk(jsonObject("content" to t), null) else chunk(null, null, t)
                }
                return stream
            }
            return events(parser.feed(t))
        }

        private fun events(events: List<ChatOutputEvent>): Boolean {
            for (e in events) {
                when (e) {
                    is ChatOutputEvent.Reasoning -> {
                        reasoning.append(e.text)
                        if (stream) chunk(jsonObject("reasoning_content" to e.text), null)
                    }
                    is ChatOutputEvent.Content -> {
                        content.append(e.text)
                        if (stream) chunk(jsonObject("content" to e.text), null)
                    }
                    is ChatOutputEvent.Call -> {
                        val id = "call_" + UUID.randomUUID().toString().replace("-", "").take(24)
                        calls += id to e.call
                        if (stream) {
                            chunk(jsonObject("tool_calls" to listOf(toolCall(calls.size - 1, id, e.call))), null)
                        }
                    }
                }
            }
            return stream && events.isNotEmpty()
        }

        private fun toolCall(index: Int?, id: String, call: ChatToolCall) = jsonObject(
            "index" to index, "id" to id, "type" to "function",
            "function" to jsonObject("name" to call.name, "arguments" to call.argumentsJson),
        ).let { if (index == null) it.filterKeys { k -> k != "index" } else it }

        /** Ends the parser's text; the number of tool calls. */
        fun finishText(parser: ChatOutputParser?): Int {
            if (parser != null) events(parser.finish())
            return calls.size
        }

        /** The assistant message as the client receives it, for a later turn to match. */
        fun message() = RequestMessage("assistant", content.toString(), reasoning.toString().ifEmpty { null }, calls.map { it.second }, null)

        private fun chunk(delta: Map<String, Any?>?, finish: String?, text: String? = null, usage: Map<String, Any?>? = null) {
            val choices = if (usage != null) {
                emptyList()
            } else if (chat) {
                listOf(jsonObject("index" to 0, "delta" to (delta ?: emptyMap<String, Any?>()), "finish_reason" to finish))
            } else {
                listOf(jsonObject("index" to 0, "text" to (text ?: ""), "finish_reason" to finish))
            }
            val obj = jsonObject(
                "id" to rid, "object" to if (chat) "chat.completion.chunk" else "text_completion",
                "created" to created, "model" to config.servedName, "choices" to choices,
            )
            if (usage != null) obj["usage"] = usage
            send("data: ${json(obj)}\n\n")
        }

        /** Writes off the generation's thread, so that a client that stops reading frees its sequence. */
        private fun send(s: String) {
            val b = body ?: return
            if (stalled) throw IOException("the client stopped reading")
            val write = writers.submit {
                b.write(s.toByteArray(Charsets.UTF_8))
                b.flush()
            }
            try {
                write.get(config.writeTimeoutMillis, java.util.concurrent.TimeUnit.MILLISECONDS)
            } catch (e: java.util.concurrent.TimeoutException) {
                stalled = true
                throw IOException("the client stopped reading")
            } catch (e: java.util.concurrent.ExecutionException) {
                throw e.cause as? IOException ?: IOException(e.cause)
            }
        }

        fun end(finish: String, usage: Map<String, Any?>, usageInStream: Boolean) {
            if (stream) {
                begin()
                if (chat) chunk(emptyMap(), finish) else chunk(null, finish)
                if (usageInStream) chunk(null, null, usage = usage)
                send("data: [DONE]\n\n")
                return
            }
            val obj = if (chat) {
                val message = jsonObject("role" to "assistant", "content" to content.toString().takeIf { it.isNotEmpty() || calls.isEmpty() })
                if (reasoning.isNotEmpty()) message["reasoning_content"] = reasoning.toString()
                if (calls.isNotEmpty()) message["tool_calls"] = calls.map { (id, c) -> toolCall(null, id, c) }
                jsonObject(
                    "id" to rid, "object" to "chat.completion", "created" to created, "model" to config.servedName,
                    "choices" to listOf(jsonObject("index" to 0, "message" to message, "finish_reason" to finish)), "usage" to usage,
                )
            } else {
                jsonObject(
                    "id" to rid, "object" to "text_completion", "created" to created, "model" to config.servedName,
                    "choices" to listOf(jsonObject("index" to 0, "text" to content.toString(), "finish_reason" to finish)), "usage" to usage,
                )
            }
            reply(ex, 200, obj)
        }

        fun fail(code: Int, message: String) {
            try {
                if (body != null) {
                    send("data: ${json(jsonObject("error" to jsonObject("message" to message, "code" to code)))}\n\n")
                    send("data: [DONE]\n\n")
                } else {
                    error(ex, code, message)
                }
            } catch (_: IOException) {
            }
        }
    }
}

/**
 * Holds back text that may begin a stop string; [matched] once one appears.
 *
 * Top-level and internal so the cut can be tested directly: the defect it guards (the audit's
 * SV-11) is a UTF-16 boundary, and driving it through a tokenizer and a chat template would
 * test the pipeline instead of the cut.
 */
internal class StopStrings(private val stops: List<String>) {
    private val held = StringBuilder()
    var matched = false
        private set
    private val longest = stops.maxOfOrNull { it.length } ?: 0

    fun feed(text: String): String {
        if (stops.isEmpty()) return text
        held.append(text)
        val s = held.toString()
        val at = stops.mapNotNull { stop -> s.indexOf(stop).takeIf { it >= 0 } }.minOrNull()
        if (at != null) {
            matched = true
            held.clear()
            return s.substring(0, safeCut(s, at))
        }
        val keep = minOf(s.length, longest - 1)
        val cut = safeCut(s, s.length - keep)
        held.delete(0, cut)
        return s.substring(0, cut)
    }

    fun finish(): String = held.toString().also { held.clear() }

    /**
     * A cut that does not split a surrogate pair. Holding back `longest - 1` UTF-16 units can
     * land between an emoji's high and low surrogate, and emitting the high one alone gives a
     * client a lone surrogate — JSON `\ud83d`, rendered as `?`. Cutting one unit earlier keeps
     * the pair in [held], where the next feed or [finish] emits it whole.
     */
    private fun safeCut(s: String, k: Int): Int =
        if (k > 0 && k < s.length && Character.isHighSurrogate(s[k - 1]) && Character.isLowSurrogate(s[k])) k - 1 else k
}
