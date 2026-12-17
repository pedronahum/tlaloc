package io.tlaloc.tokenizer

import io.tlaloc.core.io.JsonObject
import io.tlaloc.core.io.JsonString
import io.tlaloc.core.io.parseJson

// The Qwen3.5 / Qwen3.8 chat template, written out from the Jinja source Sabi-Noema-1.5
// ships (byte-identical to Qwen3.8-27B's chat_template.jinja) and checked against
// transformers' apply_chat_template by GoldenTest's sabi_noema goldens.

private val QWEN35_EFFORTS = setOf("xhigh", "medium", "low")

private const val QWEN35_XHIGH_NOTE =
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, " +
        "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."

private const val QWEN35_LOW_NOTE =
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion " +
        "without unnecessary elaboration."

internal fun renderQwen35(messages: List<ChatMessage>, options: ChatOptions): String {
    val instructions = if (options.enableThinking != false) {
        val effort = options.reasoningEffort ?: "xhigh"
        require(effort in QWEN35_EFFORTS) {
            "Unexpected reasoning effort $effort. Supported types are xhigh (default), medium, and low."
        }
        when (effort) {
            "xhigh" -> QWEN35_XHIGH_NOTE
            "low" -> QWEN35_LOW_NOTE
            else -> ""
        }
    } else {
        ""
    }
    val sb = StringBuilder()
    val leadingSystem = messages[0].role == "system"
    val systemContent = if (leadingSystem) messages[0].content.pyTrim() else ""
    if (options.tools.isNotEmpty()) {
        sb.append("<|im_start|>system\n")
        if (instructions.isNotEmpty()) sb.append(instructions).append("\n\n")
        sb.append("# Tools\n\nYou have access to the following functions:\n\n<tools>")
        for (text in options.tools) {
            val tool = parseJson(text) as? JsonObject ?: throw IllegalArgumentException("a tool definition is a JSON object: $text")
            sb.append('\n').append(pyJson(tool))
        }
        sb.append("\n</tools>")
        sb.append(TWIL_TOOL_INSTRUCTIONS)
        if (systemContent.isNotEmpty()) sb.append("\n\n").append(systemContent)
        sb.append("<|im_end|>\n")
    } else if (systemContent.isNotEmpty()) {
        sb.append("<|im_start|>system\n")
        if (instructions.isNotEmpty()) sb.append(instructions).append("\n\n")
        sb.append(systemContent).append("<|im_end|>\n")
    } else if (instructions.isNotEmpty()) {
        sb.append("<|im_start|>system\n").append(instructions).append("<|im_end|>\n")
    }
    // The last user turn that is not a wrapped tool response; the template refuses a chat without one.
    var lastQuery = -1
    for (i in messages.indices.reversed()) {
        val m = messages[i]
        if (m.role != "user") continue
        val c = m.content.pyTrim()
        if (!(c.startsWith("<tool_response>") && c.endsWith("</tool_response>"))) {
            lastQuery = i
            break
        }
    }
    require(lastQuery >= 0) { "No user query found in messages." }
    val preserve = options.preserveThinking ?: true
    for ((i, m) in messages.withIndex()) {
        val content = m.content.pyTrim()
        when (m.role) {
            "system" -> require(i == 0) { "System message must be at the beginning." }
            "user" -> sb.append("<|im_start|>user\n").append(content).append("<|im_end|>\n")
            "assistant" -> {
                val reasoning = m.reasoningContent?.pyTrim() ?: ""
                sb.append("<|im_start|>assistant\n")
                if (preserve || i > lastQuery) sb.append("<think>\n").append(reasoning).append("\n</think>\n\n")
                sb.append(content)
                for ((j, call) in m.toolCalls.withIndex()) {
                    sb.append(if (j == 0) (if (content.isNotEmpty()) "\n\n" else "") else "\n")
                    sb.append("<tool_call>\n<function=").append(call.name).append(">\n")
                    if (call.argumentsJson.isNotEmpty()) {
                        val args = parseJson(call.argumentsJson) as? JsonObject
                            ?: throw IllegalArgumentException("a tool call's arguments are a JSON object: ${call.argumentsJson}")
                        for ((k, v) in args.fields) {
                            sb.append("<parameter=").append(k).append(">\n")
                                .append(if (v is JsonString) v.value else pyJson(v))
                                .append("\n</parameter>\n")
                        }
                    }
                    sb.append("</function>\n</tool_call>")
                }
                sb.append("<|im_end|>\n")
            }
            "tool" -> {
                if (i > 0 && messages[i - 1].role != "tool") sb.append("<|im_start|>user")
                sb.append("\n<tool_response>\n").append(content).append("\n</tool_response>")
                if (i == messages.size - 1 || messages[i + 1].role != "tool") sb.append("<|im_end|>\n")
            }
            else -> throw IllegalArgumentException("the Qwen3.5 chat template does not render role '${m.role}'")
        }
    }
    if (options.addGenerationPrompt) {
        sb.append("<|im_start|>assistant\n")
        sb.append(if (options.enableThinking == false) "<think>\n\n</think>\n\n" else "<think>\n")
    }
    return sb.toString()
}
