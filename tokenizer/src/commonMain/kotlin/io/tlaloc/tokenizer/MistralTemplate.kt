package io.tlaloc.tokenizer

/**
 * Mistral's tekken v15 chat format (NemoChonk / Mistral Large), written out from
 * `mistral_common`'s `InstructTokenizerV15` and checked byte-for-byte against its
 * `encode_chat_completion` output (see `TekkenChatGoldenTest`).
 *
 * The prompt (bos is added by the tokenizer) is:
 * ```
 * [SYSTEM_PROMPT] system [/SYSTEM_PROMPT]        (when a system message exists)
 * [AVAILABLE_TOOLS] toolsJson [/AVAILABLE_TOOLS] (when tools are given)
 * [MODEL_SETTINGS] {"reasoning_effort": effort} [/MODEL_SETTINGS]  (always; default high)
 * [INST] user [/INST]                            (per user turn)
 * [THINK] reasoning [/THINK] content [TOOL_CALLS] name [ARGS] argsJson … </s>  (assistant)
 * [TOOL_RESULTS] content [/TOOL_RESULTS]         (tool turn)
 * ```
 * The system/tools/settings prefix is emitted once, before the first user turn. The
 * special tokens are literal control tokens the tekken tokenizer emits as their ids.
 */
internal fun renderMistral(messages: List<ChatMessage>, options: ChatOptions): String {
    val sb = StringBuilder()
    val system = messages.firstOrNull { it.role == "system" }
    val effort = options.reasoningEffort ?: "high"
    var prefixEmitted = false

    fun emitPrefix() {
        if (prefixEmitted) return
        prefixEmitted = true
        if (system != null) {
            sb.append("[SYSTEM_PROMPT]").append(system.content).append("[/SYSTEM_PROMPT]")
        }
        if (options.tools.isNotEmpty()) {
            sb.append("[AVAILABLE_TOOLS]").append(options.tools.joinToString(", ", "[", "]")).append("[/AVAILABLE_TOOLS]")
        }
        sb.append("[MODEL_SETTINGS]{\"reasoning_effort\": \"").append(effort).append("\"}[/MODEL_SETTINGS]")
    }

    for (m in messages) {
        when (m.role) {
            "system" -> {} // rendered in the prefix
            "user" -> {
                emitPrefix()
                sb.append("[INST]").append(m.content).append("[/INST]")
            }
            "assistant" -> {
                if (m.reasoningContent != null) {
                    sb.append("[THINK]").append(m.reasoningContent).append("[/THINK]")
                }
                sb.append(m.content)
                for (call in m.toolCalls) {
                    sb.append("[TOOL_CALLS]").append(call.name).append("[ARGS]").append(call.argumentsJson)
                }
                sb.append("</s>")
            }
            "tool" -> sb.append("[TOOL_RESULTS]").append(m.content).append("[/TOOL_RESULTS]")
            else -> refuseRole("Mistral", m.role)
        }
    }
    // A conversation with no user turn still carries the prefix.
    emitPrefix()
    return sb.toString()
}