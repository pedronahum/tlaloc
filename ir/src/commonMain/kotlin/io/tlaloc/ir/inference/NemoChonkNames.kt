package io.tlaloc.ir.inference

/**
 * The Megatron tensor-name map for NemoChonk / Mistral-5 (`mistralai/NemoChonk-Nano`).
 * The checkpoint names weights Megatron-style (`layers.N.attention.wq`, `experts.E.w1`,
 * `tok_embeddings`), not HF-style, so the family needs its own name -> role mapping.
 * This is the ingestion foundation (Phase 1); binding these to [DecoderWeightRole]s and
 * the graph is Phase 2 (the GDP / DSA-indexer / latent-MoE roles are new).
 *
 * Vision tensors (`vision_encoder.*`, `patch_merger.*`, `pre_mm_projector_norm`) are not
 * mapped: tlaloc serves the text trunk only, as with Sabi's `model.visual`.
 */
object NemoChonkNames {
    // Global (text trunk) tensors.
    const val EMBED_TOKENS: String = "tok_embeddings.weight"
    const val LM_HEAD: String = "output.weight"
    const val FINAL_NORM: String = "norm.weight"
    const val READOUT: String = "wide_residual_readout.read_logit"
    const val MTP_LINEAR: String = "mtp_linear.weight"
    const val MTP_NORM: String = "mtp_norm.weight"
    const val MTP_NORM_E: String = "mtp_norm_e.weight"
    const val MTP_NORM_H: String = "mtp_norm_h.weight"

    /** The logical component a trunk tensor names (the graph role it will bind to). */
    enum class Kind {
        // Attention projections (GDP and DSA layers both have these).
        WQ, WK, WV, WO,
        // GDP (Gated DeltaProduct) extras.
        Q_CONV1D, K_CONV1D, V_CONV1D, W_BETA, W_DECAY, WO_GATE, O_NORM, DECAY_A_LOG, DECAY_DT_BIAS,
        // DSA indexer.
        INDEXER_WQ_B, INDEXER_WK, INDEXER_WEIGHTS_PROJ, INDEXER_Q_INPUT_NORM, INDEXER_K_NORM,
        // Per-sublayer norms.
        ATTENTION_NORM, FFN_NORM,
        // Wide-residual hyper-connections (read / write / retention).
        ATTN_CONN_READ, ATTN_CONN_WRITE, ATTN_CONN_RETENTION,
        FFN_CONN_READ, FFN_CONN_WRITE, FFN_CONN_RETENTION,
        // Latent MoE.
        EXPERT_W1, EXPERT_W2, GATE, ROUTER_BIASES,
        ROUTED_EXPERT_DOWN, ROUTED_EXPERT_UP, ROUTED_EXPERT_NORM,
        SHARED_W1, SHARED_W2, SHORTCUT_MOE_PRE_NORM, SHORTCUT_MOE_READ,
        // Dense FFN (squared-ReLU).
        FFN_W1, FFN_W2,
    }

    /** A parsed trunk tensor: its sublayer index, component [kind], and expert index for [Kind.EXPERT_W1]/[Kind.EXPERT_W2]. */
    data class Tensor(val layer: Int, val kind: Kind, val expert: Int = -1, val mtp: Boolean = false)

    /**
     * Parse a trunk tensor name (`layers.N.…` or `mtp_layers.N.…`), or null for a global
     * or vision tensor. The `qscale_weight` / `weight_scale` quant-scale companions map to
     * the same [Kind] as their weight (the scale is read alongside it).
     */
    fun parse(name: String): Tensor? {
        val (prefix, rest, mtp) = when {
            name.startsWith("layers.") -> Triple("layers.", name.removePrefix("layers."), false)
            name.startsWith("mtp_layers.") -> Triple("mtp_layers.", name.removePrefix("mtp_layers."), true)
            else -> return null
        }
        val dot = rest.indexOf('.')
        if (dot < 0) return null
        val layer = rest.substring(0, dot).toIntOrNull() ?: return null
        var suffix = rest.substring(dot + 1)
        // Strip the weight / bias / quant-scale companion suffixes to the base component.
        suffix = suffix.removeSuffix(".qscale_weight").removeSuffix(".weight_scale")
            .removeSuffix(".weight").removeSuffix(".bias")
        val expert = if (suffix.startsWith("experts.")) {
            val e = suffix.removePrefix("experts.").substringBefore('.').toIntOrNull() ?: return null
            suffix = "experts." + suffix.removePrefix("experts.").substringAfter('.')
            e
        } else -1
        val kind = when (suffix) {
            "attention.wq" -> Kind.WQ
            "attention.wk" -> Kind.WK
            "attention.wv" -> Kind.WV
            "attention.wo" -> Kind.WO
            "attention.q_conv1d" -> Kind.Q_CONV1D
            "attention.k_conv1d" -> Kind.K_CONV1D
            "attention.v_conv1d" -> Kind.V_CONV1D
            "attention.w_beta" -> Kind.W_BETA
            "attention.w_decay" -> Kind.W_DECAY
            "attention.wo_gate" -> Kind.WO_GATE
            "attention.o_norm" -> Kind.O_NORM
            "attention.decay.A_log" -> Kind.DECAY_A_LOG
            "attention.decay.dt_bias" -> Kind.DECAY_DT_BIAS
            "attention.indexer.wq_b" -> Kind.INDEXER_WQ_B
            "attention.indexer.wk" -> Kind.INDEXER_WK
            "attention.indexer.weights_proj" -> Kind.INDEXER_WEIGHTS_PROJ
            "attention.indexer.q_input_norm" -> Kind.INDEXER_Q_INPUT_NORM
            "attention.indexer.k_norm" -> Kind.INDEXER_K_NORM
            "attention_norm" -> Kind.ATTENTION_NORM
            "ffn_norm" -> Kind.FFN_NORM
            "attention_connection.reader.read_logit" -> Kind.ATTN_CONN_READ
            "attention_connection.writer.write_logit" -> Kind.ATTN_CONN_WRITE
            "attention_connection.writer.discount.retention_logit" -> Kind.ATTN_CONN_RETENTION
            "ffn_connection.reader.read_logit" -> Kind.FFN_CONN_READ
            "ffn_connection.writer.write_logit" -> Kind.FFN_CONN_WRITE
            "ffn_connection.writer.discount.retention_logit" -> Kind.FFN_CONN_RETENTION
            "experts.w1" -> Kind.EXPERT_W1
            "experts.w2" -> Kind.EXPERT_W2
            "gate" -> Kind.GATE
            "router_biases" -> Kind.ROUTER_BIASES
            "routed_expert_down_proj" -> Kind.ROUTED_EXPERT_DOWN
            "routed_expert_up_proj" -> Kind.ROUTED_EXPERT_UP
            "routed_expert_norm" -> Kind.ROUTED_EXPERT_NORM
            "shared_experts.w1" -> Kind.SHARED_W1
            "shared_experts.w2" -> Kind.SHARED_W2
            "shortcut_moe_pre_norm" -> Kind.SHORTCUT_MOE_PRE_NORM
            "shortcut_moe_reader.read_logit" -> Kind.SHORTCUT_MOE_READ
            "ffn.ffn.w1" -> Kind.FFN_W1
            "ffn.ffn.w2" -> Kind.FFN_W2
            else -> return null
        }
        return Tensor(layer, kind, expert, mtp)
    }
}