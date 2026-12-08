package io.tlaloc.maestro.viz

/**
 * Classifies CUDA kernel names, StableHLO `@tlaloc_*` custom calls, and Tlaloc weight tensor names
 * into [Subsystem], [KernelOrigin], layer index, sublayer label, and source file hint.
 *
 * Works across all Tlaloc decoder architectures (Qwen4, Qwen3/3.5, Llama, Ripple, TwIL, Muse Glimmer).
 */
object KernelClassifier {

    data class KernelClassification(
        val subsystem: Subsystem,
        val origin: KernelOrigin,
        val sublayer: String,
        val sourceHint: String?,
    )

    data class WeightClassification(
        val subsystem: Subsystem,
        val layerIndex: Int?, // -1 = Embed, 0..N-1 = Layer, null = Global/Head/Draft
        val isDraft: Boolean,
        val isHead: Boolean,
        val isEmbed: Boolean,
        val sublayer: String,
    )

    private val TRAILING_LAYER_REGEX = Regex(".*?(\\d+)(?:Scale|Fp4Scale|Scale2)?$")
    private val DRAFT_LAYER_REGEX = Regex(".*Draft(\\d+).*")
    private val LAYER_PREFIX_REGEX = Regex("(?:layer|layers)[._]?(\\d+)", RegexOption.IGNORE_CASE)

    /** Classify a weight tensor name from `tlaloc-serving.json` into subsystem + layer. */
    fun classifyWeight(name: String): WeightClassification {
        val lower = name.lowercase()
        if ("embed" in lower && "draft" !in lower) {
            return WeightClassification(Subsystem.HEAD_EMBED, -1, isDraft = false, isHead = false, isEmbed = true, sublayer = "Token Embedding")
        }
        if ("draft" in lower || "mtp" in lower) {
            val dm = DRAFT_LAYER_REGEX.find(name)?.groupValues?.get(1)?.toIntOrNull()
            val sub = when {
                "head" in lower -> "Draft LM Head"
                dm != null -> "Draft Layer $dm"
                else -> "Speculative Draft"
            }
            return WeightClassification(Subsystem.DRAFT, null, isDraft = true, isHead = "head" in lower, isEmbed = false, sublayer = sub)
        }
        if ("lmhead" in lower || "finalnorm" in lower || name == "norm") {
            return WeightClassification(Subsystem.HEAD_EMBED, null, isDraft = false, isHead = true, isEmbed = false, sublayer = "LM Head & Final Norm")
        }

        val layerIdx = extractLayerIndex(name)

        return when {
            "ple" in lower || "ngram" in lower -> WeightClassification(
                Subsystem.PLE, layerIdx, isDraft = false, isHead = false, isEmbed = false,
                sublayer = if ("table" in lower) "PLE N-Gram Table" else "PLE Projections",
            )
            "attnhc" in lower -> WeightClassification(
                Subsystem.GATED_RESIDUAL, layerIdx, isDraft = false, isHead = false, isEmbed = false,
                sublayer = "Pre-Mixer HC",
            )
            "mlphc" in lower -> WeightClassification(
                Subsystem.GATED_RESIDUAL, layerIdx, isDraft = false, isHead = false, isEmbed = false,
                sublayer = "Pre-MoE HC",
            )
            "indexer" in lower -> WeightClassification(
                Subsystem.INDEXER, layerIdx, isDraft = false, isHead = false, isEmbed = false,
                sublayer = "Sparse Indexer",
            )
            "expert" in lower || "router" in lower || "sharedgate" in lower || "shareddown" in lower -> WeightClassification(
                Subsystem.MOE, layerIdx, isDraft = false, isHead = false, isEmbed = false,
                sublayer = when {
                    "router" in lower -> "MoE Router"
                    "shared" in lower -> "MoE Shared Expert"
                    else -> "MoE Routed Experts"
                },
            )
            "inproj" in lower || "conv1d" in lower || "dtbias" in lower || "alog" in lower ||
                "linearnorm" in lower || "outproj" in lower -> WeightClassification(
                Subsystem.GDN, layerIdx, isDraft = false, isHead = false, isEmbed = false,
                sublayer = "Gated DeltaNet",
            )
            "qproj" in lower || "kproj" in lower || "vproj" in lower || "oproj" in lower ||
                "qnorm" in lower || "knorm" in lower || "attn" in lower -> WeightClassification(
                Subsystem.ATTENTION, layerIdx, isDraft = false, isHead = false, isEmbed = false,
                sublayer = "Attention Projections",
            )
            "gateproj" in lower || "upproj" in lower || "downproj" in lower || "gateup" in lower ||
                "ffn" in lower || "mlp" in lower -> WeightClassification(
                Subsystem.DENSE_GEMM, layerIdx, isDraft = false, isHead = false, isEmbed = false,
                sublayer = "Dense MLP",
            )
            else -> WeightClassification(
                Subsystem.OTHER, layerIdx, isDraft = false, isHead = false, isEmbed = false,
                sublayer = "Other Weights",
            )
        }
    }

    fun extractLayerIndex(name: String): Int? {
        LAYER_PREFIX_REGEX.find(name)?.groupValues?.get(1)?.toIntOrNull()?.let { return it }
        TRAILING_LAYER_REGEX.find(name)?.groupValues?.get(1)?.toIntOrNull()?.let { return it }
        return null
    }

    /** Classify a StableHLO `@tlaloc_*` custom call target name. */
    fun classifyCustomCall(target: String): KernelClassification {
        val t = target.removePrefix("@")
        return when {
            t.contains("moe_fp4") || t.contains("moe_experts") -> KernelClassification(
                Subsystem.MOE, KernelOrigin.TLALOC_CUDA, "MoE NVFP4 Experts", "triton/kernels/moe_fp4.cu",
            )
            t.contains("moe_route") -> KernelClassification(
                Subsystem.MOE, KernelOrigin.TLALOC_CUDA, "MoE Router Top-K", "triton/kernels/moe_fp4.cu",
            )
            t.contains("paged_attention") || t.contains("sparse_attention") -> KernelClassification(
                Subsystem.ATTENTION, KernelOrigin.TLALOC_CUDA, "Paged Attention", "triton/kernels/paged_attention.cu",
            )
            t.contains("indexer") -> KernelClassification(
                Subsystem.INDEXER, KernelOrigin.TLALOC_CUDA, "Indexer Top-K", "triton/kernels/indexer.cu",
            )
            t.contains("gdn_prep") -> KernelClassification(
                Subsystem.GDN, KernelOrigin.TLALOC_CUDA, "GDN Prep (Conv+SiLU+L2)", "triton/kernels/gdn_fused.cu",
            )
            t.contains("gdn_out_norm") -> KernelClassification(
                Subsystem.GDN, KernelOrigin.TLALOC_CUDA, "Gated RMSNorm + FP8 Quant", "triton/kernels/gdn_fused.cu",
            )
            t.contains("gated_delta") -> KernelClassification(
                Subsystem.GDN, KernelOrigin.TLALOC_CUDA, "Gated DeltaNet Recurrence", "triton/kernels/gated_delta.cu",
            )
            t.contains("causal_conv") -> KernelClassification(
                Subsystem.GDN, KernelOrigin.TLALOC_CUDA, "Depthwise Causal Conv1D", "triton/kernels/causal_conv.cu",
            )
            t.contains("hc_prep") -> KernelClassification(
                Subsystem.GATED_RESIDUAL, KernelOrigin.TLALOC_CUDA, "HC Prep (Inject+Norm+FP8)", "triton/kernels/gated_residual.cu",
            )
            t.contains("hc_mix") -> KernelClassification(
                Subsystem.GATED_RESIDUAL, KernelOrigin.TLALOC_CUDA, "HC Mix (Scale+Sigmoid+FP8)", "triton/kernels/gated_residual.cu",
            )
            t.contains("fp4_gemm") -> KernelClassification(
                Subsystem.HEAD_EMBED, KernelOrigin.TLALOC_CUDA, "NVFP4 GEMM", "triton/kernels/fp4_gemm.cu",
            )
            t.contains("sample") -> KernelClassification(
                Subsystem.HEAD_EMBED, KernelOrigin.TLALOC_CUDA, "Token Sampling", "triton/kernels/sampling.cu",
            )
            t.contains("ple") || t.contains("ngram") -> KernelClassification(
                Subsystem.PLE, KernelOrigin.TLALOC_CUDA, "PLE N-Gram Lookup", "triton/kernels/ple_ngram.cu",
            )
            t.startsWith("tlaloc_") -> KernelClassification(
                Subsystem.OTHER, KernelOrigin.TLALOC_CUDA, t, "triton/kernels/tlaloc_kernels.cu",
            )
            else -> KernelClassification(
                Subsystem.OTHER, KernelOrigin.RUNTIME_OTHER, t, null,
            )
        }
    }

    /** Classify a raw CUDA GPU kernel `shortName` / `demangledName` from Nsight Systems. */
    fun classifyCudaKernel(shortName: String, demangledName: String = shortName): KernelClassification {
        val s = shortName
        val d = demangledName
        return when {
            // Tlaloc MoE kernels
            "ExpertGemm" in s || "QuantizeRows" in s || "WideLists" in s || "ListsKernel" in s ||
                "RouteKernel" in s || "MoeRoute" in s || "ScatterTokens" in s || "MoeCombine" in s ||
                "moe::" in d -> KernelClassification(
                Subsystem.MOE, KernelOrigin.TLALOC_CUDA,
                when {
                    "ExpertGemmFp4" in s -> "MoE Expert W4A4 FP4 GEMM"
                    "ExpertGemm" in s -> "MoE Expert NVFP4 GEMM"
                    "QuantizeRows" in s -> "MoE Activation FP4 Quant"
                    "WideLists" in s || "ListsKernel" in s -> "MoE Dispatch Lists/Sort"
                    "RouteKernel" in s || "MoeRoute" in s -> "MoE Router Top-K"
                    else -> "MoE Support"
                },
                "triton/kernels/moe_fp4.cu",
            )

            // Tlaloc Paged / Sparse Attention kernels
            "PrefillKernel" in s || "DecodeKernel" in s || "SplitKv" in s || "WriteKv" in s ||
                "PagedAttn" in s || "CombineSplit" in s || "SliceKernel" in s -> KernelClassification(
                Subsystem.ATTENTION, KernelOrigin.TLALOC_CUDA,
                when {
                    "PrefillKernelSparseF16_TQ8" in s -> "Sparse Attention Prefill (TQ=8)"
                    "PrefillKernelSparse" in s -> "Sparse Attention Prefill"
                    "PrefillKernelTc" in s -> "Paged Attention Verify (TC)"
                    "SliceKernel" in s -> "Paged Attention Slice / Draft"
                    "PrefillKernel" in s -> "Paged Attention Prefill"
                    "DecodeKernel" in s -> "Paged Attention Decode"
                    else -> "Paged Attention"
                },
                "triton/kernels/paged_attention.cu",
            )

            // Tlaloc Indexer Top-K kernels
            "ScoreKernel" in s || "SelectKernel" in s || "Indexer" in s || "idx::" in d -> KernelClassification(
                Subsystem.INDEXER, KernelOrigin.TLALOC_CUDA,
                when {
                    "ScoreKernel" in s -> "Indexer BF16 Score MMA"
                    "SelectKernel" in s -> "Indexer Top-K Radix Select"
                    else -> "Indexer Top-K"
                },
                "triton/kernels/indexer.cu",
            )

            // Tlaloc Fused GDN Prep & Output Gate/Norm/FP8
            "GdnPrep" in s || "gdn_prep::" in d -> KernelClassification(
                Subsystem.GDN, KernelOrigin.TLALOC_CUDA,
                when {
                    "Qk" in s -> "GDN Prep Q/K (Conv+SiLU+L2)"
                    "VKernel" in s -> "GDN Prep V (Conv+SiLU)"
                    "ZKernel" in s || "Z4Kernel" in s -> "GDN Prep Z Scale"
                    "UpdatePool" in s -> "GDN Conv Pool Commit"
                    else -> "GDN Prep"
                },
                "triton/kernels/gdn_fused.cu",
            )
            "GdnOutNorm" in s || "GdnOutGate" in s || "gdn_out::" in d -> KernelClassification(
                if ("Gate" in s && "Norm" !in s) Subsystem.ATTENTION else Subsystem.GDN,
                KernelOrigin.TLALOC_CUDA,
                if ("Gate" in s && "Norm" !in s) "Attn Out Gate + FP8 Quant" else "GDN Out RMSNorm + FP8 Quant",
                "triton/kernels/gdn_fused.cu",
            )

            // Tlaloc Gated DeltaNet Chunked & Recurrent kernels
            "GdnChunk" in s || "GatedDelta" in s || "gdr::" in d -> KernelClassification(
                Subsystem.GDN, KernelOrigin.TLALOC_CUDA,
                when {
                    "Recurrence32" in s -> "GDN Chunk Recurrence (3 blk/SM)"
                    "Recurrence" in s -> "GDN Chunk Recurrence"
                    "Prep" in s -> "GDN WY Chunk Prep (MMA + Inv)"
                    else -> "Gated DeltaNet Step"
                },
                "triton/kernels/gated_delta.cu",
            )

            // Tlaloc Depthwise Causal Conv1D
            "CausalConv" in s || "cconv::" in d -> KernelClassification(
                Subsystem.GDN, KernelOrigin.TLALOC_CUDA, "Depthwise Causal Conv1D", "triton/kernels/causal_conv.cu",
            )

            // Tlaloc Gated Residual (HC)
            "HcPrep" in s || "HcMix" in s || "hc::" in d -> KernelClassification(
                Subsystem.GATED_RESIDUAL, KernelOrigin.TLALOC_CUDA,
                if ("HcPrep" in s) "HC Prep (Inject+RMSNorm+FP8)" else "HC Mix (Scale+Sigmoid+FP8)",
                "triton/kernels/gated_residual.cu",
            )

            // Tlaloc FP4 GEMM (LM Head, Draft Head, Dense NVFP4 projections)
            "Fp4Gemm" in s || "Fp4Matvec" in s || "fp4::" in d -> KernelClassification(
                Subsystem.HEAD_EMBED, KernelOrigin.TLALOC_CUDA, "NVFP4 GEMM", "triton/kernels/fp4_gemm.cu",
            )

            // Tlaloc Sampling & PLE
            "SampleKernel" in s || "TopKTopP" in s || "sampling::" in d -> KernelClassification(
                Subsystem.HEAD_EMBED, KernelOrigin.TLALOC_CUDA, "Token Sampling", "triton/kernels/sampling.cu",
            )
            "Ple" in s || "Ngram" in s -> KernelClassification(
                Subsystem.PLE, KernelOrigin.TLALOC_CUDA, "PLE N-Gram Lookup", "triton/kernels/ple_ngram.cu",
            )

            // XLA Triton GEMMs (check before generic "gemm" so gemm_fusion_dot_* stays XLA Triton)
            "triton_gemm" in s || "gemm_fusion_dot" in s -> KernelClassification(
                Subsystem.DENSE_GEMM, KernelOrigin.XLA_FUSION, "XLA Triton GEMM", null,
            )

            // cuBLAS / CUTLASS / nvjet / xmma GEMMs
            "cublas" in s.lowercase() || "xmma_gemm" in s || "nvjet_" in s || "cutlass" in s.lowercase() ||
                "gemm" in s.lowercase() || s.startsWith("Kernel2") || "splitKreduce" in s ||
                "ampere_bf16" in s || "sm90_xmma" in s -> {
                val sub = when {
                    "e4m3" in s || "qqsss" in s || "qqs" in s -> "FP8 Dense GEMM"
                    "tss" in s || "bf16" in s.lowercase() -> "BF16 Dense GEMM"
                    "splitKreduce" in s -> "cuBLAS Split-K Reduce"
                    "Kernel2" in s -> "F32 / Batched GEMM"
                    else -> "cuBLAS / CUTLASS GEMM"
                }
                KernelClassification(Subsystem.DENSE_GEMM, KernelOrigin.CUBLAS_GEMM, sub, null)
            }

            // XLA Fusions (elementwise, reductions, transposes, slices, converts, softmax)
            s.startsWith("fusion") || s.startsWith("loop_") || s.startsWith("input_") ||
                s.startsWith("wrapped_") || s.startsWith("triton_") || s.startsWith("custom_call") ||
                "reduce" in s || "broadcast" in s || "concatenate" in s || "slice" in s || "transpose" in s -> {
                val sub = when {
                    "softmax" in s -> "XLA Softmax Fusion"
                    "reduce" in s -> "XLA Reduction / Norm"
                    "transpose" in s -> "XLA Layout Transpose"
                    "slice" in s -> "XLA Slice / Deinterleave"
                    "convert" in s -> "XLA Type Convert"
                    "concatenate" in s -> "XLA Concatenate"
                    else -> "XLA Elementwise Fusion"
                }
                KernelClassification(Subsystem.XLA_GLUE, KernelOrigin.XLA_FUSION, sub, null)
            }

            else -> KernelClassification(Subsystem.OTHER, KernelOrigin.RUNTIME_OTHER, "Other Kernel", null)
        }
    }

    /** Human-readable label for a layer index given model metadata. */
    fun layerLabel(layerIndex: Int?, numLayers: Int, layers: List<LayerInfo>): String {
        if (layerIndex == null || layerIndex == -2) return "Global / Unassigned"
        if (layerIndex == -1) return "Embed"
        if (layerIndex == numLayers) return "LM Head"
        if (layerIndex > numLayers) return "Draft"
        val info = layers.getOrNull(layerIndex)
        return info?.label ?: "L$layerIndex"
    }

    fun layerKind(layerIndex: Int?, numLayers: Int, layers: List<LayerInfo>): String {
        if (layerIndex == null || layerIndex == -2) return "Global"
        if (layerIndex == -1) return "Embedding"
        if (layerIndex == numLayers) return "LM Head"
        if (layerIndex > numLayers) return "Speculative Draft"
        return layers.getOrNull(layerIndex)?.kind ?: "Transformer Layer"
    }
}
