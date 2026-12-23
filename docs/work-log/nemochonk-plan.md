# NemoChonk-Nano (Mistral 5 Nano) support — plan

> ## ⚠️ STATUS: WORK IN PROGRESS — NOT YET SERVABLE
>
> This branch is a **work in progress**. NemoChonk does **not** yet run end-to-end in
> tlaloc: the wide-residual GDP layers are wired into the decode build (2026-12-23), but
> the DSA mixers and MoE/dense sublayers are refused by name, and there is no serving
> artifact, gate, or quality certificate. Do **not** treat it as a supported model.
> Resume from the checklist below.
>
> **Done & verified** (tests green; see `nemochonk-progress.md` for commits):
> - Feasibility + ground-truth inventory; GDP Householder study **resolved** (it is the
>   existing gated delta rule run `num_householder`×/token) + token-expansion parity proof.
> - `params.json` ingestion parser + converter to `HfDecoderConfig`; `HfModelFamily.NemoChonk`;
>   `HfCheckpoint.open` reads `params.json` + consolidated sharding (ingestion test green).
> - tekken v15 BPE tokenizer + Mistral v15 chat template, **byte-exact vs mistral_common
>   2.0.0rc1**; Megatron name map (`NemoChonkNames`, all ~60k trunk tensors parse).
> - Config extensions (latent MoE, squared-ReLU, LOGIT_BIAS routing, DSA, wide-residual
>   retention); heterogeneous weight roles + dims (`nemoChonkParts`/`nemoChonkDims`).
> - Verified graph components: `squaredReluClamped`, `gatedDeltaProduct`, `nemochonkRouter`,
>   `dsaIndexScores`, `wideResidualRead`/`Write`; squared-ReLU/logit-bias `MOE_EXPERTS` op
>   (host + **GB10 device parity**, decode path); `gatedDeltaProductMixer` function (compiles).
>
> **Required to finish (in order):**
> 1. ~~**Build integration**~~ **DONE 2026-12-23** (a99abd9e, cccdfbf8 + the commit/records
>    commit): wide-residual reader→norm→GDP mixer→writer in the layer loop, the readout
>    tail (`WideResidualReadout`), the GDP conv/state pools (three convs in one wide pool),
>    the sub-step expansion, and the committed recurrence (`gatedDeltaProductCommitted`,
>    records span `nhh`/token; serving-side count application lands with MTP, item 5).
>    Host + GB10 device parity green. DSA state pools land with item 2. The checkpoint is
>    downloaded + verified (`~/.cache/tlaloc-checkpoints/nemochonk`); it corrected the conv
>    layout `[C,K]`, the gated-norm gain `[Hv*Dv]` (gate-then-norm), and the layer-index
>    scheme (`checkpointLayerIndices()`).
> 2. ~~**DSA mixer emission**~~ **DONE 2026-12-23** (91a94782 + the DSA emission commit):
>    LayerNorm'd indexer projections (the biases are new parts), per-token indexer keys,
>    INDEXER_TOPK's optional per-head weights at chunk=1 (token-level top-k, weight after
>    relu), sparse MQA over the keep mask, no RoPE. `IndexerKeyPool.tokenLevel` (DSA keeps
>    indexKeys, no chunkKeys). Host consistency + GB10 device parity green (decode 7e-8,
>    prefill 1.1e-4). The fp8 indexer/KV quantization is items 4–5.
> 3. ~~**Latent-MoE + dense sublayer emission**~~ **DONE 2026-12-23**: the fork's
>    `ShortcutMoELayer` order — the routed branch reads the BLOCK INPUT before the mixer
>    write (SHORTCUT_MOE_READ + SHORTCUT_MOE_PRE_NORM), the experts run in the latent space
>    (down → squared-ReLU/logit-bias MOE_EXPERTS → norm on the OUTPUT → up), the shared
>    branch reads after the mixer write (WIDE_RES_FFN_READ + ffn_norm) and sums in; dense
>    squared-ReLU FFN. The checkpoint corrected the shared intermediate (4096 =
>    expertHiddenDim, not hiddenDim). Pool-less layers (dense-only) carry no pools
>    (`DecodeModelShape.poollessLayers`); NemoChonk's plain router is not fused with the
>    shared expert. The full 44-layer heterogeneous pattern builds; host consistency +
>    GB10 device parity green (MoE 9e-8/1.3e-4, dense 6e-8/1.1e-4).
> 4. **GPU lowering completion** — **StableHLO part DONE 2026-12-23**: squared-ReLU experts
>    lower in the while-loop expander (prefill, pairs > 160) and the ragged-dot form, not
>    just gathered (device parity ~2e-6); DSA's weighted token-level selection + keep-mask
>    MQA verified at prefill scale (ctx 256, top_k 16, 128-token chunk; 7e-8/1.5e-4).
>    **Fused CUDA DONE 2026-12-23**: `tlaloc_indexer_topk` carries the per-head weights in
>    both scorers (f32 exact masks; bf16 99.2% overlap, exact counts); DSA runs with e4m3
>    KV pools (device parity). REMAINING (item 5): the fp8 indexer quantization + the
>    NVFP4 squared-ReLU kernel activation.
> 5. **MXFP4→NVFP4** expert conversion + **MTP** (MoE+DSA, depth 3) wiring.
>    **5a DONE 2026-12-23** (dd0d3dbe): `Mxfp4` unpack (even-low-nibble e2m1, ue8m0
>    2^(b-127) per 32) + `toNvfp4` via Nvfp4Quantizer; verified vs the fork's torch
>    dequant on a real expert. **5b scoped** (design in the progress doc): MTP is a
>    plain-residual DSA+MoE layer (mtp_linear/norm_e/norm_h/norm), depth 3 = 3 passes
>    (the draft loop already supports k>1); needs a mtpHead third path, the
>    residual-style config flag, MTP DSA pools, the trunk readout under speculation,
>    the converter/names, and the serving-side GDP record count (accepted+1)·nhh.
>    MTP is a perf optimization (serves with mtpDraftTokens=0); the serving-critical
>    remainder is the NVFP4 squared-ReLU kernel + export binding (item 8).
> 6. **Mistral output parser** (reasoning `[THINK]` + `[TOOL_CALLS]` extraction).
> 7. **Oracle** (mistral_common 2.0 / the Mistral fork) + **serving gate** (greedy agreement).
> 8. **Perf/quality certificates** (decode sweep, GSM8K/MATH, 1M-context) + export/serving.
> 9. **Docs across every supported-model list** (triton/README, CAPABILITIES,
>    SERVING_ARCHITECTURE, generated MODELS.md, README, CHANGELOG, FOLLOWUPS) — only once
>    actually servable.
>
> Open verification items: ~~GDP projection/conv shapes vs the real checkpoint tensors~~
> (verified 2026-12-23: conv `[C,K]`, o_norm `[Hv*Dv]` gate-then-norm); ~~the shared-expert
> intermediate~~ (4096 = expertHiddenDim, checkpoint-verified); ~~the wide-residual
> reader/writer exact norm placement~~ (fork `ShortcutMoELayer`: routed read before the
> mixer write, shared read after, readout tail). Vision is intentionally skipped
> (text-only, like Sabi). Remaining: the oracle's end-to-end agreement (item 7).

Opened 2026-12-18 at the user's request: review
`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark` and support the model it serves.
Branch `feat/nemochonk`. Progress in `nemochonk-progress.md`.

## The model

`mistralai/NemoChonk-Nano-95B-A7B-Preview` ("Mistral 5 Nano"), Mistral + NVIDIA,
released 2026-12-17. **95.2B total / 6.7B active**, 1,048,576 context, text+image in,
tool calling, reasoning effort `low/high/max`. The linked repo is a **vLLM recipe**
(no weights) serving it on one DGX Spark at **71.5 tok/s ×1 / 90.8 ×4**, GSM8K-300
294/300 (98%), 131K/523K needle PASS, MTP acceptance ~2.3–2.4. Weights: 63.3 GB,
4 `consolidated-*.safetensors` shards, **Mistral `params.json` + `tekken.json`** (not
HF `config.json`/`tokenizer.json`), Megatron tensor naming. License: Mistral 5
Ecosystem Open-Weight License (modified MIT) — check redistribution before hosting.

## Ground-truth architecture (from `params.json` + the 60,861-tensor index)

Saved under `harness/python/nemochonk/` (`params.json`,
`consolidated.safetensors.index.json`). `dim=3072`, `head_dim=256`, `n_heads=16`,
`n_kv_heads=1`, `vocab=262144`, `max_position_embeddings=1048576`.

**44 physical layers (72 sublayers)**, decoded from `hybrid_layer_pattern`
(`M`=GDP-only, `-`=dense FFN, `ME`=GDP+MoE, `*E`=DSA+MoE), verified against the index:

| Physical layer kind | Count | Mixer | FFN |
|---|---|---|---|
| GDP-only | 12 | Gated DeltaProduct | — |
| GDP + MoE | 20 | Gated DeltaProduct | latent MoE |
| DSA + MoE | 8 | sparse MQA + indexer | latent MoE |
| dense FFN | 4 | — | squared-ReLU |

- **GDP (32 layers)** — `gdp`: `n_qk_heads=24`, `n_v_heads=24`, `qk_head_dim=128`,
  `v_head_dim=64`, `conv_kernel_size=4`, `output_gate=mamba2`, softplus decay,
  **`num_householder=3`**. Tensors: `q/k/v_conv1d`, `w_beta`, `w_decay`, `wo_gate`,
  `o_norm`, `decay.A_log`, `decay.dt_bias`. **This is a Householder-augmented delta
  rule, NOT tlaloc's plain Gated DeltaNet — the single biggest research risk.**
- **DSA (8 layers)** — `dsa`: `topk=2048`, `n_heads=4`, `head_dim=128`,
  `rope_head_dim=0` (**no RoPE**, `match_nope`), `fp8_indexer`, `fp8_kv_cache`, 1 KV
  head. Tensors: `indexer.{wq_b,wk,weights_proj,q_input_norm,k_norm}`, `wq/wk/wv/wo`
  (+`qscale_weight`). DeepSeek-V3.2-style query-selective sparse attention.
- **Latent MoE (28 layers)** — `moe`: 512 experts top-10, `expert_hidden_dim=4096`,
  **`expert_latent_dim=768`** + `expert_latent_rms_norm`, `shortcut_moe_pos1`,
  `routed_scale=3.16`, `NORMALIZED_SIGMOID` router + `router_biases`
  (`use_load_balancing_bias`), 1 shared expert. Tensors: `routed_expert_{down,up}_proj`,
  `routed_expert_norm`, `experts.E.{w1,w2}.weight(+_scale)` (MXFP4), `gate.weight`,
  `shared_experts.{w1,w2}`, `shortcut_moe_{pre_norm,reader}`. Experts run in a 768-dim
  latent space (down-project → experts → up-project), **not** tlaloc's per-expert
  hidden-space SwiGLU.
- **FFN activation** — `ffn_type=squared_relu`, `squared_relu_tanh_clamp_scale=16.0`
  (clamped squared ReLU, no gate multiply). tlaloc's MLP is **SiLU/SwiGLU only**.
- **Wide residual** — `residual.wide_residual`: `num_residuals=3`,
  `write_init_scale=0.01`, retention `init=0.999`, `max_forget=0.1`. Tensors:
  `{attention,ffn}_connection.reader.read_logit`, `.writer.write_logit`,
  `.writer.discount.retention_logit`. Hyper-connections **with a learned retention
  (forget) gate** — extends tlaloc's `GatedResidualConfig`.
- **MTP** — `mtp`: 1 layer, `depth=3`, `is_moe`, `shortcut_moe`, its own DSA,
  `norm_strategy=megatron`. Tensors: `mtp_layers.0.*` (a full DSA+MoE layer),
  `mtp_linear`, `mtp_norm{,_e,_h}`.
- **Quantization** — trunk MXFP8 (`fp8_e4m3` + **ue8m0** per-32 block scales,
  `block_size_in=32`, dynamic act quant, attn + indexer-q projections quantized);
  routed experts packed **MXFP4** (`converted.PackMxfp4RoutedExperts`).
- **Vision** — 30-layer encoder, `patch_merge` projector, image tokens 10/12/13.
  tlaloc is text-only; skip (document limitation, as with Sabi's `model.visual`).
- **Tokenizer** — `tekken.json` v15 BPE: 261,144 vocab + 1,000 special = 262,144;
  Unicode-category pretokenize regex. Mistral chat template, `reasoning_effort`
  `low/high/max` (no `none`), tool calling.

## What tlaloc already has (reuse)

`MlaConfig` (DeepSeek-V3 latent attention), `IndexerConfig` + `INDEXER_TOPK`
(query-selective sparse attention), Gated DeltaNet, MoE + gated shared expert +
sigmoid router/bias (`Xing4_0` is DeepSeek-V3-style MLA+MoE), MTP, gated-residual
hyper-connections, MXFP8 dequant (Inkling path: E4M3 + E8M0 per-32). The decoder
core is largely expressible; the work is the deltas below, not a from-scratch model.

## Deltas (the actual work)

1. **GDP Householder recurrence** (`num_householder=3`) — **STUDIED, RESOLVED (best
   case).** It is the standard gated delta rule run 3× per token (Gated DeltaProduct),
   not a new mixer; tlaloc's GDN matches the per-sub-step math op-for-op. Express it by
   expanding each token into 3 sub-steps (decay on sub-step 0, q-read on the last) over
   the EXISTING `GATED_DELTA_RULE` op — no new recurrence kernel. Work is projection
   shapes (3× k/v/beta) + the expansion + speculation rollback over sub-steps. See
   `nemochonk-progress.md` (2026-12-18 study). **Parity PROVEN** by
   `GdnDeltaProductExpansionTest` (reference GDP loop vs tlaloc's GDN op fed expanded
   tokens, real 128/64 dims, output + state match to F32).
2. **Wide residual with retention** — extend `GatedResidualConfig` (3 streams,
   `read_logit`/`write_logit`/`retention_logit`).
3. **DSA indexer variant** — no-RoPE, `match_nope`, fp8 indexer/kv, top-2048; verify
   against tlaloc's Qwen4 indexer and extend where it differs.
4. **Latent MoE** — shared `routed_expert_{down,up}_proj` + latent norm; experts in
   latent space; `shortcut_moe`. New MoE structure.
5. **Clamped squared-ReLU activation** — new graph op + CUDA kernel (tanh clamp 16).
6. **MXFP4 expert dequant** (e2m1 + ue8m0 per-32) → convert to tlaloc NVFP4; port
   MXFP8 trunk dequant from the Inkling path into the serving export.
7. **Mistral `params.json` ingestion** — a NemoChonk `HfModelFamily` + config parse
   (nested `dsa/moe/mtp/gdp/residual/vision_encoder`), or a params→config converter.
8. **Megatron→tlaloc tensor-name mapping** (`layers.N.attention.wq`, `experts.E.w1`,
   `mtp_layers`, …).
9. **tekken tokenizer + Mistral chat template + output parser** (effort, tools).
10. **MTP** (MoE+DSA, megatron norms) wiring; **vision** skipped.

## The vLLM patches — evaluated, not portable

`sm121_dispatch.diff` (GB10 lacks tcgen05 → SM12x MXMMA MoE route),
`online_mxfp8_and_lm_head.diff` + INT4 (load-time quant of BF16 GDP/latent/lm_head,
MSE-clipped INT4-asym), Triton clamped-ReLU², fused-MTP CUDA graph. All are
**vLLM-fork Python**; none ports to tlaloc's Kotlin/CUDA stack. Their value is the
knowledge: tlaloc already targets sm_121 and does export-time NVFP4 + chained verify
steps. **Caution:** the recipe measured INT4-asym beating NVFP4 on quality here
(relerr 0.080 vs 0.094) — tlaloc's NVFP4 conversion needs a quality certificate, not
just agreement.

## Phases

- **Phase 1 — ground truth + ingestion + tokenizer.** Inventory tool (done:
  `nemochonk_inventory.py`); params.json→config parse + Megatron name map; tekken
  tokenizer + Mistral template + parser; tiny-fixture parity for GDP/DSA/latent-MoE
  against the reference. **Gate: GDP Householder parity understood and reproduced.**
- **Phase 2 — graph + kernels.** Clamped squared-ReLU op + CUDA kernel; latent MoE;
  wide-residual retention; DSA indexer variant; MXFP4→NVFP4 conversion; family wiring.
- **Phase 3 — oracle + serving gate.** Reference oracle (Mistral fork /
  `mistral_common`, or fixture parity); export; greedy-agreement gate; MTP.
- **Phase 4 — certification.** Perf sweep (×1/×2/×4, stream), GSM8K/MATH quality,
  1M-context validation; docs across every supported-model list (triton/README,
  CAPABILITIES, SERVING_ARCHITECTURE, generated MODELS.md, README, CHANGELOG,
  FOLLOWUPS, work-log).

## Risks / open questions

- **GDP Householder recurrence** — RESOLVED by the 2026-12-18 study: it is the existing
  delta rule looped 3× per token, expressible via token-expansion over tlaloc's GDN op
  (no new mixer). Remaining care: projection shapes, sub-step decay/read scheduling,
  and speculation commit/records rollback across the 3 sub-steps.
- **Oracle**: reference is Mistral's vLLM fork + `mistral_common`, not HF transformers
  — harder than Sabi/Qwen4. May need the fork checked out + a venv.
- **PJRT staging limit** (2.1G elements): the 512-expert stacks may need chunked
  staging (Qwen4's 41 GB PLE table couldn't stage).
- **Quant quality**: NVFP4 vs the recipe's INT4-asym; certify on GSM8K/MATH.
- **1M context**: only 8 DSA layers keep per-token KV (latent, 1 head) + indexer; GDN
  keeps fixed state — tractable, but KV-pool sizing needs care.
- **License**: confirm redistribution terms before any hosted artifact.

## Targets

Bandwidth-bound ~270 GB/s at ~3.4 GB/token (NVFP4, 6.7B active) suggests ~40–70 tok/s
×1 plausible (recipe: 71.5 with INT4+MTP). MTP acceptance ~2.3–2.4. A larger sibling
to Qwen4-35B-A3B with 1M context; quality target GSM8K ≥ ~97% (recipe 98%).