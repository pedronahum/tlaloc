# NemoChonk-Nano support — progress

Plan: `nemochonk-plan.md`. Branch `feat/nemochonk`.

## 2026-12-18 — feasibility + Phase 1 opened

- Reviewed the recipe repo + HF checkpoint. Verdict: **feasible as a dedicated
  new-family arc**, not an alias. tlaloc already has MLA / sparse-attention indexer /
  GDN / MoE+shared / MTP; the deltas are the GDP Householder recurrence, wide-residual
  retention, latent MoE, clamped squared-ReLU, MXFP4, Mistral `params.json` + tekken.
- Ground truth saved: `harness/python/nemochonk/params.json` and
  `consolidated.safetensors.index.json` (60,861 tensors). Model is **not gated**.
- Decoded the architecture from the index: **44 physical layers / 72 sublayers** —
  12 GDP-only, 20 GDP+MoE, 8 DSA+MoE, 4 dense-FFN. `hybrid_layer_pattern` maps
  `M`=GDP-only, `-`=dense, `ME`=GDP+MoE, `*E`=DSA+MoE (verified, 0 mismatches).
- **Key risk identified:** `gdp.num_householder=3` — a Householder-augmented delta
  rule, not tlaloc's plain Gated DeltaNet. Parity-gate in Phase 1 before downstream.
- Phase 1a: `harness/python/nemochonk_inventory.py` — parses params.json + index,
  decodes the layer pattern, emits the structural inventory (layer map, per-type
  tensor shapes, quant formats). Foundation for ingestion + the fixture/oracle.

## 2026-12-18 — GDP Householder study (Phase 1 gating item): RESOLVED, best case

Studied the authoritative reference (`mistral/Mistral5-NemoChonk-Preview` fork:
`vllm/models/mistral/mistral_large5/nvidia/gdp.py`,
`vllm/models/nemotron_shortcut/nvidia/gdp_recur.py`). **GDP is NOT a new recurrence.**
"Gated DeltaProduct" (`num_householder=3`) is the *standard gated delta rule run 3×
per token*. The reference's `_expand_householder_updates` flattens each token's 3
(k,v,beta) tuples into 3 consecutive delta steps: decay applied only on sub-step 0
(zero log-decay on the others), q reads the state only on the last sub-step, output =
last step. Per token/head the math is:

```
alpha = exp(-exp(A_log) * softplus(a + dt_bias))   # decay ONCE, before the loop
S = alpha * S
for j in 0..2:
    kq = l2norm(k_j);  u = S·kq;  S += sigmoid(b_j)·(v_j − u)⊗kq
out = S · (l2norm(q) · 1/sqrt(dk))                 # read AFTER the loop
```

**tlaloc's GDN matches this op-for-op** (`HfDecoderGraph` ~3054–3100): same
`l2norm = x·rsqrt(Σx²+1e-6)`, same `q·1/√dk`, `beta=sigmoid`, and
`g = -exp(A_log)·softplus(a+dt_bias)` (stable softplus). State `[S,Hv,Dk,Dv]`,
fused kernel wants `Dk=128, Dv%64=0` — NemoChonk is exactly 128/64.

**Implementation path (no new recurrence kernel):** projections emit `num_householder×`
k/v/beta; conv1d stays on the original T tokens; then expand to `T·3` sub-steps
(`g=[g,0,0]`, `q=[0,0,q]`, per-sub-step k/v/beta), run the EXISTING `GATED_DELTA_RULE`
op, reshape `[B,T,3,Hv,Dv]` and take `[:,:,-1]`. Verify speculation commit/records
rollback over the 3 sub-steps per token. Risk downgraded from "new mixer" to "bounded
graph-level extension + projection shapes".

**PARITY PROVEN** (`GdnDeltaProductExpansionTest`, ir commonTest, green): a Kotlin
reference of the GDP loop vs tlaloc's actual `GATED_DELTA_RULE` host interpreter fed
the token-expanded inputs, at the real `dk=128, dv=64`, `hv=hk=2`, 3 tokens × 3
sub-steps. Both per-token output (read at the last sub-step) and the final recurrent
state match to F32 accumulation (1e-5). Two interpreter semantics the expansion must
respect: the state is F32-rounded after every update, and a sequence at position 0
starts from a ZERO state (the slot is reset). The GDP crux is closed.

## 2026-12-18 — params.json ingestion + tekken tokenizer (Phase 1)

- **`NemoChonkConfig`** (ir commonMain) parses the real Mistral `params.json` into the
  architecture params (trunk + gdp/dsa/moe/wide_residual/mtp/quant blocks) and decodes
  `hybrid_layer_pattern` into the 44 physical layers. `NemoChonkConfigTest` (jvmTest,
  green, 2 tests) asserts the real values + the layer counts (12/20/8/4). params.json
  saved as an ir test resource. Wiring into an `HfDecoderConfig` family + the Megatron
  tensor-name map is Phase 2.
- **tekken v15 BPE tokenizer** (`TekkenTokenizer` commonMain + `TekkenFiles` jvm loader):
  tiktoken-style rank BPE over the pretokenize pattern; id layout verified against
  `mistral_common` (special tokens 0–999, regular vocab at `1000+rank`, byte b→1000+b).
  `TekkenGoldenTest` (green) matches mistral_common's encodings on 6 cases (Unicode,
  code/newlines, leading spaces, numbers). The 33 MB tekken.json is gitignored, fetched
  on demand; the small golden is committed. Plain-text encode core only — special tokens
  embedded in input text + the Mistral chat template (effort low/high/max, tools) are next.
- ABI dumps regenerated (ir.api, tokenizer.api) and `checkKotlinAbi` green. Note: run
  `updateKotlinAbi` and `checkKotlinAbi` in SEPARATE Gradle invocations (together trips a
  task-dependency validation error).

## 2026-12-18 — Mistral chat template + Megatron name map (Phase 1 tail)

- **tekken special-token handling**: `TekkenTokenizer.encode` now splits on control
  special tokens (emits their ids) and BPEs the rest; `TekkenFiles` loads the control
  tokens. The plain-text BPE golden still passes (no regression).
- **Mistral chat template** (`ChatTemplate.MISTRAL` + `renderMistral`): the tekken v15
  format — `[SYSTEM_PROMPT]` → `[AVAILABLE_TOOLS]` → `[MODEL_SETTINGS]{"reasoning_effort":
  …}` (always, default high) → `[INST]` turns; assistant `[THINK]`/content/`[TOOL_CALLS]
  name [ARGS] argsJson`/`</s>`; `[TOOL_RESULTS]`. **Byte-exact vs mistral_common 2.0.0rc1**
  `encode_chat_completion` on 6 cases (system/user, multiturn, tools, tool-calls,
  tools+system) — `TekkenChatGoldenTest` green. Reference obtained by installing
  mistral-common 2.0.0rc1 into `~/.local/venvs/mistral2-overlay` (1.11.7 rejects the
  low/high/max effort enum). Output parser (reasoning/tool extraction) still to come.
- **Megatron name map** (`NemoChonkNames`, ir): maps every trunk tensor name to a
  component kind + sublayer (+ expert index); globals `tok_embeddings`/`output`/`norm`/
  `mtp_*`; vision skipped. `NemoChonkNamesTest` green: representative names + **all ~60k
  trunk tensors in the real index parse, 0 unmapped**. Binding these to DecoderWeightRoles
  + the graph is Phase 2 (GDP/DSA-indexer/latent-MoE roles are new).

## 2026-12-18 — Phase 2 started: graph components

Building the NemoChonk graph as standalone, reference-verified components before wiring
the family (the graph builder is deeply nested; components first keeps each step tested).

- **Clamped squared-ReLU activation** (`squaredReluClamped`, `NemoChonkOps.kt`): composed
  from existing ops — soft-clamp `16·tanh(x/16)` in f32 then `relu(x)²` (outputs ≤ 256).
  Matches the fork's `NemotronShortcutClampedActivation` + `squared_relu`. `NemoChonkOpsTest`
  green (f32 + bf16 vs a Double reference). Used by the dense FFN and the MoE experts.
- **GDP mixer recurrence** (`gatedDeltaProduct`, `NemoChonkOps.kt`): the token-expansion
  wrapped as a reusable graph component — folds the sub-step axis into tokens, `g` on
  sub-step 0 / `q` on the last via concat-with-zeros, runs `GATED_DELTA_RULE`, gathers the
  last sub-step per token. `NemoChonkGdpTest` green: per-token output + final state match
  the Householder-loop reference at 128/64. The conv1d / decay / beta / l2norm / output-gate
  around it reuse the Qwen3.5 GDN emission and bind in the family wiring.
- **Latent-MoE router** (`nemochonkRouter`, `NemoChonkOps.kt`): select top-k by
  `logits+bias`, weight by the **unbiased** `sigmoid(logits)` gathered at the ids,
  renormalize (`sum+1e-20`), scale by `routed_scale` (3.16). Matches the fork's
  `route_logit_space`. `NemoChonkRouterTest` green.

### Latent MoE design (from the fork's `moe/layer.py`)
`routed = routed_scale · fc2_latent_proj(fc2_norm(Σ_topk w_j · expert_j(fc1_latent_proj(x))))`,
`shared = shared_experts(x)`, `out = routed + shared` (shortcut block reads full hidden).
- `fc1_latent_proj`=`routed_expert_down_proj` (hidden 3072→latent 768); `fc2_norm`=
  `routed_expert_norm` (RMSNorm 768); `fc2_latent_proj`=`routed_expert_up_proj` (768→hidden).
- Experts are **squared-ReLU, no gate** (`ckpt_names=("up_proj","down_proj",None)`):
  `expert_j(x)=w2_j·squaredReluClamped(w1_j·x)`, w1 768→4096, w2 4096→768. **Key sub-task:**
  tlaloc's `MOE_EXPERTS` op is SwiGLU (gate+up); a squared-ReLU no-gate expert variant
  (op + kernel) is needed. The activation (`squaredReluClamped`) is ready.
- Shared expert reads full hidden; `shortcut_moe` adds a shortcut path (MTP uses plain residual).

## Phase 2 remaining (prioritized)

1. **Latent MoE experts** — squared-ReLU no-gate expert **op DONE** (host): `MOE_EXPERTS`
   gains `activation=squared_relu_clamped` (+`clamp`, up-only `[E,I,H]` gateUp) and
   `routing=logit_bias`; `MoeWalk.experts` + `DxirInterpreter` handle them (defaults keep
   SwiGLU paths). `NemoChonkMoeWalkTest` green (walk + op vs manual ref); existing MoE tests
   green. **Pending:** GPU StableHLO lowering + CUDA kernel for squared-ReLU; the latent
   down/up/norm assembly + shared expert + shortcut in the family emission.
2. **DSA indexer** — index-score component DONE (`dsaIndexScores`, `NemoChonkOps.kt`):
   `score[t,s]=Σ_h weights[t,h]·relu(q[t,h]·k[s])` via batched MATMUL+RELU; `NemoChonkDsaTest`
   green vs a manual reference. **Pending:** the projections (wq_b/q_input_norm, fused
   wk+weights_proj, LayerNorm k_norm), top-2048 selection, and the sparse-MQA attention over
   the selected keys. DeepSeek-V3.2-style (the fork reuses `deepseek_v2.Indexer`), NOT
   tlaloc's chunk-based Qwen4 indexer. From `Indexer.forward`: `q=wq_b(q_input_norm(x))`
   `[tokens,n_head=4,head_dim=128]`; fused `wk_weights_proj(x)` splits into `k[128]` +
   per-head `weights[4]`; `k=k_norm(k)` (**LayerNorm**, eps 1e-6, not RMSNorm); RoPE on the
   `rope_dim` slice — **NemoChonk rope_dim=0 (all nope, match_nope)**; q→fp8; index score =
   weighted `q·k` over heads (`weights_proj`), then **top-2048** token selection; sparse MQA
   attention (1 KV head) over the selected keys, fp8 KV. Delta vs tlaloc: token-level (not
   chunk), no-RoPE, LayerNorm k_norm, weights_proj head weighting, fp8 indexer. The score
   kernel + top-2048 + sparse-attention gather are the build items.
4. **Wide-residual retention** — 3-stream hyper-connections + retention_logit forget gate.
5. **Family integration** — `HfModelFamily.NemoChonk`, new DecoderWeightRoles, wire
   NemoChonkConfig + NemoChonkNames into HfDecoderConfig; HfCheckpoint.open detects params.json.
6. **MXFP4→NVFP4** expert dequant/conversion; **MTP** wiring.
7. Mistral **output parser**; **oracle** (mistral_common 2.0 / fork), serving gate,
   perf/quality certs; all supported-model lists.

## 2026-12-18 — Family wiring started

- **`LinearAttentionConfig.numHouseholder`** added (default 1 = plain GDN; NemoChonk = 3).
  The foundational config field for the GDP mixer; the graph emission binds
  `gatedDeltaProduct` when > 1.

### Family wiring design
The standard `HfDecoderConfig.parse` reads HF `config.json` keys; NemoChonk ships Mistral
`params.json`, so it needs a dedicated ingestion path + config extensions:

1. **Config extensions** (HfDecoder.kt): `LinearAttentionConfig.numHouseholder` (done);
   `MoeConfig` latent fields (`expertLatentDim`, latent norm, squared-ReLU activation,
   `shortcutMoe`); a squared-ReLU dense-FFN activation flag; `IndexerConfig` DeepSeek
   variant (token-level top-2048, no-RoPE, LayerNorm k_norm, weights_proj); a
   `GatedResidualConfig` retention field (forget gate).
2. **Ingestion**: `HfCheckpoint.open` detects `params.json` (no `config.json`) →
   `NemoChonkConfig.parse` → a `NemoChonkConfig.toHfDecoderConfig()` converter mapping the
   44-layer pattern to `DecoderLayerSpec`s (GDP-only / GDP+MoE / DSA+MoE / dense) and the
   Megatron names (`NemoChonkNames`) to `DecoderWeightRole`s (new roles for GDP conv/decay/
   beta/gate, DSA indexer, latent down/up/norm, wide-residual read/write/retention).
3. **Graph emission** (HfDecoderGraph): per-layer-kind branches assembling the verified
   components — GDP mixer (`gatedDeltaProduct` + conv1d/decay/beta/l2norm/output-gate from
   the Qwen3.5 GDN emission), latent MoE (`nemochonkRouter` + latent down/up/norm +
   squared-ReLU `MOE_EXPERTS` + shared expert + shortcut), DSA (`dsaIndexScores` +
   projections + top-2048 + sparse MQA), wide-residual retention.
4. **GPU lowering**: StableHLO/CUDA for squared-ReLU experts + DSA (the host-interpretable
   ops need fused kernels for serving speed).
5. **MXFP4→NVFP4** expert conversion at export; **MTP** (MoE+DSA, depth 3) wiring.

Order: config extensions → converter + name-map roles → graph emission (GDP first, the
proven crux) → GPU lowering → MXFP4/MTP → oracle + gate + certs.

### Done 2026-12-18 (converter + config extensions)
- Config extensions (9b9cad34): `MoeConfig` latent/activation/clamp/shortcut,
  `MoeRouting.LOGIT_BIAS`, `MoeActivation`, `GatedResidualConfig` retention (lowRank 0 for
  the direct reader/writer), `TokenMixer.DSA` + `DsaConfig` + `HfDecoderConfig.dsa`.
- **Heterogeneous layers**: NemoChonk's 44 physical layers are mixer-only (12 GDP),
  mlp-only (4 dense), or both (20 GDP+MoE, 8 DSA+MoE) — added `MlpKind.NONE` +
  `TokenMixer.NONE` (+ `mlpParts` NONE branch, init allows DSA).
- **`HfModelFamily.NemoChonk`** (+ in `ALL`): BF16, default GDP+MoE gated-residual layer,
  the Mistral params.json extraKeys.
- **`NemoChonkConfig.toHfDecoderConfig()`** converter: trunk dims + GDP/latent-MoE/DSA/
  wide-residual sub-configs + one `DecoderLayerSpec` per physical layer from the pattern.
  `NemoChonkConfigTest.convertsToHfDecoderConfig` green (3 tests). Shared-expert intermediate
  taken as hiddenDim (verify vs checkpoint `shared_experts` shapes when wiring emission).
- **Ingestion DONE:** `HfCheckpoint.open` detects `params.json` (no `config.json`) →
  `NemoChonkConfig.toHfDecoderConfig`; `SafetensorsIndex.openCheckpoint` reads Mistral's
  `consolidated.safetensors.index.json`; the head sanity check uses the Megatron
  `output.weight` for NemoChonk. `NemoChonkIngestionTest` green (tiny params.json +
  consolidated-shard fixture → NemoChonk config).
- **GPU lowering started (squared-ReLU experts, decode path):** `StablehloEmitter.emitMoeExperts`
  gains a `LOGIT_BIAS` routing branch (select by logits+bias, weight unbiased sigmoid) and a
  squared-ReLU activation branch in the gathered form (up-only `[E,I,H]`,
  `relu(clamp·tanh(x/clamp))²` via tanh/maximum/multiply). A guard refuses squared-ReLU in the
  while-loop/ragged/NVFP4 paths (still SwiGLU) rather than emit the wrong activation.
  **`PjrtNemoChonkMoeTest` green on the GB10** (device parity vs the interpreter, decode-sized).
- **Weight roles DONE:** new `DecoderLayerPart` entries (GDP q/k/v proj+conv, w_beta/w_decay/
  wo_gate/o_norm/A_log/dt_bias/out_proj; DSA indexer q_input_norm/wq_b/wk/weights_proj/k_norm
  + q/k/v/o proj; latent routed_expert down/up/norm + shortcut; wide-residual attn/ffn
  read/write/retention), their `partSlotName`s, the base `leaf` else-refusal, and
  `HfModelFamily.NemoChonk.leaf` Megatron spellings. Compiles clean; ABI re-dumped.

### Roles generation DONE
`DecoderLayerSpec.wideResidual` flag (set by the converter) routes the `parts` getter to a
`nemoChonkParts` builder emitting the heterogeneous parts per layer kind (GDP mixer +
wide-residual attn; DSA indexer + sparse-MQA; latent MoE + shortcut + wide-residual ffn;
dense squared-ReLU up/down; mixer-only / mlp-only skip the absent sublayer). `nemoChonkDims`
gives the weight shapes (GDP from the linear-attention config, latent MoE, DSA, wide-residual
per-stream logits). `NemoChonkConfigTest.generatesHeterogeneousWeightRolesAndDims` green
(4 tests): parts per layer kind, `HfDecoderNames.roles` carries them + trunk tensors,
`expectedDims` correct. GDP shapes confirmed vs the fork (`gdp_ml5.py`): q `[heads, key_dim]`
read once per token; k `[heads, nhh, key_dim]`, v `[value_heads, nhh, value_dim]`, beta
`[value_heads, nhh]` carry the sub-step factor; decay `[value_heads]` per token; state
`[slots, value_heads, value_dim, key_dim]`. `nemoChonkDims` fixed to include the nhh factor
for k/v/beta (q/decay/gate unchanged); roles/dims test green (4 tests).

### Wide-residual components DONE
`wideResidualRead` / `wideResidualWrite` (`NemoChonkOps.kt`) match the fork's
`NemotronShortcutWideResidualConnection`: read mixes the streams by `sigmoid(read_logit)`
(`Σ_k sigmoid(readLogit_k)·stream_k`, caller norms); write decays each stream by
`retention_k = 1 − maxForget·sigmoid(−retentionLogit_k)` and adds `2·sigmoid(writeLogit_k)·update`.
`NemoChonkWideResidualTest` green (2 tests vs a manual reference). These are the reader/writer
ports the heterogeneous layer emission will call around each mixer/MLP sublayer.

### GDP mixer function DONE
`gatedDeltaProductMixer` (`HfDecoderGraph`, parallel to `gatedDeltaNet`): separate q/k/v
projections, each its own causal conv (silu), q l2norm + 1/sqrt(dk), k l2norm per head,
beta=sigmoid(w_beta), g=-exp(A_log)·softplus(w_decay+dt_bias), then `gatedDeltaProduct`'s
nhh sub-steps, then gated RMSNorm (`o_norm`, silu gate from `wo_gate`) + `out_proj`. Returns
`GdpMixerOut` (out + 3 conv pools + recurrent state). Plain (non-speculative) path; compiles
clean. The conv/gate activations confirmed vs the fork (silu conv, silu `RMSNormGated`).
Next: the commit/records (speculation) path + the build integration (reader→mixer→writer
layer loop, state pools) + a full mixer parity test.

## 2026-12-23 — Memory feasibility, disk cleanup, checkpoint download

User asked whether the DGX Spark can load/use the model. Verified: repo is 63.33 GB /
58.98 GiB (4 consolidated shards, HF API); ~93B of 95.2B params are MXFP4 routed experts
(29 MoE layers × 512 × 2 × 768×4096). RAM fits ONLY with quantized experts: NVFP4 experts +
FP8 trunk ≈ 60 GiB device-resident; 1M-ctx KV ≈ 3 GB/seq (8 DSA layers, fp8, 1 KV head) +
fixed GDP state; the vLLM recipe serves it on one Spark (71.5 tok/s ×1). bf16 dequant of the
experts = 180 GB, f32 = 360 GB — OOM. So checklist item 5 (MXFP4→NVFP4) is a HARD memory
prerequisite, not just perf: the current squared-ReLU MoE lowering is gathered-f32-only.
Per-layer expert stack 1.61G elements < PJRT 2.1G limit, but f32 staging = 6.4 GB/stack —
stage packed bytes or chunk. Disk was the blocker (63 GiB free of 3.7 TB): cleared ~225 GB
of regenerable/dormant caches (pip 32G, uv 42G, bazel 160G — dormant since Oct 25,
showcase-sabi artifact 28G — page pushed at 0248ce1c); kept all dense-arc artifacts (recent),
TwIL attnfp8 (kept variant), qwen4-dflash2-v17 (docs reference it), inkling-serving,
tolteca, and the 937 GB shared HF dedup blob store (per-model blobs symlink into it, .refs
refcounts — do not blind-delete). Downloaded the checkpoint to
~/.cache/tlaloc-checkpoints/nemochonk/ (the tekken golden test's cache convention).

## 2026-12-23 — Build integration: wide-residual reader → GDP mixer → writer (checklist item 1, plain path)

`HfDecoderGraph.build` gained the wide-residual layer branch: reader (`sigmoid(read_logit)`
stream mix) → `INPUT_LAYERNORM` → `gatedDeltaProductMixer` → writer (retention decay +
`2·sigmoid(write_logit)` update); mixer-only layers skip the FFN sublayer. DSA mixers and
MoE/dense sublayers are refused BY NAME (items 2–3). The tail reads the streams out through
the checkpoint's `wide_residual_readout.read_logit` (found in the index — a dedicated
top-level tensor) then `norm.weight`: new `DecoderWeightRole.WideResidualReadout` takes the
Mixer roles' place when `GatedResidualConfig.hasRetention`. Streams stay F32 and FLAT
`[rows, n*d]` for the wide residual (the Qwen4 gated path keeps rank-3 `[r, n, d]`); the
reader/writer compute the stream width from the flat form.

GDP state pools: the three convs (q `Hk·Dk`, k `nhh·Hk·Dk`, v `nhh·Hv·Dv` channels) share
the ONE conv pool as consecutive channel ranges — `linearStatePool` sizes it
`keyWidth + nhh·keyWidth + nhh·valueWidth`, the graph slices and re-concatenates, so the
two-pool-per-layer signature (and the serving/export plumbing) is unchanged. The recurrent
state is the GDN shape (sub-steps share one state). `gatedDeltaProduct` now expands
slots/pos internally (`[B,T]` → `[B,T·nhh]`: slot repeated, positions `pos·nhh + j`, so only
a position-0 token's first sub-step resets the state) — the mixer had passed them unexpanded.
Staging helpers learned the GDP parts: conv kernels `[C,1,K]`→`[K,C]`, `GDP_O_NORM` /
`DSA_*_NORM` / `ROUTED_EXPERT_NORM` / `SHORTCUT_MOE_PRE_NORM` are norms, the wide-res logits
are vectors, `GDP_A_LOG`/`GDP_DT_BIAS`/`GDP_O_NORM` always f32. `unsupportedFeatures` accepts
`hidden_act=squared_relu` for the NemoChonk family.

Tests: `HfNemoChonkGraphTest` (ir commonTest, 5 green, skipped=0) — roles/slots/pool shapes,
DSA/MoE refusal by name, and the tiny 2-layer random model's prefill/decode consistency
(split prompt, token-by-token, batch equivalence, slot reuse) through the host interpreter.
`PjrtNemoChonkGdpTest` (runtime-pjrt) — the same graph decode + prefill on the GB10 against
the interpreter (logits + every pool, TF32 dot tolerance).

STILL OPEN in item 1: the commit/records (speculation) path for the GDP mixer — the conv
commit and the delta-rule commit over the expanded sub-steps (records must span `nhh`
sub-steps per token; the serving-side record application lands with MTP, item 5). Then
items 2–3 (DSA mixer, latent-MoE + dense emission).

### Checkpoint-verified corrections (same day, after the download)

The real checkpoint (all 60,861 tensors present, shard sizes byte-exact vs the HF API)
corrected three things the fork-source-only study had guessed:

1. **GDP conv kernels are `[C, K]`**, not `[C, 1, K]` (q [3072,4], k [9216,4], v [4608,4];
   the fork's fused front checks `(D, 4)` too). `nemoChonkDims` fixed; staging transposes
   the 2-D form to `[K, C]` (the 3-D GDN/PLE form keeps its own path).
2. **`o_norm` is `[Hv*Dv]` = [1536]**, not per-head `[Dv]`: the fork's `RMSNormGated`
   (`gdp.py`, `group_size = value_dim // num_groups = Dv`, `num_groups == num_heads`
   enforced) with **`norm_before_gate=False` → GATE THEN NORM**:
   `rmsnorm(out * silu(wo_gate x))`, gain one value per head-channel, reduction per head
   over Dv. The mixer had norm-then-gate with a `[Dv]` gain — both fixed.
3. **Checkpoint `layers.N` indices are pattern character positions**, not contiguous
   physical indices: 44 physical layers at the M/*/- positions of the 72-char pattern
   (DSA at 5, 12, 21, 30, 39, 48, 57, 64; the E sublayer shares its mixer's index —
   layers.6/8 do not exist, layers.7 carries attention AND experts).
   `NemoChonkConfig.checkpointLayerIndices()` exposes the mapping for weight binding.

Fork sources fetched from `mistral/Mistral5-NemoChonk-Preview` (`vllm/models/
nemotron_shortcut/nvidia/gdp.py`, `gdp_front.py`) — the local checkout was gone. Also
confirmed there: per-head l2norm over the head width, conv SiLU, the checkpoint's fused
in_proj packing [gate, v, k, q, beta, decay] (our Megatron separate-tensor map is the
`converted` layout), no decay clamp when `lower_bound` is null.

Tests updated: NemoChonkConfigTest gains the index-mapping test (DSA indices match the
checkpoint) and the corrected conv/o_norm dim assertions; the graph + device parity tests
re-run green with the gate-then-norm arithmetic.

### Commit/records (speculation) path — item 1 complete

`gatedDeltaProductCommitted` (NemoChonkOps): the committed delta rule over the expanded
sub-steps — records `[S, R, Hv, Dk+Dv+4]` span `nhh` rows per verified token, the commit
`count` is in sub-steps. The expansion is shared with the plain form
(`gdpExpandedOperands`/`gdpLastSubstep`). The mixer takes `commit`/`convCommit`
(`StateCommit`), the three conv record slices re-concatenate into the one conv records
pool (as the conv pool does), and `GdpMixerOut` carries the records; the build branch
passes `commitOf(...)` and writes `extraOut` under the spec's record-pool names.
`LinearStatePool.numHouseholder` sizes the spec's `recurrentRecordsType`
(`recordTokens * nhh`; conv records stay per token); `stateCommitType` documents the
serving-side count `(accepted + 1) * nhh` (the application itself lands with MTP, item 5).

Verified: `NemoChonkGdpCommittedTest` against a Double reference of the fork loop —
RECORDS writes the starting state at the target + one (k, kv, g) record per sub-step;
applying c records reproduces the state after c sub-steps (rollback to any boundary,
c = 1, nhh, te-1, te); a FINAL continuation with count = nhh resumes after one accepted
token. `PjrtNemoChonkGdpTest` committed case: device vs interpreter worst rel error
1.5e-8 over out/state/records. `HfNemoChonkGraphTest` gains the speculative record-sizing
assertion ((1+2 drafts)×3 = 9 rows). Snapshot ordering matters: the expanded op runs
(token, sub-step, head), so record idx = (t·nhh + j)·Hv + h.

## 2026-12-23 — DSA mixer emission (checklist item 2)

Semantics confirmed against the fork (`deepseek_v2.Indexer`, which the NemoChonk fork
reuses; `sdsa/attention.py`, `sdsa/prefill.py`): `q = wq_b(q_input_norm(x))` [4 heads ×
128], `k = k_norm(wk(x))` [128], `weights = weights_proj(x)` [4]; both norms are
**LayerNorms** (the checkpoint stores `.bias`; eps = dsa.norm_eps = 1e-6), no RoPE
(rope_dim = 0); score = Σ_h w·relu(q·k) with the weights scaled by
`softmax_scale·n_head_scale` = 128^-0.5 · 4^-0.5; token-level top-2048; sparse MQA
(1 KV head, scale = head_dim^-0.5) over the selected keys; o_proj. The fork's fused
paths quantize q/k to fp8/NVFP4 — the f32 host emission is the unquantized form (the
fp8 indexer/KV are items 4–5).

Two commits:
- **INDEXER_TOPK per-head weights** (91a94782): optional 5th operand `weights [R,H]`;
  score = scale·Σ_h w·relu(q·k) — the weight applies AFTER the relu (a fixture flips
  the kept token between the two orders). chunk=1 = token-level. Reference + both
  interpreters + the XLA form; the CUDA kernel sums uniformly so the weighted form
  stays XLA. Host + GB10 device parity vs the reference; Qwen4 fused-sparse regressions
  green.
- **The DSA emission**: the wide-residual branch's DSA mixer — LayerNorm'd indexer
  projections, per-token indexer keys written to `indexKeys$l` (KV_CACHE_WRITE), the
  weighted token-level INDEXER_TOPK (dense while context ≤ top_k), MQA PAGED_ATTENTION
  over the keep mask, o_proj. New parts DSA_Q_INPUT_NORM_BIAS / DSA_K_NORM_BIAS (roles,
  dims, slot names, Megatron leaves). `IndexerKeyPool.tokenLevel`: DSA layers keep
  indexKeys only (no chunkKeys); `toDecodeModelShape` collects them alongside Qwen4's
  indexer layers. Tests: HfNemoChonkDsaGraphTest (pool/signature, prefill/decode
  consistency, batch equivalence, slot reuse — top_k=4 over ctx 32 so selection runs)
  + PjrtNemoChonkDsaTest (device parity). The DSA+MoE refusal moved to item 3 (the MoE
  sublayer); the DSA mixer itself is wired.

## 2026-12-23 — Latent-MoE + dense squared-ReLU emission (checklist item 3)

The fork's `ShortcutMoELayer` forward (model.py) settled the sublayer order — it is NOT
"mixer then FFN": the routed MoE branch reads the BLOCK INPUT before the mixer writes
back ("routing never observes the mixer output"), via its own read logits
(`shortcut_moe_reader.read_logit` = SHORTCUT_MOE_READ) and norm (`shortcut_moe_pre_norm`
= SHORTCUT_MOE_PRE_NORM). The mixer reads/writes through the attention connection. The
SHARED branch reads AFTER the mixer write through the FFN connection
(`ffn_connection.reader` = WIDE_RES_FFN_READ, `ffn_norm` = POST_ATTENTION_LAYERNORM),
and the MoE output (routed + shared, a plain sum) writes through the FFN writer.

The latent MoE (moe/layer.py): the router reads the full hidden routed input; the
experts run in the latent space — `fc1_latent_proj` (down) → squared-ReLU clamped
experts (`relu2_no_mul`, clamp 16, logit-bias routing: topk(logits+bias), weights
sigmoid(logits) renormalized × routed_scale 3.16) → `fc2_norm` (RMSNorm on the expert
OUTPUT, eps = rms_norm_eps) → `fc2_latent_proj` (up). The shared expert is a gate-less
squared-ReLU MLP (mlp.py: `down(relu(clamp·tanh(up/clamp))²)`).

Checkpoint corrections: the shared expert's intermediate is **4096 = expertHiddenDim**,
not hiddenDim (the converter's `sharedIntermediate` fixed); the experts are MXFP4-packed
(`w1 [4096, 384]` = 768/2 bytes, `w2 [768, 2048]`), the shared/dense MXFP8 — the graph
emission takes dequantized f32 weights (the MXFP4→NVFP4 export conversion is item 5).

Plumbing: NemoChonk's plain router is NOT fused with the shared expert (`fusedGroups`
excludes LOGIT_BIAS routing — the Qwen3.5 moeIn fusion assumes a shared gate).
Dense-only layers have no mixer and no recurrent state, so they keep NO pools:
`DecodeModelShape.poollessLayers`, `DecodeGraphSpec.hasPools`, numPools/inputs/outputs
skip them, the build's pools list is nullable per layer.

Verified: the full 44-layer heterogeneous pattern builds (HfNemoChonkGraphTest);
HfNemoChonkMoeGraphTest — the latent/shortcut parts and staged dims, GDP+MoE and
GDP+dense prefill/decode consistency + batch equivalence; PjrtNemoChonkMoeGraphTest —
both graphs on the GB10 (MoE decode 8.9e-8 / prefill 1.3e-4; dense 6e-8 / 1.1e-4).
Batch incl. Qwen3.5 + maestro export: 48 green, skipped=0.

## 2026-12-23 — GPU lowering: squared-ReLU prefill (checklist item 4, StableHLO part)

The squared-ReLU experts now lower in ALL three unquantized forms, not just the
gathered decode form:
- **while-loop expander** (pairs > MOE_GATHER_PAIRS = 160, the prefill path): the tile's
  gateUp slice is up-only `[I, H]` (guWidth = I), the activation
  `relu(clamp·tanh(gu/clamp))²`; the per-channel scale row (int8/fp8 codes) scales the
  up projection as before.
- **ragged-dot** (`lowering = "ragged_dot"`, XLA:TPU's grouped matmul): same up-only
  width and activation over the padded sorted pairs.
- the NVFP4 kernel still computes silu(g)*u — refused by name (the MXFP4→NVFP4
  conversion + kernel activation is item 5).

DSA: the plain StableHLO forms (weighted INDEXER_TOPK at chunk=1 + PAGED_ATTENTION with
the per-token keep mask) verified at prefill scale — a 256-position context, top_k 16,
a 128-token prefill chunk (PjrtNemoChonkDsaTest.theDsaLayerScalesToAPrefillChunk).

### Fused CUDA paths (item 4 complete)

`tlaloc_indexer_topk` (triton/kernels/indexer.cu) carries the optional per-head weights
(`Shape.weights [R,H]`, applied AFTER the relu) in BOTH scorers — the f32 CUDA-core
ScoreKernel and the bf16 tensor-core ScoreKernelBf16 (the two rows' weights per warp).
The FFI handler accepts the 5th operand; the emitter's fused guard lifted (weights f32);
the DSA emission marks FUSED_KERNEL under cudaKernels. Rebuilt libtlaloc_kernels.so
(nvcc in the Triton container, sm_121a).

fp8 KV: the DSA layer runs with e4m3 KV pools (kvDtype = F8E4M3FN) — KV_CACHE_WRITE
clamps+rounds, PAGED_ATTENTION widens; device parity vs the interpreter. The indexer
keys stay f32 (the fp8 indexer quantization is item 5).

Verified: PjrtDsaIndexerTopkTest — the fused kernel's keep masks EXACT vs the reference
on the f32 scorer (mixed lengths, ties, negative weights, C=4096 fast select); the bf16
scorer (128 query rows) keeps the exact count and 99.2% mask overlap (bf16 rounds q/k,
so only near-ties at the threshold flip — a wrong weight order would flip most).
PjrtNemoChonkDsaTest fp8-KV case green; PjrtFusedSparseAttentionTest (Qwen4) regression
green. REMAINING (item 5): the fp8 indexer quantization + MXFP4→NVFP4 + MTP.

Verified: PjrtNemoChonkMoeTest prefill cases (64×4 = 256 pairs while-loop + ragged-dot;
128×2 the real model's chunk shape) on the GB10 against the interpreter; SwiGLU
regressions (MoeRaggedDotEmitTest, PjrtMoeExpertParallelTest, PjrtQwen4ExpOpsTest,
MoeWalkTest) green.

## 2026-12-23 — WEIGHT BINDING + FIRST SERVING (reduced model runs end to end)

The checkpoint binds to the graph (1318dc45): Megatron global names
(globalName hook + modelPrefix=""), the layer leaves (GDP/DSA incl. LayerNorm
biases/latent-MoE/dense ffn.ffn.w1/w2/wide-residual), resolveName remaps the
physical layer to the checkpoint's pattern-position index
(HfDecoderConfig.checkpointLayerIndices), quantFormat/dequantized recognize
MXFP4 (U8 e2m1 + ue8m0 weight_scale/32) and MXFP8 (e4m3 + ue8m0 qscale_weight/32),
nvfp4Named converts MXFP4 experts to NVFP4, expertParts resolves w1/w2,
verifyInventory accounts for qscale_weight, the 2-D GDP conv stages [K,C].
HfNemoChonkBindingTest: the real checkpoint's inventory maps every trunk role,
MXFP8 trunk + MXFP4 expert dequantize finite, conv stages, expert converts.

**FIRST SERVING**: a reduced 4-layer f32 export (HfServingExport, the generic
pipeline) → Triton repository → run_server.sh on the GB10 → READY in ~30 s →
triton/nemochonk_probe.py greedy-decodes 16 tokens: prefill 32.5 ms, decode
24.0 ms/step (41.7 tok/s), logits over the full 262144 vocab. The wide-residual
+ GDP + dense graphs compile and run; the KV/state pools and decode loop work.
(The 4-layer reduced output is not meaningful text — this validates the path.)

NEXT: the FULL 44-layer model needs quantized experts for memory (f32 experts
= 360 GB, bf16 = 180 GB — OOM; the ~60 GiB quantized form fits). FP8 per-channel
experts (~95 GB) reuse the existing quantized MOE_EXPERTS lowering IF it supports
squared-ReLU; NVFP4 (~50 GB) needs the squared-ReLU activation in the
tlaloc_moe_fp4 kernel (currently GLU-only). The latent-MoE emission must pass the
quantized operands (codes + scales) like moeMlp does.

RESOLVED (77c14fc6): FP8 experts work through the existing squared-ReLU lowering
(no new CUDA kernel). The latent-MoE emission passes codes+scales; fusedGroups
keeps the gate-less shared up standalone for LOGIT_BIAS; the quantized gateUp
scale is [E,I] (up-only). PjrtNemoChonkMoeFp8Test: device parity 6e-8 / 1.2e-4.
The full model exports with weightQuant=fp8, weightDType=bf16, kvDtype=fp8.

### Oracle path (item 7, researched)

The unpatched Mistral fork gates its MoE on SM10x (CuTe-DSL tcgen05) — fails on
GB10 sm_121. transformers 5.17 has no NemoChonk modeling and the checkpoint ships
no config.json/remote code. The viable oracle is the community recipe
**tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark**, which patches sm_121 onto the
Hopper/Humming route and is validated on this exact hardware (stock 58.1 GiB,
GSM8K-300 291/300, 1M needle PASS, 71.5 tok/s). It serves the experts MXFP4-packed
via Humming SM12x MoE (no NVFP4 requant), trunk MXFP8, pinned precompiled aarch64
cu132 wheels (sm_120 SASS runs on sm_121). `VARIANT=stock MTP=0` +
`eval/kl.py gen` (temperature 0, reasoning_effort low, return_token_ids) produces
reference greedy token ids. Gate tlaloc serving on identical ids (near-tie
divergences allowed, as qwen4_reduced_checks). Setup: clone + install.sh
(NEMO_HOME, MODEL_DIR → the existing checkpoint; image pull ~25 GB, 30-60 min);
the GPU must be idle (never co-run with tlaloc serving). Driver 580.126 vs the
recipe's 580.178 (same branch, low risk).

CONFIRMED WORKING: the recipe (VARIANT=stock MTP=0) loaded on the GB10 in ~4.5 min
(58.1 GiB, no SM121/driver/PTX errors; sm121a JIT cache). eval/kl.py gen produced
greedy reference ids for 5 chat-template prompts (reasoning_effort low, temp 0):
~/nemochonk-recipe/ref_tokens.json — [{prompt_ids, out_ids}], lengths
[20/62, 19/105, 23/44, 19/149, 19/88]. out_ids include reasoning tokens (the
model reasons; cannot be disabled); sanity-decoded coherent reasoning → correct
answers (Paris, H2O, Jupiter, "language…", "jumps over the lazy dog"). The
prompt_ids carry the Mistral chat template — feed them verbatim to tlaloc.
gate_fixture.json converts to the nemochonk_checks.py format. GPU freed after.

### Numerical debugging (2026-12-23, ongoing)

The full model SERVES end-to-end on the GB10 (READY ~160 s, generates tokens) but
the output is gibberish vs the oracle's coherent reasoning. Localization:
- host interpreter == serving EXACTLY (reduced-6 argmax 26903 @ 9.098 both) → the
  GPU lowering is faithful; the bug is graph assembly vs the fork, not lowering.
- GDP mixer matches a standalone PyTorch reference (fork semantics, real layer-0
  weights, harness/python/nemochonk/gdp_ref_mine.py) to 5.7e-7 → GDP CORRECT.
- a 5-layer GDP+dense PyTorch reference (nemo_full_ref.py) matches the host
  interpreter (26903) → GDP+dense+wide-residual assembly CORRECT; reduced-model
  gibberish is expected for a truncation.
- bf16+fp8 quantization matches f32 (26903 @ 9.134 vs 9.098) → quantization NOT
  the bug.
- MoE routing (MoeWalk logit-bias: select logits+bias, weigh unbiased sigmoid,
  renorm × routed_scale) and the latent norm placement (on the expert OUTPUT,
  the fork's fc2_norm) match the fork → MoE CORRECT.
=> the bug is in the DSA path (indexer + token-level top-k + sparse MQA), the
only component not yet numerically verified against the fork; the full model has
8 DSA layers (the reduced-6 has 1, whose contribution is small). NEXT: build a
PyTorch DSA reference (moe_ref.py pattern) for layer 5 and diff the DSA emission;
suspects are the indexer score scaling, the keep-mask→PAGED_ATTENTION wiring, or
the MQA scale. Diagnostic tests: HfNemoChonkReducedLogitsTest, HfNemoChonkGdpRefTest.

### Full-model serving (in progress)

The full 44-layer FP8 artifact (92.7 GB, 1232 weights, decode+prefill) exports
via the generic pipeline. First serve hit a bf16/f32 StableHLO type mismatch on
the wide-residual [3] logits (weightDType=bf16 stages them bf16; the ops compute
f32) — fixed by widening the logits (wideF32, 0ff125fe). Serving on port 8010
(the oracle recipe's host-network container holds 8000). Disk filled once (the
stale Triton repository's hard-links kept the deleted artifact's blocks alive);
cleared. Memory: ~93 GB weights + a small PJRT pool (fraction 0.06) on the 128 GB
GB10; the recipe's MXFP4 form is lighter (58 GiB) — NVFP4 experts (~50 GB) are the
fallback if FP8 is too tight, needing the squared-ReLU NVFP4 kernel (item 5).

## 2026-12-23 — MXFP4→NVFP4 conversion (item 5a) + MTP design (item 5b, scoped)

`Mxfp4` (ir/inference): the OCP MX unpack of the routed experts — two e2m1 codes
per byte (EVEN element low nibble), ue8m0 scale `2^(b-127)` per group of 32 along
the last axis; `toNvfp4` dequantizes to f32 and rounds through `Nvfp4Quantizer`
(block-16 e4m3 + tensor scale). Verified against the fork's
`dequantize_mxfp4_e8m0` in torch on a real expert (torch == pure python == the
Kotlin independent reference, all 3.1M values). The expert scale tensors are
`experts.N.w{1,2}.weight_scale` (NOT `.qscale_weight` — that suffix is the
MXFP8 trunk/shared/dense scales).

### MTP wiring design (item 5b — the next focused chunk)

Checkpoint MTP (verified): `mtp_layers.0` is ONE full **DSA+MoE** layer (indexer,
wq/wk/wv/wo, gate, latent down/norm/up, 512 experts, shared experts,
shortcut_moe_pre_norm) with a **PLAIN residual** (the fork's
`NemotronShortcutMoEAttentionLayer`: `h = h + attn(norm(h)); h = h + moe(norm(h))`,
no wide streams, no shortcut_moe_reader/ffn_connection). Plus `mtp_linear`
[hidden, 2·hidden] (concat of normed embedding + normed hidden → hidden),
`mtp_norm_e`/`mtp_norm_h` (the two input RMSNorms), `mtp_norm` (output norm).
`mtp.depth = 3` → 3 draft tokens via 3 autoregressive passes through the one layer.

The machinery (HfDecoderGraph.speculativeTail) already loops `mtpHead` k times
(the draft loop feeds `drafts.last()` back), so k=3 needs no loop change. The work:

1. **Residual-style assumption**: `mtpRoles` uses `MtpPart.of(gated =
   config.gatedResidual != null)` and `mtpLayerSpec` hardcodes Qwen3.5's
   (qkNorm/queryGate, gated+indexer). NemoChonk breaks the assumption: wide-residual
   TRUNK but plain-residual MTP. Add a config flag (e.g. `mtpPlainResidual`, set by
   the converter) so `mtpRoles` uses `MtpPart.of(false)` (FC, PRE_FC_NORM_EMBEDDING,
   PRE_FC_NORM_HIDDEN, NORM) and `mtpLayerSpec` = DSA+MOE, rope=false, plain.
2. **mtpHead third path**: plain residual + DSA mixer (the item-2 emission: LayerNorm'd
   indexer, weighted token-level top-k, sparse MQA) + latent MoE (the item-3 emission),
   `h + update` writes. The existing gr==null path uses plain `attention()` + `mlp()`
   (SwiGLU) — neither fits DSA/latent-MoE.
3. **speculativeTail trunk readout**: the `hc`/final-mix for gr!=null uses
   `gatedMix(streams, Mixer...)` — NemoChonk has no Mixer weights; use the
   WideResidualReadout (item 1) instead.
4. **MTP DSA pools**: the MTP layer keeps key/value + indexKeys (token-level, no
   chunkKeys) — extend `mtpPools` (currently key/value + indexer keys/chunks for
   Qwen4) with the DSA shape.
5. **Converter + Megatron names**: mtpLayers=1; map mtp_linear→Mtp(FC),
   mtp_norm_e/h→PRE_FC_NORM_*, mtp_norm→Mtp(NORM), mtp_layers.0.*→MtpLayer parts
   (the DSA/MoE leaves already exist).
6. **Serving-side GDP record count**: under speculation the trunk GDP layers'
   `stateCommit.count` is `(accepted + 1) * numHouseholder` (the records span
   sub-steps, item 1); the conv records stay `accepted + 1`. The serving loop
   (maestro) computes this — graph-side commitOf is already wired.
7. **Tests**: host + device speculative parity on a tiny NemoChonk fixture
   (GDP trunk + DSA+MoE MTP), the Qwen3.5/Qwen4 speculation regressions
   (HfQwen35MtpTest is hours-long — run targeted).

NOTE: MTP is a serving PERF optimization, not a correctness blocker — the model
serves with mtpDraftTokens=0. The serving-critical remainder of item 5 is the
NVFP4 squared-ReLU kernel activation + wiring Mxfp4.toNvfp4 into the export
binding (item 8); MTP is the speculation payoff on top.

### Graph emission design (the next build)
The graph reads weights via `weightSlotSources(config)` → `DecoderWeightRole.Layer(l, part)`
→ `family.leaf(part)`. For NemoChonk:
1. **`HfDecoderNames.roles(config)`** must emit, per physical layer kind, its parts:
   GDP-only → GDP mixer parts + wide-residual attn read/write/retention; GDP+MoE → those +
   MoE (router/bias, up-only experts, latent down/up/norm, shared, shortcut) + ffn wide-res;
   DSA+MoE → DSA indexer + sparse-MQA proj + MoE + wide-res; dense → squared-ReLU FFN + wide-res.
   The stacked experts (`experts.E.w1/w2`) need the fused-group/stacked staging the MoE
   families use; the Megatron names come from `NemoChonkNames`.
2. **Layer emission** (a NemoChonk branch in `HfDecoderGraph`): wide-residual reader
   (read_logit mix of the 3 streams) → norm → mixer (GDP `gatedDeltaProduct` + conv/decay/
   beta/l2norm/output-gate, or DSA `dsaIndexScores` + top-2048 + sparse MQA) → writer
   (write_logit + retention forget) → optional MoE/FFN sublayer (latent down → squared-ReLU
   `MOE_EXPERTS` → latent norm/up + shared + shortcut) → writer. Mixer-only / mlp-only layers
   skip the absent sublayer (`MlpKind.NONE` / `TokenMixer.NONE`).
3. **State pools**: GDP recurrent + conv state per layer (the GDN pools), DSA KV latents +
   indexer keys; speculation commit/records over the GDP sub-steps.
4. Then squared-ReLU prefill lowering (while-loop/ragged) + DSA GPU lowering; MXFP4→NVFP4;
   MTP; oracle (mistral_common 2.0) + serving gate + perf/quality certs + supported-model lists.