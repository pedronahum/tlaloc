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

## Next (Phase 1)

- params.json → NemoChonk config parse + Megatron→tlaloc name map (Kotlin, ir).
- tekken v15 tokenizer + Mistral chat template + output parser.
- GDP Householder reference study + tiny-fixture parity (the gating item).