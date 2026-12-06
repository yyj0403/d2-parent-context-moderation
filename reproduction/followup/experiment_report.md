# Consolidated Experiment Report (Active)

- **Project**: `202611_ParentContextAudit`
- **Raw Archive Provenance**: `03_experiments/raw_archive/d2_experiment/` (private project archive; 256,510 archived condition scores across 4 main rounds + 2 filler batches; cross-environment replay verified within $10^{-12}$ between Python 3.10.8 and 3.11.9).
- **Condition Mapping**:
  - `No-Parent (None)` = internal `C0`
  - `True-Parent (True)` = internal `C1`
  - `Wrong-Parent (Swap)` = internal `C2`
  - `Neutral-Filler (Filler)` = internal `C4`
  - (`C3` = earlier lexicon-masking probe omitted from main study)

## 1. Corpora & Splits

- **Gold** (Yu et al., 2022): 4,751 released pairs grouped into connected components by normalized target/parent text, minus 1 dev near-duplicate → **3,835 dev** (2,960 groups, 5 folds) + **915 held-out confirmation** (722 groups).
- **CAD** (Vidgen et al., 2021 via ConvoKit): **13,179 targets** across 1,005 threads (1,243 positive / 11,782 neutral [89.4%] / 154 counter speech; 5 thread-level folds); **12,246 matched targets** (6,123 reciprocal cross-thread donor swaps). Label verification against authors' v1.1: 13,048 budget / 12,128 matched strictly single-label targets.

## 2. Key Verified Findings by Experiment Branch

### Branch A — Neutral-Filler Controls & Matched-Flip Diagnostics (610-item frozen lists/model)
- Source: `historical_c4_effects.json` and `c4_diagnostic.json and shared_workpoint.json`.
- Exact 0-token difference between `Filler` and `True` on all 610 items per model.
- Equal-cost `Filler - None` (per 100 matched targets, 95% CI):
  - Qwen2.5: `+0.449 [+0.283, +0.615]` (121 flips; 106 unblocks / 15 new blocks)
  - Ministral 3: `+0.694 [+0.466, +0.922]` (195 flips; 185 unblocks / 10 new blocks)
  - Gemma 4: `+0.539 [+0.248, +0.823]` (250 flips; 248 unblocks / 2 new blocks)
  - Olmo 3: `+0.016 [-0.069, +0.101]` (30 flips; 26 among 75 initial blocks)
- `Filler - True`: Qwen2.5 `-0.457 [-0.731, -0.196]` (56 fewer net corrections); Ministral 3 `+0.033 [-0.196, +0.271]`; Gemma 4 `+0.180 [-0.065, +0.435]`; Olmo 3 `+0.090 [-0.009, +0.199]` (31/610 item disagreements).
- Post-hoc `Filler - Near-threshold` (ConvoKit labels, conditioning on observed per-fold/action flip counts): all four 95% CIs include 0 (Qwen2.5 `+0.180 [-0.025, +0.384]`; Ministral 3 `+0.082 [-0.136, +0.300]`; Gemma 4 `+0.082 [-0.149, +0.321]`; Olmo 3 `+0.082 [0.000, +0.170]`, where Filler is `+2` items vs. Near-threshold `-8` items).
- Logit–flip dissociation on Qwen2.5: median $\Delta m = +2.75$ (toward block), yet discrete flips are 106 unblocks vs. 15 new blocks.

### Branch B — Flip Predictability & Fixed-Budget Routing
- Flip AUROC from $|m_{0i}|$: `0.876`–`0.941` across all 4 models on Gold dev and CAD.
- Gold 25% prespecified two-feature net-gain ranker (957 calls):
  - Qwen2.5: `-0.443 [-0.842, +0.132]` vs. Low Conf.; `+0.495 [-0.336, +1.359]` vs. zero-call `None` (142 vs. 123).
  - Ministral 3: `+0.078 [-0.413, +0.558]` vs. Low Conf.; `+0.183 [-0.503, +0.881]` vs. zero-call `None` (92 vs. 85).
- CAD 5% (655 calls, equal cost): `Action - Block First` is within `0.008` per 100 across Qwen2.5, Ministral 3, and Gemma 4 (100% of calls go to initial blocks). At miss cost $k=3$, `Action - Low Conf.` turns negative across all four models.

### Branch C — Shared Cost-Tuned First-Pass Threshold (CAD 5%, Strict Inner/Outer CV)
- Source: `c4_diagnostic.json and shared_workpoint.json`.
- Across 16 cells (4 models × $k \in \{1, 2, 3, 5\}$), 15/16 unadjusted 95% CIs for `Nested - Zero-call None` span 0.
- Sole unadjusted positive cell: Ministral 3 at $k=5$ (`+0.561 [+0.041, +1.079]`, FN `542 -> 519`, FP `1,337 -> 1,378`, 74 weighted errors saved), whose 16-comparison Bonferroni 95% CI spans 0 (`[-0.194, +1.384]`). Fixed policy at same cell: `-0.152 [-0.834, +0.498]`.
- Verified under authors' CAD v1.1 full (`+0.561`) and strictly single-label (`+0.567`) cohorts.
