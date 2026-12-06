# Four-model follow-up reproduction

Use the pinned [CPU environment](../requirements-cpu.txt). From the repository root run `python d2_experiment/replay_followup.py`. The command reads the original `reproduction/paired-scores.npz` and the inputs in this directory.

| Artifact | Scope |
| --- | --- |
| `c4_numeric.npz` | Four frozen 610-item lists. H/N logits and token counts in C0, C1, C2, C4 order. Randomised synthetic keys are consistent across model lists; row order preserves tie order. Includes integer groups, folds, labels, the original C0 action, and matched-pool thread sizes. |
| `c4_diagnostic.json` | Matched-flip diagnostic using ConvoKit labels. |
| `historical_c4_effects.json` | Earlier paired input-arm comparisons with thread intervals. |
| `shared_workpoint.json` | The 655-call shared-threshold replay, inner and outer fitting records, and three label scopes. |
| `workpoint_predictions.npz` | Frozen policy actions, selected masks and aligned numeric label scopes. |
| `archived_unshared_workpoint.json` | Earlier replay and the single-pass threshold reference. |
| `protocol.json` | Comparison scopes, frozen rules, and bootstrap details. |
| `SHA256SUMS` | SHA-256 digests for local integrity checks. |

The C4 replay starts with frozen lists. List reconstruction from historical full-corpus outputs is a separate step described in the paper. The workpoint replay starts with numerical margins and frozen folds. It refits the policies and verifies each selection mask and action, then checks the archived points and intervals. Author-label sensitivity uses the frozen aligned label arrays.

See the [consolidated report](experiment_report.md) and [dataset and checkpoint provenance](../README.md). The public package contains de-identified numeric materials. Original Reddit texts, source identifiers, model weights, and server logs remain with the private research archive or upstream providers.
