# Budget-Constrained Parent-Context Review for Hate Speech Moderation

Research artifact for **Using Parent Comments to Review LLM Hate Speech Decisions: Strategies and Error Trade-offs under a Fixed Budget**.

- [English manuscript](paper/manuscript-en.pdf) and [Chinese manuscript](paper/manuscript-zh.pdf)
- [English LaTeX](paper/english) and [Chinese LaTeX](paper/chinese)
- [Reproduction instructions](reproduction/README.md)
- [Archived aggregate results](d2_experiment/results)

A target comment receives an initial moderation decision without the parent. Three policies then allocate the same number of additional calls to comments that can be reviewed with their parent. The policies rank examples by low margin, predicted flip probability, or predicted net gain using the initial action.

In CAD at 5% coverage, the initial-action policy yields 1.002, 0.706, and 0.387 extra net corrections per 100 targets over the low-margin policy for Qwen2.5, Ministral 3, and Gemma 4, respectively, under equal error costs after threshold alignment. Olmo 3 yields -0.046, with an interval spanning zero. Gains can disappear as missed positive cases become costlier. The matched-parent control checks when true and matched wrong parents lead to different outcomes.

## Verify the main tables without a GPU

Use Python 3.10 or 3.11. From the repository root:

```sh
python -m pip install -r reproduction/requirements-cpu.txt
python d2_experiment/replay_public.py
```

This refits the numeric routing models on the archived training folds, replays the three selection policies at 5%, 10%, and 25%, and checks 5,000-resample grouped intervals against the stored results. It also verifies the full-parent transition counts and the two CAD matched-parent controls. The scores use synthetic ranks and group numbers. No Reddit text, original source identifiers, model weights, or server logs are needed for this verification.

The [full pipeline](reproduction/README.md) downloads the upstream inputs to rerun data preparation and model inference. Checkpoint availability and access are governed by their providers. The original corpora contain abusive language.

For attribution and dataset details, see the references in the manuscript and [source notes](paper/references-zh.md).
