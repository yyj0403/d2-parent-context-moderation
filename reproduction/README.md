For the 2026-12-06 paper update, see the [numeric follow-up instructions](followup/README.md).

# Reproduction

## CPU verification from published scores

Use Python 3.10 or 3.11 and install [the pinned CPU dependencies](requirements-cpu.txt). The analysis used NumPy 1.24.1 and scikit-learn 1.7.2. Newer NumPy releases can reorder ties when rebuilding the CAD folds. The numeric bundle already contains the frozen fold assignments.

From the repository root:

```sh
python -m pip install -r reproduction/requirements-cpu.txt
python d2_experiment/replay_public.py --output reproduction/replayed-main.json
```

The script checks overall and per-class transitions, flip AUROC, fixed-budget policy comparisons and weighted errors, paired 95% bootstrap intervals, and both CAD matched-parent controls against the published aggregates. The 5% headline is per 100 targets at 655 additional CAD calls. The corpus includes 13,179 CAD targets, 3,835 Gold development targets and 915 Gold confirmation targets.

The [numeric bundle](paired-scores.npz) stores margins, class codes, fold and group assignments, the binary reference-expression feature, truncation flags and matched-parent actions. Original identifiers are replaced by synthetic numbers. Label 0 is hate or identity-directed attack, 1 is neutral, and 2 is counter speech. C0 is the target alone, C1 uses its direct parent, and C2 uses a matched parent from another group. The Qwen masking and text-based diagnostics require the original inputs.

## Re-run the experiment from source

Run the following commands from the `d2_experiment` directory. The project uses relative paths.

### Inputs and runtime

```sh
cd d2_experiment
python prepare_data.py
```

The script downloads the fixed Gold files, Cornell's CAD ZIP and HurtLex English 1.2, checks their SHA-256 hashes and reconstructs the Gold and CAD pairs. The datasets contain abusive text. See the upstream documentation for [Gold](https://github.com/xinchenyu/counter_context/tree/5ffc513a5d57bb52044dcd97f654148f26e651fc/data/gold), [CAD](https://convokit.cornell.edu/documentation/cad.html) and [HurtLex](https://github.com/valeriobasile/hurtlex).

The archived inference used Linux, an RTX 4090 D, PyTorch 2.6.0+cu124, BF16 and a 4,096-token input cap. Set up one environment with Transformers 4.51.3 for Qwen and one with Transformers 5.7.0 for Ministral, Olmo and Gemma. Install the CPU requirements in both, the CUDA build of PyTorch, Transformers and its tokenizer dependencies, and Hugging Face Hub. The [model manifest](model-manifest.json) records model repositories, revisions and file digests. Fetch pinned checkpoints with:

```sh
python prepare_models.py qwen
python prepare_models.py ministral
python prepare_models.py olmo
python prepare_models.py gemma4
```

Authenticate through Hugging Face if a checkpoint requires acceptance of upstream terms. Checkpoints require substantial disk space. The paper specifies the scoring batches and label-token probes. Decisions near zero margin can vary by hardware or batch settings.

### Inference and replay

In the Qwen environment:

```sh
python run.py probe
python run.py dev
python analyze.py dev
python run.py confirm
python analyze.py confirm
python run.py cad
python analyze.py cad
python mechanism.py freeze
python mechanism.py score
python mechanism.py summarize
python mechanism_lexicon_audit.py
```

Keep the frozen match assignments for the Ministral control. In the newer Transformers environment:

```sh
python run_ministral.py probe --model ministral
python run_ministral.py dev --model ministral
python analyze.py dev --model ministral --replicate-branch B
python run_ministral.py confirm --model ministral
python analyze.py confirm --model ministral
python run_ministral.py cad --model ministral
python analyze.py cad --model ministral
python olmo_extension.py probe
python olmo_extension.py dev
python olmo_extension.py confirm
python olmo_extension.py cad
python gemma_extension.py model/gemma4
python ministral_parent_replication.py
```

Once scoring is complete, rerun the policy and direction analyses:

```sh
python budget_action_ablation.py --model qwen --model ministral --model olmo --model gemma4 --output ../reproduction/replayed-gpu-scores.json
python direction_analysis.py --output direction_rerun.json
```

Regenerate the figures from the archival JSON with `python d2_experiment/plot_d2_summary.py` at the repository root and with Matplotlib installed. Use `--font` if no Chinese-capable system font is detected. For manuscript build instructions, see [English](../paper/english) and [Chinese](../paper/chinese).

CPU verification exercises the numeric analysis from the archived scores. The GPU recipe describes how to generate fresh scores.
