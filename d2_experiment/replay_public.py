"""Recompute and check the paper's main tables using the public numeric scores."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from analyze import LABEL_NAMES, Paired, measure
from budget_action_ablation import summarize_replay
from export_public_scores import MODELS, STAGES
from mechanism import bootstrap_gain

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
NUMERIC = HERE.parent / "reproduction" / "paired-scores.npz"


def paired(arrays, model, stage):
    before = arrays[f"{model}_{stage}_C0_margin"]
    after = arrays[f"{model}_{stage}_C1_margin"]
    return Paired(
        ids=arrays[f"{stage}_rank"], groups=arrays[f"{stage}_group"], labels=arrays[f"{stage}_label"],
        before=before > 0, after=after > 0, margin=before, margin_after=after,
        cue=arrays[f"{stage}_cue"], lengths=np.zeros(len(before), dtype=int),
        question=np.zeros(len(before), dtype=bool), truncated=arrays[f"{model}_{stage}_C1_truncated"],
    )


def matches(arrays, model):
    labels = arrays[f"{model}_matched_label"]
    groups = arrays[f"{model}_matched_group"]
    errors = {c: arrays[f"{model}_matched_{c}"] != (labels == 0) for c in ("C0", "C1", "C2")}
    out = {}
    for new, old in (("C1", "C0"), ("C2", "C0"), ("C1", "C2")):
        gain = errors[old].astype(int) - errors[new].astype(int)
        neutral = labels == 1
        out[f"{new}_vs_{old}"] = {
            "repair": int((gain == 1).sum()),
            "regression": int((gain == -1).sum()),
            "net_per100": float(100 * gain.mean()),
            "ci95": bootstrap_gain(gain, groups),
            "neutral_false_blocks": [int(errors[c][neutral].sum()) for c in (old, new)],
        }
    return out


def same(observed, expected, key=""):
    if isinstance(observed, dict):
        assert observed.keys() == expected.keys(), key
        for name, value in observed.items():
            same(value, expected[name], f"{key}/{name}")
        return
    if isinstance(observed, list):
        assert len(observed) == len(expected), key
        for index, (a, b) in enumerate(zip(observed, expected, strict=True)):
            same(a, b, f"{key}/{index}")
        return
    if isinstance(observed, float):
        assert np.isclose(observed, expected, rtol=1e-10, atol=1e-10), (key, observed, expected)
    else:
        assert observed == expected, (key, observed, expected)


def read_result(name):
    with (RESULTS / f"{name}.json").open(encoding="utf-8") as f:
        return json.load(f)


def replay(arrays):
    expected = read_result("fourth_round_action_replay")["models"]
    expected.update(read_result("fourth_round_gemma_replay")["models"])
    models = {}
    for model in MODELS:
        models[model] = {}
        for stage in STAGES:
            data = paired(arrays, model, stage)
            scores = {"overall": measure(data), "by_label": {
                name: measure(data.subset(data.labels == label)) for label, name in enumerate(LABEL_NAMES)
            }}
            if stage in ("dev", "cad"):
                scores["replay"] = summarize_replay(data, None, arrays[f"{stage}_fold"])
            same(scores, expected[model][stage], f"{model}/{stage}")
            models[model][stage] = scores
        effect = models[model]["cad"]["replay"]["budget"]["aligned"]["5"]["comparisons"]["action_gain_vs_low"]
        print(f"{model:10s} CAD 5% Action vs Margin: {effect['per100_by_cost']['1']['value']:+.3f} per 100")
    controls = {}
    for model in ("qwen", "ministral"):
        observed = matches(arrays, model)
        report = read_result("mechanism_summary")["cad"] if model == "qwen" else read_result("fourth_round_ministral_parent")
        for contrast, values in observed.items():
            ref = report[contrast]
            same({k: values[k] for k in ("repair", "regression", "net_per100", "ci95")},
                 {k: ref[k] for k in ("repair", "regression", "net_per100", "ci95")}, f"{model}/{contrast}")
            names = ("earlier_error", "later_error") if model == "qwen" else ("errors_before", "errors_after")
            same(values["neutral_false_blocks"], [ref["by_label"]["neutral"][k] for k in names], f"{model}/{contrast}/neutral")
        controls[model] = observed
        print(f"{model:10s} CAD matched C1 vs C2:  {observed['C1_vs_C2']['net_per100']:+.3f} per 100")
    return {"models": models, "matched_parent_controls": controls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="optional JSON path for recomputed results")
    args = parser.parse_args()
    with np.load(NUMERIC, allow_pickle=False) as arrays, threadpool_limits(limits=1):
        results = replay(arrays)
    if args.output is not None:
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Verified all four model replays and both matched-parent controls.")


if __name__ == "__main__":
    main()
