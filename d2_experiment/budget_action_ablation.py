"""Measure the paired budget increment from adding first-pass actions to flip risk."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import analyze
import direction_analysis as analysis
import run


POLICIES = ("c0", "low", "flip", "action_gain")
COMPARISONS = (("flip", "low"), ("action_gain", "flip"), ("action_gain", "low"),
               ("action_gain", "c0"))
COST_RATIOS = (1, 2, 3, 5)


def paired_stage(folder, stage):
    path = run.DATA / ("sealed/confirm.jsonl" if stage == "confirm" else f"{stage}.jsonl")
    rows = run.read_rows(path)
    data = analyze.load_paired(folder, stage, "P1", rows)
    assert len(data.ids) == analysis.EXPECTED[stage]
    return data, np.array([row["target"] for row in rows])


def summarize_replay(data, texts, fold_ids):
    indices = list(analysis.slices(data, fold_ids))
    records = []
    fold_summary = []
    for held in indices:
        train, test = data.subset(~held), data.subset(held)
        train_text = texts[~held] if texts is not None else None
        held_text = texts[held] if texts is not None else None
        raw = analysis.scores(train, train_text, test, held_text)
        levels, masks, diagnostics = analysis.budget_fold(test, raw, train, train_text, held_text)
        records.append((levels, masks))
        fold_summary.append(diagnostics["alignment"])

    groups = np.concatenate([data.groups[held] for held in indices])
    labels = np.concatenate([data.labels[held] for held in indices])
    before = np.concatenate([data.before[held] for held in indices])
    positive = labels == 0
    columns, budgets, auc = {}, {}, {}
    for mode in ("raw", "aligned"):
        test = [levels[mode][0] for levels, _ in records]
        gain = np.concatenate([fold.gain for fold in test])
        events = np.concatenate([fold.flip for fold in test])
        predictions = {key: np.concatenate([levels[mode][1][key] for levels, _ in records])
                       for key in ("low", "flip", "action")}
        auc[mode] = {
            "margin_flip": float(roc_auc_score(events, predictions["low"])),
            "model_flip": float(roc_auc_score(events, predictions["flip"])),
            "action_direction": float(roc_auc_score(gain[events] == 1, predictions["action"][events])),
            "flips": int(events.sum()),
        }
        budgets[mode] = {}
        for budget in map(str, analysis.BUDGETS):
            selected = {"c0": np.zeros(len(gain), dtype=bool)}
            selected.update({policy: np.concatenate([masks[mode][budget][policy] for _, masks in records])
                             for policy in POLICIES[1:]})
            assert len({int(selected[policy].sum()) for policy in POLICIES[1:]}) == 1
            gains = {policy: gain * mask for policy, mask in selected.items()}
            effects = {}
            for new, base in COMPARISONS:
                difference = gains[new] - gains[base]
                key = f"{new}_vs_{base}"
                prefix = f"{mode}.{budget}.{key}"
                effects[key] = {
                    "false_positive_removed": int(difference[~positive].sum()),
                    "false_negative_added": -int(difference[positive].sum()),
                    "neutral_false_positive_removed": int(difference[labels == 1].sum()),
                    "counter_false_positive_removed": int(difference[labels == 2].sum()),
                    "net_corrected": int(difference.sum()),
                    "overlap": int((selected[new] & selected[base]).sum()),
                }
                for ratio in COST_RATIOS:
                    columns[f"{prefix}.{ratio}"] = difference * np.where(positive, ratio, 1)
            budgets[mode][budget] = {
                "calls": int(selected["action_gain"].sum()),
                "c0_blocked": int(before.sum()),
                "selected_c0_blocked": {policy: int((mask & before).sum()) for policy, mask in selected.items()},
                "comparisons": effects,
            }
    intervals = analysis.group_intervals(groups, columns)
    for mode, by_budget in budgets.items():
        for budget, entry in by_budget.items():
            for key, effect in entry["comparisons"].items():
                effect["per100_by_cost"] = {
                    str(ratio): intervals[f"{mode}.{budget}.{key}.{ratio}"] for ratio in COST_RATIOS
                }
    return {"counts": analysis.counts(data), "folds": fold_summary, "auc": auc, "budget": budgets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*analysis.MODELS, "gemma4"), action="append", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    reference, _, fold_ids, input_hashes = analysis.read_experiment()
    all_models = {}
    for model in args.model:
        folder = run.OUTPUT / model
        results = {}
        for stage in ("dev", "confirm", "cad"):
            data, texts = paired_stage(folder, stage)
            assert np.array_equal(data.ids, reference["qwen"][stage].ids)
            for condition in ("C0", "C1"):
                path = folder / f"{stage}_P1_{condition}.jsonl"
                input_hashes[str(path)] = run.fingerprint(path.read_bytes())
            results[stage] = {"overall": analyze.measure(data), "by_label": {
                name: analyze.measure(data.subset(data.labels == label))
                for label, name in enumerate(analyze.LABEL_NAMES)
            }}
            if stage in fold_ids:
                results[stage]["replay"] = summarize_replay(data, texts, fold_ids[stage])
            print(f"{model} {stage} n={len(data.ids)}", flush=True)
        all_models[model] = results
    run.write_json(args.output, {"models": all_models, "bootstrap_repeats": analysis.REPEATS,
                                 "input_sha256": input_hashes})


if __name__ == "__main__":
    main()
