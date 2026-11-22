"""Read-only follow-up checks on the stored D2 results."""

import argparse
import json
import numpy as np

from analyze import load_paired, measure
from run import DATA, OUTPUT, read_rows, write_json


def stage_data(folder, stage):
    source = DATA / ("sealed/confirm.jsonl" if stage == "confirm" else f"{stage}.jsonl")
    return load_paired(folder, stage, "P1", read_rows(source))


def matched_threshold(training):
    scores = np.sort(training.margin_after)
    values = np.unique(np.r_[np.nextafter(scores[0], -np.inf), scores])
    blocking_counts = len(scores) - np.searchsorted(scores, values, side="right")
    gap = np.abs(blocking_counts - training.before.sum())
    return float(values[np.lexsort((values, np.abs(values), gap))[0]])


def measure_equal_blocking(training, data, fold_by_id, cohorts):
    after = np.zeros(len(data.ids), dtype=bool)
    thresholds = []
    for fold in cohorts:
        if fold is None:
            fit, held = training, np.ones(len(data.ids), dtype=bool)
        else:
            fit = training.subset([fold_by_id[idx] != fold for idx in training.ids])
            held = np.array([fold_by_id[idx] == fold for idx in data.ids])
        threshold = matched_threshold(fit)
        after[held] = data.margin_after[held] > threshold
        thresholds.append(threshold)
    gold = data.labels == 0
    gain = (data.before != gold).astype(int) - (after != gold).astype(int)
    return {
        "thresholds_c1": thresholds,
        "blocked_before": int(data.before.sum()),
        "blocked_raw_c1": int(data.after.sum()),
        "blocked_matched_c1": int(after.sum()),
        "repair": int((gain == 1).sum()),
        "regression": int((gain == -1).sum()),
        "net_per100": float(100 * gain.mean()),
    }


def token_account(folder, stage, selection):
    scores = {}
    for cond in ("C0", "C1"):
        records = read_rows(folder / f"{stage}_P1_{cond}.jsonl")
        scores[cond] = {r["idx"]: r["tokens"] for r in records}
    first = sum(scores["C0"].values())
    direct = sum(scores["C1"].values())
    by_strategy = {}
    for key in selection[0]["selected"]:
        selected = [row["id"] for row in selection if row["selected"][key]]
        selected_tokens = sum(scores["C1"][idx] for idx in selected)
        by_strategy[key] = {"extra_calls": len(selected), "total_tokens": first + selected_tokens}
    return {"C0_total": first, "C1_direct_total": direct, "strategies": by_strategy}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("qwen", "ministral"), required=True)
    args = parser.parse_args()
    folder = OUTPUT / args.model
    training = stage_data(folder, "dev")
    result = {"method": "secondary descriptive sensitivity based on a C1 threshold matched to the C0 block rate on Gold development"}
    for stage in ("dev", "confirm", "cad"):
        if not (folder / f"{stage}_done.json").exists():
            continue
        data = training if stage == "dev" else stage_data(folder, stage)
        selection = read_rows(folder / f"{stage}_selection_25.jsonl")
        fold_by_id = {r["id"]: r["fold"] for r in selection}
        folds = sorted(set(fold_by_id.values()))
        result[stage] = {
            "tokens": token_account(folder, stage, selection),
            "absolute_margin_at_most_1": int((np.minimum(np.abs(data.margin), np.abs(data.margin_after)) <= 1).sum()),
            "equal_blocking_sensitivity": measure_equal_blocking(
                training, data, fold_by_id, folds if stage == "dev" and len(folds) > 1 else [None]
            ),
        }
    other = OUTPUT / ("ministral" if args.model == "qwen" else "qwen")
    if (folder / "confirm_done.json").exists() and (other / "confirm_done.json").exists():
        first, second = stage_data(folder, "confirm"), stage_data(other, "confirm")
        common = sorted(set(first.ids) & set(second.ids))
        def subset(data):
            offsets = {idx: i for i, idx in enumerate(data.ids)}
            return data.subset([offsets[idx] for idx in common])
        first, second = subset(first), subset(second)
        assert np.array_equal(first.ids, second.ids)
        result["shared_confirmation"] = {
            args.model: measure(first), other.name: measure(second),
            "shared_n": len(common),
            "same_g": int((first.gain == second.gain).sum()),
            "both_repair": int(((first.gain == 1) & (second.gain == 1)).sum()),
            "both_regression": int(((first.gain == -1) & (second.gain == -1)).sum()),
        }
    write_json(folder / "diagnostics.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
