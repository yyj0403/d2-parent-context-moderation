"""Report a comparable model-by-corpus matrix from stored P1 scores."""

import json

import numpy as np

from analyze import predict, train_parameters
from diagnostics import stage_data
from run import OUTPUT, read_rows
from supplemental_analysis import auc_components, auc_inputs, group_bootstrap, save_ci


MODELS = ("qwen", "ministral", "olmo")
STAGES = ("dev", "confirm", "cad")
BOOTSTRAPS = 5000
SEED = 20261124


def aucs(data, folds, supplied):
    margin = -np.abs(data.margin)
    outcomes = {"flip_low": (np.ones(len(data.ids), dtype=bool), data.flip, margin),
                "direction_low": (data.flip, data.gain == 1, margin)}
    if supplied is not None:
        outcomes["direction_net"] = data.flip, data.gain == 1, supplied
    parts = {key: np.zeros((2, BOOTSTRAPS + 1)) for key in outcomes}
    rng = np.random.default_rng(SEED)
    for fold in np.unique(folds):
        held = folds == fold
        batch = data.subset(held)
        spec = {
            key: (eligible[held], auc_inputs(score[held][eligible[held]], response[held][eligible[held]]))
            for key, (eligible, response, score) in outcomes.items()
            if eligible[held].any()
        }
        for start in range(0, BOOTSTRAPS + 1, 100):
            stop = min(BOOTSTRAPS + 1, start + 100)
            if start == 0:
                val = np.vstack((np.ones(len(batch.ids), dtype=int), group_bootstrap(batch, rng, stop - 1)))
            else:
                val = group_bootstrap(batch, rng, stop - start)
            for key, (use, formula) in spec.items():
                wins, pairs = auc_components(val[:, use], formula)
                parts[key][:, start:stop] += np.stack((wins, pairs))
    result = {}
    for name, (wins, pairs) in parts.items():
        values = np.divide(wins, pairs, out=np.full(len(wins), np.nan), where=pairs > 0)
        result[name] = {"auc": float(values[0]) if pairs[0] else None, "ci95": save_ci(values[1:])}
    return result


def evaluate(model):
    folder = OUTPUT / model
    prototype = stage_data(folder, "dev")
    first = prototype.margin
    center = float(np.median(first))
    iqr = float(np.quantile(first, .75) - np.quantile(first, .25))
    assert iqr > 0, model
    params = train_parameters(prototype)
    cuts = np.quantile(np.abs(first), (.25, .5, .75))
    result = {"c0_scale": {"center": center, "iqr": iqr}}
    for stage in STAGES:
        summary_path = folder / f"{stage}_summary.json"
        if not summary_path.exists():
            continue
        data = prototype if stage == "dev" else stage_data(folder, stage)
        if stage == "dev":
            lookup = {row["id"]: row for row in read_rows(folder / "dev_selection_25.jsonl")}
            folds = np.array([lookup[idx]["fold"] for idx in data.ids])
            score = np.array([lookup[idx]["scores"]["net"] for idx in data.ids]) if all(
                "net" in lookup[idx]["scores"] for idx in data.ids
            ) else None
        else:
            folds = np.zeros(len(data.ids), dtype=int)
            _, _, modes = predict(data, params, cuts)
            score = modes.get("net")
        summary = json.loads(summary_path.read_text())
        result[stage] = {
            "n": len(data.ids), "group_count": len(set(data.groups)),
            "blocking_before": int(data.before.sum()), "blocking_after": int(data.after.sum()),
            "correct_before": int((~data.error_before).sum()), "correct_after": int((~data.error_after).sum()),
            "repair": summary["overall"]["repair"], "regression": summary["overall"]["regression"],
            "net_per100": float(100 * data.gain.mean()),
            "net_ci95": summary["bootstrap"]["overall_measurement"]["net"],
            "normalized_median_paired_shift": float(np.median(data.margin_after - data.margin) / iqr),
            "by_label": {name: {k: part[k] for k in ("n", "error_before", "error_after", "repair", "regression")}
                         for name, part in summary["by_label"].items()},
            "auc": aucs(data, folds, score),
        }
    return result


def main():
    results = {model: evaluate(model) for model in MODELS if (OUTPUT / model / "dev_summary.json").exists()}
    results["protocol"] = {
        "seed": SEED, "bootstrap_repeats": BOOTSTRAPS,
        "folding": "Gold development archived group folds; score transports from Gold development to the two held-out pools",
        "margin_scale": "(d - median(d0 Gold development))/IQR(d0 Gold development)",
    }
    print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
