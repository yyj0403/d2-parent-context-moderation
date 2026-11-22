"""Summarize paired outcomes and compare frozen fixed-budget routing policies."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from run import DATA, OUTPUT, REFERENCE, fingerprint, read_rows, write_json, write_rows


SEED = 20261119
REPEATS = 5000
LABEL_NAMES = ("Hate", "Neutral", "Counter-hate")
ROUTERS = ("net", "repair", "flip", "direct")


@dataclass
class Paired:
    ids: np.ndarray
    groups: np.ndarray
    labels: np.ndarray
    before: np.ndarray
    after: np.ndarray
    margin: np.ndarray
    margin_after: np.ndarray
    cue: np.ndarray
    lengths: np.ndarray
    question: np.ndarray
    truncated: np.ndarray

    @property
    def error_before(self):
        return self.before != (self.labels == 0)

    @property
    def error_after(self):
        return self.after != (self.labels == 0)

    @property
    def gain(self):
        return self.error_before.astype(int) - self.error_after.astype(int)

    @property
    def flip(self):
        return self.before != self.after

    @property
    def tp_change(self):
        return (self.after.astype(int) - self.before.astype(int)) * (self.labels == 0)

    @property
    def fp_change(self):
        return (self.after.astype(int) - self.before.astype(int)) * (self.labels != 0)

    def subset(self, mask):
        return replace(self, **{key: value[mask] for key, value in vars(self).items()})


def load_paired(folder, stage, prompt, rows):
    scores = []
    for condition in ("C0", "C1"):
        prefix = f"{stage}_{prompt}_{condition}"
        seen = read_rows(folder / f"{prefix}.jsonl")
        by_id = {row["idx"]: row for row in seen}
        assert len(seen) == len(by_id)
        failures = read_rows(folder / f"{prefix}_errors.jsonl")
        assert (by_id.keys() | {row["idx"] for row in failures}) == {row["idx"] for row in rows}
        scores.append(by_id)
    before_scores, after_scores = scores
    common_ids = before_scores.keys() & after_scores.keys()
    included = [row for row in rows if row["idx"] in common_ids]
    def field(name):
        return np.array([row[name] for row in included])
    before = [before_scores[row["idx"]] for row in included]
    after = [after_scores[row["idx"]] for row in included]
    return Paired(
        ids=field("idx"),
        groups=field("group"),
        labels=field("label"),
        before=np.array([row["action"] == "H" for row in before]),
        after=np.array([row["action"] == "H" for row in after]),
        margin=np.array([row["d"] for row in before]),
        margin_after=np.array([row["d"] for row in after]),
        cue=np.array([int(bool(REFERENCE.search(row["target"]))) for row in included]),
        lengths=np.array([len(row["target"].split()) for row in included]),
        question=np.array(["?" in row["target"] for row in included]),
        truncated=np.array([row["truncated"] for row in after]),
    )


def measure(data):
    gain = data.gain
    n = len(gain)
    repairs = int((gain == 1).sum())
    regressions = int((gain == -1).sum())
    assert repairs + regressions == int(data.flip.sum())
    first_error = data.error_before
    second_error = data.error_after
    return {
        "n": n,
        "groups": len(set(data.groups)),
        "correct_both": int((~first_error & ~second_error).sum()),
        "wrong_both": int((first_error & second_error).sum()),
        "repair": repairs,
        "regression": regressions,
        "repair_groups": len(set(data.groups[gain == 1])),
        "regression_groups": len(set(data.groups[gain == -1])),
        "net": repairs - regressions,
        "checks_H_to_N": int((data.before & ~data.after).sum()),
        "checks_N_to_H": int((~data.before & data.after).sum()),
        "error_before": int(first_error.sum()),
        "error_after": int(second_error.sum()),
        "median_margin_before": float(np.median(data.margin)) if n else None,
        "median_margin_after": float(np.median(data.margin_after)) if n else None,
        "median_margin_shift": float(np.median(data.margin_after - data.margin)) if n else None,
        "c1_truncated": int(data.truncated.sum()),
    }


def train_parameters(data):
    target = data.gain
    if not ((target == 1).any() and (target == -1).any()):
        return None
    margin = np.abs(data.margin)
    mean, scale = float(margin.mean()), float(margin.std())
    scale = scale or 1
    features = np.column_stack(((margin - mean) / scale, data.cue))
    event_targets = {"repair": target == 1, "regression": target == -1, "flip": data.flip}
    params = {}
    for name, outcome in event_targets.items():
        if len(np.unique(outcome)) < 2:
            params[name] = {"constant": float(outcome[0])}
            continue
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000).fit(features, outcome)
        params[name] = {"intercept": float(model.intercept_[0]), "weights": model.coef_[0].tolist()}
    linear = Ridge(alpha=1.0).fit(features, target)
    params["direct"] = {"intercept": float(linear.intercept_), "weights": linear.coef_.tolist()}
    return {"mean": mean, "scale": scale, "models": params}


def predict(data, params, cutpoints):
    margin = np.abs(data.margin)
    strata = np.searchsorted(cutpoints, margin, side="left")
    cue_priority = np.where(strata == 0, 1 - data.cue, 2)
    ranks = {
        "low": np.lexsort((data.ids, margin)),
        "cue": np.lexsort((data.ids, margin, cue_priority)),
        "oracle": np.lexsort((data.ids, -data.gain)),
    }
    scores = {"low": -margin}
    if params is not None:
        X = np.column_stack(((margin - params["mean"]) / params["scale"], data.cue))
        for name, coefficients in params["models"].items():
            if "constant" in coefficients:
                scores[name] = np.full(len(margin), coefficients["constant"])
            else:
                prediction = X @ coefficients["weights"] + coefficients["intercept"]
                scores[name] = prediction if name == "direct" else expit(prediction)
        scores["net"] = scores["repair"] - scores["regression"]
        for name in ROUTERS:
            ranks[name] = np.lexsort((data.ids, -scores[name]))
    return strata, ranks, scores


def make_fold(data, train=None, frozen=None):
    if frozen is None:
        cutpoints = np.quantile(np.abs(train.margin), (0.25, 0.5, 0.75)).tolist()
        word_cutpoints = np.quantile(train.lengths, (0.25, 0.5, 0.75)).tolist()
        params = train_parameters(train)
    else:
        cutpoints = frozen["cutpoints"]
        word_cutpoints = frozen["word_cutpoints"]
        params = frozen["parameters"]
    strata, ranks, scores = predict(data, params, cutpoints)
    return dict(
        data=data, strata=strata, word_strata=np.searchsorted(word_cutpoints, data.lengths, side="left"),
        ranks=ranks, scores=scores, cutpoints=cutpoints, word_cutpoints=word_cutpoints,
    )


def folds_for_dev(data):
    for n in (5, 4, 3, 2):
        splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SEED)
        parts = list(splitter.split(data.ids, data.labels, data.groups))
        if all(set(data.gain[train]) >= {-1, 1} for train, _ in parts):
            return [make_fold(data.subset(held), train=data.subset(train)) for train, held in parts]
    frozen = dict(
        cutpoints=np.quantile(np.abs(data.margin), (0.25, 0.5, 0.75)).tolist(),
        word_cutpoints=np.quantile(data.lengths, (0.25, 0.5, 0.75)).tolist(),
        parameters=None,
    )
    return [make_fold(data, frozen=frozen)]


def metric_array(data):
    return np.column_stack((data.error_before, data.gain == 1, data.gain == -1, data.gain))


def ranked_counts(weights, order, quota):
    weighted = weights[..., order]
    cumulative = weighted.cumsum(axis=-1)
    return np.clip(quota[..., None] - (cumulative - weighted), 0, weighted)


def policy_summary(folds, budget, eligible="all", allow_empty=False):
    keys = list(folds[0]["ranks"])
    table = {key: np.zeros(6) for key in (*keys, "zero", "random", "all_parent")}
    n_total = 0
    full_total = 0
    for fold in folds:
        data = fold["data"]
        mask = np.ones(len(data.ids), dtype=bool) if eligible == "all" else fold["strata"] == 0
        n = int(mask.sum())
        k = int(budget * n)
        full_total += len(mask)
        n_total += n
        measurements = np.column_stack(
            (np.ones(len(data.ids)), data.gain == 1, data.gain == -1, data.gain, data.tp_change, data.fp_change)
        )
        for key, order in fold["ranks"].items():
            if allow_empty and key == "net":
                order = order[fold["scores"]["net"][order] > 0]
            if allow_empty and key == "low":
                order = order[fold["strata"][order] == 0]
            if allow_empty and key == "oracle":
                order = order[data.gain[order] == 1]
            selected = order[mask[order]][:k]
            table[key] += measurements[selected].sum(axis=0)
        table["all_parent"] += measurements[mask].sum(axis=0)
        if n:
            table["random"] += measurements[mask].sum(axis=0) * k / n
    def describe(values):
        calls, repairs, regressions, net, tp, fp = values.tolist()
        return {
            "k": calls, "repair": repairs, "regression": regressions, "net": net,
            "per100": 100 * net / n_total if n_total else None,
            "tp_change": tp, "fp_change": fp,
            "weighted_per100": {str(w): 100 * (tp - w * fp) / n_total for w in (0.5, 1, 2, 5)} if n_total else {},
        }
    return {"n": n_total, "full_n": full_total, "strategies": {key: describe(value) for key, value in table.items()}}


def percentile(values):
    if not np.isfinite(values).any():
        return None
    return np.quantile(values[np.isfinite(values)], (0.025, 0.975)).tolist()


def bootstrap(folds, n_target=None):
    rng = np.random.default_rng(SEED)
    policy_names = list(folds[0]["ranks"])
    selectors = {key: np.zeros(REPEATS) for key in policy_names}
    n_observed = sum(len(fold["data"].ids) for fold in folds)
    total_metrics = np.zeros((REPEATS, 4))
    by_confidence = np.zeros((REPEATS, 4, 5))
    by_label = np.zeros((REPEATS, 3, 5))
    total_n = np.zeros(REPEATS, dtype=int)
    for fold in folds:
        data = fold["data"]
        groups, inverse = np.unique(data.groups, return_inverse=True)
        size = len(groups) if n_target is None else max(1, round(len(groups) * n_target / n_observed))
        prob = np.full(len(groups), 1.0 / len(groups))
        measures = metric_array(data)
        measurement_with_count = np.column_stack((np.ones(len(data.ids), dtype=int), measures))
        for start in range(0, REPEATS, 100):
            batch = slice(start, min(start + 100, REPEATS))
            weights = rng.multinomial(size, prob, size=batch.stop - batch.start)[:, inverse]
            n = weights.sum(axis=1)
            quota = n // 4
            total_n[batch] += n
            if n_target is None:
                total_metrics[batch] += weights @ measures
                for idx in range(4):
                    mask = fold["strata"] == idx
                    by_confidence[batch, idx] += weights[:, mask] @ measurement_with_count[mask]
                for idx in range(3):
                    mask = data.labels == idx
                    by_label[batch, idx] += weights[:, mask] @ measurement_with_count[mask]
            for policy in policy_names:
                if n_target is not None and policy not in ("low", "net"):
                    continue
                order = fold["ranks"][policy]
                counts = ranked_counts(weights, order, quota)
                selectors[policy][batch] += counts @ data.gain[order]
    selectors = {key: 100 * value / total_n for key, value in selectors.items()}
    contrasts = {"oracle_low": selectors["oracle"] - selectors["low"], "oracle_zero": selectors["oracle"]}
    if "net" in selectors:
        contrasts.update(net_low=selectors["net"] - selectors["low"], net_zero=selectors["net"],
                         net_repair=selectors["net"] - selectors["repair"], net_direct=selectors["net"] - selectors["direct"])
    if n_target is not None:
        return total_n, contrasts
    denominators = np.where(by_confidence[:, :, 0] > 0, by_confidence[:, :, 0], np.nan)
    confidence_rates = 100 * by_confidence[:, :, 1:] / denominators[:, :, None]
    other = by_confidence[:, 1:].sum(axis=1)
    urates = confidence_rates[:, 0] - 100 * other[:, 1:] / np.where(other[:, :1] > 0, other[:, :1], np.nan)
    label_rates = 100 * by_label[:, :, 1:] / np.where(by_label[:, :, :1] > 0, by_label[:, :, :1], np.nan)
    measurement_names = ("error_before", "repair", "regression", "net")
    named = lambda values: {key: percentile(values[:, i]) for i, key in enumerate(measurement_names)}
    return {
        "seed": SEED, "repeats": REPEATS,
        "contrasts": {key: percentile(values) for key, values in contrasts.items()},
        "overall_measurement": named(100 * total_metrics / total_n[:, None]),
        "confidence_measurement": [named(confidence_rates[:, i]) for i in range(4)],
        "lowest_vs_other": named(urates),
        "label_measurement": {name: named(label_rates[:, i]) for i, name in enumerate(LABEL_NAMES)},
    }


def statistical_power(folds):
    if "net" not in folds[0]["ranks"]:
        return {"joint_at_1": None, "reason": "two-event model could not be fitted"}
    ns, draws = bootstrap(folds, n_target=915)
    e = np.column_stack((draws["net_low"], draws["net_zero"]))
    e -= e.mean(axis=0)
    if (e.std(axis=0) == 0).any():
        return {"joint_at_1": None, "reason": "degenerate resampling distribution"}
    lower_offsets = np.quantile(e, .025, axis=0)
    def achieved(delta):
        positive = delta + e + lower_offsets > 0
        return (*positive.mean(axis=0).tolist(), float(positive.all(axis=1).mean()))
    grid = np.arange(0, 1001) / 100
    curve = np.array([achieved(delta) for delta in grid])
    keys = ("net_low", "net_zero", "joint")
    return {
        "mean_n": float(ns.mean()), "sample_size_range": [int(ns.min()), int(ns.max())],
        "joint_at_1": achieved(1)[2],
        "per_contrast_at_1": dict(zip(keys, achieved(1))),
        "mdd_per100": {
            name: float(grid[np.flatnonzero(curve[:, i] >= .8)[0]]) if (curve[:, i] >= .8).any() else None
            for i, name in enumerate(keys)
        },
    }


def confidence_groups(folds, key, values):
    result = []
    for level in values:
        sets = [fold["data"].subset(fold[key] == level) for fold in folds]
        fields = {field: np.concatenate([getattr(part, field) for part in sets]) for field in vars(sets[0])}
        result.append(measure(Paired(**fields)))
    return result


def auc_by_fold(folds, only_u):
    results = {}
    for strategy in ("low", *ROUTERS):
        numerator = 0.0
        denominator = 0
        for fold in folds:
            gain = fold["data"].gain
            relevant = (gain != 0) & ((fold["strata"] == 0) if only_u else True)
            chosen = gain[relevant]
            weight = int((chosen == 1).sum() * (chosen == -1).sum())
            if weight and strategy in fold["scores"]:
                numerator += weight * roc_auc_score(chosen == 1, fold["scores"][strategy][relevant])
                denominator += weight
        results[strategy] = numerator / denominator if denominator else None
    return results


def cost(folder, stage):
    results = {}
    for path in sorted(folder.glob(f"{stage}_*_batches.jsonl")):
        batch_rows = read_rows(path)
        rows = read_rows(folder / path.name.replace("_batches", ""))
        times = np.array([batch["seconds"] for batch in batch_rows])
        assert sum(batch["n"] for batch in batch_rows) == len(rows)
        if rows:
            results[path.stem.removesuffix("_batches")] = {
                "calls": len(rows), "effective_tokens": sum(row["tokens"] for row in rows),
                "forward_seconds": float(times.sum()), "batches": len(times),
                "rate": float(len(rows) / times.sum()),
                "mean_batch_ms": float(1000 * times.mean()),
                "p95_batch_ms": float(1000 * np.quantile(times, .95)),
                "max_mib": max(batch["peak_mib"] for batch in batch_rows),
                "truncated": sum(row["truncated"] for row in rows),
            }
    return results


def prompt_sensitivity(folder, data, rows):
    ids = set(json.loads((DATA / "p2_ids.json").read_text()))
    original = data.subset(np.isin(data.ids, list(ids)))
    second = load_paired(folder, "dev", "P2", [row for row in rows if row["idx"] in ids])
    shared = sorted(set(original.ids) & set(second.ids))
    positions1 = {idx: i for i, idx in enumerate(original.ids)}
    positions2 = {idx: i for i, idx in enumerate(second.ids)}
    first = original.subset([positions1[idx] for idx in shared])
    second = second.subset([positions2[idx] for idx in shared])
    changes = (first.gain != 0) | (second.gain != 0)
    table = [[int(((first.gain == a) & (second.gain == b)).sum()) for b in (-1, 0, 1)] for a in (-1, 0, 1)]
    agree = float(np.mean(first.gain == second.gain)) if shared else None
    return {
        "n": len(shared), "g_order": [-1, 0, 1], "g_matrix": table,
        "agreement": agree,
        "kappa": float(cohen_kappa_score(first.gain, second.gain))
        if len(set(first.gain) | set(second.gain)) > 1 else None,
        "any_change_n": int(changes.sum()),
        "any_change_agreement": float(np.mean(first.gain[changes] == second.gain[changes])) if changes.any() else None,
        "p1": measure(first), "p2": measure(second),
    }


def decide(summary):
    intervals = summary["bootstrap"]["contrasts"]
    table = summary["budgets"]["0.25"]["strategies"]
    measurement = summary["overall"]
    oracle_low = table["oracle"]["per100"] - table["low"]["per100"]
    oracle_zero = table["oracle"]["per100"]
    if "net" in table:
        net_zero = table["net"]["per100"]
        net_low = net_zero - table["low"]["per100"]
    else:
        net_zero, net_low = None, None
    details = {"oracle_low": oracle_low, "oracle_zero": oracle_zero, "net_low": net_low, "net_zero": net_zero}
    credible_measurement = all(
        measurement[f"{event}_groups"] >= 2 and
        (summary["bootstrap"]["overall_measurement"][event][1] - summary["bootstrap"]["overall_measurement"][event][0]) / 2 <= 1
        for event in ("repair", "regression")
    )
    upper_failed = any(intervals[key][1] < 1 for key in ("oracle_low", "oracle_zero"))
    tight = min(oracle_low, oracle_zero) < 2 or any(
        intervals[key][0] <= 1 <= intervals[key][1] for key in ("oracle_low", "oracle_zero")
    )
    passes = False
    if not upper_failed and net_zero is not None:
        if tight:
            passes = min(net_zero, net_low) >= 1 and min(intervals[key][0] for key in ("net_low", "net_zero")) > 0
        else:
            passes = min(net_zero, net_low) > 0 and min(intervals[key][1] for key in ("net_low", "net_zero")) >= 1
    if passes:
        branch, reason = "A", "the prespecified OOF budget comparisons meet the corresponding headroom rule"
    elif credible_measurement:
        branch, reason = "B", "paired error transitions are measurable; the prespecified routing gate failed"
    else:
        branch, reason = "C", "the routing gate failed and both transitions were not measurable at the planned precision"
    return dict(branch=branch, reason=reason, upper_failed=upper_failed, tight_headroom=tight, **details)


def report(folder, stage, dataset, rows, folds):
    summary = {
        "stage": stage,
        "requested": len(rows),
        "overall": measure(dataset),
        "by_label": {name: measure(dataset.subset(dataset.labels == i)) for i, name in enumerate(LABEL_NAMES)},
        "by_confidence": confidence_groups(folds, "strata", range(4)),
        "no_truncation": measure(dataset.subset(~dataset.truncated)),
        "bootstrap": bootstrap(folds),
        "folds": [
            dict(cutpoints=fold["cutpoints"], **measure(fold["data"])) for fold in folds
        ],
        "auc": {"all": auc_by_fold(folds, False), "U": auc_by_fold(folds, True)},
        "budgets": {str(b): policy_summary(folds, b) for b in (0., .05, .1, .15, .2, .25, .3, .4, .5, .75, 1.)},
        "budget_U": {str(b): policy_summary(folds, b, eligible="U") for b in (.25, .5, 1.)},
        "budget_allow_empty_25": policy_summary(folds, .25, allow_empty=True),
        "cost": cost(folder, stage),
    }
    for covariate in ("cue", "question"):
        summary[f"by_{covariate}"] = {
            str(value): measure(dataset.subset(getattr(dataset, covariate) == value)) for value in (0, 1)
        }
    summary["by_length"] = confidence_groups(folds, "word_strata", range(4))
    if stage == "cad":
        near = {row["idx"] for row in rows if row["near_gold"]}
        summary["no_gold_near_duplicates"] = measure(dataset.subset(~np.isin(dataset.ids, list(near))))
    return summary


def write_selections(folder, stage, folds):
    rows = []
    for i, fold in enumerate(folds):
        data = fold["data"]
        k = len(data.ids) // 4
        picked = {key: set(order[:k]) for key, order in fold["ranks"].items()}
        for n, idx in enumerate(data.ids):
            detail = {
                "id": str(idx), "fold": i, "label": int(data.labels[n]), "g": int(data.gain[n]),
                "scores": {key: float(score[n]) for key, score in fold["scores"].items()},
                "selected": {key: n in chosen for key, chosen in picked.items()},
            }
            rows.append(detail)
    write_rows(folder / f"{stage}_selection_25.jsonl", rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("dev", "confirm", "cad"))
    parser.add_argument("--model", choices=("qwen", "ministral"), default="qwen")
    parser.add_argument("--replicate-branch", choices=("A", "B"))
    args = parser.parse_args()
    if args.replicate_branch and (args.model == "qwen" or args.stage != "dev"):
        parser.error("the replication branch can only be supplied for secondary-model development")
    folder = OUTPUT / args.model
    stage = args.stage
    assert (folder / f"{stage}_done.json").exists(), f"incomplete stage: {stage}"
    path = DATA / ("sealed/confirm.jsonl" if stage == "confirm" else f"{stage}.jsonl")
    rows = read_rows(path)
    dataset = load_paired(folder, stage, "P1", rows)
    if stage == "dev":
        folds = folds_for_dev(dataset)
    else:
        lock = json.loads((folder / "analysis_lock.json").read_text())
        folds = [make_fold(dataset, frozen=lock)]
    summary = report(folder, stage, dataset, rows, folds)
    write_selections(folder, stage, folds)
    if stage == "dev":
        if args.model == "qwen":
            summary["prompt_sensitivity"] = prompt_sensitivity(folder, dataset, rows)
        summary["decision"] = decide(summary)
        summary["power"] = statistical_power(folds)
        branch = args.replicate_branch or summary["decision"]["branch"]
        lock = {
            "branch": branch,
            "replicates_primary_branch": args.replicate_branch,
            "decision": summary["decision"],
            "power": summary["power"],
            "scorer": json.loads((folder / "probe_report.json").read_text())["scorer"],
            "parameters": train_parameters(dataset) if branch == "A" else None,
            "cutpoints": np.quantile(np.abs(dataset.margin), (.25, .5, .75)).tolist(),
            "word_cutpoints": np.quantile(dataset.lengths, (.25, .5, .75)).tolist(),
            "analysis_sha256": fingerprint(Path(__file__).read_bytes()),
            "scorer_sha256": fingerprint(Path("run.py").read_bytes()),
            "seed": SEED,
            "n_replicates": REPEATS,
        }
        assert not (folder / "confirm_done.json").exists(), "confirmation was already evaluated"
        write_json(folder / "analysis_lock.json", lock)
    write_json(folder / f"{stage}_summary.json", summary)
    print(json.dumps({
        "stage": stage, "overall": summary["overall"], "decision": summary.get("decision"),
        "power": summary.get("power"), "contrasts": summary["bootstrap"]["contrasts"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
