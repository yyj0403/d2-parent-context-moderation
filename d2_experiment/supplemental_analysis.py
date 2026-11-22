"""CPU-only review analyses on the frozen D2 scores and selection files."""

import json

import numpy as np
from sklearn.model_selection import GroupKFold

from analyze import percentile, ranked_counts
from diagnostics import matched_threshold, stage_data
from run import OUTPUT, read_rows


SEED = 20261122
REPEATS = 5000
WEIGHTS = (0.5, 1, 2, 5)


def save_ci(samples):
    return percentile(np.asarray(samples, dtype=float))


def aligned_selections(folder, data):
    rows = read_rows(folder / "dev_selection_25.jsonl")
    ids = {row["id"]: row for row in rows}
    assert len(rows) == len(ids) == len(data.ids)
    return [ids[idx] for idx in data.ids]


def group_bootstrap(data, rng, count):
    groups, row_groups = np.unique(data.groups, return_inverse=True)
    sample = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=count)
    return sample[:, row_groups]


def auc_inputs(scores, positive):
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(sorted_scores))]
    return order, starts, positive[order].astype(int)


def auc_components(row_weights, spec):
    order, starts, positive = spec
    sorted_weights = row_weights[:, order]
    hits = np.add.reduceat(sorted_weights * positive, starts, axis=1)
    misses = np.add.reduceat(sorted_weights * (1 - positive), starts, axis=1)
    wins = (hits * (np.cumsum(misses, axis=1) - 0.5 * misses)).sum(axis=1)
    return wins, hits.sum(axis=1) * misses.sum(axis=1)


def development_checks(data, folder):
    selections = aligned_selections(folder, data)
    folds = np.array([row["fold"] for row in selections])
    modes = ("low", "net", "repair", "flip", "direct")
    specifications = [
        ("any_flip", "all", "low"),
        ("any_flip", "all", "flip"),
        *[("repair_vs_regression", segment, mode) for segment in ("all", "U") for mode in modes],
    ]
    per_model = {entry: np.zeros((2, REPEATS + 1)) for entry in specifications}
    weighted_delta = np.zeros((REPEATS + 1, len(WEIGHTS)))
    total_n = np.zeros(REPEATS + 1)
    stage_u = np.zeros(len(data.ids), dtype=bool)
    rng = np.random.default_rng(SEED)
    for fold in np.unique(folds):
        held = folds == fold
        scores = {mode: np.array([row["scores"][mode] for row, h in zip(selections, held, strict=True) if h]) for mode in modes}
        test = data.subset(held)
        cutpoint = np.quantile(np.abs(data.margin[~held]), 0.25)
        u = np.abs(test.margin) <= cutpoint
        stage_u[held] = u
        evaluated = {}
        for outcome, segment, mode in specifications:
            positive = test.flip if outcome == "any_flip" else test.gain == 1
            mask = np.ones(len(test.ids), dtype=bool) if outcome == "any_flip" else test.gain != 0
            if segment == "U":
                mask &= u
            if mask.any():
                evaluated[(outcome, segment, mode)] = mask, auc_inputs(scores[mode][mask], positive[mask])
        orders = {mode: np.lexsort((test.ids, -scores[mode])) for mode in ("low", "net")}
        values = np.column_stack([test.tp_change - weight * test.fp_change for weight in WEIGHTS])
        for start in range(0, REPEATS + 1, 100):
            end = min(start + 100, REPEATS + 1)
            if start == 0:
                row_weights = np.vstack((np.ones(len(test.ids), dtype=int), group_bootstrap(test, rng, end - 1)))
            else:
                row_weights = group_bootstrap(test, rng, end - start)
            n = row_weights.sum(axis=1)
            total_n[start:end] += n
            for key, (mask, spec) in evaluated.items():
                wins, comparable = auc_components(row_weights[:, mask], spec)
                per_model[key][0, start:end] += wins
                per_model[key][1, start:end] += comparable
            for mode, sign in (("low", -1), ("net", 1)):
                order = orders[mode]
                selected_counts = ranked_counts(row_weights, order, n // 4)
                weighted_delta[start:end] += sign * (selected_counts @ values[order])
    auc = {}
    for (outcome, segment, mode), (wins, pairs) in per_model.items():
        rates = np.divide(wins, pairs, out=np.full(len(wins), np.nan), where=pairs > 0)
        key = f"{outcome}/{segment}/{mode}"
        auc[key] = {"auc": float(rates[0]), "ci95": save_ci(rates[1:]), "comparable_pairs": int(pairs[0])}
    weighted_delta = 100 * weighted_delta / total_n[:, None]
    a = {
        str(weight): {"gain_delta": float(column[0]), "ci95": save_ci(column[1:])}
        for weight, column in zip(WEIGHTS, weighted_delta.T, strict=True)
    }
    selected = {mode: np.array([row["selected"][mode] for row in selections]) for mode in ("low", "net")}
    return auc, a, stage_u, selected


def margin_stats(data):
    delta = data.margin_after - data.margin
    return {
        "n": len(delta),
        "c0_h": int(data.before.sum()),
        "c1_h": int(data.after.sum()),
        "quantile_levels": [0.10, 0.25, 0.50, 0.75, 0.90],
        "c0": np.quantile(data.margin, (.1, .25, .5, .75, .9)).tolist(),
        "c1": np.quantile(data.margin_after, (.1, .25, .5, .75, .9)).tolist(),
        "paired_delta": np.quantile(delta, (.1, .25, .5, .75, .9)).tolist(),
        "shift_lower": int((delta < 0).sum()),
        "shift_higher": int((delta > 0).sum()),
        "shift_equal": int((delta == 0).sum()),
    }


def boundary_stats(data, selected):
    c0_near = np.abs(data.margin) <= 1
    either_near = c0_near | (np.abs(data.margin_after) <= 1)
    out = {}
    for name, elig in {"all": np.ones(len(data.ids), dtype=bool), **selected}.items():
        out[name] = {
            "n": int(elig.sum()),
            "policy_original_flips": int((elig & data.flip).sum()),
            "c0_near_n": int((elig & c0_near).sum()),
            "c0_near_original_flips": int((elig & c0_near & data.flip).sum()),
            "either_near_n": int((elig & either_near).sum()),
            "either_near_original_flips": int((elig & either_near & data.flip).sum()),
        }
    return out


def breakdown_neutral(data, u):
    result = {}
    for name, mask in (("U", u), ("outside_U", ~u)):
        included = mask & (data.labels == 1)
        result[name] = {
            "n": int(included.sum()), "before": int(data.before[included].sum()),
            "after": int(data.after[included].sum()),
        }
    return result


def rates_with_class_weights(data, gold_weights, after=None):
    after = data.after if after is None else after
    label_h = data.labels == 0
    g = (data.before != label_h).astype(int) - (after != label_h).astype(int)
    signs = np.column_stack((g == 1, g == -1, g)).astype(int)
    counts = np.bincount(data.labels, minlength=3)
    assert np.all(counts > 0)
    weights = counts / len(data.ids)
    by_label = np.array([signs[data.labels == label].mean(axis=0) for label in range(3)])
    expected = [100 * (value @ by_label) for value in (weights, gold_weights)]
    return {"actual_weights": weights.tolist(), "actual_rates": expected[0].tolist(), "standardized_rates": expected[1].tolist()}


def standardized_net_draws(data, gold_weights, rng):
    count_lookup = np.column_stack((data.labels == 0, data.labels == 1, data.labels == 2))
    count_lookup = count_lookup.astype(int)
    gain_lookup = count_lookup * data.gain[:, None]
    output = []
    for start in range(0, REPEATS, 100):
        weight = group_bootstrap(data, rng, min(100, REPEATS - start))
        denominator = weight @ count_lookup
        rates = (weight @ gain_lookup) / np.where(denominator > 0, denominator, np.nan)
        output.extend(100 * (rates @ gold_weights))
    return np.asarray(output)


def within_cad_threshold(data, gold_weights, rng):
    after = np.zeros(len(data.ids), dtype=bool)
    thresholds = []
    for train, held in GroupKFold(n_splits=5).split(data.ids, groups=data.groups):
        threshold = matched_threshold(data.subset(train))
        after[held] = data.margin_after[held] > threshold
        thresholds.append(threshold)
    observed = rates_with_class_weights(data, gold_weights, after)
    label_h = data.labels == 0
    gain = (data.before != label_h).astype(int) - (after != label_h).astype(int)
    metrics = np.column_stack((gain, gain - data.gain))
    draws = []
    for start in range(0, REPEATS, 100):
        weights = group_bootstrap(data, rng, min(100, REPEATS - start))
        draws.extend(100 * (weights @ metrics) / weights.sum(axis=1)[:, None])
    new_gain, improvement = np.asarray(draws).T
    return {"c0_h": int(data.before.sum()), "raw_c1_h": int(data.after.sum()), "calibrated_c1_h": int(after.sum()),
            "thresholds": thresholds, "observed": observed, "net_ci95": save_ci(new_gain),
            "net_change_vs_raw_ci95": save_ci(improvement)}


def main():
    stages = (("qwen", "dev"), ("qwen", "confirm"), ("qwen", "cad"), ("ministral", "dev"), ("ministral", "confirm"))
    datasets = {(model, stage): stage_data(OUTPUT / model, stage) for model, stage in stages}
    labels = datasets["qwen", "dev"].labels
    gold_weights = np.bincount(labels) / len(labels)
    rng = np.random.default_rng(SEED)
    standardized = {}
    point = {}
    out = {}
    for model, stage in stages:
        key = f"{model}/{stage}"
        data = datasets[model, stage]
        folder = OUTPUT / model
        record = {"margins": margin_stats(data)}
        rates = rates_with_class_weights(data, gold_weights)
        draws = standardized_net_draws(data, gold_weights, rng)
        record["composition"] = {**rates, "standardized_net_ci95": save_ci(draws)}
        if stage == "dev":
            auc, weighted, u, selected = development_checks(data, folder)
            record.update(auc=auc, weighted_net_minus_low=weighted, boundary=boundary_stats(data, selected))
        else:
            cutpoints = json.loads((folder / "analysis_lock.json").read_text())["cutpoints"]
            u = np.abs(data.margin) <= cutpoints[0]
        record["neutral_by_confidence"] = breakdown_neutral(data, u)
        standardized[key] = draws
        point[key] = rates["standardized_rates"][-1]
        out[key] = record
    difference = standardized["qwen/confirm"] - standardized["qwen/dev"]
    out["qwen_confirm_minus_dev_standardized"] = {
        "estimate": point["qwen/confirm"] - point["qwen/dev"], "ci95": save_ci(difference),
    }
    out["cad_within_corpus_intercept"] = within_cad_threshold(datasets["qwen", "cad"], gold_weights, rng)
    out["class_weights"] = gold_weights.tolist()
    out["seed"] = SEED
    out["replicates"] = REPEATS
    print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
