"""Evaluate direction, cross-corpus transfer, and budget replay from stored scores."""

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import sklearn
from scipy.sparse import csr_matrix, hstack
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from analyze import LABEL_NAMES, load_paired, predict, train_parameters
from diagnostics import matched_threshold
from run import DATA, OUTPUT, fingerprint, read_rows, write_json
from supplemental_analysis import auc_components, auc_inputs, group_bootstrap, save_ci


MODELS = ("qwen", "ministral", "olmo")
EXPECTED = {"dev": 3835, "confirm": 915, "cad": 13179}
DIRECTION = ("action", "margin", "cue", "text", "signed_numeric", "original_net")
BUDGETS = (5, 10, 25)
POLICIES = ("low", "flip", "action_gain", "cue_gain", "text_gain", "original_net")
REPEATS = 5000
SEED = 20261125
SIZE_SEEDS = (20261131, 20261132, 20261133, 20261134, 20261135)


def read_experiment():
    sources = {stage: DATA / ("sealed/confirm.jsonl" if stage == "confirm" else f"{stage}.jsonl")
               for stage in EXPECTED}
    rows = {stage: read_rows(path) for stage, path in sources.items()}
    paired = {model: {stage: load_paired(OUTPUT / model, stage, "P1", items)
                      for stage, items in rows.items()} for model in MODELS}
    gold_folds = []
    for model in MODELS:
        archived = {row["id"]: row["fold"] for row in read_rows(OUTPUT / model / "dev_selection_25.jsonl")}
        assert len(archived) == EXPECTED["dev"]
        gold_folds.append(np.array([archived[idx] for idx in paired[model]["dev"].ids]))
        for stage, n in EXPECTED.items():
            data = paired[model][stage]
            assert len(data.ids) == n and np.array_equal(data.ids, paired[MODELS[0]][stage].ids)
            assert np.array_equal(data.before, data.margin > 0) and np.array_equal(data.after, data.margin_after > 0)
    assert set(gold_folds[0]) == set(range(5)) and all(np.array_equal(a, gold_folds[0]) for a in gold_folds)
    assert not (set(paired["qwen"]["dev"].groups) & set(paired["qwen"]["confirm"].groups))
    cad = paired["qwen"]["cad"]
    cad_fold = np.full(len(cad.ids), -1)
    for f, (_, held) in enumerate(GroupKFold(n_splits=5).split(cad.ids, groups=cad.groups)):
        cad_fold[held] = f
    assert set(cad_fold) == set(range(5))
    hashes = {str(path): fingerprint(path.read_bytes()) for path in sources.values()}
    for model, stage_data in paired.items():
        for stage in stage_data:
            for condition in ("C0", "C1"):
                path = OUTPUT / model / f"{stage}_P1_{condition}.jsonl"
                hashes[str(path)] = fingerprint(path.read_bytes())
    texts = {stage: np.array([row["target"] for row in items]) for stage, items in rows.items()}
    return paired, texts, {"dev": gold_folds[0], "cad": cad_fold}, hashes


def slices(data, groups):
    for number in np.unique(groups):
        held = groups == number
        assert not (set(data.groups[held]) & set(data.groups[~held]))
        yield held


def fit_probability(training, outcomes, test):
    if np.all(outcomes == outcomes[0]):
        return np.full(test.shape[0], float(outcomes[0]))
    fit = LogisticRegression(C=1, solver="liblinear", max_iter=1000).fit(training, outcomes)
    return fit.predict_proba(test)[:, 1]


def action_rates(data):
    rates = {}
    for action, name in ((False, "N"), (True, "H")):
        subset = data.flip & (data.before == action)
        total = int(subset.sum())
        repaired = int((data.gain[subset] == 1).sum())
        rates[name] = {"repair": repaired, "flip": total, "rate": repaired / total if total else None}
    return rates


def scores(training, train_text, held, held_text):
    event = training.flip
    assert event.any(), "Direction estimation requires training flips"
    y = training.gain[event] == 1
    fallback = float(y.mean())
    rates = action_rates(training)
    by_action = [rates[key]["rate"] if rates[key]["rate"] is not None else fallback for key in ("N", "H")]
    output = {"action": np.array(by_action)[held.before.astype(int)]}
    numeric = np.column_stack((training.before, np.abs(training.margin), training.cue))
    held_numeric = np.column_stack((held.before, np.abs(held.margin), held.cue))
    scale = StandardScaler().fit(numeric)
    train_num, test_num = scale.transform(numeric), scale.transform(held_numeric)
    output["margin"] = fit_probability(train_num[event, :2], y, test_num[:, :2])
    output["cue"] = fit_probability(train_num[event], y, test_num)
    if train_text is not None:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        target_train = vectorizer.fit_transform(train_text)
        target_test = vectorizer.transform(held_text)
        expanded_train = hstack((csr_matrix(train_num[event]), target_train[event]), format="csr")
        expanded_test = hstack((csr_matrix(test_num), target_test), format="csr")
        output["text"] = fit_probability(expanded_train, y, expanded_test)
    signed_train = np.column_stack((training.margin, np.abs(training.margin), training.cue))
    signed_held = np.column_stack((held.margin, np.abs(held.margin), held.cue))
    signed_scale = StandardScaler().fit(signed_train)
    output["signed_numeric"] = fit_probability(signed_scale.transform(signed_train)[event], y,
                                                signed_scale.transform(signed_held))
    parameters = train_parameters(training)
    if parameters is None:
        output["flip"] = np.full(len(held.ids), float(event.mean()))
        output["original_net"] = np.full(len(held.ids), float(training.gain.mean()))
    else:
        _, _, original = predict(held, parameters, np.quantile(np.abs(training.margin), (.25, .5, .75)))
        output["flip"], output["original_net"] = original["flip"], original["net"]
    output["low"] = -np.abs(held.margin)
    for key in ("action", "cue", "text"):
        if key not in output:
            continue
        output[f"{key}_gain"] = output["flip"] * (2 * output[key] - 1)
    return output


def rank_auc(y, score):
    if len(set(y)) < 2:
        return None
    wins, pairs = auc_components(np.ones((1, len(y)), dtype=int), auc_inputs(score, y))
    return float(wins[0] / pairs[0])


def direction_result(folds, contrasts, common=False):
    keys = tuple(folds[0][1])
    result = {}
    segments = ("all", "N", "H", "joint_flip") if common else ("all", "N", "H")
    for segment in segments:
        rng = np.random.default_rng(SEED)
        totals = np.zeros((len(keys), 2, REPEATS + 1))
        events = repairs = 0
        for data, values, shared in folds:
            use = data.flip.copy()
            if segment in ("N", "H"):
                use &= data.before == (segment == "H")
            if segment == "joint_flip":
                use &= shared
            target = data.gain[use] == 1
            events += len(target)
            repairs += int(target.sum())
            if not target.any() or target.all():
                continue
            formulas = [auc_inputs(values[name][use], target) for name in keys]
            for start in range(0, REPEATS + 1, 100):
                stop = min(start + 100, REPEATS + 1)
                weights = group_bootstrap(data, rng, stop - start - (start == 0))[:, use]
                if start == 0:
                    weights = np.vstack((np.ones(len(target), dtype=int), weights))
                for i, formula in enumerate(formulas):
                    totals[i, :, start:stop] += np.stack(auc_components(weights, formula))
        num, den = totals[:, 0], totals[:, 1]
        auc = np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)
        by_key = dict(zip(keys, auc, strict=True))

        def report(values):
            return {"value": float(values[0]), "ci95": save_ci(values[1:])} if np.isfinite(values[0]) else None

        result[segment] = {
            "flips": events, "repairs": repairs, "auc": {key: report(values) for key, values in by_key.items()},
            "contrasts": {name: report(by_key[new] - by_key[old]) for name, (new, old) in contrasts.items()},
        }
    return result


def counts(data):
    return {"n": len(data.ids), "blocked_before": int(data.before.sum()), "blocked_after": int(data.after.sum()),
            "flips": int(data.flip.sum()), "repair": int((data.gain == 1).sum()),
            "regression": int((data.gain == -1).sum())}


def composition(data, reference):
    labels = data.labels == 0
    rate = labels.mean()
    weights = np.where(labels, reference / rate, (1 - reference) / (1 - rate))
    table = {}
    for action, key in ((False, "N"), (True, "H")):
        action_rows = data.before == action
        flips = action_rows & data.flip
        table[key] = {"all": counts(data.subset(action_rows)),
                      "by_label": {name: counts(data.subset(action_rows & (data.labels == i)))
                                   for i, name in enumerate(LABEL_NAMES)},
                      "weighted_repair_rate": float(np.average(data.gain[flips] == 1, weights=weights[flips]))}
    return table


def count_threshold(margins, target_count):
    ordered = np.sort(margins)
    grid = np.unique(np.r_[np.nextafter(ordered[0], -np.inf), ordered])
    available = len(ordered) - np.searchsorted(ordered, grid, side="right")
    return float(grid[np.lexsort((grid, np.abs(grid), np.abs(available - target_count)))[0]])


def thresholds(data, before=0., after=0.):
    return replace(data, before=data.margin > before, after=data.margin_after > after,
                   margin=data.margin - before, margin_after=data.margin_after - after)


def match_to_gold(gold, cad_train):
    desired = np.array([cad_train.before.mean(), cad_train.after.mean()]) * len(gold.ids)
    c0 = count_threshold(gold.margin, round(float(desired[0])))
    c1 = count_threshold(gold.margin_after, round(float(desired[1])))
    adjusted = thresholds(gold, c0, c1)
    return adjusted, {"thresholds": [c0, c1], "target_rates": (desired / len(gold.ids)).tolist(),
                      "source_counts_raw": counts(gold), "source_counts_aligned": counts(adjusted),
                      "source_actions_aligned": action_rates(adjusted)}


def size_match(cad_train, events, seed):
    _, inverse = np.unique(cad_train.groups, return_inverse=True)
    per_group = np.bincount(inverse, weights=cad_train.flip)
    order = np.random.default_rng(seed).permutation(len(per_group))
    n_groups = int(np.argmin(np.abs(np.cumsum(per_group[order]) - events))) + 1
    return np.isin(inverse, order[:n_groups])


def size_report(records):
    rows = []
    for seed in SIZE_SEEDS:
        parts = [fold[seed] for fold in records]
        weights = [part["pairs"] for part in parts]
        rows.append({"seed": seed, "by_fold": parts,
                     "overall_auc": {key: float(np.average([fold["held_auc"][key] for fold in parts], weights=weights))
                                     for key in DIRECTION}})
    return rows


def direction_scores(output):
    return {key: output[key] for key in DIRECTION}


def basic_contrasts():
    return {"margin_minus_action": ("margin", "action"), "cue_minus_margin": ("cue", "margin"),
            "text_minus_cue": ("text", "cue"), "text_minus_action": ("text", "action"),
            "signed_numeric_minus_action": ("signed_numeric", "action")}


def fold_record(train, test, predictions):
    event = test.flip
    target = test.gain[event] == 1
    return {"train": action_rates(train), "held": action_rates(test),
            "held_auc": {key: rank_auc(target, predictions[key][event]) for key in DIRECTION}}


def ranked_mask(order, count):
    selected = np.zeros(len(order), dtype=bool)
    selected[order[:count]] = True
    return selected


def budget_fold(held, raw_scores, train, train_text, held_text):
    cut = matched_threshold(train)
    aligned_train, aligned_held = thresholds(train, after=cut), thresholds(held, after=cut)
    adjusted = scores(aligned_train, train_text, aligned_held, held_text)
    versions = {"raw": (held, raw_scores), "aligned": (aligned_held, adjusted),
                "aligned_fixed": (aligned_held, raw_scores)}
    selections, diagnostics = {}, {}
    for version, (test, predictions) in versions.items():
        orders = {key: np.lexsort((test.ids, -predictions[key])) for key in POLICIES if key in predictions}
        selections[version] = {}
        for budget in BUDGETS:
            size = len(test.ids) * budget // 100
            selections[version][str(budget)] = {policy: ranked_mask(order, size) for policy, order in orders.items()}
        if version == "aligned_fixed":
            continue
        correlations = {}
        for policy in ("action_gain", "cue_gain", "text_gain"):
            if policy not in predictions:
                continue
            a, b = predictions[policy], predictions["flip"]
            correlations[policy] = float(spearmanr(a, b).statistic) if np.ptp(a) and np.ptp(b) else None
        diagnostics[version] = {"spearman_vs_flip": correlations, "top_k": {}}
        for budget, policies in selections[version].items():
            diagnostics[version]["top_k"][budget] = {
                policy: {"k": int(policies[policy].sum()),
                         "shared_flip": int((policies[policy] & policies["flip"]).sum()),
                         "shared_low": int((policies[policy] & policies["low"]).sum())}
                for policy in correlations
            }
    diagnostics["alignment"] = {"threshold_c1": cut, "train_raw": counts(train), "train_aligned": counts(aligned_train),
                                "held_raw": counts(held), "held_aligned": counts(aligned_held)}
    return versions, selections, diagnostics


def group_intervals(groups, columns):
    _, inverse = np.unique(groups, return_inverse=True)
    sizes = np.bincount(inverse)
    group_sums = np.column_stack([np.bincount(inverse, weights=col, minlength=len(sizes))
                                  for col in columns.values()])
    rng = np.random.default_rng(SEED)
    masses = np.full(len(sizes), 1 / len(sizes))
    draws = []
    for start in range(0, REPEATS, 100):
        weights = rng.multinomial(len(sizes), masses, size=min(100, REPEATS - start))
        draws.append(100 * (weights @ group_sums) / (weights @ sizes)[:, None])
    intervals = np.quantile(np.vstack(draws), [.025, .975], axis=0).T
    return {key: {"value": float(100 * values.mean()), "ci95": interval.tolist()}
            for (key, values), interval in zip(columns.items(), intervals, strict=True)}


def replay_report(records):
    groups = np.concatenate([versions["raw"][0].groups for versions, _, _ in records])
    labels = np.concatenate([versions["raw"][0].labels for versions, _, _ in records])
    before = np.concatenate([versions["raw"][0].before for versions, _, _ in records])
    names = ("raw", "aligned", "aligned_fixed")
    full_gain = {mode: np.concatenate([versions[mode][0].gain for versions, _, _ in records]) for mode in names}
    full_after = {mode: np.concatenate([versions[mode][0].after for versions, _, _ in records]) for mode in names}
    columns = {"all_c1_raw": full_gain["raw"], "all_c1_aligned": full_gain["aligned"],
               "all_c1_alignment_difference": full_gain["aligned"] - full_gain["raw"]}
    report = {"folds": [diagnostics for _, _, diagnostics in records], "policies": {},
              "all_c1_blocked": {"C0": int(before.sum()), "raw": int(full_after["raw"].sum()),
                                 "aligned": int(full_after["aligned"].sum())}}
    for budget in map(str, BUDGETS):
        policy_stats, gains = {}, {}
        for mode in names:
            policy_stats[mode], gains[mode] = {}, {}
            for policy in POLICIES:
                selected = np.concatenate([picks[mode][budget][policy] for _, picks, _ in records])
                gain = full_gain[mode] * selected
                final = np.where(selected, full_after[mode], before)
                gains[mode][policy] = gain
                policy_stats[mode][policy] = {
                    "k": int(selected.sum()), "repair": int((gain == 1).sum()),
                    "regression": int((gain == -1).sum()), "net_per100": float(100 * gain.mean()),
                    "blocked": int(final.sum()), "selected_blocked": int(final[selected].sum()),
                    "selected_c0_blocked": int(before[selected].sum()),
                    "by_label": {label: {"n": int((labels == idx).sum()),
                                         "c0_errors": int(((before != (labels == 0)) & (labels == idx)).sum()),
                                         "final_errors": int(((final != (labels == 0)) & (labels == idx)).sum())}
                                 for idx, label in enumerate(LABEL_NAMES)},
                }
            for policy in POLICIES[1:]:
                columns[f"{budget}.{mode}.{policy}_vs_low"] = gains[mode][policy] - gains[mode]["low"]
            for policy in ("low", "action_gain", "text_gain"):
                columns[f"{budget}.{mode}.{policy}_vs_no_second_call"] = gains[mode][policy]
            for new, old in (("cue_gain", "action_gain"), ("text_gain", "action_gain"), ("text_gain", "cue_gain")):
                columns[f"{budget}.{mode}.{new}_vs_{old}"] = gains[mode][new] - gains[mode][old]
        for policy in ("action_gain", "cue_gain", "text_gain", "original_net"):
            for new, old in (("aligned_fixed", "raw"), ("aligned", "aligned_fixed"), ("aligned", "raw")):
                difference = gains[new][policy] - gains[old][policy]
                reference = gains[new]["low"] - gains[old]["low"]
                columns[f"{budget}.{policy}.lift_change.{new}_vs_{old}"] = difference - reference
        report["policies"][budget] = policy_stats
    report["intervals"] = group_intervals(groups, columns)
    return report


def run_model(stages, texts, fold_ids, shared, ref):
    dev, confirm, cad = (stages[key] for key in ("dev", "confirm", "cad"))
    dev_folds, cad_folds, gold_replay, cad_replay = [], [], [], []
    size_records = []
    diagnostics = {name: composition(data, ref) for name, data in stages.items()}
    fold_details = {"dev": [], "cad": []}
    contrasts = basic_contrasts()
    cad_contrasts = {
        f"{path}.{name}": (f"{path}.{new}", f"{path}.{old}")
        for path in ("direct", "domain", "aligned") for name, (new, old) in contrasts.items()
    }
    for metric in DIRECTION:
        for new, old in (("domain", "direct"), ("aligned", "direct"), ("aligned", "domain")):
            cad_contrasts[f"{new}_minus_{old}.{metric}"] = (f"{new}.{metric}", f"{old}.{metric}")

    for held in slices(dev, fold_ids["dev"]):
        train, test = dev.subset(~held), dev.subset(held)
        train_text, test_text = texts["dev"][~held], texts["dev"][held]
        values = scores(train, train_text, test, test_text)
        dev_folds.append((test, direction_scores(values), shared["dev"][held]))
        fold_details["dev"].append(fold_record(train, test, values))
        gold_replay.append(budget_fold(test, values, train, train_text, test_text))

    confirmation = scores(dev, texts["dev"], confirm, texts["confirm"])
    direct = scores(dev, texts["dev"], cad, texts["cad"])
    for number, held in enumerate(slices(cad, fold_ids["cad"])):
        train, test = cad.subset(~held), cad.subset(held)
        train_text, test_text = texts["cad"][~held], texts["cad"][held]
        from_gold = {key: value[held] for key, value in direct.items()}
        within = scores(train, train_text, test, test_text)
        matched_gold, matched = match_to_gold(dev, train)
        matched_transfer = scores(matched_gold, texts["dev"], test, test_text)
        arms = {"direct": (dev, from_gold), "domain": (train, within), "aligned": (matched_gold, matched_transfer)}
        values = {f"{path}.{name}": part[name] for path, (_, part) in arms.items() for name in DIRECTION}
        cad_folds.append((test, values, shared["cad"][held]))
        fold_details["cad"].append({"matching": matched, "held_counts": counts(test),
                                   **{path: fold_record(fit, test, part) for path, (fit, part) in arms.items()}})
        cad_replay.append(budget_fold(test, within, train, train_text, test_text))
        sensitivity = {}
        repairs = int((test.gain == 1).sum())
        regressions = int((test.gain == -1).sum())
        for seed in SIZE_SEEDS:
            fit_rows = size_match(train, int(dev.flip.sum()), seed + 100 * number)
            limited = train.subset(fit_rows)
            fitted = scores(limited, train_text[fit_rows], test, test_text)
            sensitivity[seed] = {"train_n": len(limited.ids), "train_flips": int(limited.flip.sum()),
                                 "pairs": repairs * regressions, "held_auc": fold_record(limited, test, fitted)["held_auc"]}
        size_records.append(sensitivity)
    return {
        "composition": diagnostics, "fold_details": fold_details,
        "gold_dev_direction": direction_result(dev_folds, contrasts, common=True),
        "gold_confirmation_direction": direction_result([(confirm, direction_scores(confirmation), shared["confirm"])],
                                                        contrasts, common=True),
        "cad_migration": direction_result(cad_folds, cad_contrasts, common=True),
        "cad_training_event_size_sensitivity": size_report(size_records),
        "cad_direct_whole_pool": direction_result([(cad, direction_scores(direct), shared["cad"])], contrasts, common=True),
        "gold_dev_replay": replay_report(gold_replay), "cad_replay": replay_report(cad_replay),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--output", default="direction_extension.json")
    args = parser.parse_args()
    paired, texts, fold_ids, hashes = read_experiment()
    shared = {stage: np.all([paired[model][stage].flip for model in MODELS], axis=0) for stage in EXPECTED}
    reference = float((paired["qwen"]["dev"].labels == 0).mean())
    report = {"protocol": {"models": list(args.models), "source_hashes": hashes, "seed": SEED,
                           "bootstrap_repeats": REPEATS, "gold_positive_reference": reference,
                           "script_sha256": fingerprint(Path(__file__).read_bytes()),
                           "numpy": np.__version__, "scikit_learn": sklearn.__version__,
                           "fold_sizes": {stage: np.bincount(ids).tolist() for stage, ids in fold_ids.items()},
                           "fold_assignment_sha256": {stage: hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
                                                      for stage, ids in fold_ids.items()},
                           "same_targets_all_models": EXPECTED,
                           "joint_flips": {stage: int(rows.sum()) for stage, rows in shared.items()}}, "models": {}}
    for model in args.models:
        print(f"{model}: fitting, paired bootstrap, replay", flush=True)
        report["models"][model] = run_model(paired[model], texts, fold_ids, shared, reference)
        write_json(OUTPUT / args.output, report)
        print(f"{model}: saved", flush=True)


if __name__ == "__main__":
    main()
