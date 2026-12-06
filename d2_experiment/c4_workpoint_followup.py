"""Replay frozen CAD input controls and shared-threshold moderation policies."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from cad_cost_replay import check, list_summary, weighted_loss
from reviewer_replay import load_jsonl, load_stage, paired, pick_by_share
from run import write_json
from submission_cpu_audit import author_records, c0_threshold, counts, digest, json_file, label_arrays


class ThreadBootstrap:
    def __init__(self, groups, protocol):
        clusters, self.positions = np.unique(groups, return_inverse=True)
        sizes = np.bincount(self.positions)
        rng = np.random.default_rng(protocol["seed"])
        self.draws = rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)),
                                     size=protocol["repetitions"]).astype(float)
        self.denominators = self.draws @ sizes
        self.n = len(groups)
        self.shape = len(self.draws), len(clusters)

    def summarize(self, columns):
        by_thread = np.column_stack([np.bincount(self.positions, weights=col) for col in columns.values()])
        draws = 100 * (self.draws @ by_thread) / self.denominators[:, None]
        ci95 = np.quantile(draws, [.025, .975], axis=0).T
        return {key: {"total": float(by_thread[:, i].sum()),
                      "per100": float(100 * by_thread[:, i].sum() / self.n),
                      "ci95": ci95[i].tolist()} for i, key in enumerate(columns)}, draws


def verify_hashes(manifest, directories):
    for label, files in manifest.items():
        for name, expected in files.items():
            check(digest(directories[label] / name), expected, f"{label}/{name}")


def score_arms(source, model, pool_groups):
    selection = json_file(source / f"{model}-selection.json")
    scores = load_jsonl((source / f"{model}-scores.jsonl").read_bytes().splitlines())
    frozen = {r["id"]: r for r in selection}
    by_id = {r["id"]: r for r in scores}
    check(len(selection), 610, "selected targets")
    check(len(by_id), len(scores), "distinct scored target ids")
    check(set(by_id), set(frozen), "selected and scored targets")
    ordered = sorted(frozen)
    roster = {key: np.asarray([frozen[i][key] for i in ordered]) for key in ("fold", "group", "label", "original_c0")}
    check(np.bincount(roster["fold"]).tolist(), [121, 119, 125, 124, 121], "frozen matched-fold calls")
    for group in np.unique(roster["group"]):
        check(len(np.unique(roster["fold"][roster["group"] == group])), 1, "roster thread spans one fold")
    check(set(roster["group"]).issubset(set(pool_groups)), True, "group in matched pool")
    arms = {arm: [] for arm in ("C0", "C1", "C2", "C4")}
    for target in ordered:
        seen = by_id[target]["arms"]
        check(set(seen), set(arms), "expected scoring arms")
        check(seen["C1"]["tokens"], seen["C4"]["tokens"], "exact matched length")
        for arm, entries in arms.items():
            record = seen[arm]
            check(record["truncated"], False, "filler roster truncation")
            margin = record["logit_H"] - record["logit_N"]
            check(record["d"], margin, "recorded H-N margin")
            check(record["action"], "H" if margin > 0 else "N", "stored action from H-N")
            entries.append(margin)
    return ordered, roster, {arm: np.asarray(margins) for arm, margins in arms.items()}


def diagnostic_controls(roster, m0, flips, signed_gain):
    baseline = m0 > 0
    random = np.zeros(len(baseline))
    near = np.zeros(len(baseline))
    thirds = np.zeros(len(baseline))
    strata = []
    for fold in range(5):
        for blocked in (False, True):
            indexes = np.flatnonzero((roster["fold"] == fold) & (baseline == blocked))
            if not len(indexes):
                continue
            magnitude = np.abs(m0[indexes])
            ordered = indexes[np.lexsort((indexes, magnitude))]
            calls = int(flips[indexes].sum())
            random[indexes] = calls / len(indexes)
            near[ordered[:calls]] = 1
            lo, hi = np.sort(magnitude)[[(len(indexes)-1)//3, 2*(len(indexes)-1)//3]]
            bins = (magnitude > lo).astype(int) + (magnitude > hi)
            for b in np.unique(bins):
                cell = indexes[bins == b]
                thirds[cell] = flips[cell].mean()
            strata.append({"fold": fold, "c0_blocked": blocked, "n": len(indexes),
                           "c4_flips": calls, "c0_errors": int((signed_gain[indexes] == 1).sum()),
                           "margin_third_cutpoints": [float(lo), float(hi)]})
    return {"random": random * signed_gain, "near_margin": near * signed_gain,
            "random_margin_thirds": thirds * signed_gain}, strata


def arm_summary(margins, baseline, positive, condition):
    new = margins[condition] > 0
    shift = margins[condition] - margins["C0"]
    strata = {"all": np.ones(len(new), dtype=bool), "same_batch_c0_allow": ~baseline,
              "same_batch_c0_block": baseline}
    result = {}
    for name, idx in strata.items():
        old, new_action, y, shift_cell = baseline[idx], new[idx], positive[idx], shift[idx]
        changed = old != new_action
        result[name] = {"n": len(old), "flips": int(changed.sum()),
                        "allow_to_block": int((~old & new_action).sum()),
                        "block_to_allow": int((old & ~new_action).sum()),
                        "corrections": int((changed & (new_action == y)).sum()),
                        "regressions": int((changed & (new_action != y)).sum()),
                        "shift_negative": int((shift_cell < 0).sum()),
                        "shift_zero": int((shift_cell == 0).sum()),
                        "shift_positive": int((shift_cell > 0).sum()),
                        "shift_q10_q25_median_q75_q90": np.quantile(shift_cell, [.1, .25, .5, .75, .9]).tolist()
                        if len(shift_cell) else None}
    return result


def c4_replay(early, late, protocol):
    sizes = np.asarray(json_file(early / "cohort-groups.json"))
    check(sizes.tolist(), json_file(late / "cohort-groups.json"), "same matched thread sizes across batches")
    groups = np.repeat(np.arange(len(sizes)), sizes)
    inputs = {}
    for model in protocol["models"]:
        source = early if model in ("qwen", "ministral") else late
        ids, roster, margins = score_arms(source, model, groups)
        reference = json_file(source / "summary.json")["models"][model]
        effects = reference["effects"] if source == early else reference["primary"]["effects"]
        inputs[model] = ids, roster, margins, effects
    return c4_replay_arrays(sizes, inputs, protocol)


def c4_replay_arrays(sizes, inputs, protocol):
    groups = np.repeat(np.arange(len(sizes)), sizes)
    check((len(groups), len(np.unique(groups))), (12246, 997), "frozen matched pool")
    ids = {}
    res = {}
    for model in protocol["models"]:
        ids[model], roster, margins, effects = inputs[model]
        base, positive = margins["C0"] > 0, roster["label"] == 0
        signed = 2 * (base != positive).astype(int) - 1
        conditions = ("C1", "C2", "C4")
        gains = {arm: signed * (base != (margins[arm] > 0)) for arm in conditions}
        controls, strata = diagnostic_controls(roster, margins["C0"], base != (margins["C4"] > 0), signed)
        metrics = {f"{arm}_minus_C0": gains[arm] for arm in conditions}
        metrics["C4_minus_C1"] = gains["C4"] - gains["C1"]
        metrics.update(controls)
        metrics.update({f"C4_minus_{name}": gains["C4"] - values for name, values in controls.items()})
        # Give both denominators the same bootstrap draws.
        boot = ThreadBootstrap(groups, protocol["bootstrap"])
        thread_names = np.unique(groups)
        positions = np.searchsorted(thread_names, roster["group"])
        sums = np.column_stack([np.bincount(positions, weights=col, minlength=boot.shape[1])
                                for col in metrics.values()])
        sampled = boot.draws @ sums
        selected_sizes = np.bincount(positions, minlength=boot.shape[1])
        check(bool(np.all(selected_sizes <= sizes[thread_names])), True, "selection within matched thread sizes")
        selected_counts = boot.draws @ selected_sizes
        check(bool(np.all(selected_counts > 0)), True, "nonempty selected roster in bootstrap draws")
        quantities = {}
        for i, name in enumerate(metrics):
            total = float(sums[:, i].sum())
            item = {"total": total}
            for denom_name, denom, draws in (("matched_pool", len(groups), boot.denominators),
                                              ("selected", len(base), selected_counts)):
                item[denom_name] = {"per100": 100 * total / denom,
                                    "ci95": np.quantile(100 * sampled[:, i] / draws, [.025, .975]).tolist()}
            quantities[name] = item
        for key in ("C1_minus_C0", "C2_minus_C0", "C4_minus_C0", "C4_minus_C1"):
            check(np.isclose(quantities[key]["matched_pool"]["per100"], effects[key]["k1"]["per100"]), True,
                  f"{model} historical paired point {key}")
        res[model] = {"original_blocks": int((roster["original_c0"] == "H").sum()),
                      "same_batch_blocks": int(base.sum()), "same_batch_false_blocks": int((base & ~positive).sum()),
                      "C1_C4_action_disagreements": int(((margins["C1"] > 0) != (margins["C4"] > 0)).sum()),
                      "matched_counts_by_fold_and_action": strata,
                      "arm_summary": {name: arm_summary(margins, base, positive, name) for name in conditions},
                      "paired_effects": quantities}
        print(f"C4 {model}: {res[model]['same_batch_blocks']} same-batch blocks; "
              f"{int(gains['C4'].sum())} net corrections; validated historical contrasts.", flush=True)
    intersection = len(set.intersection(*(set(x) for x in ids.values())))
    check(intersection, 2, "four-model roster overlap")
    return {"n_matched": len(groups), "threads": len(np.unique(groups)), "four_model_overlap": intersection, "models": res}


def fit_thresholds(train, k, names):
    fitted_c0 = c0_threshold(train.margin, train.labels == 0, penalty=k)
    vals = np.sort(train.margin_after)
    low = np.nextafter(vals[0], -np.inf)
    grid = np.unique(np.r_[low, vals])
    counts_c1 = len(vals) - np.searchsorted(vals, grid, side="right")
    gap = np.abs(counts_c1 - (train.margin > fitted_c0).sum())
    cuts = {"aligned": float(grid[np.lexsort((grid, np.abs(grid), gap))[0]]),
            "zero": 0., "below_min": float(low), "train_max": float(vals[-1])}
    quantiles = {name: float(np.quantile(vals, int(name[1:]) / 100, method="higher"))
                 for name in names if name.startswith("q")}
    return fitted_c0, {**cuts, **quantiles}


def fold_options(data, t0, quotas, calls):
    base = data.margin > t0
    order = np.lexsort((data.ids, np.abs(data.margin - t0)))
    selected = {"margin": order[:calls]}
    for name in quotas[1:]:
        size = (int(name.split("_")[1]) * calls + 50) // 100
        selected[name] = pick_by_share(order, base, calls, size)
    for name, indices in selected.items():
        check(len(np.unique(indices)), calls, f"calls for {name}")
    return base, selected


def inner_choice(data, folds, outer, k, quotas, thresholds, calls):
    candidates = [(rule, quota) for rule in thresholds for quota in quotas]
    cumulative = np.zeros(len(candidates), dtype=np.int64)
    records = []
    for valid in range(5):
        if valid == outer:
            continue
        fit, held = data.subset((folds != outer) & (folds != valid)), data.subset(folds == valid)
        check(len(np.intersect1d(fit.groups, held.groups)), 0, "inner thread leakage")
        t0, t1 = fit_thresholds(fit, k, thresholds)
        base, chosen = fold_options(held, t0, quotas, calls[valid])
        errors = []
        for rule, quota in candidates:
            idx = chosen[quota]
            action = base.copy()
            action[idx] = held.margin_after[idx] > t1[rule]
            fp = int((action & (held.labels != 0)).sum())
            fn = int((~action & (held.labels == 0)).sum())
            errors.append([fp, fn])
        cumulative += [fp + k * fn for fp, fn in errors]
        records.append({"validation_fold": valid, "training_folds": sorted(set(range(5)) - {outer, valid}),
                        "c0_threshold": t0, "c1_thresholds": t1, "candidate_fp_fn": errors})
    return candidates[int(np.argmin(cumulative))], cumulative.tolist(), records


def policy_record(data, base, action, idx):
    blocks = int(base[idx].sum())
    record = list_summary(data, idx)
    record["initial_blocks"] = blocks
    return {**record, "initial_allows": len(idx) - blocks,
            "changed": int((base[idx] != action[idx]).sum())}


def fit_workpoint(data, folds, plan, historical):
    quotas = plan["selection_rules_in_tie_order"]
    thresholds = plan["threshold_rules_in_tie_order"]
    calls = plan["review_calls_by_fold"]
    actions = {}
    selected = {}
    decisions = {}
    for k in plan["cost_ratios"]:
        key = f"k{k}"
        actions[key] = {name: np.zeros(len(folds), dtype=bool) for name in ("zero", "fixed", "nested")}
        selected[key] = {name: np.zeros(len(folds), dtype=bool) for name in ("fixed", "nested")}
        decisions[key] = []
        for outer in range(5):
            test = folds == outer
            fit, held = data.subset(~test), data.subset(test)
            check(len(np.intersect1d(fit.groups, held.groups)), 0, "outer thread leakage")
            check(len(held.ids) * 5 // 100, calls[outer], "locked calls per fold")
            choice, errors, inner = inner_choice(data, folds, outer, k, quotas, thresholds, calls)
            t0, t1 = fit_thresholds(fit, k, thresholds)
            check(t0, historical["folds"][outer]["by_cost"][key]["c0_threshold"], "historical tuned threshold")
            zero, picks = fold_options(held, t0, quotas, calls[outer])
            actions[key]["zero"][test] = zero
            policies = {"zero": counts(zero, held.labels)}
            for arm, (rule, quota) in (("fixed", ("aligned", "block_100")), ("nested", choice)):
                idx = picks[quota]
                chosen = np.zeros(len(held.ids), dtype=bool)
                chosen[idx] = True
                policy = zero.copy()
                policy[idx] = held.margin_after[idx] > t1[rule]
                check(np.array_equal(policy[~chosen], zero[~chosen]), True, "shared threshold for all unselected")
                actions[key][arm][test], selected[key][arm][test] = policy, chosen
                policies[arm] = {**policy_record(held, zero, policy, idx), **counts(policy, held.labels),
                                 "c1_rule": rule, "c1_threshold": t1[rule], "quota": quota}
            decisions[key].append({"fold": outer, "n": len(held.ids), "c0_threshold": t0, "c1_thresholds": t1,
                                   "inner_candidate_weighted_loss": errors, "inner_folds": inner,
                                   "policies": policies})
        for arm in ("fixed", "nested"):
            check(int(selected[key][arm].sum()), sum(calls), "review calls")
    return actions, selected, decisions


def evaluate_workpoint(actions, groups, label_scopes, historical, protocol):
    result = {}
    for scope, (labels, inc) in label_scopes.items():
        y = labels[inc]
        boot = ThreadBootstrap(groups[inc], protocol["bootstrap"])
        differences = {}
        scopes = {}
        for k, arms in actions.items():
            penalty = int(k[1:])
            current = {name: scores[inc] for name, scores in arms.items()}
            errors = {name: counts(action, y) for name, action in current.items()}
            for field in ("false_positive", "false_negative"):
                check(errors["zero"][field], historical[scope]["by_cost"][k]["actions"]["tuned_c0"][field],
                      f"historical zero-additional {scope}, {k}, {field}")
            scopes[k] = {"actions": {name: {**error, "weighted_error": weighted_loss(error, penalty)}
                                    for name, error in errors.items()}, "comparisons": {}}
            for arm, base in (("nested", "zero"), ("fixed", "zero"), ("nested", "fixed")):
                delta = current[base].astype(int) - current[arm]
                fp_removed = int(delta[y != 0].sum())
                fn_added = int(delta[y == 0].sum())
                tag = f"{arm}_minus_{base}"
                differences[(k, tag)] = np.where(y == 0, -penalty * delta, delta)
                check(int(differences[(k, tag)].sum()),
                      weighted_loss(errors[base], penalty) - weighted_loss(errors[arm], penalty),
                      "weighted loss decomposition")
                scopes[k]["comparisons"][tag] = {"fp_removed": fp_removed, "fn_added": fn_added}
        summary, draws = boot.summarize(differences)
        for i, (key, value) in enumerate(summary.items()):
            k, tag = key
            if scope == "convokit" and tag == "nested_minus_zero":
                alpha = .05 / (len(actions) * len(protocol["models"]))
                value["bonferroni_family95_ci"] = np.quantile(draws[:, i], [alpha / 2, 1-alpha / 2]).tolist()
            scopes[k]["comparisons"][tag].update(value)
        result[scope] = {"n": len(y), "threads": boot.shape[1], "by_cost": scopes}
    return result


def workpoint_replay(args, protocol, sources):
    audit = json_file(args.prior_audit)
    prior = json_file(args.historical)
    for name in ("numeric_scores_sha256", "cad_manifest_sha256", "original_archive_sha256"):
        check(sources[name], audit["sources"][name], f"historical {name}")
    result, predictions = {}, {}
    with np.load(args.numeric_scores, allow_pickle=False) as arrays:
        rows = load_stage(args.data, "cad", arrays)
        folds, groups = arrays["cad_fold"], arrays["cad_group"]
        check((len(rows), len(np.unique(groups))), (13179, 1005), "CAD scope")
        check(sha256(folds.astype("<i8").tobytes()).hexdigest(), audit["sources"]["fold_sha256"], "frozen CAD folds")
        check(np.unique(folds).tolist(), list(range(5)), "historical fold IDs")
        for group in np.unique(groups):
            check(len(np.unique(folds[groups == group])), 1, "CAD thread spans one fold")
        labels, strict_labels, strict, _ = label_arrays(rows, author_records(args.author_cad, "v1.1")[0])
        check(int(strict.sum()), 13048, "author strict-label scope")
        scopes = {"convokit": (labels, np.ones(len(labels), dtype=bool)),
                  "author_v1_1_same_pool": (strict_labels, np.ones(len(labels), dtype=bool)),
                  "author_v1_1_strict": (strict_labels, strict)}
        predictions.update({"target_rank": arrays["cad_rank"], "fold": folds, "group_rank": groups,
                            "labels_convokit": labels, "labels_author": strict_labels, "mask_author_strict": strict})
        for model in protocol["models"]:
            data = paired(arrays, model, "cad")
            check(np.array_equal(data.labels, labels), True, "archived model label scope")
            action, chosen, folds_result = fit_workpoint(data, folds, protocol["workpoint"], prior["models"][model])
            result[model] = {"fits": folds_result, **evaluate_workpoint(action, data.groups, scopes,
                                                                        prior["models"][model], protocol)}
            for k, policies in action.items():
                predictions.update({f"{model}_{k}_{arm}": value for arm, value in policies.items()})
                predictions.update({f"{model}_{k}_{arm}_selected": mask for arm, mask in chosen[k].items()})
            print(f"Shared C0 {model}: verified old single-pass thresholds and FP/FN, "
                  "new 655-call policies at all four costs.", flush=True)
    np.savez_compressed(args.output / "workpoint_predictions.npz", **predictions)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "numeric-scores", "author-cad", "protocol", "input-hashes", "historical", "prior-audit", "early", "late", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    verify_hashes(json_file(args.input_hashes), {"early": args.early, "late": args.late})
    protocol = json_file(args.protocol)
    sources = {"numeric_scores_sha256": digest(args.numeric_scores), "cad_manifest_sha256": digest(args.data / "cad.jsonl"),
               "original_archive_sha256": digest(args.author_cad), "historical_sha256": digest(args.historical),
               "prior_audit_sha256": digest(args.prior_audit), "protocol_sha256": digest(args.protocol),
               "input_hash_manifest_sha256": digest(args.input_hashes), "script_sha256": digest(Path(__file__))}
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {"sources": sources, "bootstrap": protocol["bootstrap"],
                "software": {"python": sys.version.split()[0], "numpy": np.__version__}}
    with threadpool_limits(limits=1):
        write_json(args.output / "c4_diagnostic.json", {**settings, **c4_replay(args.early, args.late, protocol)})
        write_json(args.output / "shared_workpoint.json", {**settings, "models": workpoint_replay(args, protocol, sources)})


if __name__ == "__main__":
    main()
