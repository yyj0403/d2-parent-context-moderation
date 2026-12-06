"""Compare weighted CAD moderation errors using existing C0 and C1 scores."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from diagnostics import matched_threshold
from reviewer_replay import REPS, SEED, effect, load_stage, paired, pick_by_share
from run import write_json
from submission_cpu_audit import author_records, c0_threshold, counts, digest, json_file, label_arrays


def check(actual, expected, message):
    if actual != expected:
        raise ValueError(f"{message}: {actual!r} != {expected!r}")


def candidate_lists(data, calls, candidates):
    order = np.lexsort((data.ids, np.abs(data.margin)))
    lists = {"margin": order[:calls]}
    for name in candidates:
        if name == "margin":
            continue
        share = int(name.removeprefix("block_"))
        block_calls = (share * calls + 50) // 100
        lists[name] = pick_by_share(order, data.before, calls, block_calls)
    for name, selected in lists.items():
        check(len(np.unique(selected)), calls, f"unique reviewed targets for {name}")
    return lists


def review_options(data, fit, candidates, budget):
    threshold = matched_threshold(fit)
    final = data.margin_after > threshold
    calls = len(data.ids) * budget // 100
    lists = candidate_lists(data, calls, candidates)
    actions = {}
    for name, indices in lists.items():
        actions[name] = data.before.copy()
        actions[name][indices] = final[indices]
    return actions, lists, threshold


def inner_validation(data, folds, outer_held, candidates, budget):
    errors = {name: {"false_positive": 0, "false_negative": 0} for name in candidates}
    records = []
    for fold in np.unique(folds[~outer_held]):
        validate = folds == fold
        fit = ~(outer_held | validate)
        check(len(np.intersect1d(data.groups[fit], data.groups[validate])), 0, "inner thread overlap")
        held = data.subset(validate)
        actions, _, threshold = review_options(held, data.subset(fit), candidates, budget)
        detail = {}
        for name in candidates:
            result = counts(actions[name], held.labels)
            detail[name] = {key: result[key] for key in errors[name]}
            for key, count in detail[name].items():
                errors[name][key] += count
        records.append({"fold": int(fold), "fit_folds": np.unique(folds[fit]).tolist(),
                        "n": int(validate.sum()), "c1_threshold": threshold, "errors": detail})
    return errors, records


def weighted_loss(error, k):
    return error["false_positive"] + k * error["false_negative"]


def list_summary(data, positions):
    selected = data.ids[positions].astype("<i8")
    return {"calls": len(selected), "initial_blocks": int(data.before[positions].sum()),
            "list_sha256": sha256(np.sort(selected).tobytes()).hexdigest()}


def check_historical_baseline(actions, rows, archived):
    for policy, reference in (("fixed_review", "simple"), ("tuned_c0", "c0_tuned_k1")):
        check(counts(actions[1][policy], rows), archived["convokit"]["action_counts"][reference],
              f"historical k=1 {policy} counts")


def evaluate_model(data, folds, protocol, archived):
    cost_ratios = protocol["cost_ratios"]
    candidates = protocol["candidate_order_for_ties"]
    budget = protocol["budget_percent"]
    predictions = {k: {arm: np.empty(len(folds), dtype=bool)
                       for arm in ("tuned_c0", "fixed_review", "nested_review")} for k in cost_ratios}
    outer_records = []
    for fold in np.unique(folds):
        held = folds == fold
        fit, test = data.subset(~held), data.subset(held)
        check(len(np.intersect1d(fit.groups, test.groups)), 0, "outer thread overlap")
        cv_errors, inner_folds = inner_validation(data, folds, held, candidates, budget)
        actions, lists, c1_cut = review_options(test, fit, candidates, budget)
        old = archived["folds"][int(fold)]
        check(old["fold"], int(fold), "frozen fold order")
        check(c1_cut, old["cut"], "historical C1 threshold")
        fixed = list_summary(test, lists["block_100"])
        check(fixed["calls"], old["calls"], "historical fold calls")
        check(fixed["initial_blocks"], old["policy_breakdown"]["simple"]["selected_initial_blocks"],
              "historical fixed roster first-pass blocks")
        record = {"fold": int(fold), "n": len(test.ids), "c1_threshold": c1_cut,
                  "fixed_review": fixed, "inner_validation": inner_folds, "by_cost": {}}
        for k in cost_ratios:
            loss = {name: weighted_loss(cv_errors[name], k) for name in candidates}
            chosen = min(candidates, key=loss.__getitem__)
            cut = c0_threshold(fit.margin, fit.labels == 0, penalty=k)
            if k == 1:
                check(cut, old["c0_cut_for_k1"], "historical single-pass threshold")
            predictions[k]["tuned_c0"][held] = test.margin > cut
            predictions[k]["fixed_review"][held] = actions["block_100"]
            predictions[k]["nested_review"][held] = actions[chosen]
            record["by_cost"][f"k{k}"] = {"c0_threshold": cut, "inner_weighted_error": loss,
                                          "chosen_rule": chosen, **list_summary(test, lists[chosen])}
        outer_records.append(record)
    check(sum(row["fixed_review"]["calls"] for row in outer_records), protocol["outer_calls"], "total calls")
    check_historical_baseline(predictions, data.labels, archived)
    for k in cost_ratios:
        check(sum(row["by_cost"][f"k{k}"]["calls"] for row in outer_records), protocol["outer_calls"],
              f"total calls for k={k}")
        check(np.array_equal(predictions[k]["fixed_review"], predictions[1]["fixed_review"]), True,
              "fixed policy predictions identical across costs")
    return predictions, outer_records


def evaluate_labels(predictions, groups, labels, inclusion):
    y = labels[inclusion]
    g = groups[inclusion]
    results = {}
    pairs = (("fixed_review", "tuned_c0"), ("nested_review", "tuned_c0"), ("nested_review", "fixed_review"))
    for k, values in predictions.items():
        actions = {name: selected[inclusion] for name, selected in values.items()}
        errors = {name: counts(action, y) for name, action in actions.items()}
        comparisons = {}
        for new, base in pairs:
            result = effect(actions[base], actions[new], y, g)
            difference = weighted_loss(errors[base], k) - weighted_loss(errors[new], k)
            check(result["fp_removed"] - k * result["fn_added"], difference, "paired weighted error count")
            comparisons[f"{new}_minus_{base}"] = {"weighted_errors_saved": difference,
                                                    "fp_removed": result["fp_removed"],
                                                    "fn_added": result["fn_added"], **result[f"k{k}"]}
        results[f"k{k}"] = {"actions": {name: {**error, "weighted_error": weighted_loss(error, k)}
                                       for name, error in errors.items()}, "comparisons": comparisons}
    return {"n": len(y), "threads": len(np.unique(g)), "class_counts": np.bincount(y, minlength=4).tolist(),
            "by_cost": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("data", "numeric-scores", "author-cad", "protocol", "reference", "output"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    args = parser.parse_args()
    protocol = json_file(args.protocol)
    reference = json_file(args.reference)
    sources = {
        "numeric_scores_sha256": digest(args.numeric_scores), "cad_manifest_sha256": digest(args.data / "cad.jsonl"),
        "original_archive_sha256": digest(args.author_cad),
    }
    for name, value in sources.items():
        check(value, reference["sources"][name], name)
    sources["prior_audit_sha256"] = digest(args.reference)
    sources["protocol_sha256"] = digest(args.protocol)
    sources["script_sha256"] = digest(Path(__file__))
    summary = {"sources": sources, "software": {"python": sys.version.split()[0], "numpy": np.__version__,
                                               "scikit_learn": sklearn.__version__},
               "bootstrap": {"repetitions": REPS, "seed": SEED}, "models": {}}
    with np.load(args.numeric_scores, allow_pickle=False) as arrays, threadpool_limits(limits=1):
        folds = arrays["cad_fold"]
        sources["fold_sha256"] = sha256(folds.astype("<i8").tobytes()).hexdigest()
        check(sources["fold_sha256"], reference["sources"]["fold_sha256"], "frozen CAD folds")
        check(np.unique(folds).tolist(), list(range(5)), "fold IDs")
        rows = load_stage(args.data, "cad", arrays)
        check(len(rows), 13179, "original CAD size")
        official_rows, _ = author_records(args.author_cad, "v1.1")
        original, official, strict, _ = label_arrays(rows, official_rows)
        for model in protocol["models"]:
            data = paired(arrays, model, "cad")
            check(np.array_equal(data.labels, original), True, "original reference labels")
            predictions, outer = evaluate_model(data, folds, protocol, reference["budget"][model])
            all_rows = np.ones(len(rows), dtype=bool)
            result = {"folds": outer}
            for key, labels, inclusion in (("convokit", original, all_rows),
                                            ("author_v1_1_same_pool", official, all_rows),
                                            ("author_v1_1_strict", official, strict)):
                result[key] = evaluate_labels(predictions, data.groups, labels, inclusion)
                check(result[key]["class_counts"], reference["budget"][model][key]["class_counts"],
                      f"historical label counts for {key}")
                old = reference["budget"][model][key]["comparisons"]["simple_minus_c0_tuned_k1"]["k1"]
                replay = result[key]["by_cost"]["k1"]["comparisons"]["fixed_review_minus_tuned_c0"]
                check(replay["per100"], old["per100"], f"historical k=1 {key} point estimate")
                check(np.allclose(replay["ci95"], old["ci95"], rtol=0, atol=1e-12), True,
                      f"historical k=1 {key} confidence interval")
            summary["models"][model] = result
            print(f"{model}: 655 calls verified; all three k=1 historical estimates and intervals reproduced.")
    write_json(args.output, summary)


if __name__ == "__main__":
    main()
