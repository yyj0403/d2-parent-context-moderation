"""Audit D2 submission comparisons using frozen scores and official CAD labels."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import md5, sha256
from io import TextIOWrapper
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from reviewer_replay import effect, load_stage, paired, routing
import summarize_c4


MODELS = ("qwen", "ministral", "olmo", "gemma4")
ARMS = ("C0", "C1", "C2", "C4")
COST_RATIOS = (1, 2, 3, 5)
LABELS = ("IdentityDirectedAbuse", "Neutral", "CounterSpeech")
AUTHOR_ARCHIVE_MD5 = "63091d7a48bac5666e818fefed1f6575"
CAD_FOLD_SHA256 = "7874f969f487a411fd1d006d53c30eb5a64874df57609f445d50fe5ad606eedd"
LABEL_SOURCE = "https://zenodo.org/records/4881008"


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def author_records(archive, version):
    filename = {"v1": "data/cad_v1.tsv", "v1.1": "data/cad_v1_1.tsv"}[version]
    entries = defaultdict(list)
    with ZipFile(archive) as outer, outer.open(filename) as inner:
        rows = csv.DictReader(TextIOWrapper(inner, encoding="utf-8-sig", newline=""), delimiter="\t", quoting=csv.QUOTE_NONE)
        raw_hash = sha256()
        for row in rows:
            identifier = row["info_id"]
            assert identifier and row["id"] and row["annotation_Primary"]
            entries[identifier].append((row["id"], row["annotation_Primary"], row["info_thread.id"], row["split"]))
            raw_hash.update((row["id"] + "\t" + identifier + "\t" + row["annotation_Primary"] + "\n").encode())
    assert sum(map(len, entries.values())) == 27494 and len(entries) == 26550
    assert all(len({row[2:] for row in items}) == 1 for items in entries.values())
    return entries, raw_hash.hexdigest()


def task_label(labels):
    if LABELS[0] in labels:
        return 0
    if labels == {LABELS[1]}:
        return 1
    if labels == {LABELS[2]}:
        return 2
    return 3  # Other original labels remain identifiable as a negative category.


def label_arrays(rows, authors):
    ids = [row["idx"] for row in rows]
    missing = [i for i in ids if i not in authors]
    if missing:
        raise ValueError(f"{len(missing)} scored CAD IDs could not be linked exactly to this original release")
    memberships = [set(label for _, label, _, _ in authors[i]) for i in ids]
    for row in rows:
        author_row = authors[row["idx"]][0]
        assert row["group"] == author_row[2] and row["split"] == author_row[3]
    current = np.array([r["label"] for r in rows], dtype=np.int8)
    alternative = np.array([task_label(s) for s in memberships], dtype=np.int8)
    strict = np.array([len(s) == 1 and bool(s & set(LABELS)) for s in memberships])
    return current, alternative, strict, memberships


def label_summary(indices, current, alternative, strict, memberships, rows):
    ids = indices.tolist()
    match_sets = Counter((LABELS[current[i]], "+".join(sorted(memberships[i]))) for i in ids)
    return {
        "n": len(indices),
        "matched_unique_info_id": len(indices),
        "unmatched": 0,
        "threads": len({rows[i]["group"] for i in ids}),
        "mixed_categories": sum(len(memberships[i]) > 1 for i in ids),
        "binary_disagreement": int(np.count_nonzero((current[indices] == 0) != (alternative[indices] == 0))),
        "strict_single_label_eligible": int(strict[indices].sum()),
        "binary_changed_to_identity": int(np.count_nonzero((current[indices] != 0) & (alternative[indices] == 0))),
        "binary_changed_from_identity": int(np.count_nonzero((current[indices] == 0) & (alternative[indices] != 0))),
        "cross_tab": [{"convokit_primary": a, "original_tag_set": b, "n": n}
                      for (a, b), n in sorted(match_sets.items())],
    }


def new_identity_candidates(project, authors, rows):
    """Apply the original non-label eligibility filters to unscored identity-tagged records."""
    from cad import SHA256, SPLITS, available
    from run import load_data, normalized

    path = project / "data/contextual-abuse.zip"
    assert digest(path) == SHA256
    with ZipFile(path) as archive:
        utterances = {row["id"]: row for row in (json.loads(line) for line in archive.open("utterances.jsonl"))}
    assert len(utterances) == 26550 and utterances.keys() == authors.keys()
    gold, _ = load_data(project / "data")
    gold_texts = {normalized(row[field]) for row in gold for field in ("target", "context")}
    assert all(target["conversation_id"] == authors[key][0][2]
               and target["meta"]["split"] == authors[key][0][3]
               for key, target in utterances.items())
    stored_last_agreement = sum(target["meta"]["annotation_Primary"] == authors[key][-1][1]
                                for key, target in utterances.items())
    scored = {r["idx"] for r in rows}
    retained = Counter()
    excluded = Counter()
    for key, target in utterances.items():
        if key in scored or key not in authors or LABELS[0] not in {row[1] for row in authors[key]}:
            continue
        meta = target["meta"]
        if meta["entry_type"] != "comment" or meta["split"] not in SPLITS:
            excluded["comment_or_split"] += 1
            continue
        if not available(target["text"]) or str(meta.get("info_image.saved")) == "1":
            excluded["target_text_or_image"] += 1
            continue
        parent_key = target.get("reply-to")
        parent = utterances.get(parent_key) or (utterances.get(f"{parent_key}-post") if parent_key else None)
        if parent is None or parent["conversation_id"] != target["conversation_id"]:
            excluded["missing_same_thread_parent"] += 1
            continue
        if not available(parent["text"]) or str(parent["meta"].get("info_image.saved")) == "1":
            excluded["parent_text_or_image"] += 1
            continue
        earlier = ((parent.get("timestamp"), target.get("timestamp")),
                   (parent["meta"].get("info_order"), meta.get("info_order")))
        if any(isinstance(p, (int, float)) and isinstance(t, (int, float)) and p > t for p, t in earlier):
            excluded["nonpreceding_parent"] += 1
            continue
        if any(normalized(row["text"]) in gold_texts for row in (target, parent)):
            excluded["exact_gold_overlap"] += 1
            continue
        retained[meta["annotation_Primary"]] += 1
    return {"release_ids_verified": len(utterances), "last_author_row_matches_convokit": stored_last_agreement,
            "new_unscored_identity": sum(retained.values()), "by_stored_primary": dict(retained),
            "otherwise_excluded_by_first_filter": dict(excluded)}


def c0_threshold(margin, positive, penalty):
    all_scores = np.sort(margin)
    grid = np.unique(np.r_[np.nextafter(all_scores[0], -np.inf), 0.0, all_scores])
    negatives = np.sort(margin[~positive])
    positives = np.sort(margin[positive])
    fp = len(negatives) - np.searchsorted(negatives, grid, side="right")
    fn = np.searchsorted(positives, grid, side="right")
    losses = fp + penalty * fn
    pick = np.lexsort((grid, np.abs(grid), losses))[0]
    return float(grid[pick])


def policy_actions(data, folds):
    selection, c1_aligned, _, fold_info = routing(data, folds, 5, True)
    action_pool = {name: np.where(selection[name], c1_aligned, data.before) for name in ("margin", "flip", "action")}
    selection = {name: selection[name] for name in action_pool}
    selection["simple"] = np.zeros(len(data.ids), dtype=bool)
    action_pool["c0_fixed"] = data.before.copy()
    action_pool["c0_tuned_k1"] = data.before.copy()
    for run in fold_info:
        fold = run["fold"]
        held = folds == fold
        assert not np.intersect1d(data.groups[held], data.groups[~held]).size
        positions = np.flatnonzero(held)
        fit = c0_threshold(data.margin[~held], data.labels[~held] == 0, penalty=1)
        action_pool["c0_tuned_k1"][held] = data.margin[held] > fit
        order = np.lexsort((data.ids[held], np.abs(data.margin[held]), ~data.before[held]))
        selection["simple"][positions[order[:run["calls"]]]] = True
        run["c0_cut_for_k1"] = fit
    action_pool["simple"] = np.where(selection["simple"], c1_aligned, data.before)
    assert all(int(mask.sum()) == 655 for mask in selection.values())
    for run in fold_info:
        held = folds == run["fold"]
        before = data.before[held]
        run["policy_breakdown"] = {}
        for policy, predictions in action_pool.items():
            after = predictions[held]
            selected = selection[policy][held] if policy in selection else np.zeros(len(before), dtype=bool)
            run["policy_breakdown"][policy] = {
                "calls": int(selected.sum()),
                "selected_initial_blocks": int(np.count_nonzero(selected & before)),
                "selected_initial_allows": int(np.count_nonzero(selected & ~before)),
                "initial_block_to_allow": int(np.count_nonzero(before & ~after)),
                "initial_allow_to_block": int(np.count_nonzero(~before & after)),
            }
    return action_pool, selection, fold_info


def counts(actions, labels):
    positive = labels == 0
    return {
        "blocked": int(actions.sum()),
        "true_positive": int(np.count_nonzero(actions & positive)),
        "false_negative": int(np.count_nonzero(~actions & positive)),
        "false_positive": int(np.count_nonzero(actions & ~positive)),
        "neutral_false_positive": int(np.count_nonzero(actions & (labels == 1))),
        "counterspeech_false_positive": int(np.count_nonzero(actions & (labels == 2))),
        "other_negative_false_positive": int(np.count_nonzero(actions & (labels == 3))),
    }


def compare(actions, labels, groups, useful_pairs):
    comparisons = {}
    for new, base in useful_pairs:
        result = effect(actions[base], actions[new], labels, groups)
        result["disagreements"] = int(np.count_nonzero(actions[base] != actions[new]))
        result["equal_cost_net_events"] = result["fp_removed"] - result["fn_added"]
        shift = actions[base].astype(np.int8) - actions[new].astype(np.int8)
        result["neutral_fp_removed"] = int(shift[labels == 1].sum())
        result["counter_fp_removed"] = int(shift[labels == 2].sum())
        result["other_fp_removed"] = int(shift[labels == 3].sum())
        comparisons[f"{new}_minus_{base}"] = result
    return {"n": len(labels), "threads": len(np.unique(groups)),
            "class_counts": np.bincount(labels, minlength=4).tolist(),
            "action_counts": {k: counts(v, labels) for k, v in actions.items()}, "comparisons": comparisons}


def c4_input(project, rows, expected_summary):
    root = project / "results/c4_length_control_20261123"
    proto = json_file(root / "protocol.json")
    assert digest(root / "protocol.json") == expected_summary["protocol_sha256"]
    assert digest(project / "data/cad.jsonl") == proto["data_sha256"]
    groups = np.array(summarize_c4.verified_json(root / "cohort-groups.json", proto["groups_sha256"]), dtype=int)
    manifest = json_rows(project / "data/mechanism/cad_manifest.jsonl")
    raw_id_index = {row["idx"]: i for i, row in enumerate(rows)}
    members = {row["id"] for row in manifest}
    indices = np.array(sorted(raw_id_index[i] for i in members), dtype=int)
    assert len(indices) == len(manifest) == int(groups.sum()) == proto["cohort_n"] == 12246
    # The C4 archive retains full-CAD thread ranks, including unmatched threads of size zero.
    _, all_groups = np.unique([row["group"] for row in rows], return_inverse=True)
    c4_groups = all_groups[indices]
    assert np.array_equal(np.bincount(c4_groups, minlength=len(groups)), groups)
    positions = {rows[i]["idx"]: j for j, i in enumerate(indices)}
    donors = {r["id"]: r["donor"] for r in manifest}
    output = {}
    for model in ("qwen", "ministral"):
        recorded = summarize_c4.summary(root, model, proto, groups)
        archived_model = expected_summary["models"][model]
        for name in ("C4_minus_C1", "C4_minus_C0"):
            for penalty in COST_RATIOS:
                k = f"k{penalty}"
                assert np.allclose(recorded["effects"][name][k]["ci95"],
                                   archived_model["effects"][name][k]["ci95"], rtol=1e-10, atol=1e-12)
                assert recorded["effects"][name][k]["per100"] == archived_model["effects"][name][k]["per100"]
        roster = json_file(root / f"{model}-selection.json")
        scored = {row["id"]: row["arms"] for row in json_rows(root / f"{model}-scores.jsonl")}
        assert all(r["donor"] == donors[r["id"]] for r in roster)
        assert all(rows[raw_id_index[r["id"]]]["label"] == r["label"] for r in roster)
        pick = np.array([positions[r["id"]] for r in roster], dtype=int)
        assert np.array_equal(c4_groups[pick], [r["group"] for r in roster])
        assert len(pick) == len(np.unique(pick)) == 610
        by_arm = {name: np.zeros(len(indices), dtype=bool) for name in ("initial", *ARMS)}
        by_arm["initial"][pick] = [r["original_c0"] == "H" for r in roster]
        numeric = {}
        for arm in ARMS:
            arm_rows = [scored[r["id"]][arm] for r in roster]
            for field in ("logit_H", "logit_N", "d", "tokens"):
                numeric[f"{model}_{arm}_{field}"] = np.array([a[field] for a in arm_rows])
            derived = numeric[f"{model}_{arm}_logit_H"] > numeric[f"{model}_{arm}_logit_N"]
            assert np.array_equal(derived, np.array([a["action"] == "H" for a in arm_rows]))
            by_arm[arm][pick] = derived
        assert np.array_equal(numeric[f"{model}_C1_tokens"], numeric[f"{model}_C4_tokens"])
        output[model] = (pick, by_arm, numeric, recorded)
    return indices, c4_groups, proto, output


def write_public_c4(path, numbers, indices, groups, orig_label, v11_label, v11_strict, sources):
    # Preserve bootstrap group order so the public CI replays exactly.
    # Randomize target positions independently of the public bootstrap seed.
    rng = np.random.default_rng()
    key_order = rng.permutation(len(indices))
    order = np.argsort(key_order)
    archive = {
        "group": groups[order].astype(np.int16), "label_convokit": orig_label[indices][order],
        "label_original_v1_1": v11_label[indices][order], "strict_v1_1": v11_strict[indices][order],
        "protocol_sha256": np.array(sources["protocol_sha256"]),
        "original_v1_1_sha256": np.array(sources["original_archive_sha256"]),
        "c4_equivalence_margin": np.array(0.25),
    }
    for model, (pick, by_arm, numeric, _) in numbers.items():
        perm = np.argsort(key_order[pick])
        archive[f"{model}_positions"] = key_order[pick][perm].astype(np.int16)
        archive[f"{model}_original_block"] = by_arm["initial"][pick][perm]
        archive.update({name: values[perm] for name, values in numeric.items()})
    np.savez_compressed(path, **archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--numeric-scores", required=True, type=Path)
    parser.add_argument("--author-cad", required=True, type=Path)
    parser.add_argument("--c4-reference", required=True, type=Path)
    parser.add_argument("--replay-reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    assert md5(args.author_cad.read_bytes()).hexdigest() == AUTHOR_ARCHIVE_MD5
    args.output.mkdir(parents=True, exist_ok=True)
    score_file = np.load(args.numeric_scores, allow_pickle=False)
    folds = score_file["cad_fold"]
    assert sha256(folds.astype("<i8").tobytes()).hexdigest() == CAD_FOLD_SHA256
    rows = load_stage(args.project / "data", "cad", score_file)
    assert len(rows) == 13179
    expected_replay = json_file(args.replay_reference)
    sources = {
        "original_archive_url": LABEL_SOURCE, "original_archive_md5": AUTHOR_ARCHIVE_MD5,
        "original_archive_sha256": digest(args.author_cad),
        "numeric_scores_sha256": digest(args.numeric_scores), "fold_sha256": CAD_FOLD_SHA256,
        "cad_manifest_sha256": digest(args.project / "data/cad.jsonl"),
        "protocol_sha256": digest(args.project / "results/c4_length_control_20261123/protocol.json"),
    }
    report = {"sources": sources, "software": {"python": sys.version.split()[0], "numpy": np.__version__,
                                               "scikit_learn": sklearn.__version__},
              "data_audit": {}, "budget": {}, "c4": {}, "full_matched": {}}
    variants = {}
    c4_pairs = (("C1","C2"),("C2","C0"),("C4","C1"),("C4","C0"),("C4","C2"),("C4","initial"))
    policy_pairs = (("simple","margin"),("action","simple"),("action","flip"),("action","margin"),
                    ("simple","c0_fixed"),("action","c0_fixed"),("c0_tuned_k1","c0_fixed"),
                    ("simple","c0_tuned_k1"),("action","c0_tuned_k1"))
    with threadpool_limits(limits=1):
        indices, groups, proto, c4 = c4_input(args.project, rows, json_file(args.c4_reference))
        for version in ("v1", "v1.1"):
            original, version_hash = author_records(args.author_cad, version)
            initial, labelled, strict, tags = label_arrays(rows, original)
            variants[version] = labelled, strict
            check = {"row_and_tag_sha256": version_hash}
            check["base"] = label_summary(np.arange(len(rows)), initial, labelled, strict, tags, rows)
            check["matched"] = label_summary(indices, initial, labelled, strict, tags, rows)
            check["c4_rosters"] = {
                model: label_summary(indices[pick], initial, labelled, strict, tags, rows)
                for model, (pick, _, _, _) in c4.items()
            }
            check["coverage"] = new_identity_candidates(args.project, original, rows)
            report["data_audit"][version] = check
        all_rows = np.arange(len(rows))
        lab_v11, strict_v11 = variants["v1.1"]
        settings = {"convokit": (all_rows, initial), "author_v1_same_pool": (all_rows, variants["v1"][0]),
                    "author_v1_1_same_pool": (all_rows, lab_v11),
                    "author_v1_1_strict": (np.flatnonzero(strict_v11), lab_v11)}
        cad_members = {r["idx"]: i for i, r in enumerate(rows)}
        for model in MODELS:
            data = paired(score_file, model, "cad")
            for arm, expected in (("C0", data.margin), ("C1", data.margin_after)):
                raw = json_rows(args.project / f"results/{model}/cad_P1_{arm}.jsonl")
                lookup = {v["idx"]: v["d"] for v in raw}
                assert len(lookup) == len(raw) == len(rows) and lookup.keys() == cad_members.keys()
                assert np.array_equal([lookup[r["idx"]] for r in rows], expected)
            actions, selection, fold_info = policy_actions(data, folds)
            expected = expected_replay["budget"][model]["cad"]["5"]["effects"]["action_vs_margin"]
            reproduced = effect(actions["margin"], actions["action"], initial, data.groups)
            for penalty in COST_RATIOS:
                key = f"k{penalty}"
                assert abs(reproduced[key]["per100"] - expected[key]["per100"]) < 1e-12
                assert np.allclose(reproduced[key]["ci95"], expected[key]["ci95"], atol=1e-12, rtol=1e-10)
            result = {"folds": fold_info, "policy_overlap": int(np.count_nonzero(selection["simple"] & selection["action"]))}
            for version, (inc, lab) in settings.items():
                subset = compare({k: v[inc] for k, v in actions.items()}, lab[inc], data.groups[inc], policy_pairs)
                subset["baseline_policy_counts"] = {
                    k: {"selected": int(v[inc].sum()), "selected_initial_blocks": int((v[inc] & data.before[inc]).sum())}
                    for k, v in selection.items()}
                result[version] = subset
            report["budget"][model] = result
            print(f"{model}: raw CAD margins, fold choices and archived action result verified", flush=True)
        for model, (pick, arms, numeric, recorded) in c4.items():
            assert len(pick) == 610
            result = {"length_exact": recorded["c4_exact_matches"], "selection_size": len(pick)}
            for version, (_, lab) in settings.items():
                use = strict_v11[indices] if version.endswith("strict") else np.ones(len(indices), dtype=bool)
                comparison = compare({k: v[use] for k, v in arms.items()}, lab[indices][use], groups[use], c4_pairs)
                comparison["selected"] = int(use[pick].sum())
                comparison["comparison_only"] = True
                ci = comparison["comparisons"]["C4_minus_C1"]["k1"]["ci95"]
                width = proto["equivalence_margin_per100"]
                comparison["practical_equivalence_at_original_margin"] = bool(-width < ci[0] and ci[1] < width)
                if version == "convokit":
                    for name in ("C4_minus_C1", "C4_minus_C0"):
                        assert np.allclose(comparison["comparisons"][name]["k1"]["ci95"],
                                           recorded["effects"][name]["k1"]["ci95"], atol=1e-12, rtol=1e-10)
                # The shared placeholders for unselected targets carry no standalone action semantics.
                comparison.pop("action_counts")
                result[version] = comparison
            report["c4"][model] = result
            pool = "mechanism" if model == "qwen" else "ministral_parent_replication"
            raw_scores = {r["id"]: r["arms"] for r in json_rows(args.project / f"results/{pool}/cad_scores.jsonl")}
            assert raw_scores.keys() == {rows[i]["idx"] for i in indices}
            scores = {arm: np.array([raw_scores[rows[i]["idx"]][arm]["action"] == "H" for i in indices])
                      for arm in ("C0", "C1", "C2")}
            report["full_matched"][model] = {}
            for version, (_, lab) in settings.items():
                use = strict_v11[indices] if version.endswith("strict") else np.ones(len(indices), dtype=bool)
                result = compare({k: v[use] for k, v in scores.items()}, lab[indices][use], groups[use],
                                 (("C1","C2"),("C2","C0"),("C1","C0")))
                report["full_matched"][model][version] = result
            print(f"{model}: C4 same-batch reference intervals and exact lengths verified", flush=True)
        write_public_c4(args.output / "c4_deidentified_scores.npz", c4, indices, groups, initial,
                        lab_v11, strict_v11, sources)
    (args.output / "submission_cpu_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
