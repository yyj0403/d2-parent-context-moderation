"""Check the locked lexical proxy against existing CAD parent annotations."""

import json
from collections import Counter
from zipfile import ZipFile

import numpy as np

from mechanism import DATA, OUTPUT, bootstrap_gain, lexicon
from run import DATA as INPUT, read_rows


ABUSE_TAGS = {"IdentityDirectedAbuse", "AffiliationDirectedAbuse", "PersonDirectedAbuse"}


def prompt_lengths(cohort, scores):
    manifest = {row["id"]: row for row in read_rows(DATA / f"{cohort}_manifest.jsonl")}
    arms = ("C0", "C1", "C2", "C3")
    assert len(scores) == len(manifest) == len({row["id"] for row in scores})
    assert {row["id"] for row in scores} == manifest.keys()
    assert all(set(row["arms"]) == set(arms) for row in scores)
    tokens = {arm: np.array([row["arms"][arm]["tokens"] for row in scores]) for arm in arms}
    hits = np.array([manifest[row["id"]]["lexicon_hits"] > 0 for row in scores])
    return {
        "arms": {arm: {"median": float(np.median(lengths)), "p95": float(np.quantile(lengths, 0.95))}
                 for arm, lengths in tokens.items()},
        "true_minus_mismatch_abs_p95": float(np.quantile(np.abs(tokens["C1"] - tokens["C2"]), 0.95)),
        "mask_minus_true_hits_median": float(np.median((tokens["C3"] - tokens["C1"])[hits])),
    }


def main():
    with ZipFile(INPUT / "contextual-abuse.zip") as archive, archive.open("utterances.jsonl") as stream:
        tags = {row["id"]: row["meta"]["annotation_Primary"] for row in map(json.loads, stream)}
    targets = {row["idx"]: row for row in read_rows(INPUT / "cad.jsonl")}
    frozen = read_rows(DATA / "cad_manifest.jsonl")
    matcher, _ = lexicon()
    parents = {row["parent_id"]: row["context"] for row in targets.values()}
    confusion = Counter()
    for parent_id, text in parents.items():
        initial = tags[parent_id]
        if initial == "Neutral" or initial in ABUSE_TAGS:
            label = "neutral" if initial == "Neutral" else "abuse"
            confusion[f"{label}_{'hit' if matcher.search(text) else 'no_hit'}"] += 1
    overlap = Counter()
    equal_annotation = set()
    comparable = ABUSE_TAGS | {"Neutral"}
    for pair in frozen:
        left = tags[targets[pair["id"]]["parent_id"]]
        right = tags[targets[pair["donor"]]["parent_id"]]
        if left in comparable and right in comparable:
            key = "same_binary_annotation" if (left in ABUSE_TAGS) == (right in ABUSE_TAGS) else "different_binary_annotation"
            overlap[key] += 1
            if key == "same_binary_annotation":
                equal_annotation.add(pair["id"])
    out = {"unique_cad_parents": len(parents), "cue_by_parent_annotation": confusion,
           "locked_c2_recipients": len(frozen), "matched_binary_parent_annotations": overlap}
    if (OUTPUT / "cad_done.json").exists():
        cad_scores = read_rows(OUTPUT / "cad_scores.jsonl")
        used = [row for row in cad_scores if row["id"] in equal_annotation]
        y = np.array([targets[row["id"]]["label"] == 0 for row in used])
        groups = np.array([targets[row["id"]]["group"] for row in used])
        actions = {c: np.array([row["arms"][c]["action"] == "H" for row in used]) for c in ("C0", "C1", "C2")}
        out["same_annotation_effects"] = {}
        for old, new in (("C0", "C2"), ("C2", "C1")):
            delta = (actions[old] != y).astype(int) - (actions[new] != y).astype(int)
            out["same_annotation_effects"][f"{new}_vs_{old}"] = {
                "n": len(delta), "net_per100": float(100 * delta.mean()), "ci95": bootstrap_gain(delta, groups),
            }
        out["actual_prompt_tokens"] = {
            cohort: prompt_lengths(cohort, scores)
            for cohort, scores in (("gold_dev", read_rows(OUTPUT / "gold_dev_scores.jsonl")),
                                   ("gold_confirm", read_rows(OUTPUT / "gold_confirm_scores.jsonl")),
                                   ("cad", cad_scores))
        }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
