"""Verify the four-arm C4 run and summarize fixed-list paired effects."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from c4_length_control import ARMS, digest
from reviewer_replay import effect
from run import read_rows, write_json

import json


def verified_json(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Hash mismatch: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def summary(root, model, protocol, group_sizes):
    done = json.loads((root / f"{model}-done.json").read_text(encoding="utf-8"))
    assert done["targets"] == 610 and done["conditions"] == list(ARMS)
    plan = verified_json(root / f"{model}-plan.json", done["plan_sha256"])
    assert plan["protocol_sha256"] == digest(root / "protocol.json")
    assert plan["scorer"] == done["scorer"]
    score_path = root / f"{model}-scores.jsonl"
    assert digest(score_path) == done["score_sha256"]
    scores = read_rows(score_path)
    lookup = {row["id"]: row["arms"] for row in scores}
    selection = verified_json(root / f"{model}-selection.json", protocol["models"][model]["selection_sha256"])
    ids = [row["id"] for row in selection]
    assert len(ids) == len(lookup) == len(scores) == 610
    assert set(ids) == set(lookup) == set(plan["targets"])
    assert all(set(lookup[idx]) == set(ARMS) for idx in ids)
    lengths = {a:np.array([lookup[idx][a]["tokens"] for idx in ids]) for a in ARMS}
    gap = lengths["C4"] - lengths["C1"]
    assert np.max(np.abs(gap)) <= 2 and int((gap == 0).sum()) == plan["exact"]
    assert all(lookup[idx]["C4"]["tokens"] == plan["targets"][idx]["tokens"] for idx in ids)
    for row in scores:
        assert all(not arm["truncated"] and (arm["d"] > 0) == (arm["action"] == "H")
                   for arm in row["arms"].values())
    chosen_groups = np.array([row["group"] for row in selection])
    # All arms leave unselected targets identical. Retain them in every thread denominator.
    residuals = group_sizes - np.bincount(chosen_groups, minlength=len(group_sizes))
    assert (residuals >= 0).all()
    groups = np.r_[chosen_groups, np.repeat(np.arange(len(group_sizes)), residuals)]
    assert len(groups) == protocol["cohort_n"]
    labels = np.r_[[row["label"] for row in selection], np.zeros(residuals.sum(), dtype=int)]
    fixed = np.zeros(len(groups), dtype=bool)
    fixed[:610] = [row["original_c0"] == "H" for row in selection]
    assert fixed.sum() == 610
    actions = {"archive_initial":fixed}
    shifts = {}
    for arm in ARMS:
        current = np.array([lookup[idx][arm]["action"] == "H" for idx in ids])
        actions[arm] = np.r_[current, fixed[610:]]
        if arm != "C4":
            old = np.array([row["archived"][arm]["action"] == "H" for row in selection])
            shifts[arm] = int((old != current).sum())
    comparisons = {f"{arm}_minus_initial":effect(fixed,actions[arm],labels,groups) for arm in ARMS}
    comparisons.update({f"{new}_minus_{old}":effect(actions[old],actions[new],labels,groups)
                        for old,new in combinations(ARMS,2)})
    primary = comparisons["C4_minus_C1"]["k1"]
    margin = protocol["equivalence_margin_per100"]
    low,high = primary["ci95"]
    return {"selection_size":610,"evaluation_size":len(groups),"selected_original_c0_blocks":int(fixed.sum()),
            "c1_median_tokens":float(np.median(lengths["C1"])),
            "c4_exact_matches":int((gap == 0).sum()),"c4_max_abs_token_difference":int(np.max(np.abs(gap))),
            "c4_token_differences":{str(k):int((gap==k).sum()) for k in sorted(set(gap))},
            "actions_disagree_with_previous_same_arm":shifts,
            "paired_action_disagreements":{"C4_minus_C1":int((actions["C4"] != actions["C1"]).sum()),
                                           "C4_minus_C2":int((actions["C4"] != actions["C2"]).sum())},
            "analytical_margin_passed":(-margin<low and high<margin),
            "gpu_synced_seconds":float(sum(row["batch_seconds_share"] for row in scores)),
            "peak_gpu_gib":done["peak_gpu_allocated_gib"], "effects":comparisons}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    root=args.directory
    protocol=json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    counts=np.array(verified_json(root / "cohort-groups.json",protocol["groups_sha256"]))
    assert counts.sum()==12246
    with threadpool_limits(limits=1):
        out={m:summary(root,m,protocol,counts) for m in ("qwen","ministral")}
    write_json(root / "summary.json", {"protocol_sha256":digest(root / "protocol.json"),
                                       "models":out})
    for m, r in out.items():
        print(m,r["c4_exact_matches"],r["c4_max_abs_token_difference"],
              r["effects"]["C4_minus_C1"]["k1"],r["analytical_margin_passed"])


if __name__=="__main__":
    main()
