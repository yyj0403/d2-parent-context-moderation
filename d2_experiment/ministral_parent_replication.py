"""Replicate the frozen CAD parent-swap contrast on Ministral with paired batching."""

import json
from pathlib import Path

import numpy as np

import mechanism
import run
from run_ministral import CorrectedMinistralScorer


ARMS = ("C0", "C1", "C2")
ROOT = run.OUTPUT / "ministral_parent_replication"


def score():
    scorer = CorrectedMinistralScorer(Path("model/ministral"), "ministral")
    original = json.loads((run.OUTPUT / "ministral/probe_report.json").read_text())
    assert scorer.model_identity == original["scorer"]
    scorer.label_ids = original["label_ids"]
    path = ROOT / "cad_scores.jsonl"
    finished = {row["id"] for row in run.read_rows(path)}
    jobs = [(match, cases[:len(ARMS)]) for match, cases in mechanism.inputs("cad", scorer)
            if match["id"] not in finished]
    jobs.sort(key=lambda job: (max(case["tokens"] for case in job[1]), job[0]["id"]))
    if not jobs:
        return
    scorer.load_model()
    size = 2
    offset = 0
    with path.open("a", encoding="utf8", newline="\n") as stream:
        while offset < len(jobs):
            batch = jobs[offset:offset + size]
            try:
                answers, elapsed = scorer.forward([case for _, cases in batch for case in cases])
            except scorer.torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
                size = 1
                scorer.torch.cuda.empty_cache()
                continue
            for i, (match, _) in enumerate(batch):
                arms = dict(zip(ARMS, answers[i * len(ARMS):(i + 1) * len(ARMS)], strict=True))
                stream.write(json.dumps({"id": match["id"], "arms": arms,
                                         "batch_seconds_share": elapsed / len(batch)}) + "\n")
            stream.flush()
            offset += len(batch)
            if offset % 1000 == 0 or offset == len(jobs):
                print(f"Ministral CAD paired targets {offset}/{len(jobs)}", flush=True)
    run.write_json(ROOT / "scorer.json", scorer.model_identity)


def summarize():
    samples = {row["idx"]: row for row in run.read_rows(run.DATA / "cad.jsonl")}
    manifest_file = mechanism.DATA / "cad_manifest.jsonl"
    expected = {row["id"] for row in run.read_rows(manifest_file)}
    raw = run.read_rows(ROOT / "cad_scores.jsonl")
    ids = [entry["id"] for entry in raw]
    assert len(ids) == len(set(ids)) == len(expected) == 12246 and set(ids) == expected
    groups = np.array([samples[idx]["group"] for idx in ids])
    labels = np.array([samples[idx]["label"] for idx in ids])
    actions = {arm: np.array([entry["arms"][arm]["action"] == "H" for entry in raw]) for arm in ARMS}
    errors = {arm: actions[arm] != (labels == 0) for arm in ARMS}
    archived = {arm: {row["idx"]: row["action"] == "H"
                     for row in run.read_rows(run.OUTPUT / f"ministral/cad_P1_{arm}.jsonl")}
                for arm in ARMS[:2]}
    report = {"n": len(ids), "groups": len(set(groups)), "conditions": list(ARMS),
              "manifest_sha256": run.fingerprint(manifest_file.read_bytes()),
              "score_sha256": run.fingerprint((ROOT / "cad_scores.jsonl").read_bytes()),
              "forward_rows": len(ids) * len(ARMS),
              "time_seconds": sum(row["batch_seconds_share"] for row in raw),
              "archived_action_disagreements": {
                  arm: sum(bool(action) != archived[arm][idx] for idx, action in zip(ids, actions[arm], strict=True))
                  for arm in archived},
              "truncated": {arm: sum(entry["arms"][arm]["truncated"] for entry in raw) for arm in ARMS}}
    for new, previous in (("C1", "C0"), ("C2", "C0"), ("C1", "C2")):
        difference = errors[previous].astype(int) - errors[new].astype(int)
        report[f"{new}_vs_{previous}"] = {
            "repair": int((difference == 1).sum()), "regression": int((difference == -1).sum()),
            "net_per100": float(100 * difference.mean()), "ci95": mechanism.bootstrap_gain(difference, groups),
            "by_label": {label: {"n": int(at.sum()), "errors_before": int((errors[previous] & at).sum()),
                                 "errors_after": int((errors[new] & at).sum())}
                         for code, label in enumerate(("hate", "neutral", "counter"))
                         for at in [labels == code]},
        }
    run.write_json(ROOT / "ministral_matched_parent_summary.json", report)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    score()
    summarize()
