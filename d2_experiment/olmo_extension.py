"""Run the third-model replication with a same-ID Gold comparability probe."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import analyze
import run


MODEL = "olmo"
MODEL_PATH = Path("model") / MODEL
FOLDER = run.OUTPUT / MODEL
ARTIFACTS = (
    "config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
    "merges.txt", "vocab.json", "model.safetensors.index.json", "chat_template.jinja",
    "special_tokens_map.json", "model-00001-of-00003.safetensors",
    "model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors",
)


def verify_weights():
    metadata = json.loads((MODEL_PATH / "hf_metadata.json").read_text())
    expected = {row["rfilename"]: row for row in metadata["siblings"]}
    hashes = {}
    for name in ARTIFACTS:
        path = MODEL_PATH / name
        info = expected[name]
        sha256 = hashlib.sha256()
        git = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                sha256.update(block)
                if "lfs" not in info:
                    git.update(block)
        assert (sha256.hexdigest() == info["lfs"]["sha256"] if "lfs" in info else git.hexdigest() == info["blobId"]), name
        hashes[name] = sha256.hexdigest()
    run.write_json(MODEL_PATH / "verified_weights.json", {
        "hf_repo": metadata["id"], "revision": metadata["sha"], "sha256": hashes,
    })


def score_key(scores, reference):
    blocked = sum(row["action"] == "H" for row in scores)
    correct = sum(row["action"] == reference[row["idx"]] for row in scores)
    return {"n": len(scores), "block": blocked, "correct": correct}


def same_id_probe(scorer):
    folder = run.OUTPUT / "qwen"
    ids = json.loads((folder / "probe_ids.json").read_text())
    assert len(ids) == len(set(ids)) == 20
    dev = {row["idx"]: row for row in run.read_rows(run.DATA / "dev.jsonl")}
    rows = [dev[idx] for idx in ids]
    reference = {row["idx"]: "H" if row["label"] == 0 else "N" for row in rows}
    baseline = {}
    for name in ("qwen", "ministral"):
        seen = run.read_rows(run.OUTPUT / name / "dev_P1_C0.jsonl")
        baseline[name] = score_key([row for row in seen if row["idx"] in reference], reference)
        assert baseline[name]["n"] == 20
    bands = {
        metric: [max(0, min(info[metric] for info in baseline.values()) - 3),
                 min(20, max(info[metric] for info in baseline.values()) + 3)]
        for metric in ("block", "correct")
    }
    data = {}
    for condition in ("C0", "C1"):
        data[condition] = sorted(
            (scorer.prepare(row, "P1", condition, check_labels=True) for row in rows),
            key=lambda entry: (entry["tokens"], entry["idx"]),
        )
    scorer.load_model()
    scorer.forward(data["C0"][:1])
    results = []
    choices = {}
    probes = {}
    for condition, items in data.items():
        single = None
        best = (0., 1)
        for batch_size in (1, 4, 8):
            scores = []
            elapsed = 0.
            scorer.torch.cuda.reset_peak_memory_stats()
            for start in range(0, len(items), batch_size):
                part, duration = scorer.forward(items[start : start + batch_size])
                scores.extend(part)
                elapsed += duration
            if single is None:
                single = scores
            changes = sum(first["action"] != second["action"] for first, second in zip(single, scores, strict=True))
            rate = len(scores) / elapsed
            results.append({"condition": condition, "batch": batch_size, "pairs": len(scores),
                            "actions_changed_vs_batch1": changes, "throughput": rate,
                            "peak_mib": scorer.torch.cuda.max_memory_allocated() / 1024**2})
            if changes == 0 and rate > best[0]:
                best = rate, batch_size
        choices[f"P1_{condition}"] = best[1]
        probes[condition] = score_key(single, reference)
    comparable = all(low <= probes["C0"][metric] <= high for metric, (low, high) in bands.items())
    report = {
        "scorer": scorer.model_identity, "label_ids": scorer.label_ids, "batch_sizes": choices,
        "same_gold_probe_ids": ids, "baseline_c0": baseline, "guard_band_counts_20": bands,
        "olmo_by_condition": probes, "comparable": comparable, "runs": results,
        "guard_band_rule": "min/max Qwen and Ministral on these 20 IDs plus/minus 3 cases",
    }
    run.write_json(FOLDER / "probe_report.json", report)
    print(json.dumps({"probe": report}, ensure_ascii=False), flush=True)


def analyze_stage(stage, scorer):
    file = run.DATA / ("sealed/confirm.jsonl" if stage == "confirm" else f"{stage}.jsonl")
    rows = run.read_rows(file)
    data = analyze.load_paired(FOLDER, stage, "P1", rows)
    if stage == "dev":
        folds = analyze.folds_for_dev(data)
        lock = {
            "branch": "B", "scorer": scorer.model_identity, "parameters": None,
            "cutpoints": np.quantile(np.abs(data.margin), (.25, .5, .75)).tolist(),
            "word_cutpoints": np.quantile(data.lengths, (.25, .5, .75)).tolist(),
            "analysis_sha256": run.fingerprint(Path("analyze.py").read_bytes()),
            "scorer_sha256": run.fingerprint(Path("run.py").read_bytes()),
            "event_count_required": "analysis determined from the fixed Gold folds",
        }
        run.write_json(FOLDER / "analysis_lock.json", lock)
    else:
        lock = json.loads((FOLDER / "analysis_lock.json").read_text())
        folds = [analyze.make_fold(data, frozen=lock)]
    summary = analyze.report(FOLDER, stage, data, rows, folds)
    analyze.write_selections(FOLDER, stage, folds)
    run.write_json(FOLDER / f"{stage}_summary.json", summary)
    print(json.dumps({"stage": stage, "overall": summary["overall"], "auc": summary["auc"]}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("verify", "probe", "dev", "confirm", "cad"))
    args = parser.parse_args()
    if args.stage == "verify":
        verify_weights()
        return
    FOLDER.mkdir(exist_ok=True)
    scorer = run.Scorer(MODEL_PATH, MODEL)
    scorer.model_identity["olmo_extension_sha256"] = run.fingerprint(Path(__file__).read_bytes())
    if args.stage == "probe":
        same_id_probe(scorer)
        return
    if not (FOLDER / f"{args.stage}_done.json").exists():
        run.run_stage(scorer, args.stage, FOLDER)
    analyze_stage(args.stage, scorer)


if __name__ == "__main__":
    main()
