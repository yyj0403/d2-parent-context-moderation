"""Score Gemma 4 E4B-IT on the existing D2 P1 datasets and preserve the frozen partitions."""

import argparse
import hashlib
import json
from pathlib import Path

import run


MODEL = "gemma4"
FILES = ("config.json", "tokenizer_config.json", "tokenizer.json", "generation_config.json",
         "processor_config.json", "chat_template.jinja", "model.safetensors")


def verify_weights(model_path):
    metadata = json.loads((model_path / "hf_metadata.json").read_text())
    assert metadata["id"] == "google/gemma-4-E4B-it"
    siblings = {row["rfilename"]: row for row in metadata["siblings"]}
    hashes = {}
    for name in FILES:
        file = model_path / name
        entry = siblings[name]
        assert file.stat().st_size == entry["size"], name
        sha = hashlib.sha256()
        if "lfs" in entry:
            with file.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024**2), b""):
                    sha.update(block)
            assert sha.hexdigest() == entry["lfs"]["sha256"], name
        else:
            payload = file.read_bytes()
            sha.update(payload)
            assert hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest() == entry["blobId"], name
        hashes[name] = sha.hexdigest()
    run.write_json(model_path / "verified_weights.json",
                   {"hf_repo": metadata["id"], "revision": metadata["sha"], "sha256": hashes})


class GemmaScorer(run.Scorer):
    def __init__(self, model_path):
        super().__init__(model_path, MODEL)
        self.model_identity["gemma_extension_sha256"] = run.fingerprint(Path(__file__).read_bytes())
        self.model_identity["thinking"] = False

    def render(self, row, prompt_id, parent):
        content = run.PROMPTS[prompt_id].format(
            parent=json.dumps(parent, ensure_ascii=False), target=json.dumps(row["target"], ensure_ascii=False)
        )
        if any(token in content for token in self.tokenizer.all_special_tokens if token):
            raise ValueError("raw payload contains a tokenizer control token")
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": run.SYSTEM}, {"role": "user", "content": content}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )

    def load_model(self):
        if self.model is None:
            self.model = self.transformers.Gemma4ForConditionalGeneration.from_pretrained(
                self.model_path, local_files_only=True, dtype=self.torch.bfloat16,
                attn_implementation="sdpa", device_map={"": "cuda:0"},
            ).eval()


def probe(scorer, folder):
    development = {row["idx"]: row for row in run.read_rows(run.DATA / "dev.jsonl")}
    probe_ids = json.loads((run.OUTPUT / "qwen/probe_ids.json").read_text())
    assert len(probe_ids) == 20 and len(set(probe_ids)) == 20
    gold = [development[idx] for idx in probe_ids]
    cad = run.read_rows(run.DATA / "cad.jsonl")
    longest = sorted(cad, key=lambda row: (len(row["target"] + row["context"]), row["idx"]))[-4:]
    rows = [*gold, *longest]
    scorer.load_model()
    runs, choices, gold_counts = [], {}, {}
    for condition in ("C0", "C1"):
        items = sorted((scorer.prepare(row, "P1", condition, check_labels=True) for row in rows),
                       key=lambda item: (item["tokens"], item["idx"]))
        reference = []
        candidates = []
        for size in (1, 4, 8, 16):
            measured = []
            elapsed = 0.
            scorer.torch.cuda.reset_peak_memory_stats()
            try:
                for start in range(0, len(items), size):
                    scores, duration = scorer.forward(items[start:start + size])
                    measured.extend(scores)
                    elapsed += duration
            except scorer.torch.cuda.OutOfMemoryError:
                scorer.torch.cuda.empty_cache()
                runs.append({"condition": condition, "batch": size, "oom": True})
                continue
            if size == 1:
                reference = measured
            assert reference
            flips = sum(first["action"] != second["action"]
                        for first, second in zip(reference, measured, strict=True))
            rate = len(items) / elapsed
            runs.append({"condition": condition, "batch": size, "n": len(items), "seconds": elapsed,
                         "rate": rate, "peak_mib": scorer.torch.cuda.max_memory_allocated() / 1024**2,
                         "flips_vs_single": flips,
                         "max_margin_drift": max(abs(a["d"] - b["d"])
                                                 for a, b in zip(reference, measured, strict=True))})
            if flips == 0:
                candidates.append((rate, size))
        choices[f"P1_{condition}"] = max(candidates)[1]
        gold_scores = {row["idx"]: row["action"] for row in reference}
        gold_counts[condition] = {
            "block": sum(gold_scores[row["idx"]] == "H" for row in gold),
            "correct": sum(gold_scores[row["idx"]] == ("H" if row["label"] == 0 else "N") for row in gold),
        }
    report = {"scorer": scorer.model_identity, "label_ids": scorer.label_ids, "batch_sizes": choices,
              "runs": runs, "gold_probe_counts": gold_counts, "gold_probe_ids": probe_ids,
              "cad_long_probe_ids": [row["idx"] for row in longest]}
    run.write_json(folder / "probe_report.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def audit_boundaries(scorer, folder):
    results = {}
    for stage, cap in (("dev", 48), ("cad", 96)):
        rows = {row["idx"]: row for row in run.read_rows(run.DATA / f"{stage}.jsonl")}
        archived = {condition: {row["idx"]: row for row in run.read_rows(folder / f"{stage}_P1_{condition}.jsonl")}
                    for condition in ("C0", "C1")}
        candidates = [idx for idx in rows if min(abs(archived[arm][idx]["d"]) for arm in archived) <= 1]
        ids = sorted(candidates, key=run.sample_key)[:cap]
        changed, maximum = {}, {}
        for arm, previous in archived.items():
            differences = []
            flips = 0
            for idx in ids:
                score, _ = scorer.forward([scorer.prepare(rows[idx], "P1", arm, check_labels=True)])
                flips += previous[idx]["action"] != score[0]["action"]
                differences.append(abs(previous[idx]["d"] - score[0]["d"]))
            changed[arm] = flips
            maximum[arm] = max(differences, default=0.)
        results[stage] = {"ids": ids, "candidate_pairs": len(candidates), "actions_changed": changed,
                          "max_margin_drift": maximum}
    run.write_json(folder / "boundary_audit.json", {
        "max_abs_margin_in_either_condition": 1, "by_stage": results,
        "n_pairs": sum(len(value["ids"]) for value in results.values()),
        "actions_changed": {arm: sum(value["actions_changed"][arm] for value in results.values())
                            for arm in ("C0", "C1")},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", type=Path)
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    folder = run.OUTPUT / MODEL
    folder.mkdir(parents=True, exist_ok=True)
    if not (args.model_path / "verified_weights.json").exists():
        verify_weights(args.model_path)
    scorer = GemmaScorer(args.model_path)
    if not (folder / "probe_report.json").exists():
        probe(scorer, folder)
    if args.probe_only:
        return
    for stage in ("dev", "confirm", "cad"):
        if not (folder / f"{stage}_done.json").exists():
            run.run_stage(scorer, stage, folder)
        if stage == "dev":
            run.write_json(folder / "analysis_lock.json", {
                "branch": "B", "scorer": scorer.model_identity,
                "analysis_sha256": run.fingerprint(Path("analyze.py").read_bytes()),
                "scorer_sha256": run.fingerprint(Path(run.__file__).read_bytes()),
            })
    if not (folder / "boundary_audit.json").exists():
        scorer.label_ids = json.loads((folder / "probe_report.json").read_text())["label_ids"]
        scorer.load_model()
        audit_boundaries(scorer, folder)


if __name__ == "__main__":
    main()
