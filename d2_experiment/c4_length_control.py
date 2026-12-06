"""Matched CAD C4 inference. Run from the existing D2 experiment directory."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import run

ARMS = ("C0", "C1", "C2", "C4")
BASE = (
    "The diagram shows a rectangular grid of numbered tiles. "
    "The top edge is gray and the lower edge is white. "
    "Each column has the same width. The row markers sit beside the grid. "
    "A short line separates the first row from the second row. "
    "The center of each tile contains a small circle. "
    "The outer margins have an even width. "
)
FILLER = (BASE * 240).strip()
WORD_ENDS = [match.end() for match in re.finditer(r"\S+", FILLER)]
PATH_RUN = Path("results/c4_length_control_20261123")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trial(scorer, row, goal):
    """Choose the nearest whole-word prefix by full rendered token length."""
    def rendered_length(words, suffix=""):
        parent = FILLER[:WORD_ENDS[words - 1]] + suffix
        return len(scorer.encode(scorer.render(row, "P1", parent)))

    left, right = 1, len(WORD_ENDS)
    while left < right:
        mid = (left + right) // 2
        if rendered_length(mid) < goal:
            left = mid + 1
        else:
            right = mid
    best = None
    for words in range(max(1, left - 4), min(len(WORD_ENDS), left + 4) + 1):
        for suffix in ("", ".", " ", " ."):
            if suffix.startswith(".") and FILLER[WORD_ENDS[words - 1] - 1] == ".":
                continue
            count = rendered_length(words, suffix)
            if count > scorer.max_tokens:
                continue
            score = (abs(count - goal), bool(suffix), words, suffix)
            if best is None or score < best[0]:
                best = (score, {"words": words, "suffix": suffix, "tokens": count})
    if best is None or best[0][0] > 2:
        raise ValueError(f"Cannot length-match full prompt for {row['idx']}")
    return best[1]


def setup(model):
    if model == "ministral":
        from run_ministral import CorrectedMinistralScorer
        scorer = CorrectedMinistralScorer(Path("model/ministral"), model)
    else:
        scorer = run.Scorer(Path("model/qwen"), model)
    probe = json.loads((run.OUTPUT / model / "probe_report.json").read_text())
    assert scorer.model_identity == probe["scorer"], "Model/runtime mismatch"
    scorer.label_ids = probe["label_ids"]
    protocol_file = PATH_RUN / "protocol.json"
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    source = run.DATA / "cad.jsonl"
    assert digest(source) == protocol["data_sha256"]
    selection = PATH_RUN / f"{model}-selection.json"
    assert digest(selection) == protocol["models"][model]["selection_sha256"]
    rows = {r["idx"]: r for r in run.read_rows(source)}
    cases = json.loads(selection.read_text(encoding="utf-8"))
    assert len(cases) == len({r["id"] for r in cases}) == 610
    matches = {r["id"]:r["donor"] for r in run.read_rows(run.DATA / "mechanism/cad_manifest.jsonl")}
    assert all(matches[r["id"]] == r["donor"] and rows[r["id"]]["label"] == r["label"] for r in cases)
    return scorer, rows, cases


def inputs(scorer, row, wrong_parent, filler):
    return tuple(scorer.prepare(dict(row, context=parent), "P1", arm if arm == "C0" else "C1",
                                check_labels=True)
                 for arm, parent in zip(ARMS, (None, row["context"], wrong_parent, filler), strict=True))


def prepare(model, scorer, rows, cases):
    plan = {}
    for n, case in enumerate(cases, 1):
        row = rows[case["id"]]
        clean = scorer.prepare(row, "P1", "C1", check_labels=True)
        assert not clean["truncated"] and clean["tokens"] == case["archived"]["C1"]["tokens"]
        plan[case["id"]] = trial(scorer, row, clean["tokens"])
        if n % 200 == 0:
            print(f"{model}: planned {n}/{len(cases)}", flush=True)
    diffs = [plan[c["id"]]["tokens"] - c["archived"]["C1"]["tokens"] for c in cases]
    outfile = PATH_RUN / f"{model}-plan.json"
    run.write_json(outfile, {"protocol_sha256":digest(PATH_RUN / "protocol.json"),
                             "code_sha256": digest(Path(__file__)), "scorer":scorer.model_identity, "targets":plan,
                             "exact":sum(x == 0 for x in diffs), "max_abs_gap":max(map(abs,diffs))})
    print(model, "length plan frozen", digest(outfile), sum(x==0 for x in diffs), max(map(abs,diffs)),flush=True)


def score(model, scorer, rows, cases):
    plan_file = PATH_RUN / f"{model}-plan.json"
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    assert plan["protocol_sha256"] == digest(PATH_RUN / "protocol.json")
    assert plan["code_sha256"] == digest(Path(__file__))
    assert plan["scorer"] == scorer.model_identity
    output = PATH_RUN / f"{model}-scores.jsonl"
    done = {r["id"] for r in run.read_rows(output)}
    assert done <= set(plan["targets"])
    jobs = []
    for case in cases:
        idx = case["id"]
        if idx in done:
            continue
        spec = plan["targets"][idx]
        filler = FILLER[:WORD_ENDS[spec["words"] - 1]] + spec["suffix"]
        batch = inputs(scorer, rows[idx], rows[case["donor"]]["context"], filler)
        assert not any(x["truncated"] for x in batch)
        assert [q["tokens"] for q in batch[:3]] == [case["archived"][a]["tokens"] for a in ARMS[:3]]
        assert batch[-1]["tokens"] == spec["tokens"] and abs(batch[-1]["tokens"] - batch[1]["tokens"]) <= 2
        jobs.append((idx,batch))
    jobs.sort(key=lambda job: (max(x["tokens"] for x in job[1]),job[0]))
    elapsed = 0.
    size = 2
    if jobs:
        scorer.load_model()
        offset = 0
        with output.open("a",encoding="utf-8",newline="\n") as f:
            while offset < len(jobs):
                items = jobs[offset:offset+size]
                try:
                    scores, seconds = scorer.forward([arm for _, batch in items for arm in batch])
                except scorer.torch.cuda.OutOfMemoryError:
                    if size == 1:
                        raise
                    scorer.torch.cuda.empty_cache()
                    size = 1
                    continue
                elapsed += seconds
                for j,(idx,_) in enumerate(items):
                    arms = dict(zip(ARMS,scores[j*len(ARMS):(j+1)*len(ARMS)],strict=True))
                    assert math.isfinite(seconds)
                    f.write(json.dumps({"id":idx,"arms":arms,"batch_seconds_share":seconds/len(items)})+"\n")
                f.flush()
                offset += len(items)
                if offset % 100 == 0 or offset == len(jobs):
                    print(f"{model}: scored {len(done)+offset}/{len(cases)} targets",flush=True)
    assert len(run.read_rows(output))==len({r["id"] for r in run.read_rows(output)})==len(cases)
    run.write_json(PATH_RUN / f"{model}-done.json",
                   {"targets":len(cases),"conditions":list(ARMS),"scorer":scorer.model_identity,
                    "score_sha256": digest(output),"plan_sha256":digest(plan_file),
                    "resumed_targets":len(done),"current_cuda_forward_seconds":elapsed,
                    "peak_gpu_allocated_gib":scorer.torch.cuda.max_memory_allocated()/2**30})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","score"))
    parser.add_argument("model",choices=("qwen","ministral"))
    args = parser.parse_args()
    scorer, rows, cases = setup(args.model)
    if args.mode == "prepare":
        prepare(args.model,scorer,rows,cases)
    else:
        score(args.model,scorer,rows,cases)

if __name__ == "__main__":
    main()
