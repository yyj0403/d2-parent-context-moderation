"""Freeze matched parent swaps, then score four conditions together on Qwen."""

import argparse
import csv
import json
import math
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

import run

SEED = 20261123
LEXICON_SHA256 = "a734820a63c87994781d182692e6dc7ec262c402016971a7fa31946ced0d470c"
DATA = run.DATA / "mechanism"
OUTPUT = run.OUTPUT / "mechanism"
COHORTS = {
    "gold_dev": run.DATA / "dev.jsonl",
    "gold_confirm": run.DATA / "sealed/confirm.jsonl",
    "cad": run.DATA / "cad.jsonl",
}
CONTRASTS = {
    "C1_vs_C0": ("C0", "C1"),
    "C2_vs_C0": ("C0", "C2"),
    "C1_vs_C2": ("C2", "C1"),
    "C3_vs_C1": ("C1", "C3"),
}


@dataclass(frozen=True)
class Parent:
    idx: str
    group: str
    normalized: str
    hits: int
    tokens: int
    topic: int


def lexicon():
    source = run.DATA / "hurtlex_EN_1.2.tsv"
    assert run.fingerprint(source.read_bytes()) == LEXICON_SHA256
    with source.open(encoding="utf-8") as stream:
        entries = list(csv.DictReader(stream, delimiter="\t"))
    terms = {
        " ".join(row["lemma"].split()).casefold()
        for row in entries
        if row["level"] == "conservative" and row["category"] in {"cds", "ps"} and row["lemma"].strip()
    }
    alternatives = [r"\s+".join(re.escape(word) for word in term.split()) for term in sorted(terms, key=lambda x: (-len(x), x))]
    return re.compile(r"(?<!\w)(?:" + "|".join(alternatives) + r")(?!\w)", re.IGNORECASE), len(terms)


def topic_groups(cleaned_parents):
    vectorizer = TfidfVectorizer(
        stop_words="english", strip_accents="unicode", min_df=3, max_features=20000, ngram_range=(1, 2)
    )
    tfidf = vectorizer.fit_transform(cleaned_parents)
    pcs = TruncatedSVD(n_components=48, random_state=SEED).fit_transform(tfidf)
    labels = MiniBatchKMeans(n_clusters=24, n_init=5, random_state=SEED, batch_size=512).fit_predict(normalize(pcs))
    return labels


def parent_records(cohort_rows, tokenizer, matcher):
    parents = [row["context"] for row in cohort_rows]
    masks = [len(list(matcher.finditer(text))) for text in parents]
    topics = topic_groups([matcher.sub(" ", text) for text in parents])
    tok = tokenizer(parents, add_special_tokens=False, verbose=False)["input_ids"]
    return [
        Parent(row["idx"], str(row["group"]), run.normalized(text), hits, len(ids), int(topic))
        for row, text, hits, ids, topic in zip(cohort_rows, parents, masks, tok, topics, strict=True)
    ]


def tolerance(tokens):
    return max(3, math.ceil(.15 * tokens))


def matched_swaps(parents):
    blocks = defaultdict(list)
    for parent in parents:
        blocks[parent.topic, bool(parent.hits)].append(parent)
    matches = {}
    for block in sorted(blocks):
        search = sorted(blocks[block], key=lambda row: (row.tokens, row.idx))
        lengths = [row.tokens for row in search]
        for source in search:
            if source.idx in matches:
                continue
            distance = tolerance(source.tokens)
            left = bisect_left(lengths, source.tokens - distance)
            right = bisect_right(lengths, source.tokens + distance)
            candidates = [
                other for other in search[left:right]
                if other.idx not in matches and other.group != source.group and other.normalized != source.normalized
                and abs(other.tokens - source.tokens) <= tolerance(other.tokens)
            ]
            if candidates:
                donor = min(candidates, key=lambda item: (abs(item.tokens - source.tokens), item.idx))
                matches[source.idx] = donor
                matches[donor.idx] = source
    return matches


def freeze():
    from transformers import AutoTokenizer

    lock_path = OUTPUT / "matching_lock.json"
    if lock_path.exists():
        print(lock_path.read_text(), flush=True)
        return
    assert not any(OUTPUT.glob("*_scores.jsonl")), "scores already exist without a matching lock"
    matcher, term_count = lexicon()
    tokenizer = AutoTokenizer.from_pretrained("model/qwen", local_files_only=True)
    audit = {}
    hashes = {}
    for cohort, path in COHORTS.items():
        rows = run.read_rows(path)
        parents = parent_records(rows, tokenizer, matcher)
        matches = matched_swaps(parents)
        manifest = []
        for parent in parents:
            if parent.idx not in matches:
                continue
            donor = matches[parent.idx]
            assert matches[donor.idx].idx == parent.idx and parent.group != donor.group
            assert bool(parent.hits) == bool(donor.hits) and parent.topic == donor.topic
            manifest.append({"id": parent.idx, "donor": donor.idx, "lexicon_hits": parent.hits,
                             "p_tokens": parent.tokens, "c2_tokens": donor.tokens, "topic": parent.topic})
        file = DATA / f"{cohort}_manifest.jsonl"
        run.write_rows(file, manifest)
        hashes[cohort] = {"manifest_sha256": run.fingerprint(file.read_bytes()), "source_sha256": run.fingerprint(path.read_bytes())}
        audit[cohort] = {
            "eligible": len(rows), "matched": len(manifest), "pairs_of_donors": len(manifest) // 2,
            "unmatched": len(rows) - len(manifest), "with_hits": sum(row["lexicon_hits"] > 0 for row in manifest),
            "total_hits": sum(row["lexicon_hits"] for row in manifest),
            "abs_length_diff_quantiles": np.quantile([abs(row["p_tokens"] - row["c2_tokens"]) for row in manifest], (.5, .9, .99, 1.)).tolist(),
            "matched_labels": dict(Counter(row["label"] for row in rows if row["idx"] in matches)),
        }
    lock = {
        "seed": SEED, "lexicon_sha256": LEXICON_SHA256, "lexicon_terms": term_count,
        "lexicon_scope": "HurtLex EN 1.2, conservative cds/ps, lexical cue proxy",
        "matching": "24 lexical topic clusters within each evaluation pool; same binary cue presence; mutually within max(3, ceil(15%)) tokens; disjoint text/thread group; two-way swaps",
        "mask": "whole cue span replaced by [masked]; C3=C1 when no hits",
        "main_contrast": "C1 (real parent) vs C2 (matched incorrect parent), correct decisions per 100 paired targets",
        "other_contrasts": list(CONTRASTS),
        "case_files": hashes, "audit": audit,
        "code_sha256": run.fingerprint(Path(__file__).read_bytes()),
    }
    run.write_json(lock_path, lock)
    print(json.dumps(lock, ensure_ascii=False), flush=True)


def inputs(cohort, scorer):
    lock = json.loads((OUTPUT / "matching_lock.json").read_text())
    assert lock["code_sha256"] == run.fingerprint(Path(__file__).read_bytes())
    path = COHORTS[cohort]
    manifest = DATA / f"{cohort}_manifest.jsonl"
    hashes = lock["case_files"][cohort]
    assert run.fingerprint(path.read_bytes()) == hashes["source_sha256"]
    assert run.fingerprint(manifest.read_bytes()) == hashes["manifest_sha256"]
    rows = {row["idx"]: row for row in run.read_rows(path)}
    matcher, _ = lexicon()
    for match in run.read_rows(manifest):
        target = rows[match["id"]]
        true = target["context"]
        masked, hits = matcher.subn("[masked]", true)
        assert hits == match["lexicon_hits"]
        contexts = [None, true, rows[match["donor"]]["context"], masked]
        prepared = [
            scorer.prepare(dict(target, context=text), "P1", "C0" if text is None else "C1")
            for text in contexts
        ]
        yield match, prepared


def score(cohort):
    scorer = run.Scorer(Path("model/qwen"), "qwen")
    probe = json.loads((run.OUTPUT / "qwen/probe_report.json").read_text())
    assert scorer.model_identity == probe["scorer"], "Qwen runtime differs from the frozen experiment"
    scorer.label_ids = probe["label_ids"]
    result_path = OUTPUT / f"{cohort}_scores.jsonl"
    past = run.read_rows(result_path)
    completed = {row["id"] for row in past}
    assert len(completed) == len(past)
    jobs = []
    for match, cases in inputs(cohort, scorer):
        if match["id"] not in completed:
            jobs.append((match, cases))
    jobs.sort(key=lambda job: (max(item["tokens"] for item in job[1]), job[0]["id"]))
    if not jobs:
        return
    scorer.load_model()
    batch_targets = 2
    with result_path.open("a", encoding="utf-8", newline="\n") as stream:
        offset = 0
        while offset < len(jobs):
            batch = jobs[offset:offset + batch_targets]
            try:
                answers, duration = scorer.forward([case for _, cases in batch for case in cases])
            except scorer.torch.cuda.OutOfMemoryError:
                if batch_targets == 1:
                    raise
                batch_targets = 1
                scorer.torch.cuda.empty_cache()
                continue
            result = []
            for i, (item, _) in enumerate(batch):
                arms = {f"C{j}": arm for j, arm in enumerate(answers[4 * i:4 * i + 4])}
                result.append({"id": item["id"], "arms": arms, "batch_seconds_share": duration / len(batch)})
            stream.write("".join(json.dumps(row) + "\n" for row in result))
            offset += len(batch)
            if offset % 1000 == 0 or offset == len(jobs):
                stream.flush()
                print(f"{cohort} {offset}/{len(jobs)}", flush=True)
    run.write_json(OUTPUT / f"{cohort}_done.json", {"scored": len(past) + len(jobs)})


def bootstrap_gain(values, groups):
    from supplemental_analysis import save_ci
    group_ids, inverse = np.unique(groups, return_inverse=True)
    n = np.bincount(inverse)
    positive = np.bincount(inverse, weights=values)
    rng = np.random.default_rng(SEED)
    out = []
    for start in range(0, 5000, 100):
        weight = rng.multinomial(len(group_ids), np.full(len(group_ids), 1. / len(group_ids)), size=100)
        out.extend(100 * (weight @ positive) / (weight @ n))
    return save_ci(out)


def summarize():
    out = {}
    for cohort, path in COHORTS.items():
        manifest = {row["id"]: row for row in run.read_rows(DATA / f"{cohort}_manifest.jsonl")}
        gold = {row["idx"]: row for row in run.read_rows(path)}
        raw = run.read_rows(OUTPUT / f"{cohort}_scores.jsonl")
        assert len(raw) == len(manifest), cohort
        assert set(manifest) == {row["id"] for row in raw}
        labels = np.array([gold[row["id"]]["label"] for row in raw])
        groups = np.array([str(gold[row["id"]]["group"]) for row in raw])
        hits = np.array([manifest[row["id"]]["lexicon_hits"] > 0 for row in raw])
        actions = {arm: np.array([row["arms"][arm]["action"] == "H" for row in raw]) for arm in ("C0", "C1", "C2", "C3")}
        old_stage = {"gold_dev": "dev", "gold_confirm": "confirm", "cad": "cad"}[cohort]
        archived = {c: {row["idx"]: row["action"] == "H" for row in run.read_rows(run.OUTPUT / "qwen" / f"{old_stage}_P1_{c}.jsonl")} for c in ("C0", "C1")}
        record = {
            "n": len(raw), "groups": len(set(groups)), "lexicon_hits": int(hits.sum()),
            "identical_parent_action_disagreements": int(((actions["C1"] != actions["C3"]) & ~hits).sum()),
            "baseline_replay_disagrees": {c: int(sum(archived[c][row["id"]] != a for row, a in zip(raw, actions[c], strict=True))) for c in archived},
            "truncated": {c: sum(row["arms"][c]["truncated"] for row in raw) for c in actions},
            "batch_seconds": sum(row["batch_seconds_share"] for row in raw),
        }
        for contrast, (earlier, later) in CONTRASTS.items():
            subset = hits if contrast == "C3_vs_C1" else np.ones(len(raw), dtype=bool)
            g = (actions[earlier] != (labels == 0)).astype(int) - (actions[later] != (labels == 0)).astype(int)
            record[contrast] = {
                "n": int(subset.sum()), "repair": int((g[subset] == 1).sum()),
                "regression": int((g[subset] == -1).sum()),
                "net_per100": float(100 * g[subset].mean()),
                "ci95": bootstrap_gain(g[subset], groups[subset]),
                "by_label": {
                    name: {"n": int(at.sum()), "earlier_error": int((actions[earlier][at] != (labels[at] == 0)).sum()),
                           "later_error": int((actions[later][at] != (labels[at] == 0)).sum())}
                    for label, name in enumerate(("hate", "neutral", "counter"))
                    for at in [subset & (labels == label)]
                },
            }
        out[cohort] = record
    run.write_json(OUTPUT / "mechanism_summary.json", out)
    print(json.dumps(out, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "score", "summarize"))
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "score":
        for cohort in COHORTS:
            score(cohort)
    else:
        summarize()


if __name__ == "__main__":
    main()
