import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline


REVISION = "5ffc513a5d57bb52044dcd97f654148f26e651fc"
SOURCE = f"https://raw.githubusercontent.com/xinchenyu/counter_context/{REVISION}/data/gold"
SEED = 20261118


def load_data(cache):
    rows = []
    hashes = {}
    cache.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        path = cache / f"{REVISION}-{split}.jsonl"
        if not path.exists():
            with urlopen(f"{SOURCE}/{split}.jsonl", timeout=25) as response:
                body = response.read()
            path.write_bytes(body)
        body = path.read_bytes()
        hashes[split] = hashlib.sha256(body).hexdigest()
        records = [json.loads(line) for line in body.decode("utf-8").split("\n") if line.strip()]
        for record in records:
            record["original_split"] = split
            record["label"] = int(record["label"])
        rows.extend(records)
    if len(rows) != 4751 or {row["label"] for row in rows} != {0, 1, 2}:
        raise ValueError("Unexpected corpus size or label IDs")
    return rows, hashes


def shared_text_groups(rows):
    roots = list(range(len(rows)))
    by_text = {}

    def root(index):
        while roots[index] != index:
            roots[index] = roots[roots[index]]
            index = roots[index]
        return index

    for index, row in enumerate(rows):
        for field in ("context", "target"):
            normalized = " ".join(row[field].casefold().split())
            if not normalized:
                raise ValueError(f"Missing {field} in sample {row['idx']}")
            first = by_text.setdefault(normalized, index)
            roots[root(index)] = root(first)
    return np.array([root(index) for index in range(len(rows))])


def probabilities(rows, fit_indices, score_indices, use_parent):
    texts = [row["target"] for row in rows]
    if use_parent:
        texts = [f"parent {row['context']} target {row['target']}" for row in rows]
    labels = np.array([row["label"] == 0 for row in rows])
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000, random_state=SEED),
    )
    model.fit([texts[index] for index in fit_indices], labels[fit_indices])
    return model.predict_proba([texts[index] for index in score_indices])[:, 1]


def features(rows, indices, scores):
    return np.array([
        [score, abs(score - 0.5), np.log1p(len(text)), text.count("?"),
         bool(re.search(r"\b(it|that|this|they|you|those)\b", text, flags=re.I))]
        for index, score in zip(indices, scores, strict=True)
        for text in [rows[index]["target"]]
    ])


def run(cache):
    rows, hashes = load_data(cache)
    labels = np.array([row["label"] for row in rows])
    groups = shared_text_groups(rows)
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = [holdout for _, holdout in split.split(labels, labels, groups)]
    fit_indices = np.concatenate(folds[:2])
    learn_indices = folds[2]
    probe_indices = folds[3]
    reserved_indices = folds[4]
    results = {
        "revision": REVISION,
        "source_sha256": hashes,
        "groups": int(len(set(groups))),
        "largest_group": max(Counter(groups).values()),
        "split": {
            name: {"rows": len(indices), "groups": len(set(groups[indices])),
                   "label_counts": dict(Counter(int(label) for label in labels[indices]))}
            for name, indices in zip(
                ("classifier_fit", "router_fit", "development_probe", "reserved_unscored"),
                (fit_indices, learn_indices, probe_indices, reserved_indices), strict=True,
            )
        },
    }
    learn_no_parent = probabilities(rows, fit_indices, learn_indices, False)
    learn_parent = probabilities(rows, fit_indices, learn_indices, True)
    learn_gold = labels[learn_indices] == 0
    learn_gain = ((learn_parent >= 0.5) == learn_gold).astype(int)
    learn_gain -= ((learn_no_parent >= 0.5) == learn_gold).astype(int)
    router = LogisticRegression(max_iter=1000, random_state=SEED)
    router.fit(features(rows, learn_indices, learn_no_parent), learn_gain)

    probe_no_parent = probabilities(rows, fit_indices, probe_indices, False)
    probe_parent = probabilities(rows, fit_indices, probe_indices, True)
    probe_gold = labels[probe_indices] == 0
    before = probe_no_parent >= 0.5
    after = probe_parent >= 0.5
    gain = (after == probe_gold).astype(int) - (before == probe_gold).astype(int)
    predicted_gain = router.predict_proba(features(rows, probe_indices, probe_no_parent)) @ router.classes_
    quota = int(0.25 * len(probe_indices))
    ranked = {
        "low_confidence": np.argsort(abs(probe_no_parent - 0.5), kind="stable")[:quota],
        "predicted_gain": np.argsort(-predicted_gain, kind="stable")[:quota],
    }
    results["development_probe"] = {
        "warning": "Two separately fitted TF-IDF classifiers. Exploratory CPU baseline only.",
        "split_fingerprint_sha256": hashlib.sha256(
            json.dumps([[rows[index]["idx"] for index in fold] for fold in folds]).encode("utf-8")
        ).hexdigest(),
        "fixed_review_count": quota,
        "target_only_correct": int((before == probe_gold).sum()),
        "all_parent_repairs": int((gain == 1).sum()),
        "all_parent_regressions": int((gain == -1).sum()),
        "all_parent_net_correct": int(gain.sum()),
        "random_expected_net_correct": float(gain.sum() * quota / len(gain)),
        "policies": {
            name: {
                "repairs": int((gain[indices] == 1).sum()),
                "regressions": int((gain[indices] == -1).sum()),
                "net_correct": int(gain[indices].sum()),
            }
            for name, indices in ranked.items()
        },
    }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the grouped parent-context CPU development baseline.")
    parser.add_argument("--cache", required=True, type=Path)
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.cache), indent=2))
