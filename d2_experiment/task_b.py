"""Compare target-only and target-plus-parent prediction of flip direction."""

import argparse
import json

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from diagnostics import stage_data
from run import DATA, OUTPUT, read_rows
from supplemental_analysis import auc_components, auc_inputs, group_bootstrap, save_ci


SEED = 20261123
REPEATS = 5000
MODES = ("numeric", "target", "target_parent")


def texts_by_id(stage):
    file = DATA / ("sealed/confirm.jsonl" if stage == "confirm" else f"{stage}.jsonl")
    return {row["idx"]: row for row in read_rows(file)}


def collect(model, stage):
    paired = stage_data(OUTPUT / model, stage)
    lookup = texts_by_id(stage)
    target = np.array([lookup[idx]["target"] for idx in paired.ids])
    parent = np.array([lookup[idx]["context"] for idx in paired.ids])
    return paired, target, parent


def predict_direction(training, test):
    train, train_target, train_parent = training
    held, held_target, held_parent = test
    features = lambda data: np.column_stack((data.margin, np.abs(data.margin), data.cue))
    normalizer = StandardScaler().fit(features(train))
    source = csr_matrix(normalizer.transform(features(train)))
    output = csr_matrix(normalizer.transform(features(held)))
    predictions = {}
    use = train.flip
    y = train.gain[use] == 1
    for mode in MODES:
        if mode != "numeric":
            train_text, held_text = (train_target, held_target) if mode == "target" else (train_parent, held_parent)
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            source = hstack((source, vectorizer.fit_transform(train_text)), format="csr")
            output = hstack((output, vectorizer.transform(held_text)), format="csr")
        model = LogisticRegression(C=1, solver="liblinear", max_iter=1000)
        model.fit(source[use], y)
        predictions[mode] = model.predict_proba(output)[:, 1]
    return predictions


def summarize(folds):
    values = np.zeros((len(MODES), 2, REPEATS + 1))
    stats = {"n": 0, "repair": 0, "regression": 0}
    rng = np.random.default_rng(SEED)
    for paired, prediction in folds:
        event = paired.flip
        stats["n"] += len(event)
        stats["repair"] += int((paired.gain == 1).sum())
        stats["regression"] += int((paired.gain == -1).sum())
        specs = [auc_inputs(prediction[mode][event], paired.gain[event] == 1) for mode in MODES]
        for start in range(0, REPEATS + 1, 100):
            stop = min(start + 100, REPEATS + 1)
            if start == 0:
                weights = np.vstack((np.ones(len(event), dtype=int), group_bootstrap(paired, rng, stop - 1)))
            else:
                weights = group_bootstrap(paired, rng, stop - start)
            for index, spec in enumerate(specs):
                wins, pairs = auc_components(weights[:, event], spec)
                values[index, 0, start:stop] += wins
                values[index, 1, start:stop] += pairs
    auc = np.divide(values[:, 0], values[:, 1], out=np.full_like(values[:, 0], np.nan), where=values[:, 1] > 0)
    delta = auc[-1] - auc[-2]
    return {
        **stats,
        "auc": {mode: {"estimate": float(v[0]), "ci95": save_ci(v[1:])} for mode, v in zip(MODES, auc, strict=True)},
        "parent_minus_target": {"estimate": float(delta[0]), "ci95": save_ci(delta[1:])},
    }


def execute(model):
    dev, target, parent = collect(model, "dev")
    records = read_rows(OUTPUT / model / "dev_selection_25.jsonl")
    by_id = {row["id"]: row["fold"] for row in records}
    folds = np.array([by_id[idx] for idx in dev.ids])
    results = []
    for fold in np.unique(folds):
        held = folds == fold
        training = dev.subset(~held), target[~held], parent[~held]
        test = dev.subset(held), target[held], parent[held]
        results.append((test[0], predict_direction(training, test)))
    out = {"development_oof": summarize(results)}
    for stage, prefix in (("confirm", "gold_confirmation"), ("cad", "cad_external")):
        if not (OUTPUT / model / f"{stage}_done.json").exists():
            continue
        test = collect(model, stage)
        out[prefix] = summarize([(test[0], predict_direction((dev, target, parent), test))])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("qwen", "ministral", "olmo"), action="append")
    args = parser.parse_args()
    models = args.model or ("qwen", "ministral")
    out = {model: execute(model) for model in models}
    out["protocol"] = {"seed": SEED, "replicates": REPEATS, "event": "original C0/C1 action flip",
                       "folds": "original shared-text-group Gold folds",
                       "features": "C0 signed and absolute margin, target cue, separate target and parent TF-IDF"}
    print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
