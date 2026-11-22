"""Export score and label arrays from an investigator's private D2 archive."""

import argparse
import json
from hashlib import sha256
import tarfile
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from run import REFERENCE

MODELS = ("qwen", "ministral", "olmo", "gemma4")
STAGES = {"dev": "dev.jsonl", "confirm": "sealed/confirm.jsonl", "cad": "cad.jsonl"}
FOLD_HASHES = {
    "dev": "b31e52e769be140ce5c005b8f4084c1fef8e8941f5415d84c6e36a409d789b73",
    "cad": "7874f969f487a411fd1d006d53c30eb5a64874df57609f445d50fe5ad606eedd",
}


def records(archive, path):
    with archive.extractfile(f"d2_experiment/{path}") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def ranks(values):
    """Preserve ranking and group order while replacing source identifiers."""
    return np.unique(values, return_inverse=True)[1].astype(np.int32)


def export(archive, output):
    arrays = {}
    for stage, filename in STAGES.items():
        rows = records(archive, f"data/{filename}")
        ids = [row["idx"] for row in rows]
        groups = ranks([row["group"] for row in rows])
        arrays[f"{stage}_rank"] = ranks(ids)
        arrays[f"{stage}_group"] = groups
        arrays[f"{stage}_label"] = np.array([row["label"] for row in rows], dtype=np.int8)
        arrays[f"{stage}_cue"] = np.array([bool(REFERENCE.search(row["target"])) for row in rows], dtype=np.int8)
        if stage == "dev":
            folds = {row["id"]: row["fold"] for row in records(archive, "results/qwen/dev_selection_25.jsonl")}
            arrays["dev_fold"] = np.array([folds[idx] for idx in ids], dtype=np.int8)
        if stage == "cad":
            fold_ids = np.full(len(rows), -1, dtype=np.int8)
            for fold, (_, held) in enumerate(GroupKFold(5).split(ids, groups=groups)):
                fold_ids[held] = fold
            assert set(fold_ids) == set(range(5))
            arrays["cad_fold"] = fold_ids
        if stage in FOLD_HASHES:
            digest = sha256(arrays[f"{stage}_fold"].astype("<i8").tobytes()).hexdigest()
            if digest != FOLD_HASHES[stage]:
                raise ValueError(f"{stage} fold assignment differs from the archived experiment")
        for model in MODELS:
            for condition in ("C0", "C1"):
                scores = {row["idx"]: row for row in records(archive, f"results/{model}/{stage}_P1_{condition}.jsonl")}
                assert set(ids) == scores.keys()
                paired = [scores[idx] for idx in ids]
                margins = np.array([row["d"] for row in paired], dtype=np.float64)
                blocked = np.array([row["action"] == "H" for row in paired], dtype=bool)
                assert np.array_equal(blocked, margins > 0)
                name = f"{model}_{stage}_{condition}"
                arrays[f"{name}_margin"] = margins
                arrays[f"{name}_truncated"] = np.array([row["truncated"] for row in paired], dtype=bool)

        if stage != "cad":
            continue
        by_id = {idx: pos for pos, idx in enumerate(ids)}
        for model, folder in (("qwen", "mechanism"), ("ministral", "ministral_parent_replication")):
            scores = records(archive, f"results/{folder}/cad_scores.jsonl")
            positions = np.array([by_id[row["id"]] for row in scores])
            assert len(np.unique(positions)) == 12246
            # Export only group and label, with no link from these rows to the base pairs.
            arrays[f"{model}_matched_group"] = groups[positions]
            arrays[f"{model}_matched_label"] = arrays["cad_label"][positions]
            for condition in ("C0", "C1", "C2"):
                arrays[f"{model}_matched_{condition}"] = np.array(
                    [row["arms"][condition]["action"] == "H" for row in scores], dtype=bool
                )

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tarfile.open(args.archive, "r:gz") as archive:
        export(archive, args.output)


if __name__ == "__main__":
    main()
