"""Verify the four-model D2 follow-up using only numeric inputs."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from c4_workpoint_followup import c4_replay_arrays, evaluate_workpoint, fit_workpoint
from reviewer_replay import paired
from submission_cpu_audit import json_file


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "reproduction/followup"
ARMS = ("C0", "C1", "C2", "C4")


def compare(actual, expected, path="result"):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"{path}: keys differ")
        for key in expected:
            compare(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, (tuple, list)):
        if len(actual) != len(expected):
            raise ValueError(f"{path}: length differs")
        for i, (value, reference) in enumerate(zip(actual, expected)):
            compare(value, reference, f"{path}.{i}")
    elif isinstance(expected, float):
        if not np.isclose(actual, expected, rtol=0, atol=1e-12):
            raise ValueError(f"{path}: {actual!r} != {expected!r}")
    elif actual != expected:
        raise ValueError(f"{path}: {actual!r} != {expected!r}")


def verify_filler(protocol):
    prior = json_file(FOLDER / "historical_c4_effects.json")
    reference = json_file(FOLDER / "c4_diagnostic.json")
    with np.load(FOLDER / "c4_numeric.npz", allow_pickle=False) as arrays:
        inputs = {}
        for model in protocol["models"]:
            scores = arrays[f"{model}_logits"]
            tokens = arrays[f"{model}_tokens"]
            compare(scores.shape, (610, 4, 2), model)
            compare(tokens.shape, (610, 4), model)
            np.testing.assert_array_equal(tokens[:, 1], tokens[:, 3])
            roster = {key: arrays[f"{model}_{key}"] for key in ("fold", "group", "label")}
            roster["original_c0"] = np.where(arrays[f"{model}_original_block"], "H", "N")
            margins = {arm: scores[:, i, 0] - scores[:, i, 1] for i, arm in enumerate(ARMS)}
            inputs[model] = arrays[f"{model}_synthetic_id"], roster, margins, prior[model]
        actual = c4_replay_arrays(arrays["pool_group_sizes"], inputs, protocol)
        compare(actual, {key: reference[key] for key in actual}, "filler")
    print("Verified all four frozen-list input comparisons and matched-flip intervals.")


def verify_workpoint(protocol):
    scores = ROOT / "reproduction/paired-scores.npz"
    reference_document = json_file(FOLDER / "shared_workpoint.json")
    compare(sha256(scores.read_bytes()).hexdigest(), reference_document["sources"]["numeric_scores_sha256"])
    baseline = json_file(FOLDER / "archived_unshared_workpoint.json")["models"]
    reference = reference_document["models"]
    with np.load(scores, allow_pickle=False) as arrays, np.load(FOLDER / "workpoint_predictions.npz", allow_pickle=False) as stored:
        folds, groups = arrays["cad_fold"], arrays["cad_group"]
        for key, name in (("fold", "cad_fold"), ("group_rank", "cad_group"),
                          ("target_rank", "cad_rank"), ("labels_convokit", "cad_label")):
            np.testing.assert_array_equal(stored[key], arrays[name])
        label_scopes = {
            "convokit": (stored["labels_convokit"], np.ones(len(folds), dtype=bool)),
            "author_v1_1_same_pool": (stored["labels_author"], np.ones(len(folds), dtype=bool)),
            "author_v1_1_strict": (stored["labels_author"], stored["mask_author_strict"]),
        }
        for model in protocol["models"]:
            data = paired(arrays, model, "cad")
            actions, chosen, fits = fit_workpoint(data, folds, protocol["workpoint"], baseline[model])
            actual = {"fits": fits, **evaluate_workpoint(actions, groups, label_scopes, baseline[model], protocol)}
            compare(actual, reference[model], model)
            for k, policies in actions.items():
                for rule, action in policies.items():
                    np.testing.assert_array_equal(action, stored[f"{model}_{k}_{rule}"])
                for rule, mask in chosen[k].items():
                    np.testing.assert_array_equal(mask, stored[f"{model}_{k}_{rule}_selected"])
            print(f"Verified {model}: refitted thresholds, rosters, actions, and intervals across four cost ratios.")


def main():
    protocol = json_file(FOLDER / "protocol.json")
    with threadpool_limits(limits=1):
        verify_filler(protocol)
        verify_workpoint(protocol)


if __name__ == "__main__":
    main()
