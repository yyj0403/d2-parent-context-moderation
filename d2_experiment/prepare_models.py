"""Download and verify a pinned set of Hugging Face model files."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

from huggingface_hub import hf_hub_download

MANIFEST = Path(__file__).resolve().parents[1] / "reproduction" / "model-manifest.json"


def main():
    models = json.loads(MANIFEST.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=models)
    args = parser.parse_args()
    info = models[args.model]
    folder = Path("model") / args.model
    for name, expected in info["files"].items():
        path = hf_hub_download(info["repo_id"], name, revision=info["revision"], local_dir=folder)
        with open(path, "rb") as f:
            if file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {path}")
    metadata = {"hf_repo": info["repo_id"], "revision": info["revision"], "sha256": info["files"]}
    (folder / "verified_weights.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
