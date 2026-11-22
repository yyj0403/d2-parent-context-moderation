"""Fetch the pinned external corpora and lexicon, then construct D2 input pairs."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import cad
import run
from mechanism import LEXICON_SHA256

HURTLEX = (
    "https://raw.githubusercontent.com/valeriobasile/hurtlex/"
    "d4d5cf1199c09868486f978fcea58af0e8936a1e/lexica/EN/1.2/hurtlex_EN.tsv"
)


def download(url, path, expected):
    if not path.exists():
        with urlopen(url, timeout=120) as response:
            data = response.read()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {url}")
        path.write_bytes(data)
    elif sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}")


if __name__ == "__main__":
    Path(run.DATA).mkdir(parents=True, exist_ok=True)
    run.prepare_gold()
    download(cad.SOURCE, run.DATA / "contextual-abuse.zip", cad.SHA256)
    download(HURTLEX, run.DATA / "hurtlex_EN_1.2.tsv", LEXICON_SHA256)
    cad.main()
