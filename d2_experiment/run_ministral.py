"""Use the upstream tokenizer regex correction for the secondary model."""

from pathlib import Path
from unittest.mock import patch

import transformers

import run


class CorrectedMinistralScorer(run.Scorer):
    def __init__(self, model_path, model_kind):
        if model_kind != "ministral":
            raise ValueError("This runner is reserved for Ministral")
        factory = transformers.AutoTokenizer.from_pretrained
        def corrected(*args, **kwargs):
            return factory(*args, fix_mistral_regex=True, **kwargs)
        with patch.object(transformers.AutoTokenizer, "from_pretrained", side_effect=corrected):
            super().__init__(model_path, model_kind)
        self.model_identity["tokenizer_fix_mistral_regex"] = True
        self.model_identity["secondary_runner_sha256"] = run.fingerprint(Path(__file__).read_bytes())


if __name__ == "__main__":
    run.Scorer = CorrectedMinistralScorer
    run.main()
