"""Fixtures for the tests that need the model's tokenizer or the datasets; they skip when those are absent."""
import os

import pytest

from pacache import ROOT

os.environ.setdefault("HF_HUB_OFFLINE", "1")


@pytest.fixture
def tokenizer():
    from pacache.workload.tokens import tokenizer as load
    try:
        return load()
    except OSError:
        pytest.skip("needs the model's tokenizer in the local Hugging Face cache")


@pytest.fixture
def datasets():
    missing = [d for d in ("synthea/output/csv", "liu") if not (ROOT / "data" / d).is_dir()]
    if missing:
        pytest.skip("needs the datasets in data/: " + ", ".join(missing))
