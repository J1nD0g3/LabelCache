import functools
import os

import numpy as np

MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
BOS = 128000
BLOCK = 16
# Plain word-piece range; avoids special/reserved ids at the top of the Llama-3 vocab.
VOCAB_LO, VOCAB_HI = 1000, 100000


@functools.lru_cache(maxsize=1)
def tokenizer():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


@functools.lru_cache(maxsize=200_000)
def _encode(text: str) -> tuple[int, ...]:
    return tuple(tokenizer().encode(text, add_special_tokens=False))


def encode(text: str) -> list[int]:
    return list(_encode(text))


def count(text: str) -> int:
    return len(encode(text))


def random_ids(n: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return rng.integers(VOCAB_LO, VOCAB_HI, size=n).tolist()


def prompt_ids(n: int, seed: int) -> list[int]:
    """BOS followed by n-1 random tokens, n tokens total."""
    return [BOS] + random_ids(n - 1, seed)
