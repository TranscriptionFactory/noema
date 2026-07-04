"""Deterministic toy embeddings for the prototype.

This intentionally avoids network/model dependencies. Replace with a real encoder
behind the same ``embed_text`` API when the corpus + budget are known.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+-]{1,}")
STOPWORDS = {
    "about",
    "after",
    "against",
    "also",
    "and",
    "are",
    "because",
    "before",
    "from",
    "into",
    "not",
    "that",
    "the",
    "their",
    "then",
    "this",
    "through",
    "with",
}


def tokenize(text: str) -> list[str]:
    """Return normalized content-ish tokens."""

    return [tok.lower() for tok in TOKEN_RE.findall(text) if tok.lower() not in STOPWORDS]


def embed_text(text: str, *, dim: int = 96) -> list[float]:
    """Hashing-vectorizer embedding normalized to unit length."""

    vector = [0.0] * dim
    for token in tokenize(text):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[bucket] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    if not norm:
        return vector
    return [value / norm for value in vector]


def cosine(left: Iterable[float], right: Iterable[float]) -> float:
    """Cosine for already-normalized vectors; robust to unnormalized input."""

    left_values = list(left)
    right_values = list(right)
    numerator = sum(a * b for a, b in zip(left_values, right_values))
    left_norm = math.sqrt(sum(a * a for a in left_values))
    right_norm = math.sqrt(sum(b * b for b in right_values))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


def blend(vectors: Iterable[Iterable[float]], *, weights: Iterable[float] | None = None) -> list[float]:
    """Weighted normalized average of vectors."""

    vector_list = [list(vector) for vector in vectors]
    if not vector_list:
        return []
    weight_list = list(weights) if weights is not None else [1.0] * len(vector_list)
    dim = len(vector_list[0])
    output = [0.0] * dim
    total = 0.0
    for vector, weight in zip(vector_list, weight_list):
        total += abs(weight)
        for index, value in enumerate(vector[:dim]):
            output[index] += weight * value
    if not total:
        return output
    norm = math.sqrt(sum(value * value for value in output))
    if not norm:
        return output
    return [value / norm for value in output]
