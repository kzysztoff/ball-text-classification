"""
src/features.py — tokenizacja i wektory dokumentów.
"""
from __future__ import annotations

import re

import numpy as np
from gensim.models import Word2Vec

TOKEN_RE = re.compile(r"[A-Za-zĄąĆćĘęŁłŃńÓóŚśŹźŻż]{2,}")


def tokenize(text: str) -> list[str]:
    """Prosta tokenizacja regexem dla języka polskiego."""
    return TOKEN_RE.findall(text.lower())


def document_vector(tokens: list[str], model: Word2Vec, dim: int) -> np.ndarray:
    """Wektor dokumentu = średnia wektorów słów z modelu Word2Vec."""
    vectors = [model.wv[t] for t in tokens if t in model.wv]
    if not vectors:
        return np.zeros(dim, dtype=np.float32)
    return np.mean(vectors, axis=0).astype(np.float32)


def build_word2vec(
    all_tokens: list[list[str]],
    vector_size: int = 200,
    window: int = 5,
    min_count: int = 2,
    workers: int = 4,
    sg: int = 1,
    negative: int = 10,
    epochs: int = 20,
    seed: int = 42,
) -> Word2Vec:
    """Trenuje i zwraca model Word2Vec."""
    return Word2Vec(
        sentences=all_tokens,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        sg=sg,
        negative=negative,
        epochs=epochs,
        seed=seed,
    )
