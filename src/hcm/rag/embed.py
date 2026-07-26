"""Embedding providers.

Embeddings always run locally via TF-IDF + truncated SVD (LSA), independent of
whichever provider ``HCM_PROVIDER`` selects for generation. This keeps
retrieval deterministic, network-free, and free of per-query embedding cost —
configuring an LLM API key must not silently start billing embedding calls
too. It is good enough on this corpus to exercise the full hybrid+fusion path,
and a reviewer can clone, run, and reproduce every number in the README
without a key.
"""
from __future__ import annotations

import numpy as np


class Embedder:
    dim: int = 0

    def fit(self, corpus: list[str]) -> "Embedder":
        return self

    def encode(self, texts: list[str], *, kind: str = "document") -> np.ndarray:
        raise NotImplementedError


class TfidfSvdEmbedder(Embedder):
    """Offline, deterministic, no network."""

    def __init__(self, dim: int = 192) -> None:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.dim = dim
        self.vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2),
                                   min_df=1, stop_words="english")
        self._svd_cls = TruncatedSVD
        self.svd = None

    def fit(self, corpus: list[str]) -> "TfidfSvdEmbedder":
        X = self.vec.fit_transform(corpus)
        k = max(2, min(self.dim, X.shape[1] - 1, max(2, X.shape[0] - 1)))
        self.svd = self._svd_cls(n_components=k, random_state=0).fit(X)
        self.dim = k
        return self

    def encode(self, texts: list[str], *, kind: str = "document") -> np.ndarray:
        X = self.vec.transform(texts)
        V = self.svd.transform(X)
        n = np.linalg.norm(V, axis=1, keepdims=True)
        return V / np.clip(n, 1e-9, None)


def get_embedder() -> Embedder:
    """Always local: embeddings are decoupled from the generation provider.

    ``HCM_PROVIDER`` only selects the generation backend — configuring Gemini
    for completions must not silently start billing/network calls for
    retrieval.
    """
    return TfidfSvdEmbedder()
