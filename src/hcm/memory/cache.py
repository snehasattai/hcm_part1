"""Semantic cache for routing decisions (and, optionally, whole answers).

HR assistants have an extremely peaked query distribution: a handful of intents
("how much leave do I have", "what's the maternity policy") cover most traffic
in dozens of surface forms. Caching *by embedding* rather than by exact string
therefore has a high hit rate, and each hit removes an entire LLM round trip
from the critical path — the single largest cost and latency lever in the
system.

Only routing decisions are cached by default. Answer-level caching is disabled
for anything that touches employee-specific data, because two employees asking
the same words must not share a response.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from ..config import SETTINGS


class SemanticCache:
    def __init__(self, path: Path | None = None, threshold: float | None = None) -> None:
        self.path = path or SETTINGS.paths["cache"]
        self.threshold = threshold or SETTINGS.semantic_cache_threshold
        self.keys: list[str] = []
        self.values: list[dict] = []
        self.vectors: np.ndarray | None = None
        self.hits = 0
        self.misses = 0
        self._embedder = None
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            blob = json.loads(self.path.read_text(encoding="utf-8"))
            self.keys = blob.get("keys", [])
            self.values = blob.get("values", [])
            self._refit()

    def _refit(self) -> None:
        if len(self.keys) < 3:  # SVD is undefined on a near-empty cache
            self.vectors = None
            return
        import warnings

        from ..rag.embed import get_embedder

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._embedder = get_embedder().fit(self.keys)
            self.vectors = self._embedder.encode(self.keys, kind="document")

    def get(self, query: str) -> dict | None:
        if self.vectors is None or len(self.keys) < 3:
            self.misses += 1
            return None
        qv = self._embedder.encode([query], kind="query")[0]  # type: ignore[union-attr]
        sims = self.vectors @ qv
        i = int(np.argmax(sims))
        if float(sims[i]) >= self.threshold:
            self.hits += 1
            return {**self.values[i], "cache_similarity": round(float(sims[i]), 3)}
        self.misses += 1
        return None

    def put(self, query: str, value: dict) -> None:
        self.keys.append(query)
        self.values.append(value)
        self._refit()
        self.path.write_text(json.dumps({"keys": self.keys, "values": self.values}),
                             encoding="utf-8")

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class AnswerCache:
    """Exact-match cache for grounded policy answers.

    Deliberately NOT similarity-based like ``SemanticCache``: a near-duplicate
    question ("maternity leave" vs "paternity leave") can require a
    materially different grounded answer, and hallucinated or misapplied
    policy is called out as an automatic failure — so fuzzy reuse here is the
    wrong trade. Reuse only fires on a literal (whitespace/case-normalised)
    repeat of the same question, the one case that is provably safe to skip
    synthesis for. Policy answers are handbook content, not employee-specific,
    so — unlike leave balance or payslip data — they are safe to share across
    employees and sessions.
    """

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or SETTINGS.paths["policy_answer_cache"]
        self.store: dict[str, dict] = {}
        self.hits = 0
        self.misses = 0
        if self.path.exists():
            self.store = json.loads(self.path.read_text(encoding="utf-8"))

    @staticmethod
    def _key(query: str) -> str:
        return re.sub(r"\s+", " ", query.strip().lower())

    def get(self, query: str) -> dict | None:
        hit = self.store.get(self._key(query))
        if hit:
            self.hits += 1
        else:
            self.misses += 1
        return hit

    def put(self, query: str, value: dict) -> None:
        self.store[self._key(query)] = value
        self.path.write_text(json.dumps(self.store), encoding="utf-8")
