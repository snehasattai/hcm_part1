"""Span-based tracing with token + cost accounting.

Design notes
------------
* One ``Trace`` per user turn. Spans nest, so the tree reads exactly like the
  agent's control flow: orchestrator -> policy_agent -> retrieve -> synthesise.
* Every LLM call attaches usage to the *currently open* span, so cost is
  attributable per agent, not just per run. That is what makes the cost
  optimisation measurable rather than anecdotal.
* Serialises to JSONL (one run per line) for offline analysis, and exposes the
  live tree to the Streamlit UI while the run is still in flight.
* Deliberately vendor-neutral: ``emit_langsmith`` / OTEL exporters can hang off
  ``Trace.finish`` without touching agent code.
"""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from ..config import MODEL_TIERS, SETTINGS


def _price(model: str) -> tuple[float, float, float]:
    for spec in MODEL_TIERS.values():
        if spec.name == model:
            return spec.input_per_mtok, spec.output_per_mtok, spec.cached_input_per_mtok
    return 0.0, 0.0, 0.0


def usd_cost(model: str, in_tok: int, out_tok: int, cached_in_tok: int = 0) -> float:
    pin, pout, pcached = _price(model)
    billable_in = max(in_tok - cached_in_tok, 0)
    return (billable_in * pin + cached_in_tok * pcached + out_tok * pout) / 1_000_000


@dataclass
class Span:
    name: str
    kind: str                      # agent | llm | tool | retrieval | router | cache
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    parent_id: str | None = None
    started_at: float = field(default_factory=time.perf_counter)
    latency_ms: float = 0.0
    input: Any = None
    output: Any = None
    model: str | None = None
    in_tokens: int = 0
    out_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    attrs: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d.pop("started_at", None)
        d["latency_ms"] = round(self.latency_ms, 1)
        d["cost_usd"] = round(self.cost_usd, 8)
        return d


class Trace:
    """Collects spans for a single user turn."""

    def __init__(self, session_id: str, user_input: str) -> None:
        self.trace_id = uuid.uuid4().hex[:12]
        self.session_id = session_id
        self.user_input = user_input
        self.spans: list[Span] = []
        self._stack: list[Span] = []
        self.t0 = time.perf_counter()
        self.finished_at: float | None = None

    # -- span lifecycle ---------------------------------------------------
    @contextmanager
    def span(self, name: str, kind: str, **attrs: Any) -> Iterator[Span]:
        sp = Span(name=name, kind=kind,
                  parent_id=self._stack[-1].span_id if self._stack else None,
                  attrs=attrs)
        self.spans.append(sp)
        self._stack.append(sp)
        try:
            yield sp
        except Exception as exc:
            sp.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            sp.latency_ms = (time.perf_counter() - sp.started_at) * 1000
            self._stack.pop()

    def record_llm(self, model: str, in_tok: int, out_tok: int, cached_tok: int = 0) -> float:
        """Attach usage to the innermost open span."""
        cost = usd_cost(model, in_tok, out_tok, cached_tok)
        if self._stack:
            sp = self._stack[-1]
            sp.model = model
            sp.in_tokens += in_tok
            sp.out_tokens += out_tok
            sp.cached_tokens += cached_tok
            sp.cost_usd += cost
        return cost

    def tag(self, **attrs: Any) -> None:
        """Attach arbitrary attrs to the innermost open span (mirrors ``record_llm``)."""
        if self._stack:
            self._stack[-1].attrs.update(attrs)

    # -- rollups ----------------------------------------------------------
    @property
    def total_cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.spans)

    @property
    def total_tokens(self) -> tuple[int, int]:
        return (sum(s.in_tokens for s in self.spans),
                sum(s.out_tokens for s in self.spans))

    @property
    def latency_ms(self) -> float:
        end = self.finished_at or time.perf_counter()
        return (end - self.t0) * 1000

    def finish(self, final_answer: str = "", **extra: Any) -> dict[str, Any]:
        self.finished_at = time.perf_counter()
        in_tok, out_tok = self.total_tokens
        doc = {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "ts": time.time(),
            "user_input": self.user_input,
            "final_answer": final_answer,
            "latency_ms": round(self.latency_ms, 1),
            "in_tokens": in_tok,
            "out_tokens": out_tok,
            "total_cost_usd": round(self.total_cost_usd, 8),
            "llm_calls": sum(1 for s in self.spans if s.kind == "llm"),
            "spans": [s.to_dict() for s in self.spans],
            **extra,
        }
        path: Path = SETTINGS.paths["runs"] / "traces.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(doc) + "\n")
        return doc

    # -- human-readable ---------------------------------------------------
    def render(self) -> str:
        depth: dict[str | None, int] = {None: 0}
        lines = [f"TRACE {self.trace_id}  session={self.session_id}"]
        for s in self.spans:
            d = depth[s.parent_id] = depth.get(s.parent_id, 0)
            depth[s.span_id] = d + 1
            pad = "  " * d
            bits = [f"{pad}{'└─' if d else ''}[{s.kind}] {s.name}",
                    f"{s.latency_ms:7.1f}ms"]
            if s.in_tokens or s.out_tokens:
                bits.append(f"tok {s.in_tokens}->{s.out_tokens}")
            if s.cost_usd:
                bits.append(f"${s.cost_usd:.6f}")
            if s.attrs:
                bits.append(" ".join(f"{k}={v}" for k, v in s.attrs.items()))
            if s.error:
                bits.append(f"ERROR {s.error}")
            lines.append("  ".join(bits))
        in_tok, out_tok = self.total_tokens
        lines.append(f"TOTAL {self.latency_ms:.1f}ms  "
                     f"tokens {in_tok}->{out_tok}  ${self.total_cost_usd:.6f}")
        return "\n".join(lines)
