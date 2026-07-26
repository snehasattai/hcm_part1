"""Resilience primitives for tool calls.

The brief asks for graceful tool failure. The important distinction implemented
here is between error classes, because retrying the wrong one is worse than not
retrying at all:

* ``TransientToolError``  — timeouts, 5xx, rate limits. **Retry** with
  exponential backoff + full jitter (jitter matters: without it, a burst of
  concurrent turns retries in lockstep and re-creates the outage).
* ``PermanentToolError``  — 4xx, validation failures, "employee not found".
  **Never retried.** Surfaced to the agent as structured data so it can explain
  the problem to the user instead of silently failing.
* ``BusinessRuleError``   — the call was well-formed but policy says no
  (insufficient balance, notice period breach). This is a *successful* tool
  call with a negative result; it flows back as data, and the agent is expected
  to quote the rule.

A per-tool circuit breaker stops us paying LLM tokens to retry a dependency
that is clearly down; once open, the tool returns its degraded fallback
immediately.
"""
from __future__ import annotations

import functools
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ..config import SETTINGS


class ToolError(Exception):
    code = "tool_error"


class TransientToolError(ToolError):
    code = "transient"


class PermanentToolError(ToolError):
    code = "permanent"


class BusinessRuleError(ToolError):
    code = "business_rule"

    def __init__(self, message: str, rule: str = "") -> None:
        super().__init__(message)
        self.rule = rule


@dataclass
class Breaker:
    failures: int = 0
    opened_at: float = 0.0

    @property
    def is_open(self) -> bool:
        if self.failures < SETTINGS.tool_breaker_threshold:
            return False
        if time.time() - self.opened_at > SETTINGS.tool_breaker_cooldown_s:
            self.failures = 0  # half-open: allow one probe
            return False
        return True

    def record_failure(self) -> None:
        self.failures += 1
        self.opened_at = time.time()

    def record_success(self) -> None:
        self.failures = 0


_BREAKERS: dict[str, Breaker] = {}


@dataclass
class ToolOutcome:
    ok: bool
    tool: str
    data: dict[str, Any] = field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None
    attempts: int = 1
    degraded: bool = False
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def resilient(name: str, fallback: Callable[..., dict[str, Any]] | None = None):
    """Wrap a tool implementation with retry + breaker + structured outcome."""

    def deco(fn: Callable[..., dict[str, Any]]):
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> ToolOutcome:
            breaker = _BREAKERS.setdefault(name, Breaker())
            t0 = time.perf_counter()
            if breaker.is_open:
                data = fallback(*args, **kwargs) if fallback else {}
                return ToolOutcome(ok=False, tool=name, data=data,
                                   error_code="circuit_open", degraded=True,
                                   error_message=f"{name} is temporarily unavailable",
                                   latency_ms=(time.perf_counter() - t0) * 1000)
            last: Exception | None = None
            for attempt in range(1, SETTINGS.tool_max_retries + 1):
                try:
                    if random.random() < SETTINGS.tool_fault_injection_rate:
                        raise TransientToolError("injected fault (HCM_FAULT_RATE)")
                    out = fn(*args, **kwargs)
                    breaker.record_success()
                    return ToolOutcome(ok=True, tool=name, data=out, attempts=attempt,
                                       latency_ms=(time.perf_counter() - t0) * 1000)
                except BusinessRuleError as exc:
                    breaker.record_success()  # dependency is healthy; policy said no
                    return ToolOutcome(ok=False, tool=name, attempts=attempt,
                                       data={"rule": exc.rule},
                                       error_code="business_rule",
                                       error_message=str(exc),
                                       latency_ms=(time.perf_counter() - t0) * 1000)
                except PermanentToolError as exc:
                    return ToolOutcome(ok=False, tool=name, attempts=attempt,
                                       error_code="permanent", error_message=str(exc),
                                       latency_ms=(time.perf_counter() - t0) * 1000)
                except TransientToolError as exc:
                    last = exc
                    breaker.record_failure()
                    if attempt < SETTINGS.tool_max_retries:
                        backoff = SETTINGS.tool_backoff_base_s * (2 ** (attempt - 1))
                        time.sleep(random.uniform(0, backoff))  # full jitter
            data = fallback(*args, **kwargs) if fallback else {}
            return ToolOutcome(ok=False, tool=name, data=data, degraded=bool(data),
                               error_code="transient",
                               error_message=str(last) if last else "exhausted retries",
                               attempts=SETTINGS.tool_max_retries,
                               latency_ms=(time.perf_counter() - t0) * 1000)

        return wrapper

    return deco
