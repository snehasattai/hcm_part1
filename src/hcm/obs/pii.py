"""PII masking for anything that leaves the process boundary — traces, logs,
the dashboard, and LLM prompts.

Scope, deliberately narrow: this masks *contact and financial* PII (email,
salary/pay figures, free-text leave reasons that can carry health/personal
detail). It does not mask employee_id or name — those are working identifiers
the UI and answers legitimately need to show the employee asking about their
own data. The threat this defends against is a *different* audience: anyone
who can see the trace log or dashboard (an admin, a reviewer, this repo's own
`.runs/traces.jsonl`) should not see a colleague's salary or medical-adjacent
leave reason just because a tool happened to fetch it, and no such figure
should ever be silently forwarded into an LLM prompt (e.g. the tool-narration
fallback, or with template rendering disabled).
"""
from __future__ import annotations

from typing import Any

SENSITIVE_KEYS = {
    "email", "reason",
    "gross_inr", "basic_inr", "hra_inr", "special_allowance_inr",
    "employer_pf_inr", "net_pay_inr", "pf_inr", "tds_inr", "lop_inr",
    "monthly_gross_inr",
}

MASK = "[MASKED:pii]"


def mask_pii(obj: Any, _path: str = "") -> tuple[Any, list[str]]:
    """Recursively mask sensitive keys. Returns (masked_copy, dotted_paths_masked)."""
    masked: list[str] = []

    def walk(node: Any, path: str) -> Any:
        if isinstance(node, dict):
            out = {}
            for k, v in node.items():
                p = f"{path}.{k}" if path else k
                if k in SENSITIVE_KEYS and v not in (None, ""):
                    out[k] = MASK
                    masked.append(p)
                else:
                    out[k] = walk(v, p)
            return out
        if isinstance(node, list):
            return [walk(v, f"{path}[{i}]") for i, v in enumerate(node)]
        return node

    result = walk(obj, _path)
    return result, masked
