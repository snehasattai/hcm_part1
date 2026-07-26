"""Shared graph state.

Every node takes the whole state and returns a *partial* update — the same
contract LangGraph uses — so nodes stay independently testable and the state
transition log is the trace. No node calls another node directly; routing is
expressed only as edges.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Turn:
    role: str
    content: str


@dataclass
class AgentState:
    session_id: str
    user_input: str = ""
    employee_id: str = ""    # who is asking; set by the caller, not inferred

    # conversation memory
    history: list[Turn] = field(default_factory=list)
    summary: str = ""
    slots: dict[str, Any] = field(default_factory=dict)   # persistent entities
    pending: dict[str, Any] = field(default_factory=dict)  # awaiting confirmation

    # routing
    route: str = ""
    route_method: str = ""       # slot | rule | cache | llm

    # policy agent
    context: str = ""
    citations: list[str] = field(default_factory=list)
    retrieval_diag: dict[str, Any] = field(default_factory=dict)

    # action agent
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    # output
    answer: str = ""

    def apply(self, update: dict[str, Any]) -> "AgentState":
        for k, v in update.items():
            if not hasattr(self, k):
                raise KeyError(f"unknown state key '{k}'")
            cur = getattr(self, k)
            if isinstance(cur, list) and isinstance(v, list):
                setattr(self, k, (cur + v) if v else [])   # append; [] clears
            elif isinstance(cur, dict) and isinstance(v, dict):
                setattr(self, k, {**cur, **v} if v else {})  # merge; {} clears
            else:
                setattr(self, k, v)
        return self
