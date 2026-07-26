"""A ~90-line LangGraph-compatible state graph runtime.

Why hand-rolled?
----------------
The node contract here is byte-for-byte LangGraph's (``state -> partial dict``,
conditional edges returning a node name, START/END sentinels, a checkpointer
keyed by thread id). ``build.to_langgraph()`` will assemble the *same* node
functions into a real ``langgraph.graph.StateGraph`` when the package is
installed. Keeping a tiny local engine as the default means the repo clones and
runs with three dependencies and no network, which matters more for a reviewer
than a framework logo — and it makes the state machine legible rather than
hidden behind a library.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from typing import Any, Callable

from .state import AgentState, Turn

START, END = "__start__", "__end__"
Node = Callable[[AgentState], dict[str, Any]]


class SqliteCheckpointer:
    """Durable per-session state. Restarting the process keeps the conversation."""

    def __init__(self, path: str) -> None:
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS ckpt (session_id TEXT PRIMARY KEY, blob TEXT)")
        self.conn.commit()

    def load(self, session_id: str) -> AgentState:
        row = self.conn.execute("SELECT blob FROM ckpt WHERE session_id=?",
                                (session_id,)).fetchone()
        if not row:
            return AgentState(session_id=session_id)
        d = json.loads(row[0])
        d["history"] = [Turn(**t) for t in d.get("history", [])]
        return AgentState(**d)

    def save(self, state: AgentState) -> None:
        d = asdict(state)
        self.conn.execute("REPLACE INTO ckpt VALUES (?,?)",
                          (state.session_id, json.dumps(d)))
        self.conn.commit()


class StateGraph:
    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self.edges: dict[str, str] = {}
        self.branches: dict[str, Callable[[AgentState], str]] = {}
        self.entry: str = ""

    def add_node(self, name: str, fn: Node) -> "StateGraph":
        self.nodes[name] = fn
        return self

    def add_edge(self, src: str, dst: str) -> "StateGraph":
        if src == START:
            self.entry = dst
        else:
            self.edges[src] = dst
        return self

    def add_conditional_edges(self, src: str, fn: Callable[[AgentState], str]) -> "StateGraph":
        self.branches[src] = fn
        return self

    def invoke(self, state: AgentState, tracer: Any = None, max_steps: int = 24) -> AgentState:
        node = self.entry
        for _ in range(max_steps):
            if node == END:
                break
            fn = self.nodes[node]
            if tracer is not None:
                with tracer.span(node, "agent"):
                    update = fn(state)
            else:
                update = fn(state)
            state.apply(update or {})
            node = self.branches[node](state) if node in self.branches \
                else self.edges.get(node, END)
        return state
