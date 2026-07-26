"""Graph assembly and the per-turn engine.

Topology
--------
    START -> orchestrator -> (policy_agent | action_agent | smalltalk) -> finalise -> END

Nodes never call each other. The orchestrator writes ``route`` into shared state
and a conditional edge reads it; that is the only coupling. It keeps the agent
set open for extension (a payroll-dispute agent is one node plus one branch arm)
and makes every transition observable.
"""
from __future__ import annotations

from typing import Any

from ..agents.action_agent import ActionAgent
from ..agents.orchestrator import Orchestrator
from ..agents.policy_agent import PolicyAgent
from ..agents.prompts import SUMMARISE
from ..config import SETTINGS
from ..llm import get_llm
from ..memory.cache import SemanticCache
from ..obs.trace import Trace
from .runtime import END, START, SqliteCheckpointer, StateGraph
from .state import AgentState, Turn

SMALLTALK_REPLY = ("Hi! I can check leave balances, apply for leave, pull payslips, "
                   "and answer questions about the HR handbook. What do you need?")


class Engine:
    def __init__(self) -> None:
        self.llm = get_llm()
        self.cache = SemanticCache()
        self.orchestrator = Orchestrator(self.llm, self.cache)
        self.policy = PolicyAgent(self.llm)
        self.action = ActionAgent(self.llm)
        self.ckpt = SqliteCheckpointer(str(SETTINGS.paths["checkpoints"]))

    # -- graph -------------------------------------------------------------
    def _graph(self, tracer: Trace) -> StateGraph:
        g = StateGraph()
        g.add_node("orchestrator", lambda s: self.orchestrator(s, tracer))
        g.add_node("policy_agent", lambda s: self.policy(s, tracer))
        g.add_node("action_agent", lambda s: self.action(s, tracer))
        g.add_node("smalltalk", lambda s: {"answer": SMALLTALK_REPLY})
        g.add_node("finalise", lambda s: self._finalise(s, tracer))
        g.add_edge(START, "orchestrator")
        g.add_conditional_edges("orchestrator", lambda s: {
            "policy_qa": "policy_agent", "action": "action_agent",
        }.get(s.route, "smalltalk"))
        for n in ("policy_agent", "action_agent", "smalltalk"):
            g.add_edge(n, "finalise")
        g.add_edge("finalise", END)
        return g

    # -- memory management -------------------------------------------------
    def _finalise(self, state: AgentState, tracer: Trace) -> dict[str, Any]:
        """Append the turn and keep the context window bounded.

        Rolling summarisation is a cost control, not a feature: without it the
        prompt grows linearly with the session and a 20-turn conversation costs
        several times what turn 1 did for no extra quality.
        """
        history = [*state.history, Turn("user", state.user_input),
                  Turn("assistant", state.answer)]
        update: dict[str, Any] = {}
        if (SETTINGS.use_history_summary
                and len(history) > SETTINGS.summary_trigger_turns * 2):
            keep = SETTINGS.history_turns_verbatim * 2
            old, recent = history[:-keep], history[-keep:]
            msgs = [{"role": "user", "content": SUMMARISE.format(
                history="\n".join(f"{t.role}: {t.content}" for t in old))}]
            with tracer.span("summarise_history", "llm"):
                res = self.llm.complete(msgs, tier="small", task="summarise", max_tokens=110)
                tracer.record_llm(res.model, res.in_tokens, res.out_tokens)
            update["summary"] = res.text.strip()
            history = recent
        state.history = history
        return update

    # -- public ------------------------------------------------------------
    def turn(self, session_id: str, user_input: str,
             employee_id: str | None = None) -> tuple[AgentState, Trace]:
        state = self.ckpt.load(session_id)
        state.user_input = user_input
        state.answer = ""
        state.tool_calls = []
        state.citations = []
        state.context = ""
        state.retrieval_diag = {}
        if employee_id:
            state.employee_id = employee_id
        tracer = Trace(session_id, user_input)
        self._graph(tracer).invoke(state, tracer=tracer)
        self.ckpt.save(state)
        tracer.finish(state.answer, route=state.route, route_method=state.route_method,
                     employee_id=state.employee_id)
        return state, tracer


def to_langgraph(engine: Engine):  # pragma: no cover - optional dependency
    """Assemble the identical node set into a real LangGraph StateGraph.

    Provided to show the port is mechanical: the node signatures already match,
    so only the builder API changes. Requires ``pip install langgraph``.
    """
    from langgraph.graph import END as LG_END, START as LG_START, StateGraph as LGStateGraph

    g = LGStateGraph(dict)
    g.add_node("orchestrator", lambda s: engine.orchestrator(AgentState(**s)))
    g.add_node("policy_agent", lambda s: engine.policy(AgentState(**s)))
    g.add_node("action_agent", lambda s: engine.action(AgentState(**s)))
    g.add_edge(LG_START, "orchestrator")
    g.add_conditional_edges("orchestrator", lambda s: {
        "policy_qa": "policy_agent", "action": "action_agent"}.get(s["route"], LG_END))
    g.add_edge("policy_agent", LG_END)
    g.add_edge("action_agent", LG_END)
    return g.compile()
