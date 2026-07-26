"""Orchestrator / supervisor agent.

Routing is a **cascade**, not a single LLM classifier. Each layer answers only
what it is certain about and escalates the rest:

    L0  conversation state   pending confirmation? -> action        0 tokens
    L1  deterministic rules  strong lexical + slot signal           0 tokens
    L2  semantic cache       near-duplicate of a past utterance     ~0 tokens
    L3  small-model LLM      everything genuinely ambiguous         ~200 tokens

This is the main reason the optimised pipeline costs materially less than an
all-LLM baseline: on realistic HR traffic, L0-L2 absorb most turns, and the
turns that do reach L3 use the cheap tier with a compressed context rather than
the full transcript.

Escalation is one-way and confidence-gated, so a novel phrasing still gets a
model — we trade tokens for accuracy exactly where accuracy is at risk.
"""
from __future__ import annotations

import re
from typing import Any

from ..config import SETTINGS
from ..llm import BaseLLM, looks_like_injection, sanitize_for_prompt
from ..memory.cache import SemanticCache
from ..graph.state import AgentState
from .prompts import ROUTER

ACTION_PATTERNS = [
    (r"\b(apply|book|submit|raise|request)\b.*\b(leave|day|off|holiday)\b", "action", 0.92),
    (r"\b(leave|el|cl|sl|comp[- ]?off)\s*(balance|left|remaining)\b", "action", 0.94),
    (r"\bhow (much|many) .*(leave|balance).*\b(do i|i have|left)\b", "action", 0.90),
    (r"\b(payslip|salary slip|pay slip|payslips)\b", "action", 0.88),
    (r"\b(holiday list|list of holidays|holiday calendar)\b", "action", 0.90),
    (r"\bcancel\b.*\bleave\b", "action", 0.85),
]
POLICY_NOUNS = (r"\b(maternity|paternity|adoption|probation|gratuity|notice period|"
                r"overtime|sabbatical|encash\w*|carry ?forward|bereavement|nursing|"
                r"blackout|loss of pay|lop|reimbursement|comp-?off policy)\b")
ACTION_VERBS = r"\b(apply|book|submit|raise|cancel|check|show|download|fetch|pull|get me)\b"

POLICY_PATTERNS = [
    (POLICY_NOUNS, "policy_qa", 0.93),
    (r"\b(policy|rule|entitle\w*|eligib\w*|allowed|permitted)\b", "policy_qa", 0.88),
    (r"\bwhat (is|are)\b.*\b(notice period|probation|maternity|paternity|overtime|"
     r"gratuity|cut-?off|carry ?forward|encash\w*)\b", "policy_qa", 0.90),
    (r"\bhow many (days|weeks|hours)\b.*\b(entitled|allowed|policy|maternity|paternity|"
     r"overtime|notice)\b", "policy_qa", 0.86),
    (r"\bcan i\b(?!.*\b(apply|book|check|see|show|download)\b)", "policy_qa", 0.78),
]
SMALLTALK = re.compile(r"^\s*(hi|hey|hello|thanks|thank you|thx|bye|good (morning|evening))\b",
                       re.I)


class Orchestrator:
    def __init__(self, llm: BaseLLM, cache: SemanticCache | None = None) -> None:
        self.llm = llm
        self.cache = cache or SemanticCache()

    # -- L1 -----------------------------------------------------------------
    @staticmethod
    def rule_route(text: str) -> tuple[str, float] | None:
        """Highest-confidence deterministic match, with one disambiguation rule.

        "How many days of paternity leave do I get?" trips both an action cue
        ("how many ... leave") and a policy cue ("paternity"). The tie-break is
        the presence of an explicit action verb: without one, a domain policy
        noun means the employee is asking what the rule *is*, not asking us to
        operate the HRIS.
        """
        if SMALLTALK.match(text) and len(text.split()) <= 4:
            return "smalltalk", 0.95

        def best_of(pats):
            hits = [(r, c) for pat, r, c in pats if re.search(pat, text, re.I)]
            return max(hits, key=lambda x: x[1]) if hits else None

        act, pol = best_of(ACTION_PATTERNS), best_of(POLICY_PATTERNS)
        if act and pol:
            has_verb = bool(re.search(ACTION_VERBS, text, re.I))
            return act if has_verb else pol
        return act or pol

    # -- node ---------------------------------------------------------------
    def __call__(self, state: AgentState, tracer: Any = None) -> dict[str, Any]:
        text = state.user_input.strip()

        # Observability only — never blocks the turn. False positives on
        # legitimate HR phrasing are worse than a missed flag here.
        injection_match = looks_like_injection(text)
        if injection_match and tracer:
            tracer.tag(injection_suspected=True, injection_pattern=injection_match)

        # L0 — an open confirmation owns the turn regardless of wording.
        if state.pending and SETTINGS.use_router_cascade:
            return {"route": "action", "route_method": "slot"}

        # L1 — deterministic
        hit = self.rule_route(text) if SETTINGS.use_router_cascade else None
        if hit and hit[1] >= SETTINGS.router_rule_confidence:
            return {"route": hit[0], "route_method": "rule"}

        # L2 — semantic cache
        cache_checked = SETTINGS.use_semantic_cache
        cached = self.cache.get(text) if cache_checked else None
        if cached:
            return {"route": cached["route"],
                    "route_method": f"cache_hit@{cached['cache_similarity']}"}

        # L3 — small model, compressed context only
        ctx = (state.summary or " | ".join(t.content[:60] for t in state.history[-2:])
               if SETTINGS.use_history_summary
               else "\n".join(f"{t.role}: {t.content}" for t in state.history))
        msgs = [{"role": "system", "content": "You are a strict intent classifier."},
                {"role": "user", "content": ROUTER.format(
                    context=ctx, utterance=sanitize_for_prompt(text))}]
        tier = "small" if SETTINGS.use_model_tiering else "large"
        res = self.llm.complete(msgs, tier=tier, task="route", json_mode=True, max_tokens=60)
        if tracer:
            tracer.record_llm(res.model, res.in_tokens, res.out_tokens)
        try:
            payload = res.json()
            route = payload.get("route", "policy_qa")
            conf = float(payload.get("confidence", 0.5))
        except Exception:
            route, conf = "policy_qa", 0.4
        if conf >= 0.8 and SETTINGS.use_semantic_cache:
            self.cache.put(text, {"route": route, "confidence": conf})
        return {"route": route, "route_method": "cache_miss" if cache_checked else "llm"}
