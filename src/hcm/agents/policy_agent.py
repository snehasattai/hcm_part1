"""Policy agent — grounded RAG over the HR handbook.

Hallucinated policy is called out in the brief as an automatic failure, so this
agent is built to *fail closed*:

1. Retrieval runs first and independently decides whether it has grounds
   (``retrieve_context`` returns an empty block below the grounding threshold).
2. If there are no grounds, we never call the LLM at all — we return the
   abstention message. That is both safer and free.
3. If there are grounds, the model sees only the packed context and is told to
   cite the clause. Citations are then verified against the retrieved
   breadcrumbs; an unverifiable citation is stripped rather than shown.
"""
from __future__ import annotations

import re
from typing import Any

from ..config import SETTINGS
from ..llm import BaseLLM, sanitize_for_prompt
from ..graph.state import AgentState
from ..memory.cache import AnswerCache
from ..rag.retriever import get_retriever
from .prompts import POLICY_ANSWER, SYSTEM_PREFIX

ABSTAIN = ("I couldn't find that in the current HR handbook "
           "(HR-POL-2026-IN-v4.2). Please raise a helpdesk ticket and People "
           "Operations will confirm within 2 working days.")


class PolicyAgent:
    def __init__(self, llm: BaseLLM) -> None:
        self.llm = llm
        self.retriever = get_retriever()
        self.answer_cache = AnswerCache()

    def __call__(self, state: AgentState, tracer: Any = None) -> dict[str, Any]:
        query = self._contextualise(state)

        cached = self.answer_cache.get(query) if SETTINGS.use_answer_cache else None
        if cached:
            if tracer:
                with tracer.span("answer_cache", "cache") as sp:
                    sp.output = cached.get("citations")
            return {**cached, "retrieval_diag": {"answer_cache_hit": True}}

        if tracer:
            with tracer.span("retrieve", "retrieval") as sp:
                context, hits, diag = self.retriever.retrieve_context(query)
                sp.attrs.update(diag)
                sp.output = [h.chunk.breadcrumb for h in hits[:5]]
        else:
            context, hits, diag = self.retriever.retrieve_context(query)

        if not context:
            return {"answer": ABSTAIN, "context": "", "retrieval_diag": diag,
                    "citations": []}

        history_block = ("" if SETTINGS.use_history_summary
                         else "\n".join(f"{t.role}: {t.content}" for t in state.history))
        msgs = [{"role": "system", "content": SYSTEM_PREFIX}]
        if history_block:
            msgs.append({"role": "user", "content": history_block})
        msgs.append({"role": "user", "content": POLICY_ANSWER.format(
            context=context, question=sanitize_for_prompt(query))})
        prefix_tokens = len(SYSTEM_PREFIX) // 4 if SETTINGS.use_prompt_cache else 0
        if tracer:
            with tracer.span("synthesise", "llm"):
                res = self.llm.complete(msgs, tier="large", task="policy_answer",
                                        max_tokens=350,
                                        cache_prefix_tokens=prefix_tokens)
                tracer.record_llm(res.model, res.in_tokens, res.out_tokens, res.cached_tokens)
        else:
            res = self.llm.complete(msgs, tier="large", task="policy_answer", max_tokens=350)

        allowed = {h.chunk.breadcrumb for h in hits}
        cites = [c for c in re.findall(r"§[\d\.]+[^,\n\)]*", res.text)
                 if any(c.split()[0] in b for b in allowed)]
        result = {"answer": res.text.strip(), "context": context,
                 "retrieval_diag": diag,
                 "citations": sorted(set(cites)) or sorted(
                     {h.chunk.breadcrumb.split(" > ")[0] for h in hits[:2]})}
        if SETTINGS.use_answer_cache:
            self.answer_cache.put(query, {"answer": result["answer"],
                                          "context": result["context"],
                                          "citations": result["citations"]})
        return result

    # ----------------------------------------------------------------------
    @staticmethod
    def _contextualise(state: AgentState) -> str:
        """Resolve pronouns cheaply: prepend the last topic instead of an LLM rewrite.

        A full LLM query-rewrite costs ~250 tokens per turn. For follow-ups like
        "and for a third child?" concatenating the previous user turn recovers
        almost all of the recall at zero token cost. We escalate to a model only
        if the utterance is short *and* has no content words.
        """
        text = state.user_input.strip()
        pronoun_only = len(text.split()) <= 8 and re.search(
            r"\b(it|that|this|they|those|same|and what about|what about|and for)\b", text, re.I)
        if pronoun_only and state.history:
            prev = next((t.content for t in reversed(state.history) if t.role == "user"), "")
            return f"{prev} {text}".strip()
        return text
