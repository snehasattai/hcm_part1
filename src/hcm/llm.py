"""LLM access layer.

Three things matter here:

1. **Tiering.** Callers ask for ``tier="small"`` or ``tier="large"``, never a
   model string. Swapping the model behind a tier is a one-line config change.
2. **Metering.** Every call returns exact prompt/completion token counts, which
   the tracer converts to USD. Token counting uses ``tiktoken`` locally so the
   accounting is identical whether we hit a real API or the offline stub.
3. **Offline determinism.** ``OfflineLLM`` implements the same interface with
   rule-based behaviour. That lets the eval harness, the cost benchmark and CI
   run with no API key and no network, which is what makes the reported numbers
   reproducible by a reviewer.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, ClassVar

from .config import MODEL_TIERS, SETTINGS

try:  # pragma: no cover - trivial
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text: str) -> int:
        return len(_ENC.encode(text))
except Exception:  # pragma: no cover
    def count_tokens(text: str) -> int:
        return max(1, len(text) // 4)


@dataclass
class LLMResult:
    text: str
    model: str
    in_tokens: int
    out_tokens: int
    cached_tokens: int = 0

    def json(self) -> Any:
        body = re.sub(r"^```(?:json)?|```$", "", self.text.strip(), flags=re.M).strip()
        return json.loads(body)


def _flatten(messages: list[dict[str, str]]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


def sanitize_for_prompt(text: str) -> str:
    """Neutralise the XML-style delimiters our templates use (``<question>``,
    ``<context>``, ``<utterance>``, ...) so user text can never close one of
    those tags early and forge a fake ``<context>`` block of its own. Applied
    only to user-controlled text going into a delimited slot — never to the
    trusted, system-built content (retrieved corpus, JSON) around it.
    """
    return text.replace("<", "‹").replace(">", "›")


_INJECTION_PATTERNS = [
    r"\bignore (all |any |the )?(above|previous|prior)\b.{0,20}\binstructions?\b",
    r"\bdisregard (all |any |the )?(above|previous|prior)\b",
    r"\bnew instructions?\s*:",
    r"\byou are now\b",
    r"\breveal (your|the) (system )?prompt\b",
    r"\bact as (a |an )?(different|new|another)\b",
]
_INJECTION_RE = [re.compile(p, re.I) for p in _INJECTION_PATTERNS]


def looks_like_injection(text: str) -> str | None:
    """Heuristic-only, observability-oriented — not a block gate. Returns the
    matched pattern (for the trace) or None. False negatives are expected;
    false positives on legitimate HR phrasing are the risk we're avoiding by
    not using this to silently refuse a turn.
    """
    for pat in _INJECTION_RE:
        if pat.search(text):
            return pat.pattern
    return None


class BaseLLM:
    def complete(self, messages: list[dict[str, str]], *, tier: str = "large",
                 task: str = "generic", json_mode: bool = False,
                 max_tokens: int = 800, cache_prefix_tokens: int = 0) -> LLMResult:
        raise NotImplementedError


# --------------------------------------------------------------------------
# Offline deterministic provider
# --------------------------------------------------------------------------
class OfflineLLM(BaseLLM):
    """Rule-driven stand-in that mimics a competent small model.

    It is *not* a mock in the test-double sense — it consumes the same prompts,
    so prompt size (and therefore cost) is measured truthfully.
    """

    INTENTS: ClassVar[dict[str, list[str]]] = {
        "policy_qa": [
            r"\bpolicy\b", r"\bentitle", r"\ballowed\b", r"\bhow many\b", r"\brule",
            r"\bmaternity\b", r"\bpaternity\b", r"\bnotice period\b", r"\bprobation\b",
            r"\bovertime\b", r"\bcarry ?forward\b", r"\bencash", r"\bwhat is\b",
            r"\bcan i\b", r"\beligib", r"\bcut-?off\b", r"\breimburse",
        ],
        "action": [
            r"\bapply\b", r"\bbook\b", r"\braise\b", r"\bsubmit\b", r"\bcancel\b",
            r"\bbalance\b", r"\bpayslip\b", r"\bhow much leave\b", r"\bmy leave\b",
            r"\bdownload\b", r"\bshow me my\b", r"\bholiday list\b",
        ],
        "smalltalk": [r"^\s*(hi|hey|hello|thanks|thank you|bye|ok|okay)\b"],
    }

    def _classify(self, text: str) -> dict[str, Any]:
        t = text.lower()
        scores = {k: sum(bool(re.search(p, t)) for p in pats)
                  for k, pats in self.INTENTS.items()}
        best = max(scores, key=lambda k: scores[k])
        if scores[best] == 0:
            return {"route": "policy_qa", "confidence": 0.45,
                    "rationale": "no strong signal; policy lookup is the safe default"}
        conf = min(0.55 + 0.15 * scores[best], 0.95)
        return {"route": best, "confidence": round(conf, 2),
                "rationale": f"matched {scores[best]} lexical cue(s) for {best}"}

    def _ground(self, prompt: str) -> str:
        ctx = re.search(r"<context>(.*?)</context>", prompt, flags=re.S)
        q = re.search(r"<question>(.*?)</question>", prompt, flags=re.S)
        if not ctx or not ctx.group(1).strip():
            return ("I could not find this in the current HR handbook "
                    "(HR-POL-2026-IN-v4.2). Please raise a helpdesk ticket so "
                    "People Operations can confirm.")
        question = (q.group(1).strip() if q else "").rstrip("?")
        body = ctx.group(1).strip()
        # Table rows are linearised against their header so a row carries its
        # own column semantics ("Employee Level: Manager | Notice Period: 90
        # days"). Without this, a retrieved row is a pair of bare strings.
        units: list[str] = []
        header: list[str] | None = None
        for line in body.splitlines():
            ls = line.strip()
            if not ls or ls.startswith("[§"):
                continue
            if ls.startswith("|"):
                cells = [c.strip() for c in ls.strip("|").split("|")]
                if set("".join(cells)) <= set("-: "):
                    continue
                if header is None:
                    header = cells
                    continue
                units.append("; ".join(f"{h}: {c}" for h, c in zip(header, cells, strict=False)))
            else:
                header = None
                units += [x.strip() for x in re.split(r"(?<=[.!?])\s+", ls)
                          if len(x.strip()) > 25]
        sents = [u for u in units if len(u) > 12]
        keys = {w for w in re.findall(r"[a-z]{4,}", question.lower())}
        ranked = sorted(sents, key=lambda s: -len(keys & set(re.findall(r"[a-z]{4,}", s.lower()))))
        ranked = [s for s in ranked if s]
        cite = re.findall(r"\[(§[^\]]+)\]", body)
        answer = " ".join(ranked[:2]) if ranked else body[:400]
        return f"{answer}\n\nSource: {cite[0] if cite else 'HR handbook'}"

    def complete(self, messages, *, tier="large", task="generic", json_mode=False,
                 max_tokens=800, cache_prefix_tokens=0) -> LLMResult:
        model = MODEL_TIERS[tier].name
        prompt = _flatten(messages)
        in_tok = count_tokens(prompt)
        user = messages[-1]["content"]

        if task == "route":
            payload = self._classify(re.sub(r".*<utterance>|</utterance>.*", "", user, flags=re.S))
            text = json.dumps(payload)
        elif task == "extract_slots":
            m = re.search(r"<utterance>(.*?)</utterance>", user, flags=re.S)
            text = json.dumps(_regex_slots(m.group(1) if m else user))
        elif task == "summarise":
            text = "Earlier turns: " + " | ".join(
                re.findall(r"user: (.{0,80})", prompt)[-3:])
        elif task == "policy_answer":
            text = self._ground(prompt)
        elif task == "action_reply":
            text = user.split("<data>")[-1].split("</data>")[0].strip() or "Done."
        else:
            text = "Acknowledged."

        return LLMResult(text=text, model=model, in_tokens=in_tok,
                         out_tokens=count_tokens(text),
                         cached_tokens=min(cache_prefix_tokens, in_tok))


_MONTHS = ("january february march april may june july august september "
           "october november december").split()


def _regex_slots(text: str) -> dict[str, Any]:
    """Deterministic slot extraction — no LLM needed for the common shapes."""
    t = text.lower()
    slots: dict[str, Any] = {}
    m = re.search(r"\b(emp\d{3,})\b", t)
    if m:
        slots["employee_id"] = m.group(1).upper()
    m = re.search(r"(\d+)\s*(?:days?|day)", t)
    if m:
        slots["days"] = int(m.group(1))
    m = re.search(r"(?:from|starting|on|start)\s+(\d{1,2})(?:st|nd|rd|th)?\s+"
                  r"(" + "|".join(_MONTHS) + r")", t)
    if not m:
        m = re.search(r"(" + "|".join(_MONTHS) + r")\s+(\d{1,2})(?:st|nd|rd|th)?", t)
        if m:
            slots["start_date"] = f"2026-{_MONTHS.index(m.group(1)) + 1:02d}-{int(m.group(2)):02d}"
    else:
        slots["start_date"] = f"2026-{_MONTHS.index(m.group(2)) + 1:02d}-{int(m.group(1)):02d}"
    m = re.search(r"\b(\d{4})-(\d{2})\b", t)
    if m:
        slots["month"] = m.group(0)
    elif "start_date" not in slots:
        # bare month name ("my May payslip") -> a payroll month, not a leave date
        bm = re.search(r"\b(" + "|".join(_MONTHS) + r")\b", t)
        if bm:
            slots["month"] = f"2026-{_MONTHS.index(bm.group(1)) + 1:02d}"
    for pat, key in ((r"\bsick\b", "SL"), (r"\bcasual\b", "CL"),
                     (r"\bearned\b|\bannual\b|\bel\b", "EL"),
                     (r"\bcomp[- ]?off\b", "COMP_OFF")):
        if re.search(pat, t):
            slots["leave_type"] = key
            break
    if re.search(r"\b(yes|confirm|go ahead|please do|proceed|do it)\b", t):
        slots["confirmation"] = True
    if re.search(r"\b(no|cancel|stop|don'?t|nevermind)\b", t):
        slots["confirmation"] = False
    return slots


# --------------------------------------------------------------------------
# Real providers (thin wrappers; same interface)
# --------------------------------------------------------------------------
class GeminiLLM(BaseLLM):  # pragma: no cover - requires network
    def __init__(self, api_key: str) -> None:
        from google import genai

        self.client = genai.Client(api_key=api_key)

    def complete(self, messages, *, tier="large", task="generic", json_mode=False,
                 max_tokens=800, cache_prefix_tokens=0) -> LLMResult:
        from google.genai import types

        model = MODEL_TIERS[tier].name
        sys = "\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [{"role": "user" if m["role"] == "user" else "model",
                     "parts": [{"text": m["content"]}]}
                    for m in messages if m["role"] != "system"]
        # The Gemini 3.x family "thinks" by default, and thinking tokens count
        # against max_output_tokens — a 350-token budget tuned for a
        # non-thinking model can silently burn ~300 of those on hidden
        # reasoning and truncate the actual answer to a fragment (verified:
        # thoughts_token_count=333 of 350 on this exact prompt with thinking
        # left at its default). Every task here is grounded
        # extraction/classification, not multi-step reasoning, so thinking is
        # disabled rather than just padding the token budget to absorb a
        # variable, unpriced-for cost. budget=1, not 0: gemini-3.5-flash-lite
        # (the small tier) hard-rejects 0 with a 400 INVALID_ARGUMENT
        # (verified live), while 1 is accepted on both tiers and produces the
        # same thoughts_token_count=None result as a true disable.
        cfg: dict[str, Any] = {"max_output_tokens": max_tokens, "temperature": 0.1,
                               "thinking_config": types.ThinkingConfig(thinking_budget=1)}
        if sys:
            cfg["system_instruction"] = sys
        if json_mode:
            cfg["response_mime_type"] = "application/json"
        resp = self.client.models.generate_content(model=model, contents=contents, config=cfg)
        um = resp.usage_metadata
        return LLMResult(
            text=resp.text or "",
            model=model,
            in_tokens=getattr(um, "prompt_token_count", 0),
            out_tokens=getattr(um, "candidates_token_count", 0),
            cached_tokens=getattr(um, "cached_content_token_count", 0) or 0,
        )


class OpenAILLM(BaseLLM):  # pragma: no cover - requires network
    def __init__(self, api_key: str) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)

    def complete(self, messages, *, tier="large", task="generic", json_mode=False,
                 max_tokens=800, cache_prefix_tokens=0) -> LLMResult:
        model = MODEL_TIERS[tier].name
        kwargs: dict[str, Any] = {"model": model, "messages": messages,
                                  "max_tokens": max_tokens, "temperature": 0.1}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        r = self.client.chat.completions.create(**kwargs)
        u = r.usage
        return LLMResult(text=r.choices[0].message.content or "", model=model,
                         in_tokens=u.prompt_tokens, out_tokens=u.completion_tokens,
                         cached_tokens=getattr(
                             getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0)


def get_llm() -> BaseLLM:
    provider = SETTINGS.provider.lower()
    key = SETTINGS.api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("OPENAI_API_KEY")
    if provider == "gemini" and key:
        return GeminiLLM(key)
    if provider == "openai" and key:
        return OpenAILLM(key)
    return OfflineLLM()
