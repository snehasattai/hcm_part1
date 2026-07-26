"""Action agent — tool selection, slot filling, execution, rendering.

Three things this agent does that a naive implementation does not:

* **Slots persist across turns.** "Apply 3 days leave" -> "starting June 15?" ->
  "yes" is one intent spread over three turns. Slots live in graph state, so the
  second turn does not re-ask what the first turn already established.
* **Mutating tools require confirmation.** ``apply_leave`` writes to the HRIS
  and is visible to a manager, so it is gated behind an explicit yes. Read-only
  tools are called immediately. This is the cheap version of the HITL pattern
  Part 2 asks for, and it is the correct default for any agent with write access.
* **Structured results are rendered deterministically.** A tool returns typed
  JSON; turning that into a sentence does not need a language model. Templates
  handle the known shapes and the LLM is reserved for unexpected failure modes,
  which removes roughly one LLM call per action turn.
"""
from __future__ import annotations

import contextlib
import json
from typing import Any

from ..config import SETTINGS
from ..llm import BaseLLM, _regex_slots, sanitize_for_prompt
from ..graph.state import AgentState
from ..obs.pii import mask_pii
from ..tools.hr_tools import TOOLS
from .prompts import SLOT_FILL, TOOL_NARRATION

DEFAULT_EMPLOYEE = "EMP1042"  # in production this comes from the auth context

REQUIRED_ARGS = {"apply_leave": ("start_date", "days")}

TASK_SLOTS = ("days", "start_date", "leave_type", "month", "reason",
              "confirmation", "employee_id")

TOOL_ROUTES = [
    (("payslip", "salary slip", "pay slip", "salary was", "paid less", "short by",
      "salary details", "salary", "pay details", "earnings", "net pay", "gross pay"),
     "get_payslip"),
    (("holiday", "holidays"), "list_holidays"),
    (("apply", "book", "submit", "request leave", "take leave", "raise"), "apply_leave"),
    (("balance", "left", "remaining", "how much leave", "how many leave"), "get_leave_balance"),
]


class ActionAgent:
    def __init__(self, llm: BaseLLM) -> None:
        self.llm = llm

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def pick_tool(text: str, slots: dict) -> str | None:
        """None means genuinely ambiguous — the caller must ask, not guess.

        This used to default to get_leave_balance when nothing matched, which
        silently answered the wrong question for any phrasing the keyword list
        didn't anticipate (e.g. "salary details" without the word "payslip").
        Guessing a *route* to the action lane is low-risk (a wrong guess just
        costs an extra turn); guessing a *tool* isn't — it returns a
        confident-looking wrong answer instead of asking.
        """
        t = text.lower()
        for keys, tool in TOOL_ROUTES:
            if any(k in t for k in keys):
                return tool
        if slots.get("start_date") and slots.get("days"):
            return "apply_leave"
        return None

    def fill_slots(self, state: AgentState, tracer: Any = None) -> dict[str, Any]:
        """Regex first; escalate to the small model only when regex under-fills."""
        slots = dict(state.slots)
        slots.pop("confirmation", None)  # confirmation is per-turn, never sticky
        slots.update({k: v for k, v in _regex_slots(state.user_input).items() if v is not None})
        needs_more = (not SETTINGS.use_router_cascade) or (
            "apply" in state.user_input.lower()
            and not (slots.get("days") and slots.get("start_date")))
        if needs_more:
            msgs = [{"role": "system", "content": "Extract JSON arguments. No prose."},
                    {"role": "user", "content": SLOT_FILL.format(
                        known=json.dumps(slots),
                        utterance=sanitize_for_prompt(state.user_input))}]
            res = self.llm.complete(msgs, tier="small" if SETTINGS.use_model_tiering
                                    else "large", task="extract_slots",
                                    json_mode=True, max_tokens=120)
            if tracer:
                tracer.record_llm(res.model, res.in_tokens, res.out_tokens)
            with contextlib.suppress(Exception):
                slots.update({k: v for k, v in res.json().items() if v is not None})
        return slots

    # -- node --------------------------------------------------------------
    def __call__(self, state: AgentState, tracer: Any = None) -> dict[str, Any]:
        slots = self.fill_slots(state, tracer)
        # explicit mention in the utterance wins, else the session's identity,
        # else the demo default.
        employee_id = slots.get("employee_id") or state.employee_id or DEFAULT_EMPLOYEE
        pending = dict(state.pending)

        # ---- stage: awaiting an explicit yes/no on a mutating action -------
        if pending.get("stage") == "confirm":
            if slots.get("confirmation") is True:
                return {**self._execute(pending["tool"], pending["args"], tracer),
                        "pending": {}, "slots": self._retire(slots)}
            if slots.get("confirmation") is False:
                return {"answer": "No problem — nothing has been sent for approval.",
                        "pending": {}, "slots": self._retire(slots)}
            # The user's message didn't parse as yes/no/cancel — it may be an
            # unrelated question. Say so explicitly rather than silently
            # re-asking, which reads as "the bot ignored what I just said."
            a = pending["args"]
            preview = f"{a.get('days')} day(s) of {a.get('leave_type', 'EL')} starting {a.get('start_date')}"
            return {"answer": (f"I still need a yes or no on the pending request ({preview}) "
                               f"before I can help with anything else — reply **yes** to "
                               f"submit it, or **no** to drop it."),
                    "slots": slots}

        # ---- stage: collecting missing arguments across turns --------------
        if pending.get("stage") == "collect":
            tool = pending["tool"]
            args = dict(pending["args"])
            for k, v in self._args_for(tool, slots, employee_id).items():
                if v is not None:
                    args[k] = v
        else:
            tool = self.pick_tool(state.user_input, slots)
            if tool is None:
                return {"answer": ("I can check your leave balance, fetch a payslip, list "
                                   "holidays, or help you apply for leave — which one do "
                                   "you need?"),
                        "slots": slots}
            args = self._args_for(tool, slots, employee_id)

        required = REQUIRED_ARGS.get(tool, ())
        missing = [k for k in required if args.get(k) in (None, "")]
        if missing:
            ask = {"start_date": "which date should the leave start?",
                   "days": "how many days do you need?",
                   "month": "which month?"}
            return {"answer": "Sure — " + " And ".join(ask[m] for m in missing).capitalize(),
                    "pending": {"stage": "collect", "tool": tool, "args": args},
                    "slots": slots}

        if tool in SETTINGS.confirm_required_actions:
            preview = (f"I'm ready to submit **{args['days']} day(s) of "
                       f"{args.get('leave_type', 'EL')}** starting **{args['start_date']}** "
                       f"for approval. Shall I go ahead? (yes / no)")
            return {"answer": preview,
                    "pending": {"stage": "confirm", "tool": tool, "args": args},
                    "slots": slots}

        return {**self._execute(tool, args, tracer), "pending": {},
                "slots": self._retire(slots)}

    # -- internals ---------------------------------------------------------
    @staticmethod
    def _retire(slots: dict) -> dict:
        """Drop task-scoped slots once a task completes.

        Without this, "apply 3 days from 15 Sep" leaks its dates into the next,
        unrelated turn — the classic multi-turn agent bug where the assistant
        confidently reuses stale entities.
        """
        return {k: v for k, v in slots.items() if k not in TASK_SLOTS} or {"_": 1}

    @staticmethod
    def _args_for(tool: str, slots: dict, employee_id: str) -> dict[str, Any]:
        if tool == "get_leave_balance":
            return {"employee_id": employee_id, "leave_type": slots.get("leave_type", "EL")}
        if tool == "apply_leave":
            return {"employee_id": employee_id, "start_date": slots.get("start_date"),
                    "days": slots.get("days"), "leave_type": slots.get("leave_type", "EL"),
                    "reason": slots.get("reason", "")}
        if tool == "get_payslip":
            return {"employee_id": employee_id, "month": slots.get("month")}
        return {"year": slots.get("year", 2026), "region": slots.get("region", "ALL")}

    def _execute(self, tool: str, args: dict, tracer: Any = None) -> dict[str, Any]:
        fn = TOOLS[tool]
        if tracer:
            masked_args, _ = mask_pii(args)
            with tracer.span(tool, "tool",
                             **{k: str(v)[:24] for k, v in masked_args.items()}) as sp:
                outcome = fn(**args)
                masked_output, fields = mask_pii(outcome.to_dict())
                sp.output = masked_output
                sp.attrs["attempts"] = outcome.attempts
                sp.attrs["ok"] = outcome.ok
                if fields:
                    sp.attrs["pii_masked_fields"] = fields
        else:
            outcome = fn(**args)
        return {"tool_calls": [{"tool": tool, "args": args, **outcome.to_dict()}],
                "answer": self._render(outcome, tracer)}

    def _render(self, outcome: Any, tracer: Any = None) -> str:
        d, tool = outcome.data, outcome.tool
        if outcome.ok and SETTINGS.use_template_rendering:
            if tool == "get_leave_balance":
                b = d["all_balances"]
                return (f"You currently have **{d['balance_days']} day(s) of "
                        f"{d['leave_type']}**. Full position — EL {b['EL']}, CL {b['CL']}, "
                        f"SL {b['SL']}, comp-off {b['COMP_OFF']} (as of {d['as_of']}).")
            if tool == "apply_leave":
                return (f"Submitted. Request **{d['request_id']}** for {d['days']} day(s) of "
                        f"{d['leave_type']}, {d['start_date']} to {d['end_date']}, is pending "
                        f"approval with {d['approver_name']} ({d['approver']}). "
                        f"Your balance after approval would be {d['balance_after_if_approved']} days.")
            if tool == "get_payslip":
                dd = d["deductions"]
                return (f"Payslip for {d['month']}: gross ₹{d['gross_inr']:,}, deductions "
                        f"₹{dd['pf_inr'] + dd['tds_inr'] + dd['lop_inr']:,} "
                        f"(PF ₹{dd['pf_inr']:,}, TDS ₹{dd['tds_inr']:,}, LOP ₹{dd['lop_inr']:,} "
                        f"for {d['lop_days']} day(s)), **net ₹{d['net_pay_inr']:,}** "
                        f"credited {d['credited_on']}.")
            if tool == "list_holidays":
                names = "; ".join(f"{h['name']} — {h['date']}" for h in d["holidays"])
                return f"{d['count']} holidays in {d['year']} ({d['region']}): {names}."

        if SETTINGS.use_template_rendering and outcome.error_code == "business_rule":
            rule = d.get("rule", "")
            return f"{outcome.error_message}" + (f" [{rule}]" if rule else "")
        if SETTINGS.use_template_rendering and outcome.error_code == "permanent":
            return (f"I couldn't complete that: {outcome.error_message}. "
                    "Please check the details and try again.")
        if SETTINGS.use_template_rendering and outcome.degraded:
            return (f"The {tool} service is not responding right now "
                    f"(tried {outcome.attempts} times). "
                    f"{d.get('advice', 'Please try again shortly.')}")

        # Unexpected shape — this is where a language model actually earns its cost.
        # Mask before this data ever reaches an LLM prompt, not just before it's
        # logged — the naive/ablation config (use_template_rendering=False) sends
        # every successful result through here, salary figures included.
        masked, fields = mask_pii(outcome.to_dict())
        payload = json.dumps(masked)[:600]
        msgs = [{"role": "system", "content": "You explain HR system errors kindly."},
                {"role": "user", "content": TOOL_NARRATION.format(data=payload)}]
        if tracer:
            with tracer.span("narrate_error", "llm") as sp:
                if fields:
                    sp.attrs["pii_masked_fields"] = fields
                sp.attrs["llm_payload_preview"] = payload
                res = self.llm.complete(msgs, tier="small" if SETTINGS.use_model_tiering
                                        else "large", task="action_reply", max_tokens=120)
                tracer.record_llm(res.model, res.in_tokens, res.out_tokens)
        else:
            res = self.llm.complete(msgs, tier="small" if SETTINGS.use_model_tiering
                                    else "large", task="action_reply", max_tokens=120)
        return res.text
