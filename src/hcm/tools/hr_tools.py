"""Mock HR system tools with structured JSON I/O.

Schemas are OpenAI/Gemini function-calling shaped so the same registry can be
handed to a real model's tool-calling API unmodified. Each tool:

* validates its own input and raises ``PermanentToolError`` on bad arguments
  (a retry would never help);
* raises ``BusinessRuleError`` with the *policy clause* attached when the
  request is well-formed but not allowed, so the agent can quote the rule; and
* declares a degraded fallback where a stale-but-useful answer beats an error.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from typing import Any

from ..config import SETTINGS
from .resilience import BusinessRuleError, PermanentToolError, resilient

DB = SETTINGS.paths["mock_db"]


def _load(name: str) -> dict:
    return json.loads((DB / name).read_text(encoding="utf-8"))


def _save(name: str, payload: dict) -> None:
    (DB / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _employee(employee_id: str) -> dict:
    emps = _load("employees.json")
    if employee_id not in emps:
        raise PermanentToolError(f"employee_id {employee_id} not found in HRIS")
    return emps[employee_id]


# --------------------------------------------------------------------------
# get_leave_balance
# --------------------------------------------------------------------------
def _balance_fallback(employee_id: str, leave_type: str = "EL") -> dict[str, Any]:
    return {"employee_id": employee_id, "leave_type": leave_type,
            "balance_days": None, "source": "unavailable",
            "advice": "Balance service is down; ask the employee to check the "
                      "Darwinbox portal or retry in a few minutes."}


@resilient("get_leave_balance", fallback=_balance_fallback)
def get_leave_balance(employee_id: str, leave_type: str = "EL") -> dict[str, Any]:
    emp = _employee(employee_id)
    lt = leave_type.upper()
    if lt not in emp["leave_balances"]:
        raise PermanentToolError(
            f"unknown leave_type '{leave_type}'; expected one of "
            f"{sorted(emp['leave_balances'])}")
    return {"employee_id": employee_id, "leave_type": lt,
            "balance_days": emp["leave_balances"][lt],
            "all_balances": emp["leave_balances"],
            "as_of": date.today().isoformat(), "source": "hris"}


# --------------------------------------------------------------------------
# apply_leave
# --------------------------------------------------------------------------
@resilient("apply_leave")
def apply_leave(employee_id: str, start_date: str, days: int,
                leave_type: str = "EL", reason: str = "") -> dict[str, Any]:
    emp = _employee(employee_id)
    lt = leave_type.upper()
    try:
        start = datetime.strptime(start_date, "%Y-%m-%d").date()
    except ValueError as exc:
        raise PermanentToolError(f"start_date must be YYYY-MM-DD, got '{start_date}'") from exc
    if days <= 0 or days > 90:
        raise PermanentToolError("days must be between 1 and 90")

    # --- business rules mirrored from HR-POL-2026-IN-v4.2 -----------------
    balance = emp["leave_balances"].get(lt, 0)
    if lt == "EL" and emp["probation_status"] == "on_probation":
        raise BusinessRuleError(
            "Earned Leave cannot be availed during probation without an HRBP exception.",
            rule="§1.1 Leave Types and Entitlement")
    if balance < days and not (lt == "EL" and days - balance <= 5):
        raise BusinessRuleError(
            f"Insufficient {lt} balance: {balance} day(s) available, {days} requested. "
            f"The excess would be treated as Loss of Pay.",
            rule="§1.3 Negative Balance and Loss of Pay")
    notice_needed = 2 if days <= 2 else 7 if days <= 5 else 21 if days <= 15 else 30
    notice_given = (start - date.today()).days
    if notice_given < notice_needed and lt != "SL":
        raise BusinessRuleError(
            f"{days}-day leave needs {notice_needed} days' notice; this request gives "
            f"{notice_given}. It can proceed only with an exception approval.",
            rule="§1.2 Applying for Leave and Notice Periods")

    approver = "Reporting Manager"
    if days > 15:
        approver = "Reporting Manager + HRBP"
    elif days > 5:
        approver = "Reporting Manager + Skip-level"

    reqs = _load("leave_requests.json")
    req_id = f"LR-{len(reqs) + 1001}"
    record = {"request_id": req_id, "employee_id": employee_id, "leave_type": lt,
              "start_date": start.isoformat(),
              "end_date": (start + timedelta(days=days - 1)).isoformat(),
              "days": days, "reason": reason, "status": "pending_approval",
              "approver": approver, "approver_name": emp["manager_name"],
              "submitted_at": datetime.now().isoformat(timespec="seconds"),
              "balance_after_if_approved": round(balance - days, 1)}
    reqs[req_id] = record
    _save("leave_requests.json", reqs)
    return record


# --------------------------------------------------------------------------
# get_payslip
# --------------------------------------------------------------------------
@resilient("get_payslip")
def get_payslip(employee_id: str, month: str | None = None) -> dict[str, Any]:
    _employee(employee_id)
    slips = _load("payslips.json").get(employee_id, {})
    if not slips:
        raise PermanentToolError(f"no published payslips for {employee_id}")
    month = month or sorted(slips)[-1]
    if month not in slips:
        raise BusinessRuleError(
            f"Payslip for {month} is not published. Available: {sorted(slips)}. "
            "Payslips publish within 2 working days of salary credit.",
            rule="§3.1 Payroll Calendar")
    return slips[month]


# --------------------------------------------------------------------------
# list_holidays
# --------------------------------------------------------------------------
@resilient("list_holidays")
def list_holidays(year: int = 2026, region: str = "ALL") -> dict[str, Any]:
    cal = _load("holidays.json").get(str(year))
    if not cal:
        raise PermanentToolError(f"no holiday calendar for {year}")
    items = [h for h in cal if region == "ALL" or h["region"] in ("ALL", region)]
    return {"year": year, "region": region, "count": len(items), "holidays": items}


# --------------------------------------------------------------------------
# Registry — OpenAI-style schemas
# --------------------------------------------------------------------------
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "get_leave_balance",
        "description": "Fetch current leave balances for an employee. Read-only, safe to call speculatively.",
        "parameters": {"type": "object", "properties": {
            "employee_id": {"type": "string", "description": "HRIS id, e.g. EMP1042"},
            "leave_type": {"type": "string", "enum": ["EL", "CL", "SL", "COMP_OFF"],
                           "default": "EL"}},
            "required": ["employee_id"]}}},
    {"type": "function", "function": {
        "name": "apply_leave",
        "description": ("Submit a leave request for manager approval. Mutating and "
                        "user-visible: must be confirmed by the user before calling."),
        "parameters": {"type": "object", "properties": {
            "employee_id": {"type": "string"},
            "start_date": {"type": "string", "format": "date", "description": "YYYY-MM-DD"},
            "days": {"type": "integer", "minimum": 1, "maximum": 90},
            "leave_type": {"type": "string", "enum": ["EL", "CL", "SL", "COMP_OFF"],
                           "default": "EL"},
            "reason": {"type": "string"}},
            "required": ["employee_id", "start_date", "days"]}}},
    {"type": "function", "function": {
        "name": "get_payslip",
        "description": "Fetch a published payslip with earnings, deductions and net pay.",
        "parameters": {"type": "object", "properties": {
            "employee_id": {"type": "string"},
            "month": {"type": "string", "pattern": "^\\d{4}-\\d{2}$",
                      "description": "YYYY-MM; defaults to the latest published month"}},
            "required": ["employee_id"]}}},
    {"type": "function", "function": {
        "name": "list_holidays",
        "description": "List company holidays for a year and region.",
        "parameters": {"type": "object", "properties": {
            "year": {"type": "integer", "default": 2026},
            "region": {"type": "string", "default": "ALL",
                       "description": "ALL, TN, KA, TS ..."}},
            "required": []}}},
]

TOOLS = {"get_leave_balance": get_leave_balance, "apply_leave": apply_leave,
         "get_payslip": get_payslip, "list_holidays": list_holidays}
