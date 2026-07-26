"""Unit tests for the pieces most likely to regress silently."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hcm.agents.orchestrator import Orchestrator
from hcm.config import SETTINGS
from hcm.llm import _regex_slots
from hcm.rag.chunk import chunk_markdown
from hcm.rag.retriever import get_retriever
from hcm.tools.hr_tools import apply_leave, get_leave_balance, get_payslip


# --- chunking -------------------------------------------------------------
def test_chunks_carry_breadcrumbs_and_parents():
    md = (SETTINGS.paths["policies"] / "hr_policy_handbook.md").read_text(encoding="utf-8")
    chunks = chunk_markdown(md, doc_id="T")
    assert chunks
    assert all(c.breadcrumb for c in chunks)
    assert all(c.parent_id for c in chunks)
    # section numbering is stripped from the human-readable path
    assert any("Maternity Leave" in c.breadcrumb for c in chunks)


def test_oversized_sections_are_split_but_keep_table_headers():
    md = "## 9 Big\n\n| A | B |\n| --- | --- |\n" + "".join(
        f"| row{i} | value{i} |\n" for i in range(120))
    chunks = chunk_markdown(md, doc_id="T", target_tokens=120)
    assert len(chunks) > 1
    assert all("| A | B |" in c.text for c in chunks[1:])


# --- routing --------------------------------------------------------------
@pytest.mark.parametrize("text,expected", [
    ("How many leave days do I have left?", "action"),
    ("Show me my payslip", "action"),
    ("What is our maternity leave policy?", "policy_qa"),
    ("How many days of paternity leave do I get?", "policy_qa"),   # noun beats verb-less cue
    ("Apply for paternity leave from 3 August", "action"),          # explicit verb wins
    ("hi", "smalltalk"),
])
def test_deterministic_router(text, expected):
    hit = Orchestrator.rule_route(text)
    assert hit is not None and hit[0] == expected


# --- slots ----------------------------------------------------------------
def test_slot_extraction():
    s = _regex_slots("apply for 3 days sick leave starting 15 September")
    assert s["days"] == 3 and s["start_date"] == "2026-09-15" and s["leave_type"] == "SL"
    assert _regex_slots("show my May payslip")["month"] == "2026-05"
    assert _regex_slots("yes please go ahead")["confirmation"] is True
    assert _regex_slots("no, cancel that")["confirmation"] is False


# --- retrieval ------------------------------------------------------------
def test_retrieval_finds_the_right_section():
    r = get_retriever()
    hits = r.search("how many weeks of maternity leave")
    assert hits[0].chunk.section_id.startswith("2.1")


def test_abstains_on_out_of_corpus_question():
    r = get_retriever()
    ctx, _, diag = r.retrieve_context("what is the sabbatical policy")
    assert ctx == "" and diag["abstained"]
    assert diag["abstain_reason"] == "out_of_corpus_terms"


def test_does_not_abstain_on_in_corpus_question():
    r = get_retriever()
    ctx, _, diag = r.retrieve_context("notice period for a senior manager")
    assert ctx and not diag["abstained"]


# --- tools ----------------------------------------------------------------
def test_balance_is_read_from_the_hris():
    out = get_leave_balance("EMP1042", "EL")
    assert out.ok and out.data["balance_days"] == 11.5


def test_unknown_employee_is_permanent_and_not_retried():
    out = get_leave_balance("EMP9999")
    assert not out.ok and out.error_code == "permanent" and out.attempts == 1


def test_business_rule_carries_the_clause():
    out = apply_leave("EMP1042", "2026-12-01", 40, "CL")
    assert not out.ok and out.error_code == "business_rule"
    assert "1.3" in out.data["rule"]


def test_probation_blocks_earned_leave():
    out = apply_leave("EMP1077", "2026-12-01", 2, "EL")
    assert not out.ok and "probation" in out.error_message.lower()


def test_unpublished_payslip_is_a_business_rule_not_a_crash():
    out = get_payslip("EMP1042", "2026-12")
    assert not out.ok and out.error_code == "business_rule"


def test_bad_date_format_is_permanent():
    out = apply_leave("EMP1042", "15/09/2026", 2)
    assert not out.ok and out.error_code == "permanent"
