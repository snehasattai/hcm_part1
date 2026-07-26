"""Streamlit UI — chat + live trace, plus a LangSmith-style runs dashboard.

    streamlit run ui/app.py

Two tabs:
* **Chat** — the conversation, with a per-turn status badge that tells an
  evaluator at a glance whether the turn cost an LLM call and why (rule match,
  cache hit, cache miss, or no cache available), plus the existing nested
  reasoning trace.
* **Dashboard** — aggregates ``.runs/traces.jsonl``, which every entry point
  (this UI, the CLI demo, the eval suite, the cost benchmark) appends to, so it
  reflects *all* runs against this repo, not just the current browser session.
"""
from __future__ import annotations

import json
import sys
import uuid
from dataclasses import replace
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import hcm.config as hcm_cfg
from hcm.graph.build import Engine
from hcm.config import SETTINGS

_SETTINGS_CONSUMERS = ("hcm.agents.orchestrator", "hcm.agents.policy_agent",
                       "hcm.agents.action_agent", "hcm.rag.retriever",
                       "hcm.graph.build", "hcm.memory.cache", "hcm.tools.resilience",
                       "hcm.obs.trace")


def set_template_rendering(enabled: bool) -> None:
    """Flip use_template_rendering live, in this running process.

    Every module below did ``from ..config import SETTINGS`` at import time,
    which copies the *name*, not a live reference — so replacing the
    dataclass on ``hcm.config`` alone wouldn't be seen by them. Same
    propagation trick ``benchmarks/cost_benchmark.py`` uses for its ablations.
    Debug-only: with it off, tool results skip the deterministic templates and
    go through the LLM narration path instead — which is also the one path
    that puts real PII in front of an LLM, so this is how you demo the
    masking in the Security & sensitive data dashboard section.
    """
    hcm_cfg.SETTINGS = replace(hcm_cfg.SETTINGS, use_template_rendering=enabled)
    for mod in _SETTINGS_CONSUMERS:
        m = sys.modules.get(mod)
        if m and hasattr(m, "SETTINGS"):
            m.SETTINGS = hcm_cfg.SETTINGS

st.set_page_config(page_title="Darwinbox HCM Agent", layout="wide")

KIND_ICON = {"agent": "🧩", "llm": "🧠", "tool": "🔧", "retrieval": "📚",
             "router": "🧭", "cache": "⚡"}

# Status colors (reserved — never reused as categorical series): whether a
# turn actually cost an LLM call. Validated dataviz status palette.
GOOD, WARNING, SERIOUS, MUTED = "#0ca30c", "#fab219", "#ec835a", "#898781"

# Fixed categorical order for the 5 routing mechanisms (dashboard breakdown
# chart) — a *different* job from the badge (identity across 5, not a 2-state
# cost signal), so it gets the categorical palette instead of status colors.
METHOD_ORDER = ["rule", "slot", "cache_hit", "cache_miss", "llm"]
METHOD_COLOR = {"rule": "#2a78d6", "slot": "#eb6834", "cache_hit": "#1baf7a",
                "cache_miss": "#eda100", "llm": "#e87ba4"}
ROUTE_ORDER = ["policy_qa", "action", "smalltalk"]
ROUTE_COLOR = {"policy_qa": "#2a78d6", "action": "#eb6834", "smalltalk": "#1baf7a"}


def routing_status(method: str) -> tuple[str, str, str, str]:
    """(icon, label, color, bucket) for how ROUTING was resolved — L0-L3 cascade only.

    This says nothing about whether the *chosen agent* then made its own LLM
    call (policy synthesis, slot-fill, error narration all can). Use
    ``turn_status`` for the whole-turn cost signal — that's the one that
    should drive a hit/miss badge, not this one.
    """
    if method == "slot":
        return "•", "routed via slot (continuing)", MUTED, "slot"
    if method == "rule":
        return "•", "routed via rule", MUTED, "rule"
    if method.startswith("cache_hit"):
        sim = method.split("@", 1)[1] if "@" in method else "?"
        return "🎯", f"routed via cache HIT (sim {sim})", MUTED, "cache_hit"
    if method == "cache_miss":
        return "🔍", "routed via cache MISS → LLM classifier", MUTED, "cache_miss"
    if method == "llm":
        return "🧭", "routed via LLM classifier", MUTED, "llm"
    return "•", method or "unknown", MUTED, "unknown"


def turn_status(llm_calls: int) -> tuple[str, str, str]:
    """(icon, label, color) for the WHOLE turn's LLM cost — the true hit/miss signal."""
    if llm_calls == 0:
        return "✓", "0 LLM calls this turn", GOOD
    if llm_calls == 1:
        return "🧠", "1 LLM call this turn", WARNING
    return "🧠", f"{llm_calls} LLM calls this turn", SERIOUS


def turn_badge(llm_calls: int, cost_usd: float = 0.0) -> str:
    icon, label, color = turn_status(llm_calls)
    if llm_calls and cost_usd:
        label += f" · ${cost_usd:.5f}"
    dot = (f'<span style="width:8px;height:8px;border-radius:50%;background:{color};'
           f'display:inline-block;"></span>')
    return (f'<span style="display:inline-flex;align-items:center;gap:6px;'
            f'background:{color}1a;border:1px solid {color};border-radius:999px;'
            f'padding:3px 12px;font-size:0.78rem;font-weight:600;">{dot}{icon} {label}</span>')


@st.cache_resource
def get_engine() -> Engine:
    return Engine()


@st.cache_data
def get_employees() -> dict:
    path = SETTINGS.paths["mock_db"] / "employees.json"
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(ttl=5)
def load_traces() -> pd.DataFrame:
    """Every run ever recorded against this repo — UI, CLI, evals, benchmark."""
    path = SETTINGS.paths["runs"] / "traces.jsonl"
    if not path.exists():
        return pd.DataFrame()
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        _, _, _, bucket = routing_status(d.get("route_method", ""))
        rows.append({
            "ts": d.get("ts"), "trace_id": d.get("trace_id"),
            "session_id": d.get("session_id"), "employee_id": d.get("employee_id", ""),
            "input": d.get("user_input", ""), "route": d.get("route", ""),
            "route_method": d.get("route_method", ""), "method_bucket": bucket,
            "llm_calls": d.get("llm_calls", 0), "latency_ms": d.get("latency_ms", 0.0),
            "cost_usd": d.get("total_cost_usd", 0.0), "in_tokens": d.get("in_tokens", 0),
            "out_tokens": d.get("out_tokens", 0), "spans": d.get("spans", []),
        })
    df = pd.DataFrame(rows)
    if not df.empty and df["ts"].notna().any():
        df["time"] = pd.to_datetime(df["ts"], unit="s", errors="coerce")
    return df


if "session_id" not in st.session_state:
    st.session_state.session_id = f"ui-{uuid.uuid4().hex[:8]}"
    st.session_state.messages = []
    st.session_state.traces = []
    st.session_state.cost = 0.0
    st.session_state.tokens = 0


def _on_employee_change() -> None:
    """Switching identity starts a genuinely new session — otherwise the old
    employee's history, pending confirmations and slots stay attached to the
    same session and keep running under the new employee's name."""
    for k in ("session_id", "messages", "traces", "cost", "tokens"):
        st.session_state.pop(k, None)


engine = get_engine()
employees = get_employees()

with st.sidebar:
    st.subheader("Signed in as")
    emp_id = st.selectbox(
        "Employee", options=list(employees.keys()),
        format_func=lambda eid: f"{employees[eid]['name']} ({eid})",
        key="employee_id", on_change=_on_employee_change,
    )
    st.caption(f"{employees[emp_id]['department']} · {employees[emp_id]['level']} · "
               f"manager {employees[emp_id]['manager_name']}")
    st.divider()
    st.subheader("Session")
    st.code(st.session_state.session_id, language=None)
    c1, c2 = st.columns(2)
    c1.metric("Turns", len(st.session_state.traces))
    c2.metric("Tokens", f"{st.session_state.tokens:,}")
    st.metric("Session cost", f"${st.session_state.cost:.5f}")
    if st.session_state.traces:
        avg = sum(t["latency_ms"] for t in st.session_state.traces) / len(st.session_state.traces)
        st.metric("Avg latency", f"{avg:.0f} ms")
    st.divider()
    with st.expander("🔧 Debug"):
        force_llm_narration = st.checkbox(
            "Disable template rendering",
            help="Forces successful tool results through the LLM-narration path "
                 "instead of the deterministic templates — the one path that puts "
                 "real tool data (salary, leave reason) in front of an LLM. Ask a "
                 "payslip question with this on, then check the Dashboard's "
                 "'Security & sensitive data' section to see it masked before sending.",
        )
        set_template_rendering(not force_llm_narration)
    st.divider()
    st.caption("Try:")
    for ex in ["How many leave days do I have left?",
               "What is our maternity leave policy?",
               "Apply for 3 days leave starting 15 September",
               "What is our sabbatical policy?"]:
        st.caption(f"• {ex}")
    if force_llm_narration:
        st.caption("• Show me my payslip for 2026-05  ← masking demo")
    if st.button("Reset session", width="stretch"):
        for k in ("session_id", "messages", "traces", "cost", "tokens"):
            st.session_state.pop(k, None)
        st.rerun()

chat_tab, dash_tab = st.tabs(["💬 Chat", "📊 Dashboard"])

with chat_tab:
    left, right = st.columns([3, 2])

    with left:
        st.title("Darwinbox HCM Agent")
        for m in st.session_state.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("citations"):
                    st.caption("Sources: " + ", ".join(m["citations"]))
                if m.get("context"):
                    with st.expander("🔍 View retrieved source text"):
                        st.text(m["context"])
                if "llm_calls" in m:
                    st.markdown(turn_badge(m["llm_calls"], m.get("cost", 0.0)),
                               unsafe_allow_html=True)
                    _, r_label, _, _ = routing_status(m.get("route_method", ""))
                    st.caption(r_label)

    prompt = st.chat_input("Ask about leave, payroll or policy…")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with left:
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"), st.spinner("thinking…"):
                state, tracer = engine.turn(st.session_state.session_id, prompt,
                                            employee_id=emp_id)
                llm_calls = sum(1 for s in tracer.spans if s.kind == "llm")
                st.markdown(state.answer)
                if state.citations:
                    st.caption("Sources: " + ", ".join(state.citations))
                if state.context:
                    with st.expander("🔍 View retrieved source text"):
                        st.text(state.context)
                st.markdown(turn_badge(llm_calls, tracer.total_cost_usd), unsafe_allow_html=True)
                _, r_label, _, _ = routing_status(state.route_method)
                st.caption(r_label)
        doc = {"trace_id": tracer.trace_id, "route": state.route,
               "method": state.route_method, "llm_calls": llm_calls,
               "latency_ms": tracer.latency_ms,
               "cost": tracer.total_cost_usd, "spans": tracer.spans,
               "diag": state.retrieval_diag, "input": prompt}
        st.session_state.messages.append({"role": "assistant", "content": state.answer,
                                          "citations": state.citations, "context": state.context,
                                          "route_method": state.route_method,
                                          "llm_calls": llm_calls, "cost": tracer.total_cost_usd})
        st.session_state.traces.append(doc)
        st.session_state.cost += tracer.total_cost_usd
        st.session_state.tokens += sum(tracer.total_tokens)
        load_traces.clear()

    with right:
        st.subheader("Reasoning trace")
        if not st.session_state.traces:
            st.info("Send a message to see the agent graph execute.")
        for doc in reversed(st.session_state.traces[-6:]):
            icon, label, _ = turn_status(doc["llm_calls"])
            header = (f"{doc['input'][:38]} — {icon} {label} · {doc['latency_ms']:.0f}ms · "
                      f"${doc['cost']:.5f}")
            with st.expander(header, expanded=doc is st.session_state.traces[-1]):
                st.markdown(turn_badge(doc["llm_calls"], doc["cost"]), unsafe_allow_html=True)
                _, r_label, _, _ = routing_status(doc["method"])
                st.caption(r_label)
                for sp in doc["spans"]:
                    icon = KIND_ICON.get(sp.kind, "•")
                    indent = "&nbsp;" * (4 if sp.parent_id else 0)
                    bits = [f"{indent}{icon} **{sp.name}** `{sp.latency_ms:.0f}ms`"]
                    if sp.in_tokens or sp.out_tokens:
                        bits.append(f"`{sp.in_tokens}→{sp.out_tokens} tok`")
                    if sp.cost_usd:
                        bits.append(f"`${sp.cost_usd:.5f}`")
                    if sp.error:
                        bits.append(f":red[{sp.error}]")
                    st.markdown(" ".join(bits), unsafe_allow_html=True)
                    if sp.kind == "retrieval" and sp.attrs:
                        a = sp.attrs
                        if a.get("abstained"):
                            st.warning(f"abstained — {a.get('abstain_reason')} "
                                       f"{a.get('uncovered_terms') or ''}")
                        else:
                            st.caption("selected: " + " · ".join(a.get("sections", [])))
                    if sp.kind == "tool":
                        st.caption(f"attempts={sp.attrs.get('attempts')} "
                                   f"ok={sp.attrs.get('ok')}")
                        if sp.output:
                            st.json(sp.output, expanded=False)

with dash_tab:
    st.title("Runs dashboard")
    st.caption("Every run recorded to `.runs/traces.jsonl` — this UI, the CLI demo, "
               "the eval suite, and the cost benchmark all write here.")

    top = st.columns([1, 1, 3])
    scope = top[0].radio("Scope", ["All runs", "This session"], label_visibility="collapsed")
    if top[1].button("↻ Refresh"):
        load_traces.clear()

    df = load_traces()
    if scope == "This session":
        df = df[df["session_id"] == st.session_state.session_id]

    if df.empty:
        st.info("No runs recorded yet — send a chat message, or run "
                "`python -m hcm.cli demo` / `python evals/run_eval.py`.")
    else:
        checked = df[df["method_bucket"].isin(["cache_hit", "cache_miss"])]
        hit_rate = (checked["method_bucket"] == "cache_hit").mean() if len(checked) else 0.0
        llm_rate = df["llm_calls"].gt(0).mean()

        m = st.columns(5)
        m[0].metric("Total runs", f"{len(df):,}")
        m[1].metric("LLM calls made", f"{int(df['llm_calls'].sum()):,}")
        m[2].metric("Cache hit rate", f"{hit_rate * 100:.0f}%",
                   help="Of turns that actually checked the cache (cache_hit + cache_miss)")
        m[3].metric("Turns needing an LLM", f"{llm_rate * 100:.0f}%")
        m[4].metric("Total cost", f"${df['cost_usd'].sum():.5f}")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Turns by routing mechanism**")
            counts = (df["method_bucket"].value_counts()
                     .reindex(METHOD_ORDER, fill_value=0).reset_index())
            counts.columns = ["bucket", "count"]
            chart = alt.Chart(counts).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("bucket:N", sort=METHOD_ORDER, title=None),
                y=alt.Y("count:Q", title="turns"),
                color=alt.Color("bucket:N",
                               scale=alt.Scale(domain=METHOD_ORDER,
                                              range=[METHOD_COLOR[b] for b in METHOD_ORDER]),
                               legend=None),
                tooltip=["bucket", "count"],
            ).properties(height=240)
            st.altair_chart(chart, width="stretch")
            st.caption("Routing layer only — a rule/cache-hit route can still reach an agent "
                      "(policy synthesis, slot-fill) that makes its own LLM call. See "
                      "**LLM calls made** above for the true per-turn total.")

        with c2:
            st.markdown("**Turns by route**")
            rcounts = (df["route"].value_counts()
                      .reindex(ROUTE_ORDER, fill_value=0).reset_index())
            rcounts.columns = ["route", "count"]
            rchart = alt.Chart(rcounts).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("route:N", sort=ROUTE_ORDER, title=None),
                y=alt.Y("count:Q", title="turns"),
                color=alt.Color("route:N",
                               scale=alt.Scale(domain=ROUTE_ORDER,
                                              range=[ROUTE_COLOR[r] for r in ROUTE_ORDER]),
                               legend=None),
                tooltip=["route", "count"],
            ).properties(height=240)
            st.altair_chart(rchart, width="stretch")

        spans = [dict(sp, trace_id=r["trace_id"], input=r["input"],
                     employee_id=r["employee_id"],
                     time=r.get("time"))
                for _, r in df.iterrows() for sp in r["spans"]]
        llm_spans = [s for s in spans if s.get("kind") == "llm" and s.get("cost_usd")]
        if llm_spans:
            st.markdown("**Cost by LLM task**")
            sdf = pd.DataFrame(llm_spans).groupby("name", as_index=False)["cost_usd"].sum()
            sdf = sdf.sort_values("cost_usd", ascending=False)
            schart = alt.Chart(sdf).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
                y=alt.Y("name:N", sort="-x", title=None),
                x=alt.X("cost_usd:Q", title="USD"),
                color=alt.value("#2a78d6"),
                tooltip=["name", "cost_usd"],
            ).properties(height=32 * len(sdf) + 40)
            st.altair_chart(schart, width="stretch")

        st.divider()
        st.subheader("🔒 Security & sensitive data")

        pii_spans = [s for s in spans if s.get("attrs", {}).get("pii_masked_fields")]
        sc1, sc2 = st.columns(2)
        sc1.metric("LLM calls that touched sensitive data", len(pii_spans),
                  help="Tool results (salary, leave reason, email) that were masked "
                       "before being sent to an LLM — see below for exactly what was sent.")
        injection_spans = [s for s in spans if s.get("attrs", {}).get("injection_suspected")]
        sc2.metric("Turns flagged as possible prompt injection", len(injection_spans),
                  help="Heuristic only, never auto-blocked — a false positive just means "
                       "a normal question happened to match a suspicious phrase.")

        if pii_spans:
            st.markdown("**How the query was actually sent to the LLM, with PII masked**")
            for s in sorted(pii_spans, key=lambda x: x.get("time") or 0, reverse=True)[:10]:
                a = s.get("attrs", {})
                when = s["time"].strftime("%Y-%m-%d %H:%M:%S") if s.get("time") is not None else "?"
                with st.expander(f"{when} · {s.get('employee_id', '?')} · "
                                f"{s['name']} · {len(a['pii_masked_fields'])} field(s) masked"):
                    st.caption("Fields masked: " + ", ".join(a["pii_masked_fields"]))
                    if a.get("llm_payload_preview"):
                        st.code(a["llm_payload_preview"], language="json")
                    else:
                        st.caption("(this call's tool result never reached an LLM prompt — "
                                  "only the trace log was masked)")
        else:
            st.caption("No LLM call in scope has touched sensitive tool data yet. This only "
                      "fires on the unexpected-tool-failure narration path, or when "
                      "template rendering is disabled (e.g. the naive-baseline benchmark).")

        if injection_spans:
            st.markdown("**Flagged turns**")
            idf = pd.DataFrame([{"time": s["time"], "employee_id": s.get("employee_id"),
                                "input": s.get("input"),
                                "pattern": s["attrs"].get("injection_pattern")}
                               for s in injection_spans]).sort_values("time", ascending=False)
            st.dataframe(idf, width="stretch", hide_index=True)

        st.divider()
        st.markdown("**Recent runs**")
        st.caption("`routed_via` is the routing layer only. `llm_calls`/`cost_usd` are the "
                  "whole-turn truth — a rule-routed turn can still show llm_calls > 0.")
        show = df.sort_values("ts", ascending=False).head(50).copy()
        show["routed_via"] = show["route_method"]
        cols = ["time", "session_id", "employee_id", "input", "route", "routed_via",
               "llm_calls", "cost_usd", "latency_ms"]
        cols = [c for c in cols if c in show.columns]
        st.dataframe(show[cols], width="stretch", hide_index=True,
                    column_config={"cost_usd": st.column_config.NumberColumn(format="$%.5f"),
                                  "latency_ms": st.column_config.NumberColumn(format="%.0f ms"),
                                  "llm_calls": st.column_config.NumberColumn(format="%d")})
