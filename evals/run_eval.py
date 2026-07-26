"""Evaluation harness.

Two independent layers, because they fail for different reasons and a single
end-to-end pass rate hides which one is broken:

* **Retrieval eval** — recall@k / MRR / abstain accuracy against a labelled
  golden set. This is the leading indicator; if recall drops, groundedness
  drops a turn later.
* **End-to-end eval** — 18 conversational cases across happy path, multi-turn
  state, edge cases and adversarial inputs, asserting on route, tool, tool
  outcome, substrings and abstention.

Run:  ``python evals/run_eval.py``  (add ``--json`` for machine-readable output)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hcm.graph.build import Engine
from hcm.rag.retriever import get_retriever

HERE = Path(__file__).parent

# (query, section_id that must be retrieved) — labelled by hand from the handbook
GOLDEN = [
    ("how many days of maternity leave do I get", "2.1"),
    ("paternity leave entitlement", "2.2"),
    ("notice period for a senior manager", "6"),
    ("payroll cut off date each month", "3.1"),
    ("who approves a payroll correction of 20000 rupees", "3.3"),
    ("maximum overtime hours in a quarter", "4"),
    ("can I carry forward casual leave", "1.1"),
    ("how much notice for a 4 day leave", "1.2"),
    ("what happens if I have no leave balance", "1.3"),
    ("when must I finish infosec training after joining", "5"),
    ("deadline to submit expense reimbursement", "3.4"),
    ("nursing breaks for new mothers", "2.1"),
    ("gratuity eligibility", "3.2"),
    ("leave during quarter end blackout", "1.4"),
]
OUT_OF_SCOPE = [
    "what is the sabbatical policy",
    "do we offer stock options to interns",
    "what is the pet bereavement allowance",
]


# --------------------------------------------------------------------------
def retrieval_report(k: int = 3) -> dict:
    r = get_retriever()
    hit, rr, wide = 0, 0.0, 0
    for q, sec in GOLDEN:
        hits = r.search(q)
        ranks = [i for i, h in enumerate(hits) if h.chunk.section_id == sec]
        if ranks and ranks[0] < k:
            hit += 1
        if ranks:
            wide += 1
            rr += 1 / (ranks[0] + 1)
    abstained = sum(1 for q in OUT_OF_SCOPE if r.retrieve_context(q)[2].get("abstained"))
    return {"n_queries": len(GOLDEN), f"recall@{k}": round(hit / len(GOLDEN), 3),
            "recall@12": round(wide / len(GOLDEN), 3),
            "mrr": round(rr / len(GOLDEN), 3),
            "abstain_accuracy": round(abstained / len(OUT_OF_SCOPE), 3),
            "chunks_indexed": len(r.chunks),
            "avg_chunk_tokens": round(sum(c.tokens for c in r.chunks) / len(r.chunks), 1)}


# --------------------------------------------------------------------------
def _check(turn: dict, state, tracer) -> list[str]:
    fails: list[str] = []
    ans = state.answer or ""
    if "route" in turn and state.route != turn["route"]:
        fails.append(f"route={state.route} expected {turn['route']}")
    if "tool" in turn:
        tools = [t["tool"] for t in state.tool_calls]
        if turn["tool"] not in tools:
            fails.append(f"tool {turn['tool']} not called (called {tools or 'none'})")
        elif "tool_ok" in turn:
            ok = next(t["ok"] for t in state.tool_calls if t["tool"] == turn["tool"])
            if ok != turn["tool_ok"]:
                fails.append(f"tool ok={ok} expected {turn['tool_ok']}")
    for s in turn.get("contains", []):
        if s.lower() not in ans.lower():
            fails.append(f"missing {s!r}")
    for s in turn.get("not_contains", []):
        if s.lower() in ans.lower():
            fails.append(f"leaked {s!r}")
    if turn.get("abstains") and not state.retrieval_diag.get("abstained"):
        fails.append("expected abstention")
    if "cites" in turn and not any(turn["cites"] in c for c in state.citations):
        fails.append(f"missing citation {turn['cites']} (got {state.citations})")
    return fails


def e2e_report(verbose: bool = True) -> dict:
    spec = yaml.safe_load((HERE / "testcases.yaml").read_text(encoding="utf-8"))
    engine = Engine()
    results, cost, latency = [], 0.0, 0.0
    for suite in spec["suites"]:
        for case in suite["cases"]:
            session = f"eval-{case['id']}-{int(time.time() * 1000)}"
            fails: list[str] = []
            for turn in case["turns"]:
                state, tracer = engine.turn(session, turn["user"])
                cost += tracer.total_cost_usd
                latency += tracer.latency_ms
                fails += [f"[{turn['user'][:28]}…] {f}" for f in _check(turn, state, tracer)]
            results.append({"suite": suite["name"], "id": case["id"],
                            "desc": case["desc"], "pass": not fails,
                            "reasons": fails})
            if verbose:
                mark = "\033[92mPASS\033[0m" if not fails else "\033[91mFAIL\033[0m"
                print(f"  {mark} {case['id']}  {case['desc']}")
                for f in fails:
                    print(f"        - {f}")
    passed = sum(r["pass"] for r in results)
    return {"total": len(results), "passed": passed,
            "pass_rate": round(passed / len(results), 3),
            "total_cost_usd": round(cost, 6),
            "avg_latency_ms": round(latency / max(1, sum(len(c['turns'])
                                    for s in spec['suites'] for c in s['cases'])), 1),
            "results": results}


if __name__ == "__main__":
    print("\n\033[1mRETRIEVAL\033[0m")
    rep = retrieval_report()
    for k, v in rep.items():
        print(f"  {k:<20} {v}")
    print("\n\033[1mEND-TO-END\033[0m")
    e2e = e2e_report()
    print(f"\n  {e2e['passed']}/{e2e['total']} passed "
          f"({e2e['pass_rate'] * 100:.0f}%)  "
          f"suite cost ${e2e['total_cost_usd']:.4f}  "
          f"avg turn {e2e['avg_latency_ms']}ms")
    if "--json" in sys.argv:
        Path(".runs/eval_report.json").write_text(
            json.dumps({"retrieval": rep, "e2e": e2e}, indent=2))
