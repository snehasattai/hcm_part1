"""Cost benchmark: naive all-LLM baseline vs the shipped pipeline.

Method
------
The same 26-turn workload is replayed through the same code with optimisation
flags on and off, so the comparison is apples-to-apples rather than a
hand-waved estimate. Token counts are produced by ``tiktoken`` over the actual
constructed prompts, and priced with the published Gemini rates in
``config.MODEL_TIERS``. No API key needed to reproduce.

**Baseline** (all flags off) is a defensible naive implementation, not a straw
man: every turn gets an LLM router call on the frontier model with the full
verbatim transcript, policy turns pass the raw top-8 retrieved chunks, action
turns use an LLM for slot extraction *and* an LLM to narrate the tool JSON, and
nothing is cached or summarised.

**Ablations** re-run the workload with exactly one lever disabled, so each
saving is attributed rather than lumped together.

Run: ``python benchmarks/cost_benchmark.py``
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import hcm.config as cfg
from hcm.graph.build import Engine

# A realistic session mix: policy-heavy, with repeated phrasings that a real
# tenant produces (the semantic cache only earns its keep on repeat traffic).
WORKLOAD: list[list[str]] = [
    [
        "hi",
        "how many leave days do I have left?",
        "what is our maternity leave policy?",
        "and for a third child?",
        "how much notice do I need for 10 days of leave?",
        "apply for 3 days leave starting 15 September",
        "yes",
    ],
    [
        "what is the notice period for a manager?",
        "can I encash casual leave when I leave?",
        "show me my payslip for 2026-05",
        "why is there a deduction on it?",
        "what is the payroll cut-off date?",
        "thanks",
    ],
    [
        "how many leave days are left for me?",          # paraphrase of turn 2
        "what's the maternity leave policy here?",       # paraphrase
        "what are the overtime limits?",
        "who approves a payroll correction of 20,000?",
        "give me the 2026 holiday list",
        "what is our sabbatical policy?",                # out of corpus -> abstain
    ],
    [
        "what is the probation period?",
        "when is infosec training due for a new joiner?",
        "check my sick leave balance",
        "apply for 2 days sick leave starting 28 July",
        "yes",
        "what happens if I have no leave balance left?",
        "thank you",
    ],
]

LEVERS = {
    "router cascade (L0/L1 deterministic)": "use_router_cascade",
    "semantic route cache (L2)": "use_semantic_cache",
    "policy answer cache (exact-match)": "use_answer_cache",
    "MMR rerank -> 3 chunks not 8": "use_mmr_rerank",
    "template rendering of tool JSON": "use_template_rendering",
    "rolling history summary": "use_history_summary",
    "model tiering (flash-lite for routing)": "use_model_tiering",
    "prompt caching of system prefix": "use_prompt_cache",
}


def run_workload(tag: str) -> dict:
    # Fresh cache + checkpoints so runs do not contaminate each other.
    for f in ("semantic_cache.json", "policy_answer_cache.json", "sessions.sqlite"):
        (cfg.SETTINGS.paths["runs"] / f).unlink(missing_ok=True)
    engine = Engine()
    calls = in_tok = out_tok = 0
    cost = 0.0
    latency = 0.0
    turns = 0
    for i, session in enumerate(WORKLOAD):
        sid = f"bench-{tag}-{i}-{int(time.time() * 1000)}"
        for text in session:
            _, tr = engine.turn(sid, text)
            calls += sum(1 for s in tr.spans if s.in_tokens or s.out_tokens)
            a, b = tr.total_tokens
            in_tok += a
            out_tok += b
            cost += tr.total_cost_usd
            latency += tr.latency_ms
            turns += 1
    return {"turns": turns, "llm_calls": calls, "in_tokens": in_tok,
            "out_tokens": out_tok, "total_tokens": in_tok + out_tok,
            "cost_usd": round(cost, 6),
            "cost_per_1k_turns_usd": round(cost / turns * 1000, 2),
            "avg_latency_ms": round(latency / turns, 1)}


def set_flags(**kw) -> None:
    cfg.SETTINGS = replace(cfg.SETTINGS, **kw)
    # modules captured SETTINGS by reference at import time
    for mod in ("hcm.agents.orchestrator", "hcm.agents.policy_agent",
                "hcm.agents.action_agent", "hcm.rag.retriever",
                "hcm.graph.build", "hcm.memory.cache", "hcm.tools.resilience",
                "hcm.obs.trace"):
        m = sys.modules.get(mod)
        if m and hasattr(m, "SETTINGS"):
            m.SETTINGS = cfg.SETTINGS


ALL_FLAGS = list(LEVERS.values())


def main() -> None:
    set_flags(**{f: False for f in ALL_FLAGS})
    baseline = run_workload("naive")

    set_flags(**{f: True for f in ALL_FLAGS})
    optimised = run_workload("optimised")

    def pct(a: float, b: float) -> float:
        return round((a - b) / a * 100, 1)

    print("\n\033[1mCOST BENCHMARK\033[0m  (Gemini published rates, "
          f"{baseline['turns']} turns across {len(WORKLOAD)} sessions)\n")
    hdr = f"{'':<34}{'naive baseline':>16}{'optimised':>14}{'delta':>12}"
    print(hdr)
    print("-" * len(hdr))
    rows = [("LLM calls", "llm_calls"), ("input tokens", "in_tokens"),
            ("output tokens", "out_tokens"), ("total tokens", "total_tokens"),
            ("cost (USD)", "cost_usd"), ("cost / 1k turns (USD)", "cost_per_1k_turns_usd")]
    for label, key in rows:
        b, o = baseline[key], optimised[key]
        print(f"{label:<34}{b:>16,.4f}{o:>14,.4f}{pct(b, o):>11.1f}%"
              if isinstance(b, float) else
              f"{label:<34}{b:>16,}{o:>14,}{pct(b, o):>11.1f}%")

    print(f"\n\033[1mToken reduction: {pct(baseline['total_tokens'], optimised['total_tokens'])}%   "
          f"Cost reduction: {pct(baseline['cost_usd'], optimised['cost_usd'])}%\033[0m")

    print("\n\033[1mABLATION\033[0m — one lever removed at a time, "
          "measured against the optimised run\n")
    print(f"{'lever removed':<40}{'tokens':>12}{'cost USD':>12}{'cost impact':>14}")
    print("-" * 78)
    ablations = {}
    for label, flag in LEVERS.items():
        set_flags(**{f: (f != flag) for f in ALL_FLAGS})
        r = run_workload(f"abl-{flag}")
        impact = round((r["cost_usd"] - optimised["cost_usd"]) / optimised["cost_usd"] * 100, 1)
        ablations[label] = r
        print(f"{label:<40}{r['total_tokens']:>12,}{r['cost_usd']:>12.4f}{impact:>13.1f}%")

    # The cache is a *second* line of defence: on this workload the
    # deterministic rules already absorb the repeats, so its marginal value only
    # shows once routing has to fall back to a model. Measure that explicitly
    # instead of quietly reporting 0%.
    set_flags(**{f: f not in ("use_router_cascade", "use_semantic_cache")
                 for f in ALL_FLAGS})
    both_off = run_workload("abl-router-and-cache")
    print(f"{'router cascade AND semantic cache':<40}{both_off['total_tokens']:>12,}"
          f"{both_off['cost_usd']:>12.4f}"
          f"{(both_off['cost_usd'] - optimised['cost_usd']) / optimised['cost_usd'] * 100:>13.1f}%")
    ablations["router cascade AND semantic cache"] = both_off

    set_flags(**{f: True for f in ALL_FLAGS})
    out = {"baseline": baseline, "optimised": optimised,
           "token_reduction_pct": pct(baseline["total_tokens"], optimised["total_tokens"]),
           "cost_reduction_pct": pct(baseline["cost_usd"], optimised["cost_usd"]),
           "ablations": ablations}
    Path(cfg.SETTINGS.paths["runs"] / "cost_benchmark.json").write_text(
        json.dumps(out, indent=2))
    print(f"\nwritten to {cfg.SETTINGS.paths['runs'] / 'cost_benchmark.json'}")


if __name__ == "__main__":
    main()
