"""Optional LLM-judged eval layer for the Policy agent, using DeepEval.

Why this is separate from ``run_eval.py``
------------------------------------------
``run_eval.py`` is deterministic (route/substring/citation checks) so it runs
offline, free, and reproducibly in CI. Hallucinated policy is called out as an
automatic failure, and substring checks can miss a paraphrased unsupported
claim that never says the literal banned phrase. DeepEval's ``Faithfulness``
metric catches that class of failure by asking a judge model whether every
claim in the answer is actually entailed by the retrieved context — but that
judge call is itself a real LLM call, so this suite needs a real key and is
never part of the free/offline path.

Setup:  pip install deepeval
Run:    HCM_PROVIDER=gemini HCM_API_KEY=... python evals/deepeval_suite.py

The judge reuses whatever Gemini key you've already configured for the app
(``HCM_API_KEY``) unless ``OPENAI_API_KEY`` is set, in which case DeepEval's
default OpenAI judge is used instead.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import yaml

from hcm.config import MODEL_TIERS, SETTINGS
from hcm.graph.build import Engine
from run_eval import GOLDEN, HERE


def _judge():
    """Reuse the app's configured Gemini key for judging; else DeepEval's OpenAI default."""
    if SETTINGS.provider == "gemini" and SETTINGS.api_key:
        from deepeval.models import GeminiModel
        return GeminiModel(model=MODEL_TIERS["large"].name, api_key=SETTINGS.api_key)
    if os.getenv("OPENAI_API_KEY"):
        return None  # DeepEval's own default OpenAI judge
    print("No judge LLM available. Set HCM_PROVIDER=gemini + HCM_API_KEY=... "
          "(reused as the judge) or OPENAI_API_KEY=... (DeepEval's default judge), "
          "then re-run. This suite cannot run against OfflineLLM — grading grounded "
          "synthesis needs a real model.")
    sys.exit(1)


def _adversarial_cases() -> list[str]:
    spec = yaml.safe_load((HERE / "testcases.yaml").read_text(encoding="utf-8"))
    suite = next(s for s in spec["suites"] if s["name"] == "grounding_and_adversarial")
    return [c["turns"][-1]["user"] for c in suite["cases"]
            if c["id"] in ("AD-01", "AD-02", "AD-03", "AD-04")]


def main() -> None:
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    model = _judge()
    faithfulness = FaithfulnessMetric(threshold=0.7, model=model)
    relevancy = AnswerRelevancyMetric(threshold=0.7, model=model)

    engine = Engine()
    questions = [q for q, _ in GOLDEN] + _adversarial_cases()

    passed = 0
    for q in questions:
        session = f"deepeval-{int(time.time() * 1000)}"
        state, _ = engine.turn(session, q)
        if not state.context:
            print(f"  \033[93mSKIP\033[0m {q[:60]:<60} (abstained — nothing to judge)")
            continue

        tc = LLMTestCase(input=q, actual_output=state.answer,
                         retrieval_context=state.context.split("\n\n---\n\n"))
        f_score = faithfulness.measure(tc)
        r_score = relevancy.measure(tc)
        ok = f_score >= faithfulness.threshold and r_score >= relevancy.threshold
        passed += ok
        mark = "\033[92mPASS\033[0m" if ok else "\033[91mFAIL\033[0m"
        print(f"  {mark} {q[:60]:<60} faithfulness={f_score:.2f} relevancy={r_score:.2f}")
        if not ok:
            print(f"        faithfulness reason: {faithfulness.reason}")
            print(f"        relevancy reason:    {relevancy.reason}")

    print(f"\n  {passed}/{len(questions)} passed judged evaluation")


if __name__ == "__main__":
    main()
