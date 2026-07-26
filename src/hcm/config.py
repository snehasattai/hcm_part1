"""Central configuration.

Every tunable that affects cost, latency or answer quality lives here so that a
reviewer can find the knobs in one place instead of grepping the codebase.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RUNS = ROOT / ".runs"
RUNS.mkdir(exist_ok=True)

load_dotenv(ROOT / ".env")  # populate os.environ before Settings reads it below


@dataclass(frozen=True)
class ModelSpec:
    """A model plus its published price, in USD per 1M tokens."""

    name: str
    input_per_mtok: float
    output_per_mtok: float
    cached_input_per_mtok: float = 0.0


# --- Model tiers -----------------------------------------------------------
# The architecture is deliberately two-tier. Cheap deterministic-ish work
# (routing, slot extraction, query rewriting) goes to SMALL. Only grounded
# synthesis, where quality is user-visible, goes to LARGE.
#
# gemini-2.5-flash-lite was retired for new API users on 2026-07-22 (confirmed
# live: a real call now 404s) and gemini-2.5-flash is scheduled for shutdown
# 2026-10-16, so both tiers point at the current GA (not preview) Gemini 3.5
# generation instead. Pricing verified against ai.google.dev/gemini-api/docs
# /pricing on 2026-07-25. gemini-2.5-pro (premium) is still listed as
# available, unchanged. Preview models (e.g. gemini-3.1-flash-lite-preview)
# were deliberately not used here despite being cheaper — a preview SKU is
# exactly the kind of thing that disappears without notice, which is the
# failure mode this comment exists to explain.
MODEL_TIERS: dict[str, ModelSpec] = {
    "small": ModelSpec("gemini-3.5-flash-lite", 0.30, 2.50, 0.03),
    "large": ModelSpec("gemini-3.5-flash", 1.50, 9.00, 0.15),
    "premium": ModelSpec("gemini-2.5-pro", 1.25, 10.00, 0.3125),
}


@dataclass
class Settings:
    # --- provider ---------------------------------------------------------
    provider: str = os.getenv("HCM_PROVIDER", "offline")  # offline|gemini|openai|anthropic
    api_key: str | None = os.getenv("HCM_API_KEY")

    # --- retrieval --------------------------------------------------------
    chunk_target_tokens: int = 220
    chunk_overlap_tokens: int = 40
    retrieve_k: int = 12          # wide net from hybrid fusion
    rerank_k: int = 3             # what actually reaches the LLM prompt
    dense_weight: float = 0.6     # RRF weighting, dense vs lexical
    grounding_threshold: float = 0.28  # below this we abstain instead of guessing
    context_token_budget: int = 900

    # --- orchestration ----------------------------------------------------
    router_rule_confidence: float = 0.75   # accept deterministic route above this
    semantic_cache_threshold: float = 0.93
    history_turns_verbatim: int = 4        # older turns get summarised
    summary_trigger_turns: int = 6

    # --- tools ------------------------------------------------------------
    tool_max_retries: int = 3
    tool_backoff_base_s: float = 0.25
    tool_breaker_threshold: int = 4
    tool_breaker_cooldown_s: float = 20.0
    tool_fault_injection_rate: float = float(os.getenv("HCM_FAULT_RATE", "0.0"))

    # --- optimisation flags -----------------------------------------------
    # Each flag isolates one cost lever so ``benchmarks/cost_benchmark.py`` can
    # ablate it and attribute savings. All True = shipped configuration;
    # all False = the naive all-LLM baseline the brief asks us to beat.
    use_router_cascade: bool = True      # L0/L1 deterministic routing
    use_semantic_cache: bool = True      # L2 embedding cache (routing only)
    use_answer_cache: bool = True        # exact-match cache for grounded policy answers
    use_mmr_rerank: bool = True          # 3 diverse chunks instead of 8 raw
    use_template_rendering: bool = True  # render typed tool JSON without an LLM
    use_history_summary: bool = True     # rolling summary instead of full transcript
    use_model_tiering: bool = True       # cheap tier for routing/extraction
    use_prompt_cache: bool = True        # stable system prefix is cache-eligible

    # --- risk -------------------------------------------------------------
    confirm_required_actions: tuple[str, ...] = ("apply_leave",)

    paths: dict[str, Path] = field(
        default_factory=lambda: {
            "policies": DATA / "policies",
            "mock_db": DATA / "mock_db",
            "runs": RUNS,
            "cache": RUNS / "semantic_cache.json",
            "policy_answer_cache": RUNS / "policy_answer_cache.json",
            "checkpoints": RUNS / "sessions.sqlite",
        }
    )


SETTINGS = Settings()
