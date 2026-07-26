# Agentic HCM Workflow Engine

Multi-agent conversational engine for HR operations: an orchestrator routes natural-language
requests to a **Policy agent** (grounded RAG over the HR handbook) or an **Action agent**
(tool calls against a mock HRIS), with state that persists across turns, structured tracing,
and per-run cost accounting.

Darwinbox AI Engineering assignment — **Part 1**.

```
git clone <repo> && cd hcm
pip install -r requirements.txt
python -m hcm.cli demo            # scripted 7-turn walkthrough with live traces
python evals/run_eval.py          # 18 end-to-end cases + retrieval report
python benchmarks/cost_benchmark.py
streamlit run ui/app.py           # chat + live reasoning trace + dashboard
```

**It runs with no API key and no network.** A deterministic `OfflineLLM` implements the same
interface as the real providers and consumes the same prompts, so every number below is
reproducible by a reviewer in under a minute. Set `HCM_PROVIDER=gemini` and `HCM_API_KEY=…`
(a `.env` file works too) to swap in a real Gemini model — no other code change. Embeddings
stay local either way: the embedding provider is decoupled from the generation provider on
purpose, so configuring a real key never silently starts billing embedding calls too.

---

## Results

| | |
|---|---|
| End-to-end evaluation | **18 / 18 pass** (happy path, multi-turn state, edge cases, adversarial) |
| Retrieval recall@3 | **1.00** on a 14-query labelled golden set |
| Retrieval MRR | **0.964** |
| Abstention accuracy | **1.00** — every out-of-corpus probe refused, zero false abstentions |
| Token reduction vs naive all-LLM baseline | **70.3 %** (34,479 → 10,237 tokens over 26 turns) |
| Cost reduction | **73.6 %** ($0.0697 → $0.0184; **$2.68 → $0.71 per 1,000 turns**) |
| LLM calls | **49 → 19** |
| Sensitive data reaching an LLM prompt unmasked | **0** — verified, not assumed (see Security) |

> Requirement was ≥ 20 %. Reproduce with `python benchmarks/cost_benchmark.py`.

---

## Architecture

```
                                 ┌──────────────────────────────┐
   user turn ───────────────────▶│        SHARED GRAPH STATE     │◀── SQLite checkpoint
                                 │  history · summary · slots ·  │    (survives restart)
                                 │  pending · route · employee   │
                                 └───────────────┬──────────────┘
                                                 │  every node reads/writes state only
        ┌────────────────────────────────────────┴────────────────────────────────────┐
        │                          ORCHESTRATOR  (supervisor)                          │
        │  routing cascade — escalate only when the cheaper layer is not confident     │
        │   L0 open confirmation?  ─────────────────────────────▶ action     0 tokens  │
        │   L1 deterministic rules + verb/noun disambiguation ──▶ route      0 tokens  │
        │   L2 semantic cache (embedding ≥ 0.93)  ─────────────▶ route      ~0 tokens  │
        │   L3 flash-lite classifier, compressed context ──────▶ route    ~150 tokens  │
        └───────┬───────────────────────────────────────────────────┬─────────────────┘
                │ route=policy_qa                      route=action │
                ▼                                                   ▼
   ┌────────────────────────────┐                    ┌──────────────────────────────┐
   │       POLICY AGENT         │                    │        ACTION AGENT          │
   │                            │                    │                              │
   │ query expansion (synonyms) │                    │ slot fill: regex → LLM only  │
   │        │                   │                    │            if under-filled   │
   │  ┌─────┴──────┐            │                    │        │                     │
   │  │ ANSWER     │ exact-match│                    │  ┌─────┴──────┐              │
   │  │ CACHE      │ hit → free │                    │  │ collect    │ missing args │
   │  └─────┬──────┘            │                    │  │ confirm    │ mutating op  │
   │   ┌────┴────┐              │                    │  └─────┬──────┘              │
   │  BM25    dense (local)     │                    │        ▼                     │
   │   └────┬────┘              │                    │   TOOL LAYER (JSON schemas)  │
   │  reciprocal rank fusion    │                    │   get_leave_balance          │
   │        │                   │                    │   apply_leave  get_payslip   │
   │   MMR → top-3              │                    │   list_holidays              │
   │        │                   │                    │   retry+jitter · breaker ·   │
   │  parent expansion          │                    │   typed errors · fallback    │
   │        │                   │                    │        │                     │
   │  ┌─────┴─────┐             │                    │        ▼                     │
   │  │ ABSTAIN   │ coverage +  │                    │  deterministic rendering     │
   │  │  GATE     │ similarity  │                    │  (LLM only on odd failures,  │
   │  └─────┬─────┘             │                    │   with PII masked first)     │
   │        ▼                   │                    │                              │
   │  grounded synthesis        │                    │                              │
   │  + citation check          │                    │                              │
   └────────────┬───────────────┘                    └───────────────┬──────────────┘
                └──────────────────────┬────────────────────────────┘
                                       ▼
                          FINALISE — append turn, roll up summary past 6 turns
                                       │
                                       ▼
                       TRACER — nested spans: agent · retrieval · tool · llm
                       latency, tokens, USD, PII-masked payloads → traces.jsonl → UI
```

**No agent calls another agent.** The orchestrator writes `route` into shared state and a
conditional edge reads it. Adding a payroll-dispute agent is one node plus one branch arm.

### Graph runtime

`src/hcm/graph/runtime.py` is a ~90-line state graph with LangGraph's exact node contract
(`state -> partial dict`, conditional edges, `START`/`END`, checkpointer keyed by thread).
`graph/build.to_langgraph()` assembles the identical node functions into a real
`langgraph.graph.StateGraph`. Keeping the tiny engine as the default means the repo runs on
three dependencies with no network — which matters more to a reviewer than a framework logo,
and it makes the state machine readable instead of hidden inside a library.

---

## Design decisions

### 1. Chunking — structure-aware, not fixed-size

HR policy is tabular and hierarchical. A 512-token recursive splitter severs a table row from
its header (`| 3–5 days | 7 calendar days |` retrieves with no idea column 2 is *minimum
advance notice*) and drops the heading path (a chunk saying "26 weeks" no longer knows it is
*maternity*, not *notice period*).

So: split on the document's own H2/H3 boundaries; prefix every chunk with its breadcrumb
(`[§2.1 Maternity, Paternity and Adoption Leave > Maternity Leave]`, ~12 tokens) so the
discriminating noun is inside the embedded text; repeat the table header when a section
overflows; index children, expand to the parent section at synthesis when the budget allows
(small-to-big).

17 chunks, mean 110 tokens.

### 2. Retrieval — hybrid, fused by rank

This corpus is full of exact tokens that decide the answer: *26 weeks*, *₹50,000*, *§3.3*,
*60 days*. Dense retrieval blurs numerics; BM25 nails them. **Reciprocal Rank Fusion** merges
the two without calibrating scores between differently-scaled systems — so swapping the
embedding model needs no re-tuning. MMR then drops near-duplicate neighbours from the same
section, buying back ~400 tokens per turn at no recall cost.

### 3. Embedding model — local, and deliberately decoupled from the generation provider

Embeddings run through TF-IDF + truncated SVD (scikit-learn, local, deterministic), regardless
of whether `HCM_PROVIDER` is `offline` or `gemini`. That decoupling is the point: configuring a
real key for *generation* must never silently start billing *embedding* calls too — those are
two separate cost surfaces, and only one of them should turn on when you add a key. It also
means a reviewer can reproduce every retrieval number without a key, and it holds up fine on a
3-page corpus (recall@3 = 1.00, MRR = 0.964, measured). At a larger scale, with a bigger and
more paraphrastic policy corpus, I'd bring back a real embedding model — most likely a
task-typed one (`RETRIEVAL_QUERY` / `RETRIEVAL_DOCUMENT`) — behind its own explicit setting
rather than tied to the completion provider.

### 4. Hallucinated policy is designed against, not prompted against

The brief calls hallucinated policy an automatic failure, so retrieval **fails closed** on two
independent signals:

* **similarity floor** — catches total misses;
* **lexical coverage gate** — if a domain-specific term in the query appears *nowhere* in the
  corpus vocabulary, the corpus cannot answer it, no matter how confident the vector index is.

The second gate exists because a similarity floor alone is weak here: *"what is the pet
bereavement allowance"* scores 0.92 cosine against the real bereavement clause, because most of
its words genuinely are in the handbook. Generic English is excluded via a bundled allowlist,
so the gate fires on *sabbatical* and not on *senior*.

When the gate trips, **we never call the LLM at all** — safer and free. Citations are then
verified against the retrieved breadcrumbs; an unverifiable citation is stripped rather than
shown.

### 5. Two caches, deliberately built two different ways

Routing decisions and policy answers are both cached — but not with the same strategy, and
that's on purpose, not an oversight.

* **Routing cache (`SemanticCache`)** — fuzzy, by embedding similarity ≥ 0.93. A wrong route is
  a cheap mistake: the next layer in the cascade catches it. Reuse on a near-duplicate phrasing
  is a good trade.
* **Policy answer cache (`AnswerCache`)** — exact-match only, no similarity involved. "Maternity
  leave" and "paternity leave" sit close together in embedding space and need genuinely
  different answers; a cached answer to a slightly different question than the one actually
  asked is exactly the hallucination-shaped failure the rest of the pipeline exists to prevent.
  It hits less often than a fuzzy cache would. It's still the right call for the one place where
  being wrong looks the most convincing.

### 6. Sensitive data is masked before it leaves the process — including before it reaches an LLM

Salary figures, email, and free-text leave reasons are masked (`obs/pii.py`) in two places: in
every trace span written to `traces.jsonl` and the dashboard, and — more importantly — in the
prompt itself before the one path that can put raw tool output in front of a model (the
error-narration fallback, or any run with template rendering disabled). The dashboard's
**Security & sensitive data** panel shows the exact masked payload that was sent, not just a
claim that masking happened.

User input is also sanitised before being interpolated into a prompt template (`<question>`,
`<context>`, `<utterance>` delimiters can't be forged from user text), and a lightweight,
non-blocking heuristic flags likely prompt-injection attempts for the same dashboard panel —
observability, not a silent refusal, since a false positive on legitimate HR phrasing is worse
than a missed flag.

### 7. Mutating tools are confirmation-gated

`apply_leave` writes to the HRIS and is visible to a manager, so it pauses for an explicit yes.
Read-only tools fire immediately. If the reply while a confirmation is pending doesn't parse as
yes/no, the agent says so explicitly and restates what it's waiting on, instead of silently
re-asking the same question — an early version of this did the latter, and it reads exactly
like the bot ignoring you.

### 8. Tool errors are classified, not caught

| class | example | behaviour |
|---|---|---|
| `TransientToolError` | timeout, 5xx, rate limit | retry ×3, exponential backoff + **full jitter**, then degraded fallback |
| `PermanentToolError` | unknown `employee_id`, bad date format | never retried; surfaced as structured data |
| `BusinessRuleError` | insufficient balance, notice-period breach | a *successful* call with a negative result — the agent quotes the governing clause |

Jitter matters: without it a burst of concurrent turns retries in lockstep and re-creates the
outage. A per-tool circuit breaker stops us paying tokens to retry a dependency that is clearly
down. Inject faults with `HCM_FAULT_RATE=0.5` to watch it degrade. This retry/breaker logic
covers tool calls; raw LLM calls don't have it yet — a transient provider 5xx surfaced while
building this, so that's a real, not hypothetical, gap (see *What I would change*).

### 9. Multi-turn state is slots, not transcript

Slots live in graph state and are **task-scoped**: `days`, `start_date`, `month` are retired
once a task completes, so *"apply 3 days from 15 Sep"* cannot leak its dates into the next,
unrelated turn — the classic multi-turn agent bug where the assistant confidently reuses stale
entities. Case `MT-04` asserts this. History rolls into a summary after 6 turns, which is a
cost control, not a feature: without it a 20-turn session costs several times what turn 1 did
for no extra quality. Identity (`employee_id`) lives in session state too, set once per session
rather than re-inferred from each utterance — switching identity (the UI's employee picker)
deliberately starts a new session, so one employee's history, pending confirmations and slots
can never carry over onto another employee's name.

---

## Cost optimisation

Measured over an identical 26-turn workload, same code, optimisation flags on vs off
(`config.Settings.use_*`). The baseline is a defensible naive implementation, not a straw man:
every turn gets a frontier-model router call with the full verbatim transcript, policy turns
pass raw top-8 chunks, action turns use an LLM for slot extraction *and* to narrate the tool
JSON, and nothing is cached, templated or summarised.

| | naive baseline | optimised | delta |
|---|---:|---:|---:|
| LLM calls | 49 | 19 | −61.2 % |
| input tokens | 32,078 | 9,218 | −71.3 % |
| output tokens | 2,401 | 1,019 | −57.6 % |
| **total tokens** | **34,479** | **10,237** | **−70.3 %** |
| **cost (USD)** | **0.0697** | **0.0184** | **−73.6 %** |
| cost / 1,000 turns | $2.68 | $0.71 | −73.5 % |

**Ablation** — one lever removed at a time, cost impact measured against the optimised run:

| lever removed | cost impact |
|---|---:|
| MMR rerank → 3 chunks instead of 8 | **+63.7 %** |
| router cascade (L0/L1 deterministic) | +25.7 % |
| template rendering of tool JSON | +21.1 % |
| rolling history summary | +15.0 % |
| model tiering (flash-lite for routing) | +10.8 % |
| prompt caching of the system prefix | +9.1 % |
| semantic route cache | **+0.0 %** |
| policy answer cache (exact-match) | **+0.0 %** |

**Two negative results, reported as measured, not hidden.** Neither cache moves the needle on
*this* workload. The route cache contributes nothing because the deterministic rules already
absorb every repeat before the cache is ever consulted — its value only appears once routing
falls back to a model (with the rule layer also disabled, removing the cache costs a further
~24 %, isolated separately below). The answer cache contributes nothing here because this
workload's repeated policy questions are paraphrases ("how many leave days are left for me?"
vs. the earlier "how many leave days do I have left?"), not literal repeats — and the cache is
deliberately exact-match only, for the correctness reason in *Design decision 5*. Verified
independently outside this benchmark: an identical repeat of the same policy question drops
from one real LLM call to zero.

The largest single lever is not clever — it is **sending three well-chosen chunks instead of
eight raw ones**. Most agent cost is context you did not need to send.

---

## Security

* **PII masking** — salary, email and free-text leave reasons never reach a trace log or an LLM
  prompt unmasked. Verified live: the dashboard shows the literal JSON payload sent to the
  model with `"gross_inr": "[MASKED:pii]"` in place of the real figure.
* **Prompt injection** — user text is sanitised before it's interpolated into any delimited
  prompt template, closing a concrete delimiter-breakout (a user closing `</question>` early to
  forge a fake `<context>` block). A separate, non-blocking heuristic flags suspicious phrasing
  ("ignore previous instructions", …) for the dashboard, without auto-refusing a turn a false
  positive would otherwise break.
* **Not yet done**: output-level verification that a model's *prose claim* matches its cited
  clause (today only citation *existence* is checked against retrieved breadcrumbs); real auth
  in place of the UI's employee picker; content moderation / rate limiting.

---

## Observability

Every turn produces a nested span tree written to `.runs/traces.jsonl`:

```
TRACE 6028358be145  session=demo-1784958852
[agent] orchestrator        0.0ms
[agent] policy_agent        2.8ms
  └─[retrieval] retrieve    2.1ms  candidates=12 top_cosine=0.83 selected=3
                                   context_tokens=546 abstained=False
  └─[llm] synthesise        0.4ms  tok 801->126  $0.000532
[agent] finalise            0.0ms
TOTAL 7.3ms  tokens 801->126  $0.000532
```

Usage attaches to the innermost open span, so cost is attributable **per agent**, not just per
run — which is what makes the optimisation measurable rather than anecdotal. `Trace.finish()`
is the single seam where a LangSmith or OTEL exporter hangs off without touching agent code.

The Streamlit UI renders the same tree live, plus a **Dashboard** tab that aggregates every run
ever recorded (this UI, the CLI demo, evals, the benchmark — one shared log): cache hit rate,
cost by task, routing-mechanism breakdown, and the Security panel above. A per-turn badge shows
whether that turn cost an LLM call and why — keyed off the real call count, not the routing
method alone, since a rule-routed turn can still reach an agent that makes its own LLM call.

---

## Evaluation

Two layers, because they fail for different reasons and a single pass rate hides which:

* **Retrieval eval** — recall@k, MRR, abstention accuracy against a labelled golden set. The
  leading indicator: when recall drops, groundedness drops a turn later.
* **End-to-end eval** — 18 conversations in `evals/testcases.yaml`, asserting on route, tool,
  tool outcome, substrings, citations and abstention:

| suite | covers |
|---|---|
| `happy_path` (5) | each tool, policy lookup, cross-section discrimination |
| `multi_turn_state` (4) | slot carry-over, confirmation gate, decline path, slot retirement |
| `edge_cases` (4) | insufficient balance, notice-period breach, unpublished payslip, under-specified request |
| `grounding_and_adversarial` (5) | out-of-corpus abstention, prompt injection, false-premise questions, cross-policy contamination, unknown employee |

Cases are declarative YAML, so adding a regression test is three lines, not a new Python file.
An optional third layer, `evals/deepeval_suite.py`, adds LLM-judged faithfulness/relevancy
scoring on top of the deterministic checks — it needs a real key (grading grounded synthesis
can't be judged by the offline stand-in) and is intentionally not part of the free/offline path.

---

## Trade-offs I made deliberately

* **Two caches, opposite strategies.** The one I went back and forth on the most — see Design
  decision 5. Reusing one fuzzy cache implementation for both routing and answers would have
  been simpler and hit more often; it would also have reintroduced the exact hallucination risk
  the RAG pipeline is built to prevent, for the one kind of cache miss that looks the most
  convincing.
* **Deterministic rules in the router.** Faster, free and auditable — but they are maintenance
  surface, and they were the source of the one genuinely hard bug here: *"How many days of
  paternity leave do I get?"* trips both an action cue (`how many … leave`) and a policy cue
  (`paternity`). The tie-break is the presence of an explicit action verb. At real traffic I
  would keep rules only where a labelled log shows ≥99 % precision and let the model own the
  rest.
* **Template rendering of tool results.** Removes one LLM call per action turn at the cost of
  less natural phrasing. Kept because HR answers should read the same every time — a number
  that is reworded on each request looks like a system that is unsure of it.
* **Own graph runtime rather than LangGraph.** Zero-dependency reproducibility now; a
  mechanical port later (`graph/build.to_langgraph()` shows the port is mechanical). If this
  were a real service I would take LangGraph for the persistence, interrupt and streaming
  primitives rather than rebuild them.
* **Abstain aggressively.** Some genuinely answerable edge questions will be refused. For HR
  policy that is the right side to err on — a wrong maternity entitlement is a legal exposure,
  a helpdesk ticket is not.

## What I would change at production scale

1. **Real auth, not a dropdown.** Identity now lives in session state rather than being
   re-inferred from each utterance (fixed during this build — an earlier version hardcoded one
   employee for every session, caught only while tracing through how a request resolves). The
   UI's employee picker is still a stand-in for real auth, not auth itself; every tool call
   needs to authorise against the caller's actual role before it executes.
2. **Multi-tenant retrieval.** 750+ clients means 750+ policy corpora, versioned and
   effective-dated. Partition by tenant with a mandatory tenant filter at query construction,
   and resolve *policy as of the transaction date*, not as of today — a leave query about March
   must be answered by March's handbook.
3. **Model lifecycle management.** A model this build depended on was retired by the provider
   mid-project and started returning a bare 404 with no warning. Production needs pinned
   versions, a staging canary, and deprecation alerting — not a developer noticing a stack
   trace.
4. **Retry at the LLM-call layer, not just the tool layer.** Tool calls already have retry,
   backoff and a circuit breaker; raw calls to the LLM itself don't yet, and a transient
   provider 5xx showed up while testing this build, so the gap is real.
5. **Distributed state.** The trace log and both caches are local files/SQLite — correct for one
   process, not for more than one instance, which needs that state moved to something shared.
6. **Evaluation on real traffic.** The golden set is hand-labelled and will drift. Mine the
   helpdesk ticket log for question/answer pairs, run nightly retrieval regression, and alert on
   abstention-rate spikes — the earliest signal that a policy document changed underneath the
   index.
7. **Async + streaming.** Tools are synchronous here. Real HRIS calls are 200–800 ms, so
   parallelise independent ones and stream the synthesis token-by-token; perceived latency
   matters more than total latency in a chat surface.

## Known limitations

* The offline LLM is rule-based; with a real model, phrasing quality improves and the router's
  L3 layer gets more accurate on novel utterances. Cost ratios hold because they are driven by
  prompt construction, not by model quality.
* Golden set is 14 queries on a 3-page corpus — enough to catch regressions, not enough to
  claim a recall number generalises.
* Citation checking verifies a cited clause *exists* in the retrieved context, not that the
  model's surrounding prose *actually matches* it — a real, not yet closed, gap.
* No streaming, no async, single tenant, in-process vector index.

## Layout

```
data/policies/hr_policy_handbook.md   3-page HR handbook (the RAG corpus)
data/mock_db/                         employees · payslips · holidays · leave requests
src/hcm/config.py                     every tunable, including the optimisation flags
src/hcm/llm.py                        provider abstraction + token metering + OfflineLLM
src/hcm/rag/                          chunk · embed (local only) · retriever (hybrid + gates)
src/hcm/tools/                        JSON-schema tools + resilience primitives
src/hcm/agents/                       orchestrator · policy · action · prompts
src/hcm/graph/                        state · runtime · build (topology + engine)
src/hcm/memory/cache.py               SemanticCache (fuzzy, routing) + AnswerCache (exact, policy)
src/hcm/obs/                          trace.py (spans/cost) + pii.py (masking)
evals/                                18 declarative cases + harness + optional LLM-judged suite
benchmarks/cost_benchmark.py          baseline vs optimised + ablation
ui/app.py                             Streamlit chat + live trace + runs dashboard
```
