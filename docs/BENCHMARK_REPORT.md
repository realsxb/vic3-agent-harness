# Vic3-Agent-Bench — Benchmark Report

This report is generated from the verified, deterministic offline runs of the
Vic3-Agent-Bench / Vic3 Agent Runtime. The benchmark is an **offline,
reproducible** validation system for an AI agent that plays Victoria 3. The
first version does **not** control a real game — real game I/O is explicitly
deferred to a future phase. The runs below prove the agent loop can read a
static state snapshot, query a static GraphRAG knowledge base, query/write
Graphiti temporal memory, decompose a goal into a Division-of-Thoughts (DoT)
DAG, schedule SLM/LLM subtasks, emit a legal action plan, save trace/score/
summary artifacts, and compare routers on accuracy/cost/latency.

All artifacts referenced here live under `results/final/{smoke,smoke_dot,routers}/`.

## 1. Run configuration

All runs are **deterministic** and **offline**:

- Clock: `FixedClock` started at `2026-01-01T00:00:00Z`.
- IDs: `CounterIdFactory` (monotonic counter).
- No torch, no openai, no GPU, no MCP server, and no API key are required for
  the default (offline) runs.
- `ReportWriter` serializes JSON with sorted keys and 6-decimal rounding, which
  is what makes byte-identical reproducibility possible.

Exact commands used:

```bash
# Offline install
pip install -e .[dev]

# smoke suite (default: --planner stub)
python scripts/run_benchmark.py --suite smoke --router heuristic --deterministic

# smoke_dot suite (real DoT runtime, fake model)
python scripts/run_benchmark.py --suite smoke_dot --planner dot --model fake --deterministic

# Router comparison (offline)
python scripts/compare_routers.py --suite smoke_dot --planner dot \
  --routers always_slm,always_llm,heuristic,adapter --model fake --deterministic

# Full test suite
python -m pytest -q
```

## 2. smoke suite (default, `--planner stub`)

| metric      | value |
| ----------- | ----- |
| case_count  | 9     |
| pass        | 5     |
| fail        | 4     |
| error       | 0     |

Aggregate metrics:

| metric                       | value    |
| ---------------------------- | -------- |
| action_legality_rate         | 1.0      |
| coverage                     | 0.833333 |
| dag_validity                 | 1.0      |
| forbidden_action_violation   | 0.0      |
| mrr                          | 1.0      |
| recall_at_5                  | 0.875    |
| concept_hit_rate             | 0.875    |
| slang_top1_accuracy          | 0.5      |
| slang_top5_accuracy          | 0.5      |
| temporal_memory_hit_rate     | 1.0      |
| group_isolation_pass_rate    | 1.0      |
| episode_write_success_rate   | 1.0      |
| causal_chain_hit_rate        | 0.666667 |
| meaning_matched              | 1.0      |

**Note on the 4 failures.** The 4 fails are **designed, intentional-failure
cases** — not regressions. Each of the four case types (planning, retrieval,
slang_mapping, temporal_memory) includes at least one intentional-failure case
so that the scorer is exercised on the negative path as well as the positive
path. The failures are therefore expected and deterministic.

## 3. smoke_dot suite (`--planner dot --model fake`)

| metric      | value |
| ----------- | ----- |
| case_count  | 3     |
| pass        | 3     |
| fail        | 0     |
| error       | 0     |

Metrics:

| metric                      | value |
| --------------------------- | ----- |
| action_legality_rate        | 1.0   |
| coverage                    | 1.0   |
| dag_validity                | 1.0   |
| forbidden_action_violation  | 0.0   |

This suite drives the **real DoT runtime** (the 7-stage `DotPlanner` over the
hardened pure `dag_runtime`) offline, using a fixture-driven `FakeModelClient`
and a whitelist-only `FakeToolExecutor`. It reproduces the canonical outcomes
offline: all 3 cases pass with full coverage, full DAG validity, full action
legality, and zero forbidden-action violations.

## 4. Router comparison (`--model fake`)

| router     | pass | fail | error | slm_ratio | llm_ratio | tokens (local/cloud) | latency_ms (total/mean) |
| ---------- | ---- | ---- | ----- | --------- | --------- | -------------------- | ----------------------- |
| always_slm | 3    | 0    | 0     | 1.0       | 0.0       | 0 / 0                | 3.0 / 1.0               |
| always_llm | 3    | 0    | 0     | 0.0       | 1.0       | 0 / 0                | 3.0 / 1.0               |
| heuristic  | 3    | 0    | 0     | 0.75      | 0.25      | 0 / 0                | 3.0 / 1.0               |
| adapter    | —    | —    | —     | —         | —         | —                    | — (SKIP: torch_unavailable) |

Notes:

- The routing ratios **genuinely differ per router**, which is the point of the
  comparison. `always_slm` routes everything to the SLM (ratio 1.0);
  `always_llm` routes everything to the LLM (ratio 0.0 SLM); `heuristic` mixes
  by subtask type (retrieval subtasks go to the LLM, everything else to the
  SLM) for an SLM ratio of 0.75.
- Tokens are **0 under the fake model**. Real token usage and real latency
  require `--model real` (Qwen via vLLM + DeepSeek via SiliconFlow). Under the
  offline fake model there is no model I/O, and latency is the deterministic
  `FixedClock` value (3.0 ms total / 1.0 ms mean).
- The `adapter` router is a **truthful report-level SKIP** with reason
  `torch_unavailable`. The default offline environment has no torch, so the
  `AdapterMLPRouter` cannot run. The skip is honest: the AdapterMLP checkpoint
  (`models/adapter_all.pt`) itself **exists** — it is just not loadable without
  torch. The AdapterMLP is integrated as a **migrated general-reasoning
  baseline** router (reused from the sibling `adapterQWEN3` repo); it is not
  trained in v3agent and is not claimed to be Vic3-optimal.

## 5. Determinism guarantees

Reruns are **byte-identical**. The `ReportWriter` serializes JSON with sorted
keys and 6-decimal rounding, and the deterministic `FixedClock` /
`CounterIdFactory` remove all sources of run-to-run variance. This is proven by
acceptance tests:

- `tests/test_acceptance.py` — proves the default stub smoke run produces
  byte-identical `cases.jsonl` and traces across `--deterministic` reruns.
- `tests/test_acceptance_dot.py` — proves `--planner dot --model fake` is
  byte-identical across reruns too.

## 6. Test suite

- **233 tests collected.**
- **227 passed + 6 skipped** in the default offline run.
- No torch, openai, GPU, MCP server, or API key is needed for the default
  suite — it requires only `pydantic` and `networkx`.

The 6 skips are all **gated real-backend integration tests** that cannot run
offline:

- 3 Graphiti gated-integration tests (need a Graphiti MCP server plus
  FalkorDB/Neo4j and an LLM key).
- 3 SP5 gated-real tests (need the real Qwen / DeepSeek model clients, which
  require provisioned endpoints and keys).

## 7. Gated real backends (not exercised offline)

These paths are opt-in. They **fail clearly** (a clear message plus a non-zero
exit) when enabled without their prerequisites — there is never a silent
fallback — and they **skip** in the test suite when their dependencies are
unavailable.

- **`--graphrag real`** — real `MCPGraphRAGClient` over a stdio JSON-RPC MCP
  client to the external `vic3-graphrag` MCP server. Skips offline because the
  MCP server is not running. Enable by starting the server and setting the
  `VIC3_GRAPHRAG_*` environment variables. Default is `--graphrag mock`.
- **`--graphiti real`** — real `GraphitiMcpClient` over the generalized stdio
  MCP client (drain-then-search for Graphiti's async ingestion queue). Skips
  offline because it needs a Graphiti MCP server plus FalkorDB/Neo4j and an LLM
  key. Enable by provisioning those backends. Default is `--graphiti mock`.
- **`--model real`** — real Qwen `ModelClient` (local vLLM, OpenAI-compatible)
  plus DeepSeek `ModelClient` (SiliconFlow, OpenAI-compatible), dispatched by a
  `CompositeModelClient` (SLM → Qwen, LLM → DeepSeek). Skips offline because the
  endpoints and keys are absent. Enable by installing the optional extra
  (`pip install -e .[real]`) and setting `QWEN_OPENAI_BASE_URL` /
  `QWEN_OPENAI_MODEL` / `QWEN_OPENAI_API_KEY` and `SILICONFLOW_BASE_URL` /
  `DEEPSEEK_API_KEY` / `DEEPSEEK_MODEL`. Default is `--model fake`.
- **`--router adapter`** — the `AdapterMLPRouter`. Skips offline with reason
  `torch_unavailable` because the default environment has no torch. Enable by
  manually provisioning torch + CUDA/GPU and the `adapterQWEN3` path containing
  `adapter_all.pt`. (The checkpoint exists; only the torch runtime is missing
  offline.)
