# Vic3 Agent Harness

[English](README.md) | [中文](README.zh-CN.md)

> An offline-first, byte-reproducible benchmark and main-loop validation harness for an AI agent that plays Victoria 3.

Building an AI agent that plays a grand-strategy game like Victoria 3 means wiring together many moving parts — state reading, a knowledge base, temporal memory, goal decomposition, SLM/LLM routing, and legal action emission — and it is easy for that loop to be untestable, non-deterministic, and expensive to iterate on. Vic3-Agent-Bench solves this by proving the *entire agent loop* end-to-end against a **static, offline snapshot** of game state, with deterministic, byte-identical reproducibility and no game, GPU, network, or API keys required by default. It demonstrates that the loop can read a Vic3 state snapshot, query a GraphRAG knowledge base, query/write Graphiti temporal memory, decompose a goal into a Division-of-Thoughts (DoT) DAG, schedule SLM/LLM subtasks over that DAG, emit a legal action plan, save trace/score/summary artifacts, and compare routers on accuracy/cost/latency. Real game I/O is intentionally deferred to a future phase.

Stack: Python 3.11+, pydantic v2 (`extra="forbid"` schema-drift guard), networkx, asyncio.

```mermaid
flowchart LR
    S[State snapshot] --> H[Benchmark harness]
    H --> R[GraphRAG retrieval]
    H --> M[Graphiti temporal memory]
    H --> D[DoT DAG planner]
    D --> X[Validated executor]
    X --> O[SLM / LLM router]
    O --> V[Action validation]
    V --> T[Trace + score + report]
    T --> M
```

Related public components:

- [`vic3-graphrag`](https://github.com/realsxb/vic3-graphrag): auditable player-slang/official-mechanic retrieval.
- [`dot-qwen-router`](https://github.com/realsxb/dot-qwen-router): DoT-inspired adaptive SLM/LLM routing baseline.

## Offline-first benchmark design

- **Mock/fake defaults.** The default run path needs only `pydantic` + `networkx`. State comes from `MockVic3Adapter`; retrieval, memory, planning, and models default to `MockGraphRAGClient`, `MockGraphitiClient`, `StubPlanner` / `FakeModelClient` (`--model fake`), and a whitelist-only `FakeToolExecutor`. No game, GPU, network, MCP server, or API key is touched.
- **Deterministic, byte-identical reproducibility.** A `FixedClock` (start `2026-01-01T00:00:00Z`) and a `CounterIdFactory` make runs deterministic. `ReportWriter` serializes with sorted keys and 6-decimal rounding. `tests/test_acceptance.py` proves the default stub smoke produces byte-identical `cases.jsonl` + traces across `--deterministic` reruns; `tests/test_acceptance_dot.py` proves `--planner dot --model fake` is byte-identical too.
- **Ports & adapters.** Capabilities are defined as ports in `vic3_agent/ports/__init__.py`: `GameAdapter`, `GraphRAGClient`, `GraphitiClient`, `DotPlanner`, `ModelClient`, `Router`, `ToolExecutor`. Thin async tools wrap the semantic client ports and are registered in a `ToolRegistry`; every tool call is traced (a `ToolCall` with args / `result_summary` / `latency_ms`). Real backends swap in behind the **same ports** without touching the tools or the `BenchmarkHarness`.
- **Gated-real, fail-clear.** Real backends are opt-in via flags/env. When a required dependency, server, or key is missing they fail clearly with a message and a non-zero exit — never a silent fallback — and the corresponding tests SKIP rather than fail.

## Milestones (SP1–SP5)

The five sub-projects map 1:1 to milestones M1–M5 of the fixed development outline. All are DONE and green.

| Sub-project | Milestone | Description | Status |
| --- | --- | --- | --- |
| SP1 | M1 — Benchmark skeleton | pydantic contracts, `MockVic3Adapter`, `ToolRegistry`, `BenchmarkHarness`, case/result/`RunTrace` schemas, `StubPlanner`, deterministic `FixedClock`/`CounterIdFactory`. Fully offline. | DONE |
| SP2 | M2 — Static RAG | Real `MCPGraphRAGClient` over a dependency-free stdio JSON-RPC MCP client to the external `vic3-graphrag` MCP server; default `--graphrag mock`, gated `--graphrag real`. | DONE |
| SP3 | M3 — Temporal memory | Real `GraphitiMcpClient` over the generalized stdio MCP client, with drain-then-search for Graphiti's async ingestion queue; default `--graphiti mock`, gated `--graphiti real`. | DONE |
| SP4 | M4 — DoT DAG runtime | Real `DotPlanner` (7 stages: decompose → dependency-DAG → validate → route → execute → synthesize → repair/enforce) over a hardened pure `dag_runtime`; driven offline by `FakeModelClient` + `FakeToolExecutor`. Adds `--planner {stub,dot}` and the `smoke_dot` suite. Emitted plans never contain forbidden/unavailable actions. | DONE |
| SP5 | M5 — SLM/LLM routing | Real Qwen (local vLLM) + DeepSeek (SiliconFlow) `ModelClient`s, both gated, dispatched by `CompositeModelClient`; 4 routers (`AlwaysSLM`, `AlwaysLLM`, `HeuristicRouter`, `AdapterMLPRouter`); `--router` + `--model {fake,real}`; cross-router comparison report. Token usage aggregated into `RoutingStats`. | DONE |

> The `AdapterMLPRouter` is a **migrated general-reasoning baseline** reused from the sibling `adapterQWEN3` project (an already-trained `adapter_all.pt` checkpoint). It is **not** trained in this repo and is **not** claimed to be Vic3-optimal.

## Quickstart

Install (offline, default):

```bash
pip install -e .[dev]
```

Run the stub smoke suite (default planner):

```bash
python scripts/run_benchmark.py --suite smoke --router heuristic --deterministic
# 9 cases: pass=5 fail=4 error=0
# (the 4 fails are designed intentional-failure cases that exercise the scorer)
```

Run the DoT smoke suite (real DoT planner, fake model):

```bash
python scripts/run_benchmark.py --suite smoke_dot --planner dot --model fake --deterministic
# 3 cases: pass=3 fail=0 error=0
```

Compare routers offline:

```bash
python scripts/compare_routers.py --suite smoke_dot --planner dot \
  --routers always_slm,always_llm,heuristic,adapter --model fake --deterministic
# always_slm  3/0/0  slm_route_ratio 1.0
# always_llm  3/0/0  slm_route_ratio 0.0
# heuristic   3/0/0  slm_route_ratio 0.75   (retrieval -> LLM, else SLM)
# adapter     -> SKIP reason "torch_unavailable" (checkpoint exists; offline default has no torch)
# local/cloud_tokens 0 under fake; latency_ms_total 3.0 / mean 1.0 (FixedClock)
```

Run the full test suite:

```bash
python -m pytest -q
# 233 tests collected; 227 passed, 6 skipped offline
# (the 6 skips = 3 Graphiti gated-integration + 3 SP5 gated-real)
```

Commands work in PowerShell with `.venv\Scripts\python.exe` and in WSL with `.venv/bin/python` (examples assume an activated venv). Generated artifacts live under `results/<run-id>/`: `cases.jsonl`, `traces/<case>.json`, `summary.json` (plus `router_comparison.{json,md}` for `compare_routers`). Final closure artifacts are under `results/final/{smoke,smoke_dot,routers}/`.

## What is mocked vs gated-real

Default runs are fully offline. Real backends are opt-in, fail clearly when unavailable, and SKIP in tests when their dependencies are missing.

| Capability | Default offline (mock/fake) | Gated real (opt-in) |
| --- | --- | --- |
| Game state | `MockVic3Adapter` | (real game I/O deferred to a future phase) |
| GraphRAG | `MockGraphRAGClient` (`--graphrag mock`) | `--graphrag real` → `vic3-graphrag` MCP server (env `VIC3_GRAPHRAG_*`) |
| Temporal memory | `MockGraphitiClient` (`--graphiti mock`) | `--graphiti real` → Graphiti MCP + FalkorDB/Neo4j + an LLM key |
| Planner | `StubPlanner` (default) / `DotPlanner` (`--planner dot`) | same code path; no extra service required |
| Model | `FakeModelClient` (`--model fake`) | `--model real` → Qwen vLLM (`QWEN_OPENAI_BASE_URL`/`MODEL`/`API_KEY`) + DeepSeek (`SILICONFLOW_BASE_URL`/`DEEPSEEK_API_KEY`/`DEEPSEEK_MODEL`); needs `pip install -e .[real]` for `openai` |
| Router | `always_slm` / `always_llm` / `heuristic` | `--router adapter` → torch + `adapterQWEN3` path + `adapter_all.pt` + GPU |

`openai` is an optional extra (`pip install -e .[real]`); torch/CUDA must be provisioned manually and are never part of the default install.

## Repository layout

```
v3agent/
├── vic3_agent/
│   ├── ports/        # capability protocols (GameAdapter, GraphRAGClient, GraphitiClient,
│   │                 #   DotPlanner, ModelClient, Router, ToolExecutor)
│   ├── runtime/      # DotPlanner, dag_runtime, StubPlanner, router, tool_executor, trace, models
│   ├── clients/      # mock + gated-real clients (MCP GraphRAG, Graphiti MCP, Qwen, DeepSeek,
│   │                 #   composite/fake models, MCP stdio transport)
│   ├── tools/        # thin async tools: game_tools, rag_tools, memory_tools, dot_tools
│   ├── adapters/     # MockVic3Adapter
│   └── eval/         # BenchmarkHarness, scorers, metrics, report writer, router report
├── scripts/          # run_benchmark.py, compare_routers.py, export_schemas.py, smoke_* helpers
├── datasets/         # smoke/ and smoke_dot/ benchmark suites (+ fixtures, full)
├── docs/             # development outline, SP1–SP5 specs/plans, references
└── tests/            # 233 tests incl. acceptance (byte-identical) suites
```

## Further reading

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the ports-&-adapters design and [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) for the verified run results.
