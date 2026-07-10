# Vic3-Agent-Bench / Vic3 Agent Runtime — Architecture

## 1. Overview

Vic3-Agent-Bench is an **offline, reproducible benchmark + main-loop validation
system** for an AI agent that plays Victoria 3 (a grand-strategy game). The first
version does **not** control a real game — real game I/O is explicitly deferred to a
future phase. What it does prove, end to end and deterministically, is that the agent
loop can:

- read a static Vic3 state snapshot,
- query a static GraphRAG knowledge base,
- query/write Graphiti temporal memory,
- decompose a goal into a Division-of-Thoughts (DoT) DAG,
- schedule SLM/LLM subtasks over that DAG,
- emit a legal action plan,
- save trace/score/summary, and
- compare routers on accuracy / cost / latency.

Three design principles run through the codebase:

- **Ports & adapters (hexagonal).** Every external capability is a `Protocol` port in
  `vic3_agent/ports/__init__.py` (`GameAdapter`, `GraphRAGClient`, `GraphitiClient`,
  `DotPlanner`, `ModelClient`, `Router`, `ToolExecutor`). Default implementations are
  mocks/fakes; gated-real clients are swapped in behind the **same** ports without
  touching the tools or the harness.
- **Contract-first.** All payloads are pydantic v2 models defined with
  `extra="forbid"`, so any schema drift fails loudly instead of silently passing
  unexpected fields. Tools and the harness only ever exchange these typed contracts.
- **Offline-first.** The default suite needs only `pydantic` + `networkx`. No
  torch / openai / GPU / MCP server / API key is required. Anything that needs those is
  **gated** behind an explicit opt-in flag and **fails clear** (clear message + non-zero
  exit) rather than silently falling back; in the test suite it **skips** with a truthful
  reason when unavailable.

The implementation spans 46 Python modules across `ports / runtime / clients / tools /
adapters / eval`. Python 3.11+, pydantic v2, networkx, asyncio. There is intentionally
**no git** in this repo.

## 2. Architecture diagram

```mermaid
flowchart TB
  subgraph CLI["CLI entrypoints (scripts/)"]
    RB["run_benchmark.py"]
    CR["compare_routers.py"]
  end

  RB --> HARNESS
  CR --> HARNESS

  subgraph CORE["Core loop"]
    HARNESS["BenchmarkHarness (eval/harness.py)"]
    PHASES["Per-case phases<br/>planning | retrieval | slang_mapping | temporal_memory"]
    REG["ToolRegistry (tools/registry.py)<br/>every call traced as ToolCall"]
    HARNESS --> PHASES --> REG
  end

  subgraph TOOLS["Thin async tools (tools/)"]
    GT["game_tools"]
    RT["rag_tools"]
    MT["memory_tools"]
    DT["dot_tools"]
  end
  REG --> GT
  REG --> RT
  REG --> MT
  REG --> DT

  subgraph PORTS["Ports (ports/__init__.py)"]
    P_GAME["GameAdapter"]
    P_RAG["GraphRAGClient"]
    P_MEM["GraphitiClient"]
    P_PLAN["DotPlanner"]
    P_MODEL["ModelClient"]
    P_ROUTE["Router"]
    P_EXEC["ToolExecutor"]
  end
  GT --> P_GAME
  RT --> P_RAG
  MT --> P_MEM
  DT --> P_PLAN

  subgraph DOT["DotPlanner — 7 stages (runtime/dot_planner.py + dag_runtime.py)"]
    S["decompose -> dependency-DAG -> validate -> route -> execute -> synthesize -> repair/enforce"]
  end
  P_PLAN --> DOT
  DOT -->|stage: route| P_ROUTE
  DOT -->|stage: execute| P_MODEL
  DOT -->|stage: execute| P_EXEC

  subgraph ROUTERS["Routers (runtime/router.py)"]
    R1["AlwaysSLM"]
    R2["AlwaysLLM"]
    R3["HeuristicRouter"]
    R4["AdapterMLPRouter (gated)"]
  end
  P_ROUTE --> R1
  P_ROUTE --> R2
  P_ROUTE --> R3
  P_ROUTE --> R4

  subgraph IMPL["Default impl (mock/fake)  |  Gated-real impl"]
    I_GAME["MockVic3Adapter"]
    I_RAG["MockGraphRAGClient | MCPGraphRAGClient"]
    I_MEM["MockGraphitiClient | GraphitiMcpClient"]
    I_MODEL["FakeModelClient | CompositeModelClient"]
    I_EXEC["FakeToolExecutor | RegistryToolExecutor"]
  end
  P_GAME --> I_GAME
  P_RAG --> I_RAG
  P_MEM --> I_MEM
  P_MODEL --> I_MODEL
  P_EXEC --> I_EXEC

  subgraph COMPOSITE["CompositeModelClient dispatch (by messages[0].meta.route)"]
    QWEN["Qwen ModelClient<br/>local vLLM, OpenAI-compatible (SLM)"]
    DS["DeepSeek ModelClient<br/>SiliconFlow, OpenAI-compatible (LLM)"]
  end
  I_MODEL -->|route=SLM| QWEN
  I_MODEL -->|route=LLM| DS

  subgraph OUT["Reporting"]
    RW["ReportWriter (eval/report.py)"]
    ART["results/<run-id>/<br/>cases.jsonl, traces/<case>.json, summary.json<br/>(+ router_comparison.{json,md} for compare_routers)"]
  end
  HARNESS --> RW --> ART
```

### ASCII fallback

```
CLI: run_benchmark.py / compare_routers.py
      |
      v
BenchmarkHarness (eval/harness.py)
      |  per-case phase: planning | retrieval | slang_mapping | temporal_memory
      v
ToolRegistry (every call traced)  -->  tools: game / rag / memory / dot
      |
      v
PORTS (Protocols):
  GameAdapter      -> MockVic3Adapter
  GraphRAGClient   -> MockGraphRAGClient   | MCPGraphRAGClient   (gated --graphrag real)
  GraphitiClient   -> MockGraphitiClient   | GraphitiMcpClient   (gated --graphiti real)
  DotPlanner       -> StubPlanner (default) | DotPlanner          (--planner dot)
  ModelClient      -> FakeModelClient      | CompositeModelClient (--model real)
                                              |--route=SLM--> Qwen (vLLM)
                                              `--route=LLM--> DeepSeek (SiliconFlow)
  Router           -> AlwaysSLM | AlwaysLLM | HeuristicRouter | AdapterMLPRouter (gated)
  ToolExecutor     -> FakeToolExecutor     | RegistryToolExecutor

DotPlanner 7 stages:
  decompose -> dependency-DAG -> validate -> route -> execute -> synthesize -> repair/enforce
    (route   uses Router; execute uses ModelClient + ToolExecutor; repair/enforce
     guarantees emitted plans never contain forbidden/unavailable actions)
      |
      v
ReportWriter -> results/<run-id>/{cases.jsonl, traces/<case>.json, summary.json}
                (+ router_comparison.{json,md} for compare_routers)
```

## 3. Component responsibilities

| Module | Responsibility |
| --- | --- |
| `ports/__init__.py` | The 7 `Protocol` ports — `GameAdapter`, `GraphRAGClient`, `GraphitiClient`, `DotPlanner`, `ModelClient`, `Router`, `ToolExecutor`. The only contracts tools/harness depend on. |
| `runtime/models.py` | All pydantic v2 contracts (`extra="forbid"`): state snapshots, action specs/plans, RAG/concept results, episodes, plan requests/results, traces, etc. |
| `runtime/dot_planner.py` | Real `DotPlanner` driving the 7 stages: decompose -> dependency-DAG -> validate -> route -> execute -> synthesize -> repair/enforce. Enforces that emitted plans contain no forbidden/unavailable actions. |
| `runtime/dag_runtime.py` | Hardened pure DAG executor: single local SLM worker serialized + concurrent LLM asyncio tasks; deadlock-hardened; deterministic sorted aggregation. |
| `runtime/router.py` | The 4 routers — `AlwaysSLM`, `AlwaysLLM`, `HeuristicRouter` (retrieval->LLM else SLM), `AdapterMLPRouter` (gated). Returns `"SLM"` / `"LLM"` per subtask. |
| `runtime/stub_planner.py` | Default `StubPlanner`: deterministic, fixture-free planner used by the `smoke` suite (no model needed). |
| `runtime/run_context.py` | Per-case run context binding clock/id factory and tracing; injected into tools and executors. |
| `runtime/trace.py`, `builders.py`, `errors.py`, `prompts.py`, `text.py`, `tool_executor.py` | Tracing types (`ToolCall`), object builders, typed errors, prompt assembly, text helpers, and the concrete `ToolExecutor` seam. |
| `clients/mock_graphrag.py` / `mcp_graphrag.py` | `MockGraphRAGClient` (offline default) / real `MCPGraphRAGClient` over a stdio JSON-RPC MCP client to the external vic3-graphrag server. |
| `clients/mock_graphiti.py` / `graphiti_mcp.py` | `MockGraphitiClient` (offline default) / real `GraphitiMcpClient` (drain-then-search for Graphiti's async ingestion queue). |
| `clients/fake_model.py` / `composite_model.py` | `FakeModelClient` (fixture-driven offline) / `CompositeModelClient` dispatching by `messages[0]["meta"]["route"]` (SLM->Qwen, LLM->DeepSeek). |
| `clients/qwen_client.py` / `deepseek_client.py` | Real `ModelClient`s: Qwen (local vLLM, OpenAI-compatible, SLM) and DeepSeek (SiliconFlow, OpenAI-compatible, LLM). |
| `clients/mcp_stdio.py` | Generalized dependency-free stdio JSON-RPC MCP client shared by the GraphRAG and Graphiti real clients. |
| `clients/openai_compat.py` | Shared OpenAI-compatible HTTP plumbing for Qwen/DeepSeek. |
| `clients/fixtures.py`, `graphrag_config.py`, `graphiti_config.py`, `sp5_config.py` | Offline fixtures and env-driven config for the gated-real clients. |
| `tools/game_tools.py` | Async tools wrapping `GameAdapter` (read state, list/apply actions, verify plan). |
| `tools/rag_tools.py` | Async tools wrapping `GraphRAGClient` (explain / retrieve / lookup). |
| `tools/memory_tools.py` | Async tools wrapping `GraphitiClient` (write episode / search memory / recent episodes). |
| `tools/dot_tools.py` | Async tool wrapping `DotPlanner.plan_and_execute`. |
| `tools/registry.py`, `base.py`, `schema_export.py` | `ToolRegistry`, tool base class, and JSON-schema export; every call is traced as a `ToolCall` (args / result_summary / latency_ms). |
| `adapters/mock_vic3.py` | `MockVic3Adapter`: reads the static Vic3 state snapshot and serves the offline action catalogue. |
| `eval/harness.py` | `BenchmarkHarness`: runs phase logic per case type (planning / retrieval / slang_mapping / temporal_memory), scores, and drives the `ReportWriter`. |
| `eval/scorers.py` | Per-case-type scorers producing the metric values. |
| `eval/metrics.py` | Metric definitions / aggregation across cases. |
| `eval/report.py` | `ReportWriter`: serializes `cases.jsonl` + `traces/<case>.json` + `summary.json` with sorted keys and 6-decimal rounding (byte-identical reruns). |
| `eval/router_report.py` | Builds the cross-router comparison report (`router_comparison.{json,md}`) for `compare_routers.py`. |

## 4. How SP1–SP5 map to the original fixed outline

The five sub-projects (SP1–SP5) map **1:1** to milestones M1–M5 of the original fixed
outline, `docs/给Codex和ClaudeCode看的固定开发总纲.md`. All five are done and green.

| Sub-project | Outline milestone | One-line summary |
| --- | --- | --- |
| SP1 | M1 — Benchmark skeleton | Offline contracts + harness: pydantic contracts, `MockVic3Adapter`, `ToolRegistry`, `BenchmarkHarness`, case/result/`RunTrace` schemas, `StubPlanner`, and a deterministic `FixedClock` / `CounterIdFactory`. |
| SP2 | M2 — Static RAG | Real `MCPGraphRAGClient` over a dependency-free stdio JSON-RPC MCP client to the external vic3-graphrag server; default `--graphrag mock`, gated `--graphrag real` via `VIC3_GRAPHRAG_*` env. |
| SP3 | M3 — Temporal memory | Real `GraphitiMcpClient` over the generalized stdio MCP client with drain-then-search for Graphiti's async ingestion queue; default `--graphiti mock`, gated `--graphiti real` (needs FalkorDB/Neo4j + an LLM key, so it SKIPs in CI). |
| SP4 | M4 — DoT DAG runtime | Real `DotPlanner` (7 stages) over the hardened pure `dag_runtime`, driven offline by `FakeModelClient` + `FakeToolExecutor`; adds `--planner {stub,dot}` (default stub) and the `smoke_dot` suite, with enforcement that plans never contain forbidden/unavailable actions. |
| SP5 | M5 — SLM/LLM routing | Real Qwen (local vLLM) + DeepSeek (SiliconFlow) `ModelClient`s behind `CompositeModelClient`; 4 routers (AlwaysSLM / AlwaysLLM / Heuristic / AdapterMLP); `--router` + `--model {fake,real}` (default fake); cross-router comparison report; token usage aggregated into `RoutingStats.local/cloud_tokens`. |

## 5. adapterQWEN3 reuse & AdapterMLP integration

The `AdapterMLPRouter` is **not** trained inside this repo — it is a **migrated
general-reasoning baseline** reused from the sibling repo `D:/code/claudecode/adapterQWEN3`
(outline §3), which is a MUST-REUSE prior result rather than an unrelated reference.

Reused assets from adapterQWEN3:

- `models/adapter_all.pt` — an **already-trained** `AdapterMLP` checkpoint (~15.7 MB).
- `utils/{adapter_model, qwen_client, deepseek_client}.py` — reused logic/semantics.
- `results/eval_results.json` — the adapter's prior eval baseline.

**AdapterMLP** is a small MLP over **3 concatenated Qwen-14B embeddings** —
`problem_text` + `all_subtasks` + `now_subtask` (`5120 * 3 -> 256 -> 2`) — that outputs
**SLM (label 0)** or **LLM (label 1)** for a given subtask. Its embeddings reuse
adapterQWEN3's transformers `qwen_client.embed`, i.e. the **exact training-time
representation** — **not** a generic vLLM `/embeddings` call — so the router sees inputs
in the same space the checkpoint was trained on.

Integration boundaries (kept truthful and concrete):

- It is integrated as a **migrated general-reasoning baseline** router. It is **not**
  trained in v3agent and is **not** claimed to be Vic3-optimal.
- It is **gated** behind `--router adapter`, requiring `torch` + the adapterQWEN3 path +
  `adapter_all.pt` + a GPU. None of these are part of the default offline install.
- When those prerequisites are absent (the offline default), it produces a **truthful
  report-level SKIP** with reason `"torch_unavailable"` — the checkpoint itself exists;
  only the runtime dependencies are missing. The other three routers
  (AlwaysSLM / AlwaysLLM / Heuristic) run fully offline.
