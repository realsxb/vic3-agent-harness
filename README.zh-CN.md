# Vic3 Agent Harness

[English](README.md) | [中文](README.zh-CN.md)

> 一个离线优先、字节级可复现的《Victoria 3》AI Agent 基准与主循环验证框架。

构建能够游玩大型策略游戏的 AI Agent，需要连接状态读取、知识库、时序记忆、目标分解、SLM/LLM 路由和合法动作输出等多个环节，这种主循环很容易变得不可测试、不确定且迭代成本高。Vic3 Agent Harness 通过一份静态离线游戏状态快照，对完整 Agent 主循环进行端到端验证；默认不需要游戏本体、GPU、网络或 API key，并提供确定性、字节完全一致的复现能力。

框架可验证以下完整链路：读取 Vic3 状态快照、查询 GraphRAG 知识库、查询/写入 Graphiti 时序记忆、把目标分解成 Division-of-Thoughts（DoT）DAG、在 DAG 上调度 SLM/LLM 子任务、输出合法动作计划、保存 trace/score/summary 产物，并比较不同路由器的准确率、成本和延迟。真实游戏 I/O 被明确推迟到后续阶段。

技术栈：Python 3.11+、pydantic v2（`extra="forbid"` 防止 schema 漂移）、networkx、asyncio。

```mermaid
flowchart LR
    S[状态快照] --> H[基准框架]
    H --> R[GraphRAG 检索]
    H --> M[Graphiti 时序记忆]
    H --> D[DoT DAG 规划器]
    D --> X[受验证执行器]
    X --> O[SLM / LLM 路由]
    O --> V[动作校验]
    V --> T[Trace + Score + Report]
    T --> M
```

相关公开组件：

- [`vic3-graphrag`](https://github.com/realsxb/vic3-graphrag)：玩家黑话与官方机制之间的可审计检索。
- [`dot-qwen-router`](https://github.com/realsxb/dot-qwen-router)：受 DoT 启发的自适应 SLM/LLM 路由基线。

## 离线优先的基准设计

- **默认使用 mock/fake。** 默认运行路径只需要 `pydantic` 和 `networkx`。状态来自 `MockVic3Adapter`；检索、记忆、规划和模型默认使用 `MockGraphRAGClient`、`MockGraphitiClient`、`StubPlanner` / `FakeModelClient`（`--model fake`）以及仅允许白名单动作的 `FakeToolExecutor`。默认不会接触游戏、GPU、网络、MCP 服务或 API key。
- **确定且字节级一致。** `FixedClock` 固定从 `2026-01-01T00:00:00Z` 开始，`CounterIdFactory` 生成确定 ID。`ReportWriter` 使用排序后的键和 6 位小数序列化。`tests/test_acceptance.py` 证明默认 stub smoke 在 `--deterministic` 重跑时生成字节完全一致的 `cases.jsonl` 和 trace；`tests/test_acceptance_dot.py` 对 `--planner dot --model fake` 做同样保证。
- **Ports & Adapters。** `vic3_agent/ports/__init__.py` 定义 `GameAdapter`、`GraphRAGClient`、`GraphitiClient`、`DotPlanner`、`ModelClient`、`Router`、`ToolExecutor`。轻量异步工具封装语义客户端 port，并注册到 `ToolRegistry`；每次工具调用都以带参数、结果摘要和延迟的 `ToolCall` 形式记录。真实后端可在同一 port 后替换，不需要修改工具或 `BenchmarkHarness`。
- **真实后端显式门控并清晰失败。** 真实后端只能通过 flag/env 显式启用。缺少依赖、服务或密钥时会给出清晰错误并以非零码退出，绝不静默 fallback；对应测试会 SKIP，而不是产生误导性失败。

## 里程碑（SP1-SP5）

五个子项目与固定开发大纲的 M1-M5 一一对应，当前均已完成并通过门禁。

| 子项目 | 里程碑 | 内容 | 状态 |
|---|---|---|---|
| SP1 | M1 - 基准骨架 | pydantic 契约、`MockVic3Adapter`、`ToolRegistry`、`BenchmarkHarness`、case/result/`RunTrace` schema、`StubPlanner`、确定性时钟和 ID 工厂；完全离线 | DONE |
| SP2 | M2 - 静态 RAG | 通过无依赖 stdio JSON-RPC MCP 客户端连接外部 `vic3-graphrag` MCP 服务的真实 `MCPGraphRAGClient`；默认 `--graphrag mock`，真实模式显式门控 | DONE |
| SP3 | M3 - 时序记忆 | 基于通用 stdio MCP 客户端的真实 `GraphitiMcpClient`，支持 Graphiti 异步摄取队列的 drain-then-search；默认 mock，真实模式显式门控 | DONE |
| SP4 | M4 - DoT DAG 运行时 | 真实 `DotPlanner` 七阶段流程：分解 -> 依赖 DAG -> 校验 -> 路由 -> 执行 -> 综合 -> 修复/强制约束；由离线 `FakeModelClient` + `FakeToolExecutor` 驱动；输出计划不会包含禁止或不可用动作 | DONE |
| SP5 | M5 - SLM/LLM 路由 | 真实 Qwen（本地 vLLM）和 DeepSeek（SiliconFlow）客户端，由 `CompositeModelClient` 调度；提供四种路由器与跨路由比较报告；token 用量汇总到 `RoutingStats` | DONE |

> `AdapterMLPRouter` 是从相邻 `adapterQWEN3` 项目迁移的通用推理基线，复用了已训练的 `adapter_all.pt`。它不是在本仓库训练的，也不声称针对 Vic3 达到最优。

## 快速开始

安装默认离线环境：

```bash
pip install -e .[dev]
```

运行默认 stub smoke：

```bash
python scripts/run_benchmark.py --suite smoke --router heuristic --deterministic
# 9 cases: pass=5 fail=4 error=0
# 4 个 fail 是用于验证 scorer 的刻意失败用例。
```

运行真实 DoT 规划器 + fake 模型：

```bash
python scripts/run_benchmark.py --suite smoke_dot --planner dot --model fake --deterministic
# 3 cases: pass=3 fail=0 error=0
```

离线比较路由器：

```bash
python scripts/compare_routers.py --suite smoke_dot --planner dot \
  --routers always_slm,always_llm,heuristic,adapter --model fake --deterministic
# always_slm  3/0/0  slm_route_ratio 1.0
# always_llm  3/0/0  slm_route_ratio 0.0
# heuristic   3/0/0  slm_route_ratio 0.75
# adapter     -> SKIP reason "torch_unavailable"
# fake 模式下 local/cloud_tokens 为 0，确定性总延迟 3.0 ms、均值 1.0 ms。
```

运行完整测试：

```bash
python -m pytest -q
# 233 tests collected; 227 passed, 6 skipped offline
# 6 个 skip = 3 个 Graphiti 门控集成测试 + 3 个 SP5 真实后端门控测试
```

这些命令可在 PowerShell（`.venv\Scripts\python.exe`）和 WSL（`.venv/bin/python`）中运行，示例假设虚拟环境已激活。生成产物位于 `results/<run-id>/`：`cases.jsonl`、`traces/<case>.json`、`summary.json`；路由比较还会生成 `router_comparison.{json,md}`。最终收尾产物位于 `results/final/{smoke,smoke_dot,routers}/`。

## Mock 与门控真实后端

默认运行完全离线。真实后端必须显式启用；缺少依赖时清晰失败，对应测试在环境不具备时跳过。

| 能力 | 默认离线 mock/fake | 门控真实后端 |
|---|---|---|
| 游戏状态 | `MockVic3Adapter` | 真实游戏 I/O 留待后续阶段 |
| GraphRAG | `MockGraphRAGClient`（`--graphrag mock`） | `--graphrag real` -> `vic3-graphrag` MCP 服务（`VIC3_GRAPHRAG_*`） |
| 时序记忆 | `MockGraphitiClient`（`--graphiti mock`） | `--graphiti real` -> Graphiti MCP + FalkorDB/Neo4j + LLM key |
| 规划器 | 默认 `StubPlanner` / 可选 `DotPlanner` | 同一代码路径，不需要额外服务 |
| 模型 | `FakeModelClient`（`--model fake`） | `--model real` -> Qwen vLLM + DeepSeek；需要 `pip install -e .[real]` |
| 路由器 | `always_slm` / `always_llm` / `heuristic` | `--router adapter` -> torch + `adapterQWEN3` 路径 + `adapter_all.pt` + GPU |

`openai` 是可选依赖（`pip install -e .[real]`）。Torch/CUDA 需单独配置，绝不属于默认安装。

## 仓库结构

```text
v3agent/
├── vic3_agent/
│   ├── ports/        # 能力协议
│   ├── runtime/      # DotPlanner、DAG runtime、路由、工具执行、trace、模型
│   ├── clients/      # mock + 门控真实客户端、MCP stdio 传输
│   ├── tools/        # 游戏、RAG、记忆和 DoT 异步工具
│   ├── adapters/     # MockVic3Adapter
│   └── eval/         # BenchmarkHarness、scorer、指标和报告
├── scripts/          # 基准运行、路由比较、schema 导出、smoke 工具
├── datasets/         # smoke / smoke_dot 基准集与 fixture
├── docs/             # 开发大纲、SP1-SP5 规格/计划和参考资料
└── tests/            # 233 个测试，含字节一致性验收
```

## 延伸阅读

Ports & Adapters 设计见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)，已验证运行结果见 [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md)。
