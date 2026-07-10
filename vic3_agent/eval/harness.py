# vic3_agent/eval/harness.py
from __future__ import annotations
from pathlib import Path
from vic3_agent.runtime.run_context import RunContext
from vic3_agent.runtime.trace import iso
from vic3_agent.runtime.builders import build_rag_query, build_memory_query, build_episode_summary
from vic3_agent.runtime.models import (
    RunResult, CaseResult, RunSummary, StateSnapshot, RagResult, MemoryResult,
    PlanResult, VerifyResult, ConceptResult,
)
from vic3_agent.adapters.mock_vic3 import MockVic3Adapter
from vic3_agent.clients.mock_graphrag import MockGraphRAGClient
from vic3_agent.clients.mock_graphiti import MockGraphitiClient
from vic3_agent.runtime.stub_planner import StubPlanner
from vic3_agent.tools.registry import ToolRegistry
from vic3_agent.tools.game_tools import (
    GameReadStateTool, GameListActionsTool, GameApplyActionTool, GameVerifyPlanTool)
from vic3_agent.tools.rag_tools import RagExplainTool, RagRetrieveTool, ConceptLookupTool
from vic3_agent.tools.memory_tools import MemoryWriteEpisodeTool, MemorySearchTool
from vic3_agent.tools.dot_tools import DotPlanAndExecuteTool
from vic3_agent.eval.scorers import score_case
from vic3_agent.eval.metrics import aggregate
from vic3_agent.runtime.dot_planner import DotPlanner
from vic3_agent.runtime.router import HeuristicRouter
from vic3_agent.runtime.tool_executor import FakeToolExecutor
from vic3_agent.clients.fixtures import FixtureResolver
from vic3_agent.runtime.errors import FixtureMissing

def load_dot_tool_results(base, goal: str) -> dict:
    """Canned tool_results for a dot goal's FakeToolExecutor; {} if no goal/fixture."""
    if not goal:
        return {}
    try:
        script = FixtureResolver(Path(base) / "datasets/fixtures/dot/index.json").resolve(goal)
    except FixtureMissing:
        return {}
    return script.get("tool_results", {})

class BenchmarkHarness:
    def __init__(self, base_dir, clock_factory, id_factory_factory, graphrag=None, graphiti=None, planner="stub", dot_model=None, dot_router=None):
        self.base = Path(base_dir)
        self._clock_factory = clock_factory
        self._id_factory_factory = id_factory_factory
        # default (graphrag=None) keeps the SP1 mock construction byte-for-byte; the harness
        # never closes self.graphrag (the construction site owns lifecycle).
        self.graphrag = graphrag if graphrag is not None else MockGraphRAGClient(
            self.base / "datasets/fixtures/rag/index.json",
            self.base / "datasets/fixtures/rag/concepts/index.json")
        self._graphiti = graphiti
        self.planner = StubPlanner()
        self._planner_kind = planner
        self._dot_model = dot_model
        self._dot_router = dot_router

    def _registry(self, adapter, graphiti) -> ToolRegistry:
        reg = ToolRegistry()
        for t in (GameReadStateTool(adapter), GameListActionsTool(adapter),
                  GameApplyActionTool(adapter), GameVerifyPlanTool(adapter),
                  RagExplainTool(self.graphrag), RagRetrieveTool(self.graphrag),
                  ConceptLookupTool(self.graphrag),
                  MemoryWriteEpisodeTool(graphiti), MemorySearchTool(graphiti)):
            reg.register(t)
        return reg

    def _build_planner(self, case):
        if self._planner_kind != "dot":
            return self.planner                       # StubPlanner (default)
        canned = load_dot_tool_results(self.base, getattr(case, "goal", ""))
        return DotPlanner(self._dot_model, FakeToolExecutor(canned=canned),
                          self._dot_router or HeuristicRouter())

    async def run_case(self, case, run_id: str):
        adapter = MockVic3Adapter(base_dir=self.base)
        graphiti = self._graphiti if self._graphiti is not None else MockGraphitiClient(self.base / "datasets/fixtures/memory/index.json")
        reg = self._registry(adapter, graphiti)
        ctx = RunContext.new(case.id, run_id, self._clock_factory(), self._id_factory_factory(),
                             user_goal=getattr(case, "goal", getattr(case, "query", "")))
        reg.register(DotPlanAndExecuteTool(self._build_planner(case)))   # per-case planner (stub or dot)
        rr = RunResult(case_id=case.id, run_id=run_id, trace=ctx.trace)
        trace_ref = f"traces/{case.id}.json"
        try:
            await self._run_phases(case, reg, ctx, rr)
            out = score_case(case, rr, ctx.trace)
            result = CaseResult(case_id=case.id, type=case.type, passed=out.passed,
                                score=out.score, metrics=out.metrics, reason=out.reason,
                                trace_ref=trace_ref, error=None)
        except Exception as e:  # any phase/tool failure -> error outcome, keep going
            msg = f"{type(e).__name__}: {e}"
            result = CaseResult(case_id=case.id, type=case.type, passed=False, score=0.0,
                                metrics={}, reason=f"error: {msg}", trace_ref=trace_ref, error=msg)
        return result, ctx.trace

    async def _run_phases(self, case, reg, ctx, rr) -> None:
        t = case.type
        if t == "planning":
            state = await reg.call("game.read_state", {"state_file": case.state_file}, ctx)
            await reg.call("game.list_actions", {}, ctx)
            rag = await reg.call("rag.explain",
                                 {"query": build_rag_query(case, StateSnapshot.model_validate(state))}, ctx)
            mem = await reg.call("memory.search",
                                 {"query": build_memory_query(case), "group_ids": [ctx.memory_group_id]}, ctx)
            rr.rag_result, rr.memory_result = RagResult.model_validate(rag), MemoryResult.model_validate(mem)
            plan = await reg.call("dot.plan_and_execute", {"user_goal": case.goal,
                "current_context": {"game_state": state, "static_rag": rag, "temporal_memory": mem},
                "optional_constraints": {"forbidden_actions": case.forbidden_actions}}, ctx)
            rr.plan_result = PlanResult.model_validate(plan)
            verify = await reg.call("game.verify_plan", {"goal": case.goal,
                "action_plan": plan["action_plan"], "forbidden_actions": case.forbidden_actions,
                "oracle": {"expected_actions": case.expected_actions, "expected_reasons": case.expected_reasons}}, ctx)
            rr.verify_result = VerifyResult.model_validate(verify)
            summary = build_episode_summary(case.goal, StateSnapshot.model_validate(state),
                                            rr.plan_result, rr.verify_result)
            await reg.call("memory.write_episode", {"name": f"turn_{ctx.turn_id}", "episode_body": summary,
                "group_id": ctx.memory_group_id, "reference_time": ctx.reference_time, "saga": ctx.saga_id}, ctx)
        elif t == "retrieval":
            rag = await reg.call("rag.explain", {"query": build_rag_query(case)}, ctx)
            rr.rag_result = RagResult.model_validate(rag)
        elif t == "slang_mapping":
            rag = await reg.call("rag.explain", {"query": build_rag_query(case)}, ctx)
            concept = await reg.call("concept.lookup", {"term": case.expected_slang}, ctx)
            rr.rag_result, rr.concept_result = RagResult.model_validate(rag), ConceptResult.model_validate(concept)
        elif t == "temporal_memory":
            ok = 0
            for ev in case.events:
                ack = await reg.call("memory.write_episode", {"name": f"turn_{ev.turn}",
                    "episode_body": ev.event, "group_id": ctx.memory_group_id,
                    "reference_time": ev.reference_time, "saga": ctx.saga_id}, ctx)
                ok += 1 if ack["status"] == "queued" else 0
            mem = await reg.call("memory.search",
                                 {"query": build_memory_query(case), "group_ids": [ctx.memory_group_id]}, ctx)
            rr.memory_result = MemoryResult.model_validate(mem)
            decoy = await reg.call("memory.search",
                                   {"query": build_memory_query(case), "group_ids": ["__decoy__"]}, ctx)
            ctx.trace.metrics["group_isolation_pass_rate"] = 1.0 if not decoy["facts"] else 0.0
            ctx.trace.metrics["episode_write_success_rate"] = round(ok / len(case.events), 6) if case.events else 1.0

    async def run_suite(self, cases, run_id: str, writer) -> RunSummary:
        started = iso(self._clock_factory().now())
        results = []
        for case in cases:
            result, trace = await self.run_case(case, run_id)
            writer.write_trace(trace)
            writer.write_case(result)
            results.append(result)
        summary = aggregate(run_id, started, iso(self._clock_factory().now()), results)
        writer.write_summary(summary)
        return summary
