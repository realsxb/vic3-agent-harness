# tests/tools/test_tools.py
import json
from datetime import datetime, timezone
from vic3_agent.runtime.run_context import RunContext, FixedClock, CounterIdFactory
from vic3_agent.adapters.mock_vic3 import MockVic3Adapter
from vic3_agent.clients.mock_graphrag import MockGraphRAGClient
from vic3_agent.clients.mock_graphiti import MockGraphitiClient
from vic3_agent.runtime.stub_planner import StubPlanner
from vic3_agent.tools.registry import ToolRegistry
from vic3_agent.tools.game_tools import (
    GameReadStateTool, GameListActionsTool, GameApplyActionTool, GameVerifyPlanTool)
from vic3_agent.tools.rag_tools import RagExplainTool, ConceptLookupTool
from vic3_agent.tools.memory_tools import MemoryWriteEpisodeTool, MemorySearchTool
from vic3_agent.tools.dot_tools import DotPlanAndExecuteTool

START = datetime(2026, 1, 1, tzinfo=timezone.utc)
def _ctx(): return RunContext.new("c", "r", FixedClock(START), CounterIdFactory())

def _fixtures(tmp_path):
    rag, concepts, mem = tmp_path / "rag", tmp_path / "rag" / "concepts", tmp_path / "memory"
    for d in (rag, concepts, mem): d.mkdir(parents=True, exist_ok=True)
    (rag / "index.json").write_text(json.dumps({"q": "r.json"}))
    (rag / "r.json").write_text(json.dumps({"normalized_concepts": ["Taxation Laws"]}))
    (concepts / "index.json").write_text(json.dumps({"种田": "c.json"}))
    (concepts / "c.json").write_text(json.dumps({"normalized_concepts": ["Construction Sector"]}))
    (mem / "index.json").write_text(json.dumps({"why": "m.json"}))
    (mem / "m.json").write_text(json.dumps(
        {"facts": [{"uuid": "f1", "fact": "x", "group_id": "case_c"}], "causal_chain_summary": "s"}))
    return rag, concepts, mem

async def test_game_tools_via_registry(repo_root):
    reg, adapter, ctx = ToolRegistry(), MockVic3Adapter(base_dir=repo_root), _ctx()
    reg.register(GameReadStateTool(adapter)); reg.register(GameListActionsTool(adapter))
    state = await reg.call("game.read_state", {"state_file": "states/qing_1836_deficit.json"}, ctx)
    assert state["country"] == "Qing"
    actions = await reg.call("game.list_actions", {}, ctx)
    assert any(a["action_id"] == "reduce_construction" for a in actions["actions"])

async def test_rag_and_memory_tools(tmp_path):
    rag, concepts, mem = _fixtures(tmp_path)
    reg, ctx = ToolRegistry(), _ctx()
    gr = MockGraphRAGClient(rag / "index.json", concepts / "index.json")
    gi = MockGraphitiClient(mem / "index.json")
    for t in (RagExplainTool(gr), ConceptLookupTool(gr), MemoryWriteEpisodeTool(gi), MemorySearchTool(gi)):
        reg.register(t)
    assert (await reg.call("rag.explain", {"query": "q"}, ctx))["normalized_concepts"] == ["Taxation Laws"]
    ack = await reg.call("memory.write_episode",
        {"name": "n", "episode_body": "b", "group_id": "case_c", "reference_time": "t"}, ctx)
    assert ack["status"] == "queued"
    assert len((await reg.call("memory.search", {"query": "why", "group_ids": ["case_c"]}, ctx))["facts"]) == 1

async def test_dot_and_verify_tools(repo_root):
    reg, adapter, ctx = ToolRegistry(), MockVic3Adapter(base_dir=repo_root), _ctx()
    await adapter.read_state("states/qing_1836_deficit.json")
    reg.register(GameVerifyPlanTool(adapter)); reg.register(DotPlanAndExecuteTool(StubPlanner()))
    state = json.loads((repo_root / "states/qing_1836_deficit.json").read_text(encoding="utf-8"))
    plan = await reg.call("dot.plan_and_execute", {"user_goal": "g",
        "current_context": {"game_state": state}, "optional_constraints": {"forbidden_actions": ["raise_tax"]}}, ctx)
    v = await reg.call("game.verify_plan", {"goal": "g", "action_plan": plan["action_plan"],
        "forbidden_actions": ["raise_tax"],
        "oracle": {"expected_actions": ["reduce_construction"], "expected_reasons": ["deficit"]}}, ctx)
    assert v["passed"] is True and v["missing_expected_actions"] == []

def test_schema_export_in_sync(repo_root):
    from vic3_agent.tools.schema_export import build_schema
    committed = json.loads((repo_root / "configs/tools.schema.json").read_text(encoding="utf-8"))
    assert committed == build_schema()
