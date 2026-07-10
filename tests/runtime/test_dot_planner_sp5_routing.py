import json
from vic3_agent.runtime.dot_planner import DotPlanner
from vic3_agent.runtime.tool_executor import FakeToolExecutor
from vic3_agent.runtime.models import PlanRequest

class _RecordingModel:
    def __init__(self, scripts):
        self.scripts = scripts
        self.metas = []
    async def generate(self, messages, temperature=0.0):
        m = messages[0]["meta"]
        self.metas.append(dict(m))
        key = f"solve:{m['subtask_id']}" if m["stage"] == "solve" else m["stage"]
        return self.scripts[key], {"prompt_tokens": 0, "completion_tokens": 0}

class _RecordingRouter:
    def __init__(self): self.seen = []
    def route(self, subtask: dict) -> str:
        self.seen.append(subtask)
        return "LLM" if subtask.get("type") == "retrieval" else "SLM"

def _scripts():
    decompose = [
        {"subtask_id": 1, "title": "analyze", "type": "analysis", "description": "d",
         "required_context": [], "allowed_tools": [], "expected_output": "o", "depends_on": [], "tool_calls": []},
        {"subtask_id": 2, "title": "recall", "type": "retrieval", "description": "d",
         "required_context": [], "allowed_tools": [], "expected_output": "o", "depends_on": [1], "tool_calls": []}]
    syn = {"actions": [], "rationale": "r", "risk_assessment": "ok"}
    return {"decompose": json.dumps(decompose), "dependency": "subtask 1 -> subtask 2",
            "solve:1": "a1", "solve:2": "a2", "synthesize": json.dumps(syn)}

def _req():
    return PlanRequest(user_goal="my goal", current_context={"game_state": {"available_actions": []}},
                       optional_constraints={})

async def test_control_stages_routed_llm_and_solve_keeps_node_route():
    model = _RecordingModel(_scripts())
    p = DotPlanner(model, FakeToolExecutor(canned={}), _RecordingRouter())
    await p.plan_and_execute(_req())
    by_stage = {}
    for m in model.metas:
        by_stage.setdefault(m["stage"], []).append(m)
    assert all(m["route"] == "LLM" for m in by_stage["decompose"])
    assert all(m["route"] == "LLM" for m in by_stage["dependency"])
    assert all(m["route"] == "LLM" for m in by_stage["synthesize"])
    solve_routes = {m["subtask_id"]: m["route"] for m in by_stage["solve"]}
    assert solve_routes == {1: "SLM", 2: "LLM"}

async def test_router_receives_enriched_subtask_dict():
    router = _RecordingRouter()
    p = DotPlanner(_RecordingModel(_scripts()), FakeToolExecutor(canned={}), router)
    await p.plan_and_execute(_req())
    assert len(router.seen) == 2
    for d in router.seen:
        assert d["goal"] == "my goal"
        assert isinstance(d["all_subtasks"], list) and len(d["all_subtasks"]) == 2
        assert d["now_subtask"]["subtask_id"] == d["subtask_id"]
        assert "type" in d and "title" in d
