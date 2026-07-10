import json
from vic3_agent.runtime.dot_planner import DotPlanner
from vic3_agent.runtime.router import HeuristicRouter
from vic3_agent.runtime.tool_executor import FakeToolExecutor
from vic3_agent.runtime.models import PlanRequest

class _TokModel:
    def __init__(self, scripts): self.scripts = scripts
    async def generate(self, messages, temperature=0.0):
        m = messages[0]["meta"]
        key = f"solve:{m['subtask_id']}" if m["stage"] == "solve" else m["stage"]
        return self.scripts[key], {"prompt_tokens": 10, "completion_tokens": 5, "latency_ms": 1.0}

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
    return PlanRequest(user_goal="g", current_context={"game_state": {"available_actions": []}},
                       optional_constraints={})

async def test_tokens_attributed_by_route():
    p = DotPlanner(_TokModel(_scripts()), FakeToolExecutor(canned={}), HeuristicRouter())
    res = await p.plan_and_execute(_req())
    assert res.routing_stats.local_tokens == 15
    assert res.routing_stats.cloud_tokens == 60

async def test_fake_zero_usage_keeps_tokens_zero():
    class _Zero(_TokModel):
        async def generate(self, messages, temperature=0.0):
            text, _ = await super().generate(messages, temperature)
            return text, {"prompt_tokens": 0, "completion_tokens": 0}
    p = DotPlanner(_Zero(_scripts()), FakeToolExecutor(canned={}), HeuristicRouter())
    res = await p.plan_and_execute(_req())
    assert res.routing_stats.local_tokens == 0 and res.routing_stats.cloud_tokens == 0
