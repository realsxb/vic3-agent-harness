import json
from vic3_agent.runtime.dot_planner import DotPlanner
from vic3_agent.runtime.router import HeuristicRouter
from vic3_agent.runtime.tool_executor import FakeToolExecutor
from vic3_agent.runtime.models import PlanRequest, PlanResult

class _ScriptModel:
    def __init__(self, scripts): self.scripts = scripts
    async def generate(self, messages, temperature=0.0):
        m = messages[0]["meta"]
        key = f"solve:{m['subtask_id']}" if m["stage"] == "solve" else m["stage"]
        return self.scripts[key], {"prompt_tokens": 0, "completion_tokens": 0}

def _p(scripts, **kw):
    return DotPlanner(_ScriptModel(scripts), FakeToolExecutor(canned={}), HeuristicRouter(), **kw)

def _action(aid, prio=1, reason="r"):
    return {"action_id": aid, "args": {}, "priority": prio, "reason": reason,
            "expected_effects": [], "risk": ""}

async def test_enforcement_drops_forbidden_and_unavailable():
    syn = {"actions": [_action("reduce_construction"), _action("raise_tax", 2),
                       _action("invent_nukes", 3)], "rationale": "r", "risk_assessment": "ok"}
    req = PlanRequest(user_goal="g",
        current_context={"game_state": {"available_actions": [{"action_id": "reduce_construction"}]}},
        optional_constraints={"forbidden_actions": ["raise_tax"]})
    plan, valid = await _p({"synthesize": json.dumps(syn)})._synthesize_and_enforce(req, {})
    assert [a.action_id for a in plan.actions] == ["reduce_construction"]
    assert valid is True
    assert "dropped forbidden: raise_tax" in plan.rationale
    assert "dropped unavailable: invent_nukes" in plan.rationale

async def test_unrepairable_synthesis_yields_empty_fallback():
    req = PlanRequest(user_goal="g", current_context={"game_state": {"available_actions": []}},
                      optional_constraints={})
    plan, valid = await _p({"synthesize": json.dumps({"bad": "shape"})},
                           max_repairs=2)._synthesize_and_enforce(req, {})
    assert plan.actions == [] and valid is False
    assert plan.rationale.startswith("[synthesis unrepairable]")

async def test_full_plan_and_execute_assembles_planresult():
    decompose = [
        {"subtask_id": 1, "title": "analyze", "type": "analysis", "description": "d",
         "required_context": [], "allowed_tools": [], "expected_output": "o",
         "depends_on": [], "tool_calls": []},
        {"subtask_id": 2, "title": "propose", "type": "action", "description": "d",
         "required_context": [], "allowed_tools": [], "expected_output": "o",
         "depends_on": [1], "tool_calls": []}]
    syn = {"actions": [_action("reduce_construction", reason="deficit")],
           "rationale": "fired deficit", "risk_assessment": "ok"}
    p = _p({"decompose": json.dumps(decompose), "dependency": "subtask 1 -> subtask 2",
            "solve:1": "deficit high", "solve:2": "reduce", "synthesize": json.dumps(syn)})
    req = PlanRequest(user_goal="g",
        current_context={"game_state": {"available_actions": [{"action_id": "reduce_construction"}]}},
        optional_constraints={"forbidden_actions": []})
    res = await p.plan_and_execute(req)
    assert isinstance(res, PlanResult)
    assert [a.action_id for a in res.action_plan.actions] == ["reduce_construction"]
    assert res.dag_edges == [[1, 2]]
    assert [t.subtask_id for t in res.subtask_trace] == [1, 2]
    assert res.routing_stats.slm_count == 2 and res.routing_stats.llm_count == 0
    assert res.validation.dag_is_valid and res.validation.action_schema_valid
    assert res.validation.used_forbidden_action is False
