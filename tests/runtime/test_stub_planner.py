# tests/runtime/test_stub_planner.py
import json
from vic3_agent.runtime.stub_planner import StubPlanner
from vic3_agent.runtime.models import PlanRequest

def _req(repo_root, state_file, forbidden=("raise_tax",), extra=None):
    state = json.loads((repo_root / state_file).read_text(encoding="utf-8"))
    oc = {"forbidden_actions": list(forbidden)}
    if extra:
        oc.update(extra)
    return PlanRequest(user_goal="stabilize", current_context={"game_state": state},
                       optional_constraints=oc)

async def test_emits_expected_actions_for_qing(repo_root):
    res = await StubPlanner().plan_and_execute(_req(repo_root, "states/qing_1836_deficit.json"))
    ids = [a.action_id for a in res.action_plan.actions]
    assert ids == ["reduce_construction", "build_tools_workshop", "build_coal_mine"]
    assert "raise_tax" not in ids
    assert res.validation.dag_is_valid and res.validation.action_schema_valid
    assert res.validation.used_forbidden_action is False

async def test_rationale_notes_radicals_avoidance(repo_root):
    res = await StubPlanner().plan_and_execute(_req(repo_root, "states/qing_1836_deficit.json"))
    assert "radicals" in res.action_plan.rationale.casefold()
    assert res.action_plan.risk_assessment != ""

async def test_only_available_actions_for_prussia(repo_root):
    res = await StubPlanner().plan_and_execute(_req(repo_root, "states/prussia_1840_unification.json"))
    ids = [a.action_id for a in res.action_plan.actions]
    assert "build_coal_mine" not in ids   # not available in prussia
    assert "reduce_construction" in ids and "build_tools_workshop" in ids

async def test_independent_of_expected_actions_and_case_id(repo_root):
    base = await StubPlanner().plan_and_execute(_req(repo_root, "states/qing_1836_deficit.json"))
    poisoned = await StubPlanner().plan_and_execute(_req(
        repo_root, "states/qing_1836_deficit.json",
        extra={"expected_actions": ["raise_tax"], "case_id": "anything"}))
    assert base.action_plan.model_dump() == poisoned.action_plan.model_dump()
