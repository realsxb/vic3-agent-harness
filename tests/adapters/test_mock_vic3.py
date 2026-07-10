# tests/adapters/test_mock_vic3.py
from vic3_agent.adapters.mock_vic3 import MockVic3Adapter
from vic3_agent.runtime.models import ActionItem, ActionPlan, PlanOracle

async def _load(repo_root, name="states/qing_1836_deficit.json"):
    a = MockVic3Adapter(base_dir=repo_root)
    await a.read_state(name)
    return a

async def test_read_state_and_list_actions(repo_root):
    a = await _load(repo_root)
    ids = {s.action_id for s in await a.list_actions()}
    assert {"reduce_construction", "build_tools_workshop", "build_coal_mine"} <= ids
    assert a._state.budget.weekly_balance == -20000
    assert a._state.politics.radicals == 1200000

async def test_per_case_isolation(repo_root):
    a1 = await _load(repo_root)
    a2 = MockVic3Adapter(base_dir=repo_root)   # not loaded
    assert a2._state is None and a1._state is not None

async def test_apply_action_legality(repo_root):
    a = await _load(repo_root)
    assert (await a.apply_action("reduce_construction", {"amount": 2})).legal is True
    assert (await a.apply_action("does_not_exist", {})).legal is False

async def test_verify_plan_legality_forbidden_and_oracle(repo_root):
    a = await _load(repo_root)
    plan = ActionPlan(
        actions=[ActionItem(action_id="reduce_construction", priority=1, reason="deficit"),
                 ActionItem(action_id="build_coal_mine", priority=2, reason="coal shortage")],
        rationale="radicals: avoided radical-increasing actions", risk_assessment="ok")
    v = await a.verify_plan("g", plan, forbidden_actions=["raise_tax"],
                            oracle=PlanOracle(expected_actions=["reduce_construction", "build_coal_mine"],
                                              expected_reasons=["deficit", "radicals", "coal shortage"]))
    assert v.action_legality_rate == 1.0 and v.forbidden_action_violation is False
    assert v.missing_expected_actions == []
    assert set(v.matched_expected_reasons) == {"deficit", "radicals", "coal shortage"}
    assert v.passed is True

async def test_verify_plan_without_oracle_leaves_oracle_fields_empty(repo_root):
    a = await _load(repo_root)
    plan = ActionPlan(actions=[ActionItem(action_id="reduce_construction", priority=1, reason="d")],
                      rationale="r", risk_assessment="x")
    v = await a.verify_plan("g", plan, forbidden_actions=[])
    assert v.missing_expected_actions == [] and v.matched_expected_reasons == []
