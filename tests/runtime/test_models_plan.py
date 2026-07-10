# tests/runtime/test_models_plan.py
import pytest
from pydantic import ValidationError
from vic3_agent.runtime.models import (
    ActionItem, ActionPlan, PlanOracle, PlanResult, RoutingStats, Validation,
)

def test_action_plan_forbids_extra_keys():
    with pytest.raises(ValidationError):
        ActionPlan(actions=[], rationale="r", risk_assessment="x", bogus=1)

def test_action_plan_round_trip():
    p = ActionPlan(
        actions=[ActionItem(action_id="reduce_construction", args={"amount": 2},
                            priority=1, reason="deficit", expected_effects=["weekly_balance_up"])],
        rationale="cut spend", risk_assessment="growth slowdown",
    )
    assert ActionPlan.model_validate(p.model_dump()) == p

def test_plan_oracle_defaults_empty():
    o = PlanOracle()
    assert o.expected_actions == [] and o.expected_reasons == []

def test_plan_result_requires_routing_and_validation():
    with pytest.raises(ValidationError):
        PlanResult(final_answer="a",
                   action_plan=ActionPlan(actions=[], rationale="r", risk_assessment="x"))
