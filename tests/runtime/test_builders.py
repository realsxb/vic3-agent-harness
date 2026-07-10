# tests/runtime/test_builders.py
from vic3_agent.runtime.builders import build_rag_query, build_memory_query, build_episode_summary
from vic3_agent.runtime.models import (
    parse_case, StateSnapshot, PlanResult, ActionPlan, ActionItem, RoutingStats, Validation, VerifyResult,
)

QING = StateSnapshot.model_validate({
    "country": "Qing", "date": "1836-01-01",
    "budget": {"weekly_balance": -20000}, "market": {"shortages": ["tools", "coal"]},
})

def test_rag_query_verbatim_for_retrieval():
    c = parse_case({"id": "r", "type": "retrieval", "query": "大清怎么改税", "expected_concepts": []})
    assert build_rag_query(c) == "大清怎么改税"

def test_rag_query_for_planning_is_state_aware_template():
    c = parse_case({"id": "p", "type": "planning", "goal": "稳定财政，同时不要继续增加激进派",
                    "state_file": "states/qing_1836_deficit.json"})
    assert build_rag_query(c, QING) == (
        "稳定财政，同时不要继续增加激进派 | country=Qing date=1836-01-01 "
        "deficit=-20000 shortages=coal,tools")

def test_memory_query_uses_query_or_goal():
    m = parse_case({"id": "m", "type": "temporal_memory", "query": "为什么激进派变多",
                    "events": [{"turn": 1, "event": "e", "reference_time": "1836-01-01T00:00:00Z"}]})
    assert build_memory_query(m) == "为什么激进派变多"
    p = parse_case({"id": "p", "type": "planning", "goal": "稳定财政", "state_file": "s.json"})
    assert build_memory_query(p) == "稳定财政"

def test_episode_summary_deterministic():
    plan = PlanResult(final_answer="", action_plan=ActionPlan(
        actions=[ActionItem(action_id="reduce_construction", priority=1, reason="deficit")],
        rationale="r", risk_assessment="x"),
        routing_stats=RoutingStats(), validation=Validation(
            dag_is_valid=True, action_schema_valid=True, used_forbidden_action=False))
    v = VerifyResult(action_legality_rate=1.0, forbidden_action_violation=False, passed=True)
    s = build_episode_summary("g", QING, plan, v)
    assert s == "goal=g; actions=['reduce_construction']; legality=1.0; forbidden=False"
