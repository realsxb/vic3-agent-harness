# tests/runtime/test_models_core.py
import pytest
from pydantic import ValidationError
from vic3_agent.runtime.models import (
    StateSnapshot, ActionSpec, VerifyResult, RagResult, MemoryResult,
    ToolCall, RunTrace, CaseResult, RunResult, RunSummary, ScoreOutput,
)

def test_state_snapshot_allows_extra_fields():
    s = StateSnapshot.model_validate({
        "country": "Qing", "date": "1836-01-01",
        "budget": {"weekly_balance": -20000}, "politics": {"radicals": 1200000},
        "market": {"shortages": ["tools", "coal"]},
        "available_actions": [{"action_id": "reduce_construction"}],
        "population": {"radicals": 1200000},  # extra, tolerated
    })
    assert s.budget.weekly_balance == -20000
    assert s.politics.radicals == 1200000
    assert s.market.shortages == ["tools", "coal"]
    assert s.available_actions[0].action_id == "reduce_construction"

def test_ragresult_keeps_ranked_concepts_and_allows_extra():
    r = RagResult.model_validate({"normalized_concepts": ["A", "B"], "raw_envelope": {"x": 1}})
    assert r.normalized_concepts == ["A", "B"]

def test_verifyresult_forbids_extra():
    with pytest.raises(ValidationError):
        VerifyResult(action_legality_rate=1.0, forbidden_action_violation=False,
                     passed=True, bogus=1)

def test_run_result_optional_phases_default_none():
    rr = RunResult(case_id="c", run_id="r",
                   trace=RunTrace(case_id="c", run_id="r"))
    assert rr.rag_result is None and rr.plan_result is None and rr.verify_result is None

def test_tool_call_and_summary_forbid_extra():
    with pytest.raises(ValidationError):
        ToolCall(tool_call_id="t", tool="x", started_at="a", ended_at="b",
                 status="ok", bogus=1)
    with pytest.raises(ValidationError):
        RunSummary(run_id="r", started_at="a", ended_at="b", case_count=1,
                   pass_count=1, fail_count=0, error_count=0, bogus=1)
