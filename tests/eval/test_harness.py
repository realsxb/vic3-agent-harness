# tests/eval/test_harness.py
import json
from datetime import datetime, timezone
from vic3_agent.runtime.run_context import FixedClock, CounterIdFactory
from vic3_agent.runtime.models import parse_case
from vic3_agent.eval.harness import BenchmarkHarness

START = datetime(2026, 1, 1, tzinfo=timezone.utc)

def _harness(repo_root):
    return BenchmarkHarness(repo_root, clock_factory=lambda: FixedClock(START),
                            id_factory_factory=CounterIdFactory)

def _cases(repo_root, name):
    p = repo_root / "datasets" / "smoke" / name
    return {c.id: c for c in (parse_case(json.loads(l))
            for l in p.read_text(encoding="utf-8").splitlines() if l.strip())}

async def test_planning_pass_case(repo_root):
    res, _ = await _harness(repo_root).run_case(
        _cases(repo_root, "planning_cases.jsonl")["plan_qing_budget_001"], "run1")
    assert res.passed and res.error is None

async def test_planning_fail_case_has_reason(repo_root):
    res, _ = await _harness(repo_root).run_case(
        _cases(repo_root, "planning_cases.jsonl")["plan_prussia_coal_fail_001"], "run1")
    assert not res.passed and res.error is None and res.reason

async def test_memory_pass_case(repo_root):
    res, _ = await _harness(repo_root).run_case(
        _cases(repo_root, "memory_cases.jsonl")["memory_001"], "run1")
    assert res.passed and res.error is None

async def test_error_outcome_does_not_raise(repo_root):
    bad = parse_case({"id": "plan_bad", "type": "planning", "goal": "g",
        "state_file": "states/does_not_exist.json", "expected_actions": [], "expected_reasons": []})
    res, trace = await _harness(repo_root).run_case(bad, "run1")
    assert res.error is not None and res.passed is False
    assert any(tc.status == "error" for tc in trace.tool_calls)
