from datetime import datetime, timezone
from vic3_agent.eval.harness import BenchmarkHarness
from vic3_agent.clients.fake_model import FakeModelClient
from vic3_agent.runtime.router import HeuristicRouter
from vic3_agent.runtime.run_context import FixedClock, CounterIdFactory

def _factories():
    return (lambda: FixedClock(datetime(2026, 1, 1, tzinfo=timezone.utc)), lambda: CounterIdFactory())

def _dot_harness(repo_root):
    cf, iff = _factories()
    return BenchmarkHarness(repo_root, cf, iff, planner="dot",
                            dot_model=FakeModelClient(repo_root / "datasets" / "fixtures" / "dot"),
                            dot_router=HeuristicRouter())

def _stub_harness(repo_root):
    cf, iff = _factories()
    return BenchmarkHarness(repo_root, cf, iff)

def _cases(repo_root, suite, name):
    import json
    from vic3_agent.runtime.models import parse_case
    p = repo_root / "datasets" / suite / name
    return {c.id: c for c in (parse_case(json.loads(l)) for l in
            p.read_text(encoding="utf-8").splitlines() if l.strip())}

async def test_dot_mode_passes_chain_case(repo_root):
    case = _cases(repo_root, "smoke_dot", "planning_cases.jsonl")["dot_chain_001"]
    res, _ = await _dot_harness(repo_root).run_case(case, "run1")
    assert res.error is None and res.passed

async def test_dot_mode_reproduces_existing_qing_pass(repo_root):
    case = _cases(repo_root, "smoke", "planning_cases.jsonl")["plan_qing_budget_001"]
    res, _ = await _dot_harness(repo_root).run_case(case, "run1")
    assert res.error is None and res.passed

async def test_dot_mode_reproduces_existing_coal_fail(repo_root):
    case = _cases(repo_root, "smoke", "planning_cases.jsonl")["plan_prussia_coal_fail_001"]
    res, _ = await _dot_harness(repo_root).run_case(case, "run1")
    assert not res.passed and res.error is None

async def test_stub_mode_unchanged(repo_root):
    case = _cases(repo_root, "smoke", "planning_cases.jsonl")["plan_qing_budget_001"]
    res, _ = await _stub_harness(repo_root).run_case(case, "run1")
    assert res.passed and res.error is None
