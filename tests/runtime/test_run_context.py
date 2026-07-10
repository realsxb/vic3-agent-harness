# tests/runtime/test_run_context.py
from datetime import datetime, timezone, timedelta
from vic3_agent.runtime.run_context import (
    RunContext, FixedClock, CounterIdFactory,
)

START = datetime(2026, 1, 1, tzinfo=timezone.utc)

def test_fixed_clock_is_deterministic_and_advances():
    c1, c2 = FixedClock(START, timedelta(milliseconds=1)), FixedClock(START, timedelta(milliseconds=1))
    seq1 = [c1.now() for _ in range(3)]
    seq2 = [c2.now() for _ in range(3)]
    assert seq1 == seq2
    assert seq1[1] - seq1[0] == timedelta(milliseconds=1)

def test_counter_id_factory_sequence():
    f = CounterIdFactory()
    assert [f.new_id() for _ in range(2)] == ["id-0001", "id-0002"]

def test_run_context_ids():
    ctx = RunContext.new("plan_qing_budget_001", "20260101_001",
                         FixedClock(START), CounterIdFactory())
    assert ctx.memory_group_id == "case_plan_qing_budget_001"
    assert ctx.saga_id == "run_20260101_001_plan_qing_budget_001"
    assert ctx.trace.case_id == "plan_qing_budget_001"
