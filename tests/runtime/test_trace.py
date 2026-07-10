# tests/runtime/test_trace.py
from datetime import datetime, timezone
from vic3_agent.runtime.models import RunTrace, ToolCall
from vic3_agent.runtime.trace import TraceRecorder, iso

def test_iso_is_deterministic_utc_z():
    assert iso(datetime(2026, 1, 1, tzinfo=timezone.utc)) == "2026-01-01T00:00:00.000000Z"

def test_record_appends_tool_call():
    tr = RunTrace(case_id="c", run_id="r")
    rec = TraceRecorder(tr)
    rec.record(ToolCall(tool_call_id="id-0001", tool="game.read_state",
                        started_at="a", ended_at="b", status="ok"))
    assert len(tr.tool_calls) == 1
    assert tr.tool_calls[0].tool == "game.read_state"
