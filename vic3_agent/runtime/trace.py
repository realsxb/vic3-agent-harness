# vic3_agent/runtime/trace.py
from __future__ import annotations
from datetime import datetime
from vic3_agent.runtime.models import RunTrace, ToolCall

def iso(dt: datetime) -> str:
    """Deterministic ISO-8601 UTC string ending in Z (microsecond precision)."""
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

class TraceRecorder:
    """Owns a RunTrace and appends ToolCall records (the only mutation path)."""
    def __init__(self, trace: RunTrace):
        self.trace = trace
    def record(self, tool_call: ToolCall) -> None:
        self.trace.tool_calls.append(tool_call)
