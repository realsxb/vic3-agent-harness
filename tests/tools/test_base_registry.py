# tests/tools/test_base_registry.py
from datetime import datetime, timezone
import pytest
from pydantic import BaseModel
from vic3_agent.runtime.models import Contract
from vic3_agent.runtime.run_context import RunContext, FixedClock, CounterIdFactory
from vic3_agent.runtime.errors import (
    ToolInputError, ToolOutputError, ToolExecutionError, ToolNotFound,
)
from vic3_agent.tools.base import BaseTool
from vic3_agent.tools.registry import ToolRegistry

START = datetime(2026, 1, 1, tzinfo=timezone.utc)

class InModel(Contract):
    x: int
class OutModel(Contract):
    y: int

class EchoTool(BaseTool):
    name, description = "t.echo", "double x"
    input_model, output_model = InModel, OutModel
    async def _execute(self, args, ctx):
        return OutModel(y=args.x * 2)

class BadOutputTool(EchoTool):
    name = "t.badout"
    async def _execute(self, args, ctx):
        return {"y": "not-an-int", "z": 1}   # fails OutModel

class BoomTool(EchoTool):
    name = "t.boom"
    async def _execute(self, args, ctx):
        raise RuntimeError("kaboom")

def _ctx():
    return RunContext.new("c", "r", FixedClock(START), CounterIdFactory())

async def test_success_records_one_ok_call():
    ctx = _ctx()
    out = await EchoTool().run({"x": 3}, ctx)
    assert out == {"y": 6}
    assert len(ctx.trace.tool_calls) == 1
    tc = ctx.trace.tool_calls[0]
    assert tc.status == "ok" and tc.tool == "t.echo"
    assert tc.args == {"x": 3} and tc.result_summary == {"y": 6}

async def test_input_validation_error_is_traced_and_raised():
    ctx = _ctx()
    with pytest.raises(ToolInputError):
        await EchoTool().run({"x": "nope"}, ctx)
    assert ctx.trace.tool_calls[0].status == "error"

async def test_output_validation_error_is_traced_and_raised():
    ctx = _ctx()
    with pytest.raises(ToolOutputError):
        await BadOutputTool().run({"x": 1}, ctx)
    assert ctx.trace.tool_calls[0].status == "error"

async def test_execution_exception_is_traced_and_raised():
    ctx = _ctx()
    with pytest.raises(ToolExecutionError):
        await BoomTool().run({"x": 1}, ctx)
    assert ctx.trace.tool_calls[0].status == "error"

async def test_registry_unknown_tool_is_traced_and_raised():
    ctx = _ctx()
    reg = ToolRegistry()
    with pytest.raises(ToolNotFound):
        await reg.call("t.missing", {}, ctx)
    assert ctx.trace.tool_calls[0].error == "unknown tool"

async def test_registry_public_specs_shape():
    reg = ToolRegistry(); reg.register(EchoTool())
    spec = reg.public_specs()[0]
    assert spec["name"] == "t.echo" and "input_schema" in spec and "output_schema" in spec
