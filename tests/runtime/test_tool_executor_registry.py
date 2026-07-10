from datetime import datetime, timezone
import pytest
from pydantic import BaseModel, ConfigDict
from vic3_agent.tools.base import BaseTool
from vic3_agent.tools.registry import ToolRegistry
from vic3_agent.runtime.run_context import RunContext, FixedClock, CounterIdFactory
from vic3_agent.runtime.tool_executor import RegistryToolExecutor, ToolNotWhitelisted, READ_WHITELIST


class _Echo(BaseTool):
    class _M(BaseModel):
        model_config = ConfigDict(extra="allow")
    def __init__(self, name):
        self.name, self.description = name, "echo"
        self.input_model, self.output_model = _Echo._M, _Echo._M
    async def _execute(self, args, ctx):
        return {"echo": self.name}


def _ctx():
    return RunContext.new("c1", "r1", FixedClock(datetime(2026, 1, 1, tzinfo=timezone.utc)),
                          CounterIdFactory())

def _registry():
    reg = ToolRegistry()
    reg.register(_Echo("memory.search"))        # whitelisted
    reg.register(_Echo("game.apply_action"))    # registered but NOT whitelisted
    reg.register(_Echo("dot.plan_and_execute")) # registered but NOT whitelisted (non-recursion)
    return reg

async def test_call_allows_whitelisted_and_traces_into_ctx():
    ctx = _ctx()
    ex = RegistryToolExecutor(_registry(), ctx)
    out = await ex.call("memory.search", {"query": "x"})
    assert out["echo"] == "memory.search"
    assert [tc.tool for tc in ctx.trace.tool_calls] == ["memory.search"]

async def test_call_rejects_non_whitelisted_even_if_registered():
    ex = RegistryToolExecutor(_registry(), _ctx())
    for bad in ("game.apply_action", "memory.write_episode", "dot.plan_and_execute"):
        with pytest.raises(ToolNotWhitelisted):
            await ex.call(bad, {})

def test_descriptors_filtered_to_whitelist():
    names = {d["name"] for d in RegistryToolExecutor(_registry(), _ctx()).descriptors()}
    assert names == {"memory.search"}
    assert names <= READ_WHITELIST
