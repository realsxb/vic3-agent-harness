# vic3_agent/tools/registry.py
from __future__ import annotations
from vic3_agent.runtime.errors import ToolNotFound
from vic3_agent.runtime.models import ToolCall
from vic3_agent.runtime.trace import TraceRecorder, iso
from vic3_agent.tools.base import BaseTool

class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def public_specs(self) -> list[dict]:
        return [
            {"name": t.name, "description": t.description,
             "input_schema": t.input_model.model_json_schema(),
             "output_schema": t.output_model.model_json_schema()}
            for t in self._tools.values()
        ]

    async def call(self, name: str, args: dict, ctx) -> dict:
        tool = self._tools.get(name)
        if tool is None:
            ts = iso(ctx.clock.now())
            TraceRecorder(ctx.trace).record(ToolCall(
                tool_call_id=ctx.id_factory.new_id(), tool=name,
                started_at=ts, ended_at=ts, status="error", error="unknown tool"))
            raise ToolNotFound(name)
        return await tool.run(args, ctx)
