# vic3_agent/tools/dot_tools.py
from __future__ import annotations
from vic3_agent.runtime.models import PlanRequest, PlanResult
from vic3_agent.tools.base import BaseTool

class DotPlanAndExecuteTool(BaseTool):
    name, description = "dot.plan_and_execute", "Decompose + plan (StubPlanner in SP1)"
    input_model, output_model = PlanRequest, PlanResult
    def __init__(self, planner): self.planner = planner
    async def _execute(self, args, ctx):
        return await self.planner.plan_and_execute(args)
