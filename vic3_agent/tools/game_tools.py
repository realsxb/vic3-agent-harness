# vic3_agent/tools/game_tools.py
from __future__ import annotations
from pydantic import Field
from vic3_agent.runtime.models import (
    Contract, StateSnapshot, ActionSpec, ActionEffect, ActionPlan, VerifyResult, PlanOracle,
)
from vic3_agent.tools.base import BaseTool

class ReadStateIn(Contract):
    state_file: str
class ListActionsIn(Contract):
    pass
class ListActionsOut(Contract):
    actions: list[ActionSpec]
class ApplyActionIn(Contract):
    action_id: str
    args: dict = Field(default_factory=dict)
class VerifyPlanIn(Contract):
    goal: str
    action_plan: ActionPlan
    forbidden_actions: list[str] = Field(default_factory=list)
    oracle: PlanOracle | None = None

class GameReadStateTool(BaseTool):
    name, description = "game.read_state", "Load a game state snapshot"
    input_model, output_model = ReadStateIn, StateSnapshot
    def __init__(self, adapter): self.adapter = adapter
    async def _execute(self, args, ctx):
        return await self.adapter.read_state(args.state_file)

class GameListActionsTool(BaseTool):
    name, description = "game.list_actions", "List available actions"
    input_model, output_model = ListActionsIn, ListActionsOut
    def __init__(self, adapter): self.adapter = adapter
    async def _execute(self, args, ctx):
        return ListActionsOut(actions=await self.adapter.list_actions())

class GameApplyActionTool(BaseTool):
    name, description = "game.apply_action", "Predict an action's effect (no real mutation)"
    input_model, output_model = ApplyActionIn, ActionEffect
    def __init__(self, adapter): self.adapter = adapter
    async def _execute(self, args, ctx):
        return await self.adapter.apply_action(args.action_id, args.args)

class GameVerifyPlanTool(BaseTool):
    name, description = "game.verify_plan", "Verify a plan (benchmark oracle optional)"
    input_model, output_model = VerifyPlanIn, VerifyResult
    def __init__(self, adapter): self.adapter = adapter
    async def _execute(self, args, ctx):
        return await self.adapter.verify_plan(args.goal, args.action_plan,
                                              args.forbidden_actions, args.oracle)
