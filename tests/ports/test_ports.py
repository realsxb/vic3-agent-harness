# tests/ports/test_ports.py
from vic3_agent.ports import (
    GameAdapter, GraphRAGClient, GraphitiClient, DotPlanner, ModelClient, Router,
)

class _Game:
    async def read_state(self, state_file): ...
    async def list_actions(self): ...
    async def apply_action(self, action_id, args): ...
    async def verify_plan(self, goal, action_plan, forbidden_actions, oracle=None): ...

def test_protocols_are_importable_and_structural():
    assert isinstance(_Game(), GameAdapter)   # runtime_checkable: methods present
    for proto in (GraphRAGClient, GraphitiClient, DotPlanner, ModelClient, Router):
        assert proto is not None
