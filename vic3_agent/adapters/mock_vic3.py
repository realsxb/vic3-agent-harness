# vic3_agent/adapters/mock_vic3.py
from __future__ import annotations
import json
from pathlib import Path
from vic3_agent.runtime.models import (
    StateSnapshot, ActionSpec, ActionEffect, ActionPlan, VerifyResult, PlanOracle,
)
from vic3_agent.runtime.text import matches

class MockVic3Adapter:
    """Per-case game adapter. Construct one per case (no shared mutable state)."""
    def __init__(self, base_dir: Path = Path(".")):
        self._base = Path(base_dir)
        self._state: StateSnapshot | None = None

    async def read_state(self, state_file: str) -> StateSnapshot:
        path = Path(state_file)
        if not path.is_absolute():
            path = self._base / path
        data = json.loads(path.read_text(encoding="utf-8"))
        self._state = StateSnapshot.model_validate(data)
        return self._state

    async def list_actions(self) -> list[ActionSpec]:
        return list(self._state.available_actions) if self._state else []

    def _spec(self, action_id: str) -> ActionSpec | None:
        for s in (self._state.available_actions if self._state else []):
            if s.action_id == action_id:
                return s
        return None

    async def apply_action(self, action_id: str, args: dict) -> ActionEffect:
        spec = self._spec(action_id)
        if spec is None:
            return ActionEffect(legal=False, predicted_state_diff={},
                                warnings=[f"unknown action: {action_id}"])
        return ActionEffect(legal=True,
                            predicted_state_diff={e: "applied" for e in spec.predicted_effects},
                            warnings=[])

    async def verify_plan(self, goal: str, action_plan: ActionPlan,
                          forbidden_actions: list[str],
                          oracle: PlanOracle | None = None) -> VerifyResult:
        available = {s.action_id for s in (self._state.available_actions if self._state else [])}
        planned = [a.action_id for a in action_plan.actions]
        legal = sum(1 for aid in planned if aid in available)
        legality_rate = (legal / len(planned)) if planned else 1.0
        forbidden_hit = any(aid in set(forbidden_actions) for aid in planned)
        missing: list[str] = []
        matched: list[str] = []
        if oracle is not None:
            missing = [a for a in oracle.expected_actions if a not in planned]
            surface = [a.reason for a in action_plan.actions] + [action_plan.rationale]
            matched = [r for r in oracle.expected_reasons if any(matches(r, s) for s in surface)]
        return VerifyResult(
            action_legality_rate=legality_rate,
            forbidden_action_violation=forbidden_hit,
            missing_expected_actions=missing,
            matched_expected_reasons=matched,
            passed=(legality_rate == 1.0 and not forbidden_hit),
        )
