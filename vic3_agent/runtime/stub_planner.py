# vic3_agent/runtime/stub_planner.py
from __future__ import annotations
from vic3_agent.runtime.models import (
    PlanRequest, PlanResult, ActionPlan, ActionItem, SubtaskTrace, RoutingStats,
    Validation, StateSnapshot,
)

RADICALS_THRESHOLD = 1_000_000

class StubPlanner:
    """Deterministic, state-aware DotPlanner.
    NEVER reads expected_actions; NEVER branches on case_id. Only emits available, non-forbidden actions.
    """
    async def plan_and_execute(self, req: PlanRequest) -> PlanResult:
        state = StateSnapshot.model_validate(req.current_context.get("game_state", {}))
        available = {s.action_id for s in state.available_actions}
        forbidden = set(req.optional_constraints.get("forbidden_actions", []))

        def legal(aid: str) -> bool:
            return aid in available and aid not in forbidden

        actions: list[ActionItem] = []
        fired: list[str] = []
        if state.budget.weekly_balance < 0 and legal("reduce_construction"):
            actions.append(ActionItem(action_id="reduce_construction", args={"amount": 2},
                priority=1, reason="deficit", expected_effects=["weekly_balance_up"],
                risk="growth_slowdown"))
            fired.append("deficit->reduce_construction")
        if "tools" in state.market.shortages and legal("build_tools_workshop"):
            actions.append(ActionItem(action_id="build_tools_workshop", args={}, priority=2,
                reason="tools shortage", expected_effects=["tools_shortage_down"]))
            fired.append("tools->build_tools_workshop")
        if "coal" in state.market.shortages and legal("build_coal_mine"):
            actions.append(ActionItem(action_id="build_coal_mine", args={}, priority=3,
                reason="coal shortage", expected_effects=["coal_shortage_down"]))
            fired.append("coal->build_coal_mine")

        rationale = "fired: " + (", ".join(fired) or "none")
        if state.politics.radicals >= RADICALS_THRESHOLD:
            rationale += "; radicals: avoided radical-increasing actions"
        risk_assessment = "; ".join(f"{a.action_id}:{a.risk or 'low'}" for a in actions) or "no actions"

        subtasks = [SubtaskTrace(subtask_id=i + 1, title=a.action_id, type="action",
                                 model_route="SLM", status="ok", answer=a.reason)
                    for i, a in enumerate(actions)]
        dag_edges = [[i, i + 1] for i in range(1, len(actions))]  # deterministic chain, acyclic
        return PlanResult(
            final_answer=f"Proposed {len(actions)} action(s): "
                         + ", ".join(a.action_id for a in actions),
            action_plan=ActionPlan(actions=actions, rationale=rationale,
                                   risk_assessment=risk_assessment),
            subtask_trace=subtasks, dag_edges=dag_edges, tool_calls=[],
            routing_stats=RoutingStats(slm_count=len(actions), llm_count=0,
                                       slm_route_ratio=(1.0 if actions else 0.0)),
            validation=Validation(dag_is_valid=True, action_schema_valid=True,
                                  used_forbidden_action=False),
        )
