# vic3_agent/runtime/builders.py
from __future__ import annotations
from vic3_agent.runtime.models import StateSnapshot, PlanResult, VerifyResult

def build_rag_query(case, state: StateSnapshot | None = None) -> str:
    # retrieval/slang -> the query verbatim; planning -> state-aware deterministic template.
    if case.type == "planning":
        shortages = ",".join(sorted(state.market.shortages)) if state else ""
        return (f"{case.goal} | country={state.country} date={state.date} "
                f"deficit={state.budget.weekly_balance} shortages={shortages}")
    return getattr(case, "query", "")

def build_memory_query(case) -> str:
    return getattr(case, "query", None) or getattr(case, "goal", "")

def build_episode_summary(goal: str, state: StateSnapshot, plan: PlanResult,
                          verify: VerifyResult) -> str:
    actions = [a.action_id for a in plan.action_plan.actions]
    return (f"goal={goal}; actions={actions}; "
            f"legality={verify.action_legality_rate}; forbidden={verify.forbidden_action_violation}")
