# vic3_agent/ports/__init__.py
from __future__ import annotations
from typing import Protocol, runtime_checkable
from vic3_agent.runtime.models import (
    StateSnapshot, ActionSpec, ActionEffect, ActionPlan, VerifyResult, PlanOracle,
    RagResult, ConceptResult, EpisodeWrite, EpisodeAck, Episode, MemoryResult,
    PlanRequest, PlanResult,
)

@runtime_checkable
class GameAdapter(Protocol):
    async def read_state(self, state_file: str) -> StateSnapshot: ...
    async def list_actions(self) -> list[ActionSpec]: ...
    async def apply_action(self, action_id: str, args: dict) -> ActionEffect: ...
    async def verify_plan(self, goal: str, action_plan: ActionPlan,
                          forbidden_actions: list[str],
                          oracle: PlanOracle | None = None) -> VerifyResult: ...

@runtime_checkable
class GraphRAGClient(Protocol):
    async def explain(self, query: str, top_k: int = 8, evidence_top_k: int = 5,
                      wiki_top_k: int = 5, player_corpus_variant: str = "current") -> RagResult: ...
    async def retrieve(self, query: str, top_k: int = 8) -> RagResult: ...
    async def lookup(self, term: str) -> ConceptResult: ...

@runtime_checkable
class GraphitiClient(Protocol):
    async def write_episode(self, episode: EpisodeWrite) -> EpisodeAck: ...
    async def search_memory(self, query: str, group_ids: list[str], max_facts: int = 10,
                            include_nodes: bool = True, valid_at_after: str | None = None,
                            valid_at_before: str | None = None) -> MemoryResult: ...
    async def get_recent_episodes(self, group_id: str, last_n: int = 10) -> list[Episode]: ...

@runtime_checkable
class DotPlanner(Protocol):
    async def plan_and_execute(self, req: PlanRequest) -> PlanResult: ...

# --- minimal future seam: declared only, NOT implemented in SP1 ---
class ModelClient(Protocol):
    async def generate(self, messages: list[dict], temperature: float = 0.0) -> tuple[str, dict]: ...

class Router(Protocol):
    def route(self, subtask: dict) -> str: ...  # "SLM" | "LLM"

class ToolExecutor(Protocol):
    """Whitelist-only, non-recursive tool seam for DoT subtasks.

    The concrete executor binds the per-case RunContext at construction, so
    `call` takes no ctx and the frozen DotPlanner.plan_and_execute(req) stays one-arg.
    """
    def descriptors(self) -> list[dict]: ...
    async def call(self, name: str, args: dict) -> dict: ...
