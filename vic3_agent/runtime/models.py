# vic3_agent/runtime/models.py
from __future__ import annotations
from typing import Any
from pydantic import BaseModel, ConfigDict, Field

class Contract(BaseModel):
    """Core contract base: unknown keys are an error (schema-drift guard)."""
    model_config = ConfigDict(extra="forbid")

class ActionItem(Contract):
    action_id: str
    args: dict[str, Any] = Field(default_factory=dict)
    priority: int = Field(ge=1)
    reason: str
    expected_effects: list[str] = Field(default_factory=list)
    risk: str = ""

class ActionPlan(Contract):
    actions: list[ActionItem]
    rationale: str
    risk_assessment: str

class PlanOracle(Contract):
    expected_actions: list[str] = Field(default_factory=list)
    expected_reasons: list[str] = Field(default_factory=list)

class SubtaskTrace(Contract):
    subtask_id: int
    title: str
    type: str
    model_route: str
    status: str
    answer: str

class RoutingStats(Contract):
    slm_count: int = 0
    llm_count: int = 0
    slm_route_ratio: float = 0.0
    local_tokens: int = 0
    cloud_tokens: int = 0

class Validation(Contract):
    dag_is_valid: bool
    action_schema_valid: bool
    used_forbidden_action: bool

class PlanRequest(Contract):
    user_goal: str
    current_context: dict[str, Any]
    available_tools: list[dict[str, Any]] = Field(default_factory=list)
    optional_constraints: dict[str, Any] = Field(default_factory=dict)

class PlanResult(Contract):
    final_answer: str
    action_plan: ActionPlan
    subtask_trace: list[SubtaskTrace] = Field(default_factory=list)
    dag_edges: list[list[int]] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    routing_stats: RoutingStats
    validation: Validation

from typing import Annotated, Literal, Union
from pydantic import TypeAdapter

class CaseMetadata(Contract):
    intentional_failure: bool = False
    intentional_failure_reason: str | None = None

class CaseBase(Contract):
    id: str
    metadata: CaseMetadata = Field(default_factory=CaseMetadata)

class RetrievalCase(CaseBase):
    type: Literal["retrieval"]
    query: str
    expected_concepts: list[str]
    metrics: list[str] = Field(default_factory=list)

class SlangCase(CaseBase):
    type: Literal["slang_mapping"]
    query: str
    expected_slang: str
    expected_meaning: str
    expected_concepts: list[str] = Field(default_factory=list)

class MemoryEvent(Contract):
    turn: int
    event: str
    reference_time: str
    tags: list[str] = Field(default_factory=list)

class MemoryCase(CaseBase):
    type: Literal["temporal_memory"]
    events: list[MemoryEvent]
    query: str
    expected_memory_hits: list[int] = Field(default_factory=list)
    expected_causal_chain: list[str] = Field(default_factory=list)

class PlanningCase(CaseBase):
    type: Literal["planning"]
    goal: str
    state_file: str
    expected_actions: list[str] = Field(default_factory=list)
    forbidden_actions: list[str] = Field(default_factory=list)
    expected_reasons: list[str] = Field(default_factory=list)

Case = Annotated[
    Union[RetrievalCase, SlangCase, MemoryCase, PlanningCase],
    Field(discriminator="type"),
]
CASE_ADAPTER: TypeAdapter = TypeAdapter(Case)

def parse_case(data: dict) -> Case:
    return CASE_ADAPTER.validate_python(data)

# --- loose base for payloads we don't fully own (state + external envelopes) ---
class Loose(BaseModel):
    model_config = ConfigDict(extra="allow")

# --- game contracts ---
class Budget(Loose):
    weekly_balance: int = 0
    gold_reserves: int = 0
    credit_limit: int = 0
    tax_level: str = ""

class Politics(Loose):
    radicals: int = 0
    loyalists: int = 0

class Market(Loose):
    shortages: list[str] = Field(default_factory=list)
    mapi: float = 0.0

class Construction(Loose):
    sectors: int = 0
    weekly_cost: int = 0

class Laws(Loose):
    taxation: str = ""
    economy: str = ""

class ActionSpec(Contract):
    action_id: str
    args_schema: dict[str, Any] = Field(default_factory=dict)
    preconditions: list[str] = Field(default_factory=list)
    predicted_effects: list[str] = Field(default_factory=list)
    risk_tags: list[str] = Field(default_factory=list)

class StateSnapshot(Loose):
    country: str = ""
    date: str = ""
    budget: Budget = Field(default_factory=Budget)
    politics: Politics = Field(default_factory=Politics)
    construction: Construction = Field(default_factory=Construction)
    market: Market = Field(default_factory=Market)
    laws: Laws = Field(default_factory=Laws)
    available_actions: list[ActionSpec] = Field(default_factory=list)

class ActionEffect(Contract):
    legal: bool
    predicted_state_diff: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)

class VerifyResult(Contract):
    action_legality_rate: float
    forbidden_action_violation: bool
    missing_expected_actions: list[str] = Field(default_factory=list)
    matched_expected_reasons: list[str] = Field(default_factory=list)
    passed: bool

# --- memory contracts ---
class EpisodeWrite(Contract):
    name: str
    episode_body: str
    group_id: str
    source: str = "text"
    source_description: str = "vic3-agent turn summary"
    reference_time: str
    previous_episode_uuids: list[str] = Field(default_factory=list)
    saga: str | None = None
    saga_previous_episode_uuid: str | None = None

class EpisodeAck(Contract):
    status: str
    message: str = ""
    group_id: str

class Episode(Contract):
    uuid: str
    name: str
    episode_body: str
    group_id: str
    reference_time: str

class MemoryFact(Loose):
    uuid: str = ""
    fact: str = ""
    group_id: str = ""

class MemoryResult(Loose):
    facts: list[MemoryFact] = Field(default_factory=list)
    nodes: list[Any] = Field(default_factory=list)
    causal_chain_summary: str = ""

# --- rag contracts ---
class RagResult(Loose):
    summary_terms: list[str] = Field(default_factory=list)
    official_context: list[Any] = Field(default_factory=list)
    player_context: list[Any] = Field(default_factory=list)
    evidence_quotes: list[Any] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    wiki_block_ids: list[str] = Field(default_factory=list)
    normalized_concepts: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

class ConceptResult(Loose):
    normalized_concepts: list[str] = Field(default_factory=list)
    summary: str = ""
    warnings: list[str] = Field(default_factory=list)

# --- trace + results ---
class ToolCall(Contract):
    tool_call_id: str
    tool: str
    started_at: str
    ended_at: str
    args: dict[str, Any] = Field(default_factory=dict)
    result_summary: dict[str, Any] = Field(default_factory=dict)
    status: str            # "ok" | "error"
    error: str | None = None
    latency_ms: float = 0.0

class RunTrace(Contract):
    case_id: str
    run_id: str
    user_goal: str = ""
    retrieval: dict[str, Any] = Field(default_factory=dict)
    memory_hits: dict[str, Any] = Field(default_factory=dict)
    subtasks: list[dict[str, Any]] = Field(default_factory=list)
    dag_edges: list[list[int]] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    routing: dict[str, Any] = Field(default_factory=dict)
    action_plan: dict[str, Any] = Field(default_factory=dict)
    verification: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)

class ScoreOutput(Contract):
    passed: bool
    score: float
    metrics: dict[str, float] = Field(default_factory=dict)
    reason: str | None = None

class CaseResult(Contract):
    case_id: str
    type: str
    passed: bool
    score: float
    metrics: dict[str, float] = Field(default_factory=dict)
    reason: str | None = None
    trace_ref: str
    error: str | None = None

class RunResult(Contract):
    case_id: str
    run_id: str
    rag_result: RagResult | None = None
    concept_result: ConceptResult | None = None
    memory_result: MemoryResult | None = None
    plan_result: PlanResult | None = None
    verify_result: VerifyResult | None = None
    trace: RunTrace

class RunSummary(Contract):
    run_id: str
    started_at: str
    ended_at: str
    case_count: int
    pass_count: int
    fail_count: int
    error_count: int
    metrics: dict[str, float] = Field(default_factory=dict)
