"""Shared CLI helpers for run_benchmark + compare_routers (router dispatch, suite loading, factories)."""
import json
from datetime import datetime, timezone
from pathlib import Path
from vic3_agent.runtime.models import parse_case
from vic3_agent.runtime.run_context import FixedClock, CounterIdFactory, SystemClock, UuidFactory

SUITE_FILES = ["planning_cases.jsonl", "retrieval_cases.jsonl", "slang_cases.jsonl", "memory_cases.jsonl"]
_DET_START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def load_suite(base: Path, suite: str):
    cases, d = [], Path(base) / "datasets" / suite
    for name in SUITE_FILES:
        p = d / name
        if p.exists():
            cases += [parse_case(json.loads(l)) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return cases


def build_factories(deterministic: bool):
    if deterministic:
        return (lambda: FixedClock(_DET_START)), CounterIdFactory
    return SystemClock, UuidFactory


def build_router(name: str, base=None):
    from vic3_agent.runtime.router import HeuristicRouter, AlwaysSLM, AlwaysLLM
    if name == "heuristic":
        return HeuristicRouter()
    if name == "always_slm":
        return AlwaysSLM()
    if name == "always_llm":
        return AlwaysLLM()
    if name == "adapter":
        from vic3_agent.clients.sp5_config import build_adapter_router
        return build_adapter_router(base)
    raise ValueError(f"unknown router: {name!r}")
