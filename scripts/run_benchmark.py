# scripts/run_benchmark.py
from __future__ import annotations
import argparse, asyncio, json, sys
from datetime import datetime, timezone
from pathlib import Path
from vic3_agent.runtime.run_context import SystemClock, UuidFactory, FixedClock, CounterIdFactory
from vic3_agent.runtime.models import parse_case
from vic3_agent.eval.harness import BenchmarkHarness
from vic3_agent.eval.report import ReportWriter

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

async def _amain(args) -> int:
    base = Path(args.base_dir).resolve()
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    clock_factory, id_factory_factory = build_factories(args.deterministic)
    graphrag = None
    if args.graphrag == "real":
        from vic3_agent.clients.graphrag_config import resolve_launch_spec
        from vic3_agent.clients.mcp_graphrag import MCPGraphRAGClient
        res = resolve_launch_spec(base)
        if res.spec is None:
            print(f"--graphrag real: {res.reason}", file=sys.stderr)
            return 2                                  # clear failure; NO silent fallback to mock
        graphrag = MCPGraphRAGClient(res.spec)
    graphiti = None
    if args.graphiti == "real":
        from vic3_agent.clients.graphiti_config import resolve_launch_spec as _resolve_graphiti
        from vic3_agent.clients.graphiti_mcp import GraphitiMcpClient
        gres = _resolve_graphiti(base)
        if gres.spec is None:
            print(f"--graphiti real: {gres.reason}", file=sys.stderr)
            return 2                                   # clear failure; NO silent fallback to mock
        kw = {}
        if gres.spec.timeout is not None: kw["timeout"] = gres.spec.timeout
        if gres.spec.drain_timeout is not None: kw["drain_timeout"] = gres.spec.drain_timeout
        if gres.spec.drain_poll is not None: kw["drain_poll_interval"] = gres.spec.drain_poll
        graphiti = GraphitiMcpClient(gres.spec, **kw)
    dot_model = dot_router = None
    if args.planner == "dot":
        from vic3_agent.eval.runner_support import build_router
        dot_router = build_router(args.router, base)
        if args.model == "real":
            from vic3_agent.clients.sp5_config import build_composite_model
            dot_model, reason = build_composite_model()
            if dot_model is None:
                print(f"--model real: {reason}", file=sys.stderr)
                return 2
        else:
            from vic3_agent.clients.fake_model import FakeModelClient
            dot_model = FakeModelClient(base / "datasets/fixtures/dot")
    harness = BenchmarkHarness(base, clock_factory, id_factory_factory, graphrag=graphrag,
                               graphiti=graphiti, planner=args.planner,
                               dot_model=dot_model, dot_router=dot_router)
    writer = ReportWriter(Path(args.out_dir) / run_id)
    try:
        summary = await harness.run_suite(load_suite(base, args.suite), run_id, writer)
    finally:
        for client in (graphrag, graphiti):
            if client is not None:
                await client.aclose()
    print(f"run_id={run_id} cases={summary.case_count} pass={summary.pass_count} "
          f"fail={summary.fail_count} error={summary.error_count}")
    return 0

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="smoke", choices=["smoke", "full", "smoke_dot"])
    p.add_argument("--planner", default="stub", choices=["stub", "dot"])
    p.add_argument("--router", default="heuristic",
                   choices=["heuristic", "always_slm", "always_llm", "adapter"])  # recorded; no-op in SP1
    p.add_argument("--model", default="fake", choices=["fake", "real"])
    p.add_argument("--run-id", default=None)
    p.add_argument("--out-dir", default="results")
    p.add_argument("--base-dir", default=".")
    p.add_argument("--graphrag", default="mock", choices=["mock", "real"])  # default mock; real never falls back
    p.add_argument("--graphiti", default="mock", choices=["mock", "real"])
    p.add_argument("--deterministic", action="store_true",
                   help="FixedClock+CounterIdFactory for byte-stable artifacts")
    raise SystemExit(asyncio.run(_amain(p.parse_args())))

if __name__ == "__main__":
    main()
