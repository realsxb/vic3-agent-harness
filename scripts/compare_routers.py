#!/usr/bin/env python
"""Run the same suite once per router and write a cross-router comparison report (spec 8)."""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vic3_agent.eval.harness import BenchmarkHarness
from vic3_agent.eval.report import ReportWriter
from vic3_agent.eval.router_report import aggregate_router, skip_row, write_report
from vic3_agent.eval.runner_support import load_suite, build_factories, build_router
from vic3_agent.runtime.router import AdapterUnavailable


async def _amain(args) -> int:
    base = Path(args.base_dir).resolve()
    out_root = Path(args.out_dir) / args.run_id
    clock_factory, id_factory_factory = build_factories(args.deterministic)

    if args.model == "real":
        from vic3_agent.clients.sp5_config import build_composite_model
        model, reason = build_composite_model()
        if model is None:
            print(f"--model real: {reason}", file=sys.stderr)
            return 2
        make_model = lambda: model
    else:
        from vic3_agent.clients.fake_model import FakeModelClient
        make_model = lambda: FakeModelClient(base / "datasets/fixtures/dot")

    rows = []
    for name in [r.strip() for r in args.routers.split(",") if r.strip()]:
        router = build_router(name, base)
        if name == "adapter":
            try:
                router.probe()
            except AdapterUnavailable as exc:
                rows.append(skip_row(name, exc.reason))
                continue
        rdir = out_root / name
        writer = ReportWriter(rdir)
        harness = BenchmarkHarness(base, clock_factory, id_factory_factory,
                                   planner="dot", dot_model=make_model(), dot_router=router)
        await harness.run_suite(load_suite(base, args.suite), name, writer)
        rows.append(aggregate_router(name, rdir))

    write_report(rows, out_root)
    print(f"router_comparison written to {out_root}/router_comparison.json (rows={len(rows)})")
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="smoke_dot", choices=["smoke", "full", "smoke_dot"])
    p.add_argument("--planner", default="dot", choices=["dot"])
    p.add_argument("--routers", default="always_slm,always_llm,heuristic,adapter")
    p.add_argument("--model", default="fake", choices=["fake", "real"])
    p.add_argument("--run-id", default="compare")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--base-dir", default=".")
    p.add_argument("--deterministic", action="store_true")
    raise SystemExit(asyncio.run(_amain(p.parse_args())))


if __name__ == "__main__":
    main()
