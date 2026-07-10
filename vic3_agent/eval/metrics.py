# vic3_agent/eval/metrics.py
from __future__ import annotations
from collections import defaultdict
from vic3_agent.runtime.models import CaseResult, RunSummary

def aggregate(run_id: str, started_at: str, ended_at: str,
              results: list[CaseResult]) -> RunSummary:
    pass_count = sum(1 for r in results if r.passed and r.error is None)
    fail_count = sum(1 for r in results if not r.passed and r.error is None)
    error_count = sum(1 for r in results if r.error is not None)
    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for r in results:
        for k, v in r.metrics.items():
            sums[k] += v
            counts[k] += 1
    metrics = {k: round(sums[k] / counts[k], 6) for k in sorted(sums)}
    return RunSummary(run_id=run_id, started_at=started_at, ended_at=ended_at,
                      case_count=len(results), pass_count=pass_count,
                      fail_count=fail_count, error_count=error_count, metrics=metrics)
