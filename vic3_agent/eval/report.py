# vic3_agent/eval/report.py
from __future__ import annotations
import json
from pathlib import Path
from vic3_agent.runtime.models import CaseResult, RunSummary, RunTrace

def _round(o):
    if isinstance(o, float): return round(o, 6)
    if isinstance(o, dict): return {k: _round(v) for k, v in o.items()}
    if isinstance(o, list): return [_round(v) for v in o]
    return o

def _dumps(obj: dict) -> str:
    return json.dumps(_round(obj), sort_keys=True, ensure_ascii=False, separators=(", ", ": "))

class ReportWriter:
    def __init__(self, out_dir):
        self.out_dir = Path(out_dir)
        self.traces_dir = self.out_dir / "traces"
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "cases.jsonl").write_text("", encoding="utf-8")  # truncate on (re)run

    def write_case(self, result: CaseResult) -> None:
        with (self.out_dir / "cases.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(_dumps(result.model_dump()) + "\n")

    def write_trace(self, trace: RunTrace) -> str:
        rel = f"traces/{trace.case_id}.json"
        (self.out_dir / rel).write_text(_dumps(trace.model_dump()), encoding="utf-8")
        return rel

    def write_summary(self, summary: RunSummary) -> None:
        (self.out_dir / "summary.json").write_text(_dumps(summary.model_dump()), encoding="utf-8")
