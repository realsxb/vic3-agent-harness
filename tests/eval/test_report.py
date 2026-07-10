# tests/eval/test_report.py
import json
from vic3_agent.runtime.models import CaseResult, RunSummary, RunTrace
from vic3_agent.eval.report import ReportWriter

def _cr(cid="a"):
    return CaseResult(case_id=cid, type="retrieval", passed=False, score=0.3333333333,
                      metrics={"concept_hit_rate": 0.3333333333}, reason="x",
                      trace_ref=f"traces/{cid}.json", error=None)

def test_writes_files_and_rounds_floats(tmp_path):
    w = ReportWriter(tmp_path)
    w.write_case(_cr("a"))
    rel = w.write_trace(RunTrace(case_id="a", run_id="r"))
    w.write_summary(RunSummary(run_id="r", started_at="t0", ended_at="t1",
        case_count=1, pass_count=0, fail_count=1, error_count=0, metrics={"concept_hit_rate": 0.3333333333}))
    assert rel == "traces/a.json"
    lines = (tmp_path / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["case_id"] == "a"
    assert "0.333333" in (tmp_path / "summary.json").read_text(encoding="utf-8")
    assert (tmp_path / "traces" / "a.json").exists()

def test_rerun_truncates_cases_jsonl(tmp_path):
    ReportWriter(tmp_path).write_case(_cr("a"))
    ReportWriter(tmp_path).write_case(_cr("b"))  # fresh writer truncates
    assert len((tmp_path / "cases.jsonl").read_text(encoding="utf-8").splitlines()) == 1

def test_byte_identical_writes(tmp_path):
    w1 = ReportWriter(tmp_path / "r1"); w1.write_case(_cr("a"))
    w2 = ReportWriter(tmp_path / "r2"); w2.write_case(_cr("a"))
    assert (tmp_path / "r1" / "cases.jsonl").read_bytes() == (tmp_path / "r2" / "cases.jsonl").read_bytes()
