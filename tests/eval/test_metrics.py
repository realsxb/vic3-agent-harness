from vic3_agent.runtime.models import CaseResult
from vic3_agent.eval.metrics import aggregate

def _cr(cid, passed, error=None, metrics=None):
    return CaseResult(case_id=cid, type="retrieval", passed=passed, score=0.0,
                      metrics=metrics or {}, reason=None if passed else "x",
                      trace_ref=f"traces/{cid}.json", error=error)

def test_counts_pass_fail_error():
    results = [_cr("a", True, metrics={"concept_hit_rate": 1.0}),
               _cr("b", False, metrics={"concept_hit_rate": 0.5}),
               _cr("c", False, error="boom")]
    s = aggregate("run1", "t0", "t1", results)
    assert (s.case_count, s.pass_count, s.fail_count, s.error_count) == (3, 1, 1, 1)
    assert s.metrics["concept_hit_rate"] == 0.75  # mean of 1.0 and 0.5

def test_empty_run():
    s = aggregate("run1", "t0", "t1", [])
    assert s.case_count == 0 and s.metrics == {}
