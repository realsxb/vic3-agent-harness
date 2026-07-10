import json
from vic3_agent.eval.router_report import aggregate_router, skip_row, write_report

def _write_run(tmp_path, router, cases):
    d = tmp_path / router
    (d / "traces").mkdir(parents=True)
    with (d / "cases.jsonl").open("w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps({"case_id": c["id"], "type": "planning", "passed": c["passed"],
                                 "score": 1.0, "metrics": {}, "reason": None,
                                 "trace_ref": f"traces/{c['id']}.json", "error": None}) + "\n")
            trace = {"case_id": c["id"], "run_id": "r", "tool_calls": [
                {"tool_call_id": "id-1", "tool": "dot.plan_and_execute",
                 "started_at": "", "ended_at": "", "args": {},
                 "result_summary": {"routing_stats": c["rs"]},
                 "status": "ok", "error": None, "latency_ms": c["lat"]}]}
            (d / "traces" / f"{c['id']}.json").write_text(json.dumps(trace), encoding="utf-8")
    return d

def test_aggregate_router_sums_routing_stats_and_latency(tmp_path):
    d = _write_run(tmp_path, "always_slm", [
        {"id": "a", "passed": True, "rs": {"slm_count": 2, "llm_count": 0, "local_tokens": 30, "cloud_tokens": 45}, "lat": 10.0},
        {"id": "b", "passed": False, "rs": {"slm_count": 1, "llm_count": 2, "local_tokens": 15, "cloud_tokens": 60}, "lat": 20.0}])
    row = aggregate_router("always_slm", d)
    assert row["pass"] == 1 and row["fail"] == 1 and row["error"] == 0
    # slm=2+1=3, llm=0+2=2, total=5  ->  ratios 3/5 and 2/5
    assert row["slm_route_ratio"] == round(3 / 5, 6) and row["llm_route_ratio"] == round(2 / 5, 6)
    assert row["local_tokens"] == 45 and row["cloud_tokens"] == 105
    assert row["latency_ms_total"] == 30.0 and row["latency_ms_mean"] == 15.0
    assert row["skip"] is None

def test_skip_row_is_report_level_only():
    r = skip_row("adapter", "torch_unavailable")
    assert r["router"] == "adapter" and r["skip"] is True and r["reason"] == "torch_unavailable"
    assert r["pass"] is None and r["slm_route_ratio"] is None

def test_write_report_is_stable_and_has_both_rows(tmp_path):
    rows = [skip_row("adapter", "torch_unavailable"),
            aggregate_router("heuristic", _write_run(tmp_path, "heuristic",
                [{"id": "a", "passed": True, "rs": {"slm_count": 1, "llm_count": 0, "local_tokens": 0, "cloud_tokens": 0}, "lat": 1.0}]))]
    write_report(rows, tmp_path / "out")
    j = json.loads((tmp_path / "out" / "router_comparison.json").read_text(encoding="utf-8"))
    by = {r["router"]: r for r in j}
    assert by["adapter"]["skip"] is True and by["adapter"]["reason"] == "torch_unavailable"
    md = (tmp_path / "out" / "router_comparison.md").read_text(encoding="utf-8")
    assert "adapter" in md and "skip" in md and "heuristic" in md
    write_report(rows, tmp_path / "out2")
    assert (tmp_path / "out" / "router_comparison.json").read_bytes() == \
           (tmp_path / "out2" / "router_comparison.json").read_bytes()
