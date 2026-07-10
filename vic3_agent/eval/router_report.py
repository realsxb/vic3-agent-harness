"""Aggregate per-router metrics from a benchmark run dir into a comparison report (spec 8)."""
import json
from pathlib import Path

_COLS = ["router", "pass", "fail", "error", "slm_route_ratio", "llm_route_ratio",
         "local_tokens", "cloud_tokens", "latency_ms_total", "latency_ms_mean", "reason"]


def aggregate_router(router_name: str, run_dir) -> dict:
    run_dir = Path(run_dir)
    cases = [json.loads(l) for l in (run_dir / "cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    p = sum(1 for c in cases if c["passed"] and c["error"] is None)
    f = sum(1 for c in cases if not c["passed"] and c["error"] is None)
    e = sum(1 for c in cases if c["error"] is not None)
    slm = llm = local = cloud = 0
    latencies = []
    for c in cases:
        tr = run_dir / c["trace_ref"]
        if not tr.exists():
            continue
        trace = json.loads(tr.read_text(encoding="utf-8"))
        for tc in trace.get("tool_calls", []):
            if tc.get("tool") != "dot.plan_and_execute":
                continue
            rs = (tc.get("result_summary") or {}).get("routing_stats", {})
            slm += rs.get("slm_count", 0)
            llm += rs.get("llm_count", 0)
            local += rs.get("local_tokens", 0)
            cloud += rs.get("cloud_tokens", 0)
            latencies.append(tc.get("latency_ms", 0.0))
    total = slm + llm
    lat_total = round(sum(latencies), 6)
    lat_mean = round(lat_total / len(latencies), 6) if latencies else 0.0
    return {"router": router_name, "skip": None, "reason": None,
            "pass": p, "fail": f, "error": e,
            "slm_route_ratio": round(slm / total, 6) if total else 0.0,
            "llm_route_ratio": round(llm / total, 6) if total else 0.0,
            "local_tokens": local, "cloud_tokens": cloud,
            "latency_ms_total": lat_total, "latency_ms_mean": lat_mean}


def skip_row(router_name: str, reason: str) -> dict:
    return {"router": router_name, "skip": True, "reason": reason,
            "pass": None, "fail": None, "error": None,
            "slm_route_ratio": None, "llm_route_ratio": None,
            "local_tokens": None, "cloud_tokens": None,
            "latency_ms_total": None, "latency_ms_mean": None}


def to_markdown(rows: list[dict]) -> str:
    lines = ["| " + " | ".join(_COLS) + " |", "| " + " | ".join("---" for _ in _COLS) + " |"]
    for r in sorted(rows, key=lambda x: x["router"]):
        cells = []
        for col in _COLS:
            v = r.get(col)
            if r.get("skip") and col not in ("router", "reason"):
                v = "skip"
            cells.append("" if v is None else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_report(rows: list[dict], out_dir) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_sorted = sorted(rows, key=lambda x: x["router"])
    (out_dir / "router_comparison.json").write_text(
        json.dumps(rows_sorted, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "router_comparison.md").write_text(to_markdown(rows_sorted), encoding="utf-8")
