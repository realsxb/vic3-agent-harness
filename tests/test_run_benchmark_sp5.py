import json, os, sys, subprocess

def _run(repo_root, out_dir, extra, run_id="rbsp5"):
    cmd = [sys.executable, str(repo_root / "scripts" / "run_benchmark.py"),
           "--suite", "smoke_dot", "--planner", "dot", "--run-id", run_id,
           "--base-dir", str(repo_root), "--out-dir", str(out_dir), "--deterministic"] + extra
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    return subprocess.run(cmd, capture_output=True, text=True, cwd=str(repo_root), env=env)

def test_router_always_slm_is_live_and_routes_all_slm(repo_root, tmp_path):
    r = _run(repo_root, tmp_path / "o", ["--router", "always_slm", "--model", "fake"])
    assert r.returncode == 0, r.stderr
    assert "cases=3 pass=3 fail=0 error=0" in r.stdout
    traces = sorted((tmp_path / "o" / "rbsp5" / "traces").glob("*.json"))
    ratios = []
    for tp in traces:
        trace = json.loads(tp.read_text(encoding="utf-8"))
        for tc in trace["tool_calls"]:
            if tc["tool"] == "dot.plan_and_execute":
                ratios.append(tc["result_summary"]["routing_stats"]["slm_route_ratio"])
    assert ratios and all(rr == 1.0 for rr in ratios)

def test_model_real_fail_clear_without_key(repo_root, tmp_path):
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    env.pop("DEEPSEEK_API_KEY", None)
    cmd = [sys.executable, str(repo_root / "scripts" / "run_benchmark.py"),
           "--suite", "smoke_dot", "--planner", "dot", "--router", "heuristic", "--model", "real",
           "--run-id", "real", "--base-dir", str(repo_root), "--out-dir", str(tmp_path / "o"), "--deterministic"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(repo_root), env=env)
    assert r.returncode == 2
    assert "DEEPSEEK_API_KEY" in r.stderr
