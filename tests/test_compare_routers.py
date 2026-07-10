import json, os, sys, subprocess

def _run(repo_root, out_dir, run_id="cmp"):
    cmd = [sys.executable, str(repo_root / "scripts" / "compare_routers.py"),
           "--suite", "smoke_dot", "--planner", "dot",
           "--routers", "always_slm,always_llm,heuristic,adapter",
           "--model", "fake", "--run-id", run_id,
           "--base-dir", str(repo_root), "--out-dir", str(out_dir), "--deterministic"]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    return subprocess.run(cmd, capture_output=True, text=True, cwd=str(repo_root), env=env)

def test_compare_routers_fake_distinct_ratios_and_adapter_skip(repo_root, tmp_path):
    r = _run(repo_root, tmp_path / "o")
    assert r.returncode == 0, r.stderr
    rows = json.loads((tmp_path / "o" / "cmp" / "router_comparison.json").read_text(encoding="utf-8"))
    by = {x["router"]: x for x in rows}
    assert set(by) == {"always_slm", "always_llm", "heuristic", "adapter"}
    assert by["adapter"]["skip"] is True
    assert by["adapter"]["reason"] in ("torch_unavailable", "adapterqwen3_path_unavailable")
    assert by["adapter"]["reason"] != "checkpoint_missing"
    assert by["always_slm"]["slm_route_ratio"] == 1.0
    assert by["always_llm"]["slm_route_ratio"] == 0.0
    assert 0.0 < by["heuristic"]["slm_route_ratio"] < 1.0
    assert by["always_slm"]["cloud_tokens"] == 0
    assert (tmp_path / "o" / "cmp" / "router_comparison.md").exists()
