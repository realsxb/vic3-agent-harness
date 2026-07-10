import os, sys, subprocess

def _run(repo_root, out_dir, suite, planner, run_id="dot_run"):
    cmd = [sys.executable, str(repo_root / "scripts" / "run_benchmark.py"),
           "--suite", suite, "--planner", planner, "--run-id", run_id,
           "--base-dir", str(repo_root), "--out-dir", str(out_dir), "--deterministic"]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    return subprocess.run(cmd, capture_output=True, text=True, cwd=str(repo_root), env=env)

def test_smoke_dot_with_dot_planner_all_pass(repo_root, tmp_path):
    r = _run(repo_root, tmp_path / "o", "smoke_dot", "dot")
    assert r.returncode == 0, r.stderr
    assert "cases=3 pass=3 fail=0 error=0" in r.stdout

def test_smoke_dot_is_byte_identical_across_reruns(repo_root, tmp_path):
    a = _run(repo_root, tmp_path / "a", "smoke_dot", "dot")
    b = _run(repo_root, tmp_path / "b", "smoke_dot", "dot")
    assert a.returncode == 0 and b.returncode == 0
    assert (tmp_path / "a" / "dot_run" / "cases.jsonl").read_bytes() == \
           (tmp_path / "b" / "dot_run" / "cases.jsonl").read_bytes()
    ta = sorted((tmp_path / "a" / "dot_run" / "traces").glob("*.json"))
    tb = sorted((tmp_path / "b" / "dot_run" / "traces").glob("*.json"))
    assert [p.read_bytes() for p in ta] == [p.read_bytes() for p in tb]

def test_existing_smoke_under_dot_reproduces_counts(repo_root, tmp_path):
    # The real DoT runtime reproduces the canonical outcomes: qing + prussia_growth pass,
    # coal_fail fails; non-planning cases are unaffected by --planner. Net 5 pass / 4 fail.
    r = _run(repo_root, tmp_path / "o", "smoke", "dot")
    assert r.returncode == 0, r.stderr
    assert "cases=9 pass=5 fail=4 error=0" in r.stdout
