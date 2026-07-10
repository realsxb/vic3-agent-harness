# tests/test_acceptance.py
import json, os, subprocess, sys

def _run(repo_root, out_dir, run_id="acc_run", deterministic=True):
    cmd = [sys.executable, str(repo_root / "scripts" / "run_benchmark.py"),
           "--suite", "smoke", "--router", "heuristic",
           "--run-id", run_id, "--base-dir", str(repo_root), "--out-dir", str(out_dir)]
    if deterministic:
        cmd.append("--deterministic")
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    return subprocess.run(cmd, capture_output=True, text=True, cwd=str(repo_root), env=env)

def test_smoke_runs_clean_with_designed_failures(repo_root, tmp_path):
    proc = _run(repo_root, tmp_path / "out")
    assert proc.returncode == 0, proc.stderr
    run_dir = tmp_path / "out" / "acc_run"
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["error_count"] == 0
    assert summary["pass_count"] > 0
    assert summary["fail_count"] > 0
    assert summary["case_count"] == 9
    for line in (run_dir / "cases.jsonl").read_text(encoding="utf-8").splitlines():
        cr = json.loads(line)
        assert (run_dir / cr["trace_ref"]).exists()
        if not cr["passed"] and cr["error"] is None:
            assert cr["reason"]

def test_bare_acceptance_command_runs_clean(repo_root, tmp_path):
    # the spec's headline command (non-deterministic ids/clock) still produces valid artifacts
    proc = _run(repo_root, tmp_path / "out2", run_id="bare", deterministic=False)
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "out2" / "bare" / "summary.json").exists()

def test_reproducible_byte_identical(repo_root, tmp_path):
    p1, p2 = _run(repo_root, tmp_path / "a"), _run(repo_root, tmp_path / "b")
    assert p1.returncode == 0 and p2.returncode == 0
    assert (tmp_path / "a" / "acc_run" / "cases.jsonl").read_bytes() == \
           (tmp_path / "b" / "acc_run" / "cases.jsonl").read_bytes()
    ta = sorted((tmp_path / "a" / "acc_run" / "traces").glob("*.json"))
    tb = sorted((tmp_path / "b" / "acc_run" / "traces").glob("*.json"))
    assert [p.read_bytes() for p in ta] == [p.read_bytes() for p in tb]
