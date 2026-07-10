import os, sys, subprocess, tomllib
from pathlib import Path

def test_default_install_has_no_openai_or_torch(repo_root):
    data = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    deps = " ".join(data["project"]["dependencies"]).lower()
    assert "openai" not in deps and "torch" not in deps
    extras = data["project"].get("optional-dependencies", {})
    all_extra_deps = " ".join(d for v in extras.values() for d in v).lower()
    assert "torch" not in all_extra_deps

def test_offline_path_imports_no_openai_or_torch(repo_root):
    code = (
        "import sys; "
        "import vic3_agent.eval.harness, vic3_agent.runtime.dot_planner, "
        "vic3_agent.runtime.router, vic3_agent.clients.fake_model, "
        "vic3_agent.eval.router_report, vic3_agent.eval.runner_support, "
        "vic3_agent.clients.sp5_config; "
        "assert 'openai' not in sys.modules, 'openai imported on offline path'; "
        "assert 'torch' not in sys.modules, 'torch imported on offline path'; "
        "print('CLEAN')")
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert "CLEAN" in r.stdout
