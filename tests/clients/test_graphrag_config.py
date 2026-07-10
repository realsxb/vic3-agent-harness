# tests/clients/test_graphrag_config.py
import json, sys
from pathlib import Path
from vic3_agent.clients.graphrag_config import resolve_launch_spec, _validate

def test_env_valid(monkeypatch, tmp_path):
    script = tmp_path / "srv.py"; script.write_text("x=1\n")
    monkeypatch.setenv("VIC3_GRAPHRAG_PYTHON", sys.executable)
    monkeypatch.setenv("VIC3_GRAPHRAG_SCRIPT", str(script))
    monkeypatch.setenv("VIC3_GRAPHRAG_ARGS", "--force-jsonl")
    monkeypatch.delenv("VIC3_GRAPHRAG_CWD", raising=False)
    res = resolve_launch_spec(tmp_path)
    assert res.spec is not None and res.source == "env"
    assert Path(res.spec.python).is_file() and res.spec.args == ["--force-jsonl"]

def test_env_missing_one_var_unresolved(monkeypatch, tmp_path):
    monkeypatch.setenv("VIC3_GRAPHRAG_PYTHON", sys.executable)
    monkeypatch.delenv("VIC3_GRAPHRAG_SCRIPT", raising=False)
    res = resolve_launch_spec(tmp_path)
    assert res.spec is None and res.reason

def test_config_json_valid(monkeypatch, tmp_path):
    monkeypatch.delenv("VIC3_GRAPHRAG_PYTHON", raising=False)
    monkeypatch.delenv("VIC3_GRAPHRAG_SCRIPT", raising=False)
    script = tmp_path / "srv.py"; script.write_text("x=1\n")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "mcp_graphrag.json").write_text(
        json.dumps({"python": sys.executable, "script": str(script), "args": ["--force-jsonl"]}))
    res = resolve_launch_spec(tmp_path)
    assert res.spec is not None and res.source == "config"

def test_example_placeholder_never_resolves(repo_root):
    cfg = json.loads((repo_root / "configs" / "mcp_graphrag.example.json").read_text(encoding="utf-8"))
    assert _validate(cfg["python"], cfg["script"], cfg.get("args"), None, {}, "config").spec is None
