# tests/clients/test_graphiti_config.py
import json, sys
from vic3_agent.clients.graphiti_config import resolve_launch_spec, _validate

def test_env_valid_with_drain_knobs(monkeypatch, tmp_path):
    script = tmp_path / "srv.py"; script.write_text("x=1\n")
    monkeypatch.setenv("VIC3_GRAPHITI_PYTHON", sys.executable)
    monkeypatch.setenv("VIC3_GRAPHITI_SCRIPT", str(script))
    monkeypatch.setenv("VIC3_GRAPHITI_ARGS", "--transport stdio")
    monkeypatch.setenv("VIC3_GRAPHITI_TIMEOUT", "11")
    monkeypatch.setenv("VIC3_GRAPHITI_DRAIN_TIMEOUT", "5")
    monkeypatch.setenv("VIC3_GRAPHITI_DRAIN_POLL", "0.1")
    monkeypatch.setenv("VIC3_GRAPHITI_ENV", json.dumps({"OPENAI_API_KEY": "x"}))
    monkeypatch.delenv("VIC3_GRAPHITI_CWD", raising=False)
    res = resolve_launch_spec(tmp_path)
    assert res.spec is not None and res.source == "env"
    assert res.spec.args == ["--transport", "stdio"]
    assert res.spec.timeout == 11.0
    assert res.spec.drain_timeout == 5.0 and res.spec.drain_poll == 0.1
    assert res.spec.env == {"OPENAI_API_KEY": "x"}

def test_missing_var_unresolved(monkeypatch, tmp_path):
    monkeypatch.setenv("VIC3_GRAPHITI_PYTHON", sys.executable)
    monkeypatch.delenv("VIC3_GRAPHITI_SCRIPT", raising=False)
    res = resolve_launch_spec(tmp_path)
    assert res.spec is None and res.reason

def test_config_json(monkeypatch, tmp_path):
    monkeypatch.delenv("VIC3_GRAPHITI_PYTHON", raising=False)
    monkeypatch.delenv("VIC3_GRAPHITI_SCRIPT", raising=False)
    script = tmp_path / "srv.py"; script.write_text("x=1\n")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "mcp_graphiti.json").write_text(json.dumps(
        {"python": sys.executable, "script": str(script), "args": ["--transport", "stdio"],
         "timeout": 17, "drain_timeout": 7}))
    res = resolve_launch_spec(tmp_path)
    assert res.spec is not None and res.source == "config" and res.spec.drain_timeout == 7.0
    assert res.spec.timeout == 17.0

def test_example_never_resolves(repo_root):
    cfg = json.loads((repo_root / "configs" / "mcp_graphiti.example.json").read_text(encoding="utf-8"))
    assert _validate(cfg["python"], cfg["script"], cfg.get("args"), None, {}, "config").spec is None
