# tests/scripts/test_smoke_graphiti.py
import asyncio, importlib.util, sys

def _load(repo_root):
    spec = importlib.util.spec_from_file_location("smoke_graphiti", repo_root / "scripts" / "smoke_graphiti.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def test_skip_when_no_config(repo_root, monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("VIC3_GRAPHITI_PYTHON", raising=False)
    monkeypatch.delenv("VIC3_GRAPHITI_SCRIPT", raising=False)
    rc = asyncio.run(_load(repo_root)._amain(str(tmp_path)))
    assert rc == 0 and "GRAPHITI SMOKE SKIP" in capsys.readouterr().out

def test_pass_against_fake(repo_root, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("VIC3_GRAPHITI_PYTHON", sys.executable)
    monkeypatch.setenv("VIC3_GRAPHITI_SCRIPT", str(repo_root / "tests" / "_fakes" / "fake_graphiti_server.py"))
    monkeypatch.setenv("VIC3_GRAPHITI_DRAIN_POLL", "0.001")
    monkeypatch.delenv("VIC3_GRAPHITI_ARGS", raising=False)
    rc = asyncio.run(_load(repo_root)._amain(str(tmp_path)))
    assert rc == 0
    assert "GRAPHITI SMOKE PASS" in capsys.readouterr().out
    assert (tmp_path / "results" / "graphiti_smoke" / "sample.json").exists()
