# tests/scripts/test_smoke_graphrag.py
import asyncio, importlib.util, sys

def _load(repo_root):
    spec = importlib.util.spec_from_file_location("smoke_graphrag", repo_root / "scripts" / "smoke_graphrag.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def test_skip_when_no_config(repo_root, monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("VIC3_GRAPHRAG_PYTHON", raising=False)
    monkeypatch.delenv("VIC3_GRAPHRAG_SCRIPT", raising=False)
    rc = asyncio.run(_load(repo_root)._amain(str(tmp_path)))   # tmp_path has no configs/ -> SKIP
    assert rc == 0 and "GRAPHRAG SMOKE SKIP" in capsys.readouterr().out

def test_pass_against_fake_server(repo_root, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("VIC3_GRAPHRAG_PYTHON", sys.executable)
    monkeypatch.setenv("VIC3_GRAPHRAG_SCRIPT", str(repo_root / "tests" / "_fakes" / "fake_mcp_server.py"))
    monkeypatch.delenv("VIC3_GRAPHRAG_ARGS", raising=False)
    rc = asyncio.run(_load(repo_root)._amain(str(tmp_path)))
    assert rc == 0
    assert "GRAPHRAG SMOKE PASS" in capsys.readouterr().out
    assert (tmp_path / "results" / "graphrag_smoke" / "sample.json").exists()
