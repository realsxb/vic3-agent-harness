# tests/clients/test_example_config.py
import json

def test_example_config_is_template_only(repo_root):
    cfg = json.loads((repo_root / "configs" / "mcp_graphrag.example.json").read_text(encoding="utf-8"))
    # placeholder paths that DO NOT exist (so the resolver never launches the example)
    assert not (repo_root / cfg["python"]).exists() and "abs/path" in cfg["python"]
    assert "abs/path" in cfg["script"]
    assert isinstance(cfg.get("args"), list)

def test_gitignore_excludes_local_config_and_results(repo_root):
    gi = (repo_root / ".gitignore").read_text(encoding="utf-8")
    assert "configs/mcp_graphrag.json" in gi
    assert "results/" in gi
