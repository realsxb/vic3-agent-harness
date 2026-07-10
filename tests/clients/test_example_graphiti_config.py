# tests/clients/test_example_graphiti_config.py
import json

def test_graphiti_example_is_template_only(repo_root):
    cfg = json.loads((repo_root / "configs" / "mcp_graphiti.example.json").read_text(encoding="utf-8"))
    assert "abs/path" in cfg["python"] and "abs/path" in cfg["script"]   # placeholder, fails validation
    assert cfg["args"] == ["--transport", "stdio"]

def test_gitignore_has_graphiti_config(repo_root):
    assert "configs/mcp_graphiti.json" in (repo_root / ".gitignore").read_text(encoding="utf-8")
