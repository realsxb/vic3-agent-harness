# tests/clients/test_mcp_stdio.py
import sys
import pytest
from vic3_agent.clients.mcp_stdio import McpStdioClient, McpError, McpUnavailable, McpTimeout

def _client(repo_root, timeout=10.0):
    fake = str(repo_root / "tests" / "_fakes" / "fake_mcp_server.py")
    return McpStdioClient(sys.executable, [fake], timeout=timeout)

def test_handshake_and_list_tools(repo_root):
    c = _client(repo_root)
    try:
        c.start(); info = c.initialize()
        assert info["serverInfo"]["name"] == "vic3-graphrag"
        names = {t["name"] for t in c.list_tools()}
        assert names == {"concept.lookup", "concept.search", "concept.get", "rag.retrieve", "rag.explain"}
    finally:
        c.close()

def test_call_tool_returns_structured_content(repo_root):
    c = _client(repo_root)
    try:
        c.start(); c.initialize()
        sc = c.call_tool("rag.explain", {"query": "economic vampire"})
        assert sc["status"] == "ok" and "summary_terms" in sc["result"]
    finally:
        c.close()

@pytest.mark.parametrize("mode", ["tool_error", "is_error", "missing_sc"])
def test_error_branches_raise_mcperror(repo_root, mode):
    c = _client(repo_root)
    try:
        c.start(); c.initialize()
        with pytest.raises(McpError):
            c.call_tool("rag.explain", {"query": "q", "_mode": mode})
    finally:
        c.close()

def test_id_mismatch_on_stray_line(repo_root):
    c = _client(repo_root)
    try:
        c.start(); c.initialize()
        with pytest.raises(McpError):
            c.call_tool("rag.explain", {"query": "q", "_mode": "stray"})
    finally:
        c.close()

def test_timeout(repo_root):
    c = _client(repo_root, timeout=0.5)
    try:
        c.start(); c.initialize()
        with pytest.raises(McpTimeout):
            c.call_tool("rag.explain", {"query": "q", "_mode": "delay"})
    finally:
        c.close()

def test_unavailable_on_bogus_command():
    c = McpStdioClient("/nonexistent/python", ["/nonexistent/script.py"], timeout=2.0)
    with pytest.raises(McpUnavailable):
        c.start(); c.initialize()
