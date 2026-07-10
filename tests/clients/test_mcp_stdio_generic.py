# tests/clients/test_mcp_stdio_generic.py
import sys
import pytest
from vic3_agent.clients.mcp_stdio import McpStdioClient, McpUnavailable

def _write_fake(tmp_path, name, proto="2025-06-18"):
    s = tmp_path / "fake_named.py"
    s.write_text(
        "import json,sys\n"
        "for line in sys.stdin:\n"
        "    line=line.strip()\n"
        "    if not line: continue\n"
        "    m=json.loads(line); mid=m.get('id')\n"
        "    if m.get('method')=='initialize':\n"
        f"        sys.stdout.write(json.dumps({{'jsonrpc':'2.0','id':mid,'result':{{'protocolVersion':{proto!r},'capabilities':{{}},'serverInfo':{{'name':{name!r}}}}}}})+'\\n'); sys.stdout.flush()\n"
        "    elif mid is not None:\n"
        "        sys.stdout.write(json.dumps({'jsonrpc':'2.0','id':mid,'result':{}})+'\\n'); sys.stdout.flush()\n",
        encoding="utf-8")
    return s

def test_accepts_any_name_and_negotiated_proto(tmp_path):
    c = McpStdioClient(sys.executable, [str(_write_fake(tmp_path, "Graphiti Agent Memory", "2024-11-05"))])
    try:
        c.start(); info = c.initialize()
        assert info["serverInfo"]["name"] == "Graphiti Agent Memory"
        assert c.server_protocol == "2024-11-05"     # accepted, not asserted-equal to client proto
    finally:
        c.close()

def test_empty_server_name_raises(tmp_path):
    c = McpStdioClient(sys.executable, [str(_write_fake(tmp_path, ""))])
    with pytest.raises(McpUnavailable):
        c.start(); c.initialize()

def test_expected_name_mismatch_raises(tmp_path):
    c = McpStdioClient(sys.executable, [str(_write_fake(tmp_path, "X"))], expected_server_name="Y")
    with pytest.raises(McpUnavailable):
        c.start(); c.initialize()

def test_backward_compatible_vic3_graphrag(repo_root):
    fake = str(repo_root / "tests" / "_fakes" / "fake_mcp_server.py")
    c = McpStdioClient(sys.executable, [fake], expected_server_name="vic3-graphrag")
    try:
        c.start(); assert c.initialize()["serverInfo"]["name"] == "vic3-graphrag"
    finally:
        c.close()
