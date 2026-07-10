# tests/clients/test_fake_graphiti.py
import sys
from vic3_agent.clients.mcp_stdio import McpStdioClient

def _client(repo_root):
    fake = str(repo_root / "tests" / "_fakes" / "fake_graphiti_server.py")
    return McpStdioClient(sys.executable, [fake])

def test_initialize_and_list(repo_root):
    c = _client(repo_root)
    try:
        c.start(); info = c.initialize()
        assert info["serverInfo"]["name"] == "Graphiti Agent Memory"
        assert c.server_protocol == "2024-11-05"      # negotiated proto accepted (§4 generalization)
        assert {t["name"] for t in c.list_tools()} == {
            "add_memory", "search_memory_facts", "get_episodes", "search_nodes", "get_status"}
    finally:
        c.close()

def test_union_wrapped_but_get_status_flat(repo_root):   # req 4
    c = _client(repo_root)
    try:
        c.start(); c.initialize()
        add = c.call_tool("add_memory", {"name": "t", "episode_body": "b", "group_id": "g"})
        assert "result" in add and "message" in add["result"]     # Union -> {"result": ...}
        st = c.call_tool("get_status", {})
        assert st.get("status") == "ok" and "result" not in st     # non-Union -> FLAT
    finally:
        c.close()

def test_get_episodes_reveals_one_per_call(repo_root):
    c = _client(repo_root)
    try:
        c.start(); c.initialize()
        for i in range(3):
            c.call_tool("add_memory", {"name": f"t{i}", "episode_body": f"b{i}", "group_id": "g"})
        counts = [len(c.call_tool("get_episodes", {"group_ids": ["g"], "max_episodes": 100})["result"]["episodes"])
                  for _ in range(3)]
        assert counts == [1, 2, 3]      # at most one pending->processed per call
    finally:
        c.close()
