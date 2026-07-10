# tests/clients/test_graphiti_client.py
import sys
import pytest
from vic3_agent.clients.graphiti_config import LaunchSpec
from vic3_agent.clients.graphiti_mcp import GraphitiMcpClient, GraphitiDrainTimeout
from vic3_agent.clients.mcp_stdio import McpStdioClient, McpError
from vic3_agent.runtime.models import EpisodeWrite

def _spec(repo_root):
    fake = str(repo_root / "tests" / "_fakes" / "fake_graphiti_server.py")
    return LaunchSpec(python=sys.executable, script=fake, args=[], cwd=None, env={})

def _ew(gid, n, body):
    return EpisodeWrite(name=n, episode_body=body, group_id=gid, reference_time="1836-01-01T00:00:00Z")

async def test_seed_then_search_drains_and_returns_facts(repo_root, monkeypatch):
    seen = []
    orig = McpStdioClient.call_tool
    monkeypatch.setattr(McpStdioClient, "call_tool", lambda self, n, a: (seen.append(n), orig(self, n, a))[1])
    c = GraphitiMcpClient(_spec(repo_root), drain_poll_interval=0.001)
    try:
        for i in range(3):
            ack = await c.write_episode(_ew("g1", f"t{i}", f"body{i}"))
            assert ack.status == "queued"
        mr = await c.search_memory("q", ["g1"])
        assert {f.fact for f in mr.facts} == {"body0", "body1", "body2"}
        assert mr.causal_chain_summary == ""                  # req 8
        assert seen.count("get_episodes") >= 3                # drained over multiple polls (+baseline)
    finally:
        await c.aclose()

async def test_decoy_group_does_not_wait(repo_root, monkeypatch):
    seen = []
    orig = McpStdioClient.call_tool
    monkeypatch.setattr(McpStdioClient, "call_tool",
                        lambda self, n, a: (seen.append((n, tuple(a.get("group_ids", [])))), orig(self, n, a))[1])
    c = GraphitiMcpClient(_spec(repo_root))
    try:
        mr = await c.search_memory("q", ["__decoy__"])
        assert mr.facts == []
        assert not any(n == "get_episodes" and gids == ("__decoy__",) for (n, gids) in seen)  # no poll
    finally:
        await c.aclose()

async def test_more_than_10_events_drains(repo_root):
    c = GraphitiMcpClient(_spec(repo_root), drain_poll_interval=0.001)
    try:
        for i in range(12):
            await c.write_episode(_ew("gbig", f"t{i}", f"b{i}"))
        mr = await c.search_memory("q", ["gbig"])
        assert len(mr.facts) == 12                            # DRAIN_MAX target-relative, not capped at 10
    finally:
        await c.aclose()

async def test_drain_timeout_raises(repo_root):
    c = GraphitiMcpClient(_spec(repo_root), drain_timeout=0.05, drain_poll_interval=0.01)
    try:
        await c.write_episode(_ew("never_grp", "t", "b"))     # 'never' -> fake never processes
        with pytest.raises(GraphitiDrainTimeout):
            await c.search_memory("q", ["never_grp"])
    finally:
        await c.aclose()

async def test_tool_error_raises_mcperror(repo_root):         # req 2 (client level)
    c = GraphitiMcpClient(_spec(repo_root))
    try:
        with pytest.raises(McpError):
            await c.write_episode(_ew("g2", "ERR", "ERR"))    # 'ERR' -> fake ErrorResponse (not swallowed)
    finally:
        await c.aclose()

async def test_aclose_idempotent_and_terminates(repo_root):
    c = GraphitiMcpClient(_spec(repo_root))
    await c.write_episode(_ew("g3", "t", "b"))
    proc = c._client._proc
    await c.aclose(); assert proc.poll() is not None
    await c.aclose()                                          # no-op
