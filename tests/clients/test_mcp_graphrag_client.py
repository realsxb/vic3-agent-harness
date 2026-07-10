# tests/clients/test_mcp_graphrag_client.py
import asyncio, sys
from vic3_agent.clients.graphrag_config import LaunchSpec
from vic3_agent.clients.mcp_graphrag import MCPGraphRAGClient
from vic3_agent.clients import mcp_stdio

def _spec(repo_root):
    fake = str(repo_root / "tests" / "_fakes" / "fake_mcp_server.py")
    return LaunchSpec(python=sys.executable, script=fake, args=[], cwd=None, env={})

async def test_explain_retrieve_lookup_normalized(repo_root):
    c = MCPGraphRAGClient(_spec(repo_root))
    try:
        assert (await c.explain("economic vampire")).normalized_concepts == ["economic vampire"]
        assert (await c.retrieve("economic vampire")).normalized_concepts == ["economic vampire"]
        assert (await c.lookup("LF")).normalized_concepts == ["Laissez-Faire"]
    finally:
        await c.aclose()

async def test_lazy_init_once_and_serialized(repo_root, monkeypatch):
    calls = {"start": 0}
    orig = mcp_stdio.McpStdioClient.start
    monkeypatch.setattr(mcp_stdio.McpStdioClient, "start",
                        lambda self: (calls.__setitem__("start", calls["start"] + 1), orig(self))[1])
    c = MCPGraphRAGClient(_spec(repo_root))
    try:
        await asyncio.gather(*[c.explain("economic vampire") for _ in range(5)])
        assert calls["start"] == 1            # lazy-init exactly once under the lock
    finally:
        await c.aclose()

async def test_synthesis_fallback_no_deadlock(repo_root, monkeypatch):
    seen = []
    orig = mcp_stdio.McpStdioClient.call_tool
    monkeypatch.setattr(mcp_stdio.McpStdioClient, "call_tool",
                        lambda self, name, args: (seen.append(name), orig(self, name, args))[1])
    c = MCPGraphRAGClient(_spec(repo_root))
    try:
        r = await c.explain("needs_fallback")    # fake returns empty summary_terms -> fallback to rag.retrieve
        assert r.normalized_concepts == ["economic vampire"]
        assert seen == ["rag.explain", "rag.retrieve"]   # exactly two calls, no deadlock
    finally:
        await c.aclose()

async def test_aclose_idempotent_and_terminates(repo_root):
    c = MCPGraphRAGClient(_spec(repo_root))
    await c.explain("economic vampire")
    proc = c._client._proc
    await c.aclose()
    assert proc.poll() is not None             # subprocess terminated
    await c.aclose()                           # second close is a no-op (no raise)
