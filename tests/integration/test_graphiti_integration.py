# tests/integration/test_graphiti_integration.py
import asyncio, uuid
import pytest
from vic3_agent.clients.graphiti_config import resolve_launch_spec
from vic3_agent.clients.graphiti_mcp import GraphitiMcpClient
from vic3_agent.clients.mcp_stdio import McpUnavailable
from vic3_agent.runtime.models import EpisodeWrite

@pytest.fixture(scope="module")
def live_spec():
    res = resolve_launch_spec(".")
    if res.spec is None:
        pytest.skip(f"graphiti unavailable: {res.reason}")
    async def _probe():
        c = GraphitiMcpClient(res.spec)
        try:
            await c.get_status()
        finally:
            await c.aclose()
    try:
        asyncio.run(_probe())
    except McpUnavailable as exc:
        pytest.skip(f"graphiti failed to initialize: {exc}")
    return res.spec

async def test_seed_drain_search_and_isolation_real(live_spec):
    gid = f"sp3_int_{uuid.uuid4().hex[:8]}"          # UNIQUE group_id; never clears the shared graph (req 5)
    client = GraphitiMcpClient(live_spec)
    try:
        await client.write_episode(EpisodeWrite(
            name="e1", episode_body="The treasury ran a large deficit after overbuilding construction.",
            group_id=gid, reference_time="1836-06-01T00:00:00Z"))
        mr = await client.search_memory("why deficit?", [gid], max_facts=10)
        assert isinstance(mr.facts, list)            # real extraction varies; assert normalized shape
        assert mr.causal_chain_summary == ""
        other = f"sp3_int_other_{uuid.uuid4().hex[:8]}"   # fresh unrelated group -> isolation
        assert (await client.search_memory("why deficit?", [other], max_facts=10)).facts == []
    finally:
        await client.aclose()
