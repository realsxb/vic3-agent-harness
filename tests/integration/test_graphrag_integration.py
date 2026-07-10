# tests/integration/test_graphrag_integration.py
import asyncio, json
from datetime import datetime, timezone
import pytest
from vic3_agent.clients.graphrag_config import resolve_launch_spec
from vic3_agent.clients.mcp_graphrag import MCPGraphRAGClient
from vic3_agent.clients.mcp_stdio import McpUnavailable
from vic3_agent.runtime.run_context import FixedClock, CounterIdFactory
from vic3_agent.runtime.models import parse_case
from vic3_agent.eval.harness import BenchmarkHarness

START = datetime(2026, 1, 1, tzinfo=timezone.utc)

@pytest.fixture(scope="module")
def live_spec():
    res = resolve_launch_spec(".")
    if res.spec is None:
        pytest.skip(f"vic3-graphrag unavailable: {res.reason}")
    async def _probe():
        c = MCPGraphRAGClient(res.spec)
        try:
            await c.explain("economic vampire")
        finally:
            await c.aclose()
    try:
        asyncio.run(_probe())
    except McpUnavailable as exc:
        pytest.skip(f"vic3-graphrag failed to initialize: {exc}")
    return res.spec

async def test_explain_retrieve_lookup_real(live_spec):
    c = MCPGraphRAGClient(live_spec)
    try:
        assert (await c.explain("economic vampire")).normalized_concepts          # non-empty (fallback guarantees)
        assert isinstance((await c.retrieve("economic vampire")).normalized_concepts, list)
        assert (await c.lookup("LF")).normalized_concepts
    finally:
        await c.aclose()

async def test_retrieval_and_slang_case_end_to_end_real(live_spec, repo_root):
    # acceptance #4: real client's normalized outputs flow through the UNCHANGED harness + scorers
    client = MCPGraphRAGClient(live_spec)
    try:
        h = BenchmarkHarness(repo_root, lambda: FixedClock(START), CounterIdFactory, graphrag=client)
        cases = {}
        for name in ("retrieval_cases.jsonl", "slang_cases.jsonl"):
            for line in (repo_root / "datasets" / "smoke" / name).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    cc = parse_case(json.loads(line)); cases[cc.id] = cc
        for cid in ("rag_tax_001", "slang_eco_001"):
            res, trace = await h.run_case(cases[cid], "real_int")
            assert res.error is None     # scored from REAL outputs without a harness error (pass/fail is a baseline)
            assert any(tc.tool in ("rag.explain", "concept.lookup") for tc in trace.tool_calls)
    finally:
        await client.aclose()
