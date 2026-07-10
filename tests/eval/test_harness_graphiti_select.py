# tests/eval/test_harness_graphiti_select.py
import asyncio, importlib.util, json, sys
from datetime import datetime, timezone
from vic3_agent.eval.harness import BenchmarkHarness
from vic3_agent.runtime.run_context import FixedClock, CounterIdFactory
from vic3_agent.clients.graphiti_config import LaunchSpec
from vic3_agent.clients.graphiti_mcp import GraphitiMcpClient
from vic3_agent.runtime.models import parse_case

START = datetime(2026, 1, 1, tzinfo=timezone.utc)
def _h(repo_root, **kw): return BenchmarkHarness(repo_root, lambda: FixedClock(START), CounterIdFactory, **kw)
def _spec(repo_root):
    return LaunchSpec(python=sys.executable,
                      script=str(repo_root / "tests" / "_fakes" / "fake_graphiti_server.py"),
                      args=[], cwd=None, env={})
def _mem(repo_root, cid):
    for line in (repo_root / "datasets/smoke/memory_cases.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            c = parse_case(json.loads(line))
            if c.id == cid: return c
    raise KeyError(cid)

def test_default_graphiti_is_none_per_case_mock(repo_root):
    assert _h(repo_root)._graphiti is None        # default -> per-case MockGraphitiClient in run_case

def test_injected_graphiti_stored(repo_root):
    sentinel = object()
    assert _h(repo_root, graphiti=sentinel)._graphiti is sentinel

async def test_end_to_end_temporal_memory_via_fake(repo_root):     # req 6 path (real client through harness)
    client = GraphitiMcpClient(_spec(repo_root), drain_poll_interval=0.001)
    try:
        res, trace = await _h(repo_root, graphiti=client).run_case(_mem(repo_root, "memory_001"), "g3e2e")
        assert res.error is None
        assert any(tc.tool == "memory.search" for tc in trace.tool_calls)
    finally:
        await client.aclose()

async def test_tool_error_becomes_case_error_outcome(repo_root):   # req 2 (harness level)
    client = GraphitiMcpClient(_spec(repo_root), drain_poll_interval=0.001)
    try:
        bad = parse_case({"id": "mem_err", "type": "temporal_memory", "query": "q",
            "events": [{"turn": 1, "event": "ERR", "reference_time": "1836-01-01T00:00:00Z"}],
            "expected_memory_hits": [1], "expected_causal_chain": ["x"]})
        res, _ = await _h(repo_root, graphiti=client).run_case(bad, "g3err")
        assert res.error is not None and res.passed is False       # NOT silent empty facts
    finally:
        await client.aclose()

def _cli(repo_root):
    spec = importlib.util.spec_from_file_location("run_benchmark", repo_root / "scripts" / "run_benchmark.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def test_graphiti_real_without_config_exits_nonzero(repo_root, monkeypatch, tmp_path, capsys):   # req 7
    monkeypatch.delenv("VIC3_GRAPHITI_PYTHON", raising=False)
    monkeypatch.delenv("VIC3_GRAPHITI_SCRIPT", raising=False)
    class Args:
        suite, router, run_id = "smoke", "heuristic", "x"
        out_dir, base_dir = str(tmp_path), str(tmp_path)
        deterministic, graphrag, graphiti = True, "mock", "real"
    rc = asyncio.run(_cli(repo_root)._amain(Args()))
    assert rc == 2 and "graphiti real" in capsys.readouterr().err
