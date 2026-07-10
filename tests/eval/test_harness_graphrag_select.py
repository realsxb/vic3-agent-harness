# tests/eval/test_harness_graphrag_select.py
import asyncio, importlib.util
from datetime import datetime, timezone
from vic3_agent.eval.harness import BenchmarkHarness
from vic3_agent.runtime.run_context import FixedClock, CounterIdFactory
from vic3_agent.clients.mock_graphrag import MockGraphRAGClient

START = datetime(2026, 1, 1, tzinfo=timezone.utc)

def test_default_wires_mock(repo_root):
    h = BenchmarkHarness(repo_root, lambda: FixedClock(START), CounterIdFactory)
    assert isinstance(h.graphrag, MockGraphRAGClient)

def test_injected_client_is_used(repo_root):
    sentinel = object()
    h = BenchmarkHarness(repo_root, lambda: FixedClock(START), CounterIdFactory, graphrag=sentinel)
    assert h.graphrag is sentinel

def _load_cli(repo_root):
    spec = importlib.util.spec_from_file_location("run_benchmark", repo_root / "scripts" / "run_benchmark.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def test_real_without_config_exits_nonzero_no_fallback(repo_root, monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("VIC3_GRAPHRAG_PYTHON", raising=False)
    monkeypatch.delenv("VIC3_GRAPHRAG_SCRIPT", raising=False)
    cli = _load_cli(repo_root)
    class Args:
        suite, router, run_id = "smoke", "heuristic", "x"
        out_dir, base_dir = str(tmp_path), str(tmp_path)   # no configs/ here -> unresolved
        deterministic, graphrag = True, "real"
    rc = asyncio.run(cli._amain(Args()))
    assert rc == 2 and "graphrag real" in capsys.readouterr().err
