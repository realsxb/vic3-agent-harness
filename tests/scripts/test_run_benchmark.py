# tests/scripts/test_run_benchmark.py
import importlib.util

def _load_cli(repo_root):
    spec = importlib.util.spec_from_file_location("run_benchmark", repo_root / "scripts" / "run_benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def test_load_suite_counts(repo_root):
    cases = _load_cli(repo_root).load_suite(repo_root, "smoke")
    assert len(cases) == 9   # 3 planning + 2 retrieval + 2 slang + 2 memory

def test_build_factories_deterministic(repo_root):
    from vic3_agent.runtime.run_context import FixedClock, CounterIdFactory
    cf, iff = _load_cli(repo_root).build_factories(True)
    assert isinstance(cf(), FixedClock) and isinstance(iff(), CounterIdFactory)
