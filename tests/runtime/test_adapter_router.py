import importlib.util
import pytest
from vic3_agent.runtime.router import AdapterMLPRouter, AdapterUnavailable

_HAS_TORCH = importlib.util.find_spec("torch") is not None

def test_inputs_builder_extracts_three_strings():
    sub = {"goal": "G", "type": "analysis", "title": "T", "description": "D",
           "all_subtasks": [{"title": "a", "description": "x"}, {"title": "b", "description": "y"}],
           "now_subtask": {"title": "T", "description": "D"}}
    problem, allsub, now = AdapterMLPRouter._inputs(sub)
    assert problem == "G"
    assert "a: x" in allsub and "b: y" in allsub
    assert now == "T"

def test_probe_never_reports_checkpoint_missing_before_torch_and_path():
    r = AdapterMLPRouter(checkpoint_path="/nonexistent/adapter_all.pt", adapterqwen3_path="/nonexistent")
    with pytest.raises(AdapterUnavailable) as ei:
        r.probe()
    assert ei.value.reason in ("torch_unavailable", "adapterqwen3_path_unavailable")
    assert ei.value.reason != "checkpoint_missing"

@pytest.mark.skipif(_HAS_TORCH, reason="asserts the no-torch offline-default reason specifically")
def test_probe_without_torch_is_torch_unavailable():
    r = AdapterMLPRouter(checkpoint_path="/nonexistent/adapter_all.pt", adapterqwen3_path="/nonexistent")
    with pytest.raises(AdapterUnavailable) as ei:
        r.probe()
    assert ei.value.reason == "torch_unavailable"
