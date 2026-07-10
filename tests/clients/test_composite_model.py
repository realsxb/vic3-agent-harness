import pytest
from vic3_agent.clients.composite_model import CompositeModelClient
from vic3_agent.clients.openai_compat import ModelClientError

class _Fake:
    def __init__(self, tag): self.tag = tag; self.calls = 0
    async def generate(self, messages, temperature=0.0):
        self.calls += 1
        return f"{self.tag}-out", {"prompt_tokens": 1, "completion_tokens": 2, "latency_ms": 0.0}

def _msg(route=None):
    meta = {"stage": "solve", "goal": "g"}
    if route is not None:
        meta["route"] = route
    return [{"role": "system", "content": "c", "meta": meta}]

async def test_slm_route_dispatches_to_slm_with_usage_passthrough():
    slm, llm = _Fake("slm"), _Fake("llm")
    text, usage = await CompositeModelClient(slm, llm).generate(_msg("SLM"))
    assert text == "slm-out" and slm.calls == 1 and llm.calls == 0
    assert usage == {"prompt_tokens": 1, "completion_tokens": 2, "latency_ms": 0.0}

async def test_llm_route_dispatches_to_llm():
    slm, llm = _Fake("slm"), _Fake("llm")
    text, _ = await CompositeModelClient(slm, llm).generate(_msg("LLM"))
    assert text == "llm-out" and llm.calls == 1 and slm.calls == 0

async def test_missing_route_defaults_to_llm():
    slm, llm = _Fake("slm"), _Fake("llm")
    text, _ = await CompositeModelClient(slm, llm).generate(_msg(None))
    assert text == "llm-out" and llm.calls == 1 and slm.calls == 0

async def test_missing_subclient_fail_clear():
    with pytest.raises(ModelClientError):
        await CompositeModelClient(slm=None, llm=_Fake("llm")).generate(_msg("SLM"))
