import importlib.util
from types import SimpleNamespace
import pytest
from vic3_agent.clients.openai_compat import OpenAICompatibleClient, ModelClientError

_HAS_OPENAI = importlib.util.find_spec("openai") is not None

def _resp(text, p, c):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=p, completion_tokens=c))

def test_strip_meta_removes_meta_keeps_role_content():
    msgs = [{"role": "system", "content": "c", "meta": {"stage": "decompose", "route": "LLM"}},
            {"role": "user", "content": "u"}]
    out = OpenAICompatibleClient._strip_meta(msgs)
    assert out == [{"role": "system", "content": "c"}, {"role": "user", "content": "u"}]
    assert all("meta" not in m for m in out)

def test_text_and_usage_extraction():
    r = _resp("hello", 12, 8)
    assert OpenAICompatibleClient._text_from(r) == "hello"
    assert OpenAICompatibleClient._usage_from(r, 5.0) == {
        "prompt_tokens": 12, "completion_tokens": 8, "latency_ms": 5.0}

def test_usage_handles_missing_usage_and_none_content():
    r = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))], usage=None)
    assert OpenAICompatibleClient._text_from(r) == ""
    assert OpenAICompatibleClient._usage_from(r, 1.0) == {
        "prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 1.0}

@pytest.mark.skipif(_HAS_OPENAI, reason="asserts fail-clear when openai is not installed")
def test_ensure_client_fail_clear_without_openai():
    c = OpenAICompatibleClient(base_url="http://x/v1", api_key="EMPTY", model="m")
    with pytest.raises(ModelClientError):
        c._ensure_client()
