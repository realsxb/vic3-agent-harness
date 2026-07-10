import importlib.util, os
import pytest

_HAS_OPENAI = importlib.util.find_spec("openai") is not None
_HAS_TORCH = importlib.util.find_spec("torch") is not None
_HAS_DS_KEY = bool(os.environ.get("DEEPSEEK_API_KEY"))
_HAS_QWEN = bool(os.environ.get("QWEN_OPENAI_BASE_URL"))
_HAS_AQ = bool(os.environ.get("VIC3_ADAPTERQWEN3_PATH"))

@pytest.mark.skipif(not (_HAS_OPENAI and _HAS_DS_KEY), reason="needs openai + DEEPSEEK_API_KEY")
async def test_real_deepseek_generate():
    from vic3_agent.clients.deepseek_client import DeepSeekClient
    text, usage = await DeepSeekClient().generate(
        [{"role": "user", "content": "Reply with the single word: ok", "meta": {"stage": "x"}}])
    assert isinstance(text, str)
    assert {"prompt_tokens", "completion_tokens", "latency_ms"} <= set(usage)

@pytest.mark.skipif(not (_HAS_OPENAI and _HAS_QWEN), reason="needs openai + a reachable Qwen vLLM endpoint")
async def test_real_qwen_generate():
    from vic3_agent.clients.qwen_client import QwenClient
    text, usage = await QwenClient().generate([{"role": "user", "content": "Reply: ok"}])
    assert isinstance(text, str) and "latency_ms" in usage

@pytest.mark.skipif(not (_HAS_TORCH and _HAS_AQ), reason="needs torch + adapterQWEN3 + Qwen embedding (GPU)")
def test_real_adapter_probe_and_route():
    from vic3_agent.clients.sp5_config import build_adapter_router
    r = build_adapter_router(None)
    r.probe()
    out = r.route({"goal": "stabilize the budget", "type": "analysis", "title": "analyze",
                   "description": "look at deficit",
                   "all_subtasks": [{"title": "analyze", "description": "look at deficit"}],
                   "now_subtask": {"title": "analyze", "description": "look at deficit"}})
    assert out in ("SLM", "LLM")
