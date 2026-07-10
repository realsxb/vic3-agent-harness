from vic3_agent.clients.qwen_client import QwenClient
from vic3_agent.clients.deepseek_client import DeepSeekClient

def test_qwen_env_defaults(monkeypatch):
    for k in ("QWEN_OPENAI_BASE_URL", "QWEN_OPENAI_MODEL", "QWEN_OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    q = QwenClient()
    assert q._base_url == "http://127.0.0.1:8000/v1"
    assert q._model == "qwen-local" and q._api_key == "EMPTY"

def test_qwen_env_override(monkeypatch):
    monkeypatch.setenv("QWEN_OPENAI_BASE_URL", "http://q/v1")
    monkeypatch.setenv("QWEN_OPENAI_MODEL", "qw-x")
    q = QwenClient()
    assert q._base_url == "http://q/v1" and q._model == "qw-x"

def test_qwen_explicit_kwargs_override_env(monkeypatch):
    monkeypatch.setenv("QWEN_OPENAI_MODEL", "env-model")
    q = QwenClient(base_url="http://x/v1", model="explicit")
    assert q._base_url == "http://x/v1" and q._model == "explicit"

def test_deepseek_env_defaults(monkeypatch):
    for k in ("SILICONFLOW_BASE_URL", "DEEPSEEK_MODEL", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    d = DeepSeekClient()
    assert d._base_url == "https://api.siliconflow.cn/v1"
    assert d._model == "deepseek-ai/DeepSeek-V4-Flash"

def test_deepseek_reads_api_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "secret")
    assert DeepSeekClient()._api_key == "secret"
