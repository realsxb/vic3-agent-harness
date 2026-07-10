from vic3_agent.clients.sp5_config import adapter_paths, resolve_models

def test_adapter_paths_default():
    aq, ckpt = adapter_paths()
    assert aq.endswith("adapterQWEN3")
    assert ckpt.endswith("adapter_all.pt")

def test_adapter_paths_env_override(monkeypatch):
    monkeypatch.setenv("VIC3_ADAPTERQWEN3_PATH", "/x/aq")
    monkeypatch.setenv("VIC3_ADAPTER_CHECKPOINT", "/x/ckpt.pt")
    aq, ckpt = adapter_paths()
    assert aq == "/x/aq" and ckpt == "/x/ckpt.pt"

def test_resolve_models_fail_clear_without_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    res = resolve_models()
    assert res.spec is None and "DEEPSEEK_API_KEY" in res.reason

def test_resolve_models_uses_adapterqwen3_env_names(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    monkeypatch.setenv("QWEN_OPENAI_BASE_URL", "http://q/v1")
    monkeypatch.setenv("QWEN_OPENAI_MODEL", "qw-x")
    monkeypatch.setenv("SILICONFLOW_BASE_URL", "http://sf/v1")
    monkeypatch.setenv("DEEPSEEK_MODEL", "ds-x")
    res = resolve_models()
    assert res.spec is not None
    assert res.spec.qwen["base_url"] == "http://q/v1" and res.spec.qwen["model"] == "qw-x"
    assert res.spec.deepseek["base_url"] == "http://sf/v1" and res.spec.deepseek["model"] == "ds-x"
    assert res.spec.deepseek["api_key"] == "k"
