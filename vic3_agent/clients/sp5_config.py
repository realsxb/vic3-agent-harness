"""SP5 model + adapter launch-spec resolver (env-first; adapterQWEN3 env names; fail-clear)."""
import os
from dataclasses import dataclass
from pathlib import Path


def _default_adapterqwen3_path() -> str:
    return str(Path.home() / "adapterQWEN3")


def adapter_paths(base=None) -> tuple[str, str]:
    aq = os.environ.get("VIC3_ADAPTERQWEN3_PATH", _default_adapterqwen3_path())
    ckpt = os.environ.get("VIC3_ADAPTER_CHECKPOINT", str(Path(aq) / "models" / "adapter_all.pt"))
    return aq, ckpt


def build_adapter_router(base=None):
    from vic3_agent.runtime.router import AdapterMLPRouter
    aq, ckpt = adapter_paths(base)
    return AdapterMLPRouter(checkpoint_path=ckpt, adapterqwen3_path=aq)


@dataclass
class ModelSpec:
    qwen: dict
    deepseek: dict


@dataclass
class ModelResult:
    spec: "ModelSpec | None"
    reason: "str | None"


def resolve_models() -> ModelResult:
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        return ModelResult(None, "DEEPSEEK_API_KEY is not set (export it to use --model real)")
    qwen = {
        "base_url": os.environ.get("QWEN_OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
        "model": os.environ.get("QWEN_OPENAI_MODEL", "qwen-local"),
        "api_key": os.environ.get("QWEN_OPENAI_API_KEY", "EMPTY"),
        "timeout": float(os.environ.get("QWEN_OPENAI_TIMEOUT", "180")),
    }
    deepseek = {
        "base_url": os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"),
        "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-ai/DeepSeek-V4-Flash"),
        "api_key": key,
        "timeout": float(os.environ.get("DEEPSEEK_REQUEST_TIMEOUT", "180")),
    }
    return ModelResult(ModelSpec(qwen=qwen, deepseek=deepseek), None)


def build_composite_model():
    res = resolve_models()
    if res.spec is None:
        return None, res.reason
    from vic3_agent.clients.qwen_client import QwenClient
    from vic3_agent.clients.deepseek_client import DeepSeekClient
    from vic3_agent.clients.composite_model import CompositeModelClient
    return CompositeModelClient(QwenClient(**res.spec.qwen), DeepSeekClient(**res.spec.deepseek)), None
