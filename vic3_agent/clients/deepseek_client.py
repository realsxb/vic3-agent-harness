"""Cloud DeepSeek LLM via SiliconFlow OpenAI-compatible API (adapterQWEN3 env names). Gated."""
import os
from vic3_agent.clients.openai_compat import OpenAICompatibleClient


class DeepSeekClient(OpenAICompatibleClient):
    def __init__(self, base_url=None, model=None, api_key=None, timeout=None):
        super().__init__(
            base_url=base_url or os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"),
            api_key=api_key or os.environ.get("DEEPSEEK_API_KEY", ""),
            model=model or os.environ.get("DEEPSEEK_MODEL", "deepseek-ai/DeepSeek-V4-Flash"),
            timeout=float(timeout if timeout is not None else os.environ.get("DEEPSEEK_REQUEST_TIMEOUT", "180")))
