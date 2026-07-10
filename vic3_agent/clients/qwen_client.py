"""Local Qwen SLM via vLLM OpenAI-compatible API (adapterQWEN3 env names). Gated."""
import os
from vic3_agent.clients.openai_compat import OpenAICompatibleClient, ModelClientError


class QwenClient(OpenAICompatibleClient):
    def __init__(self, base_url=None, model=None, api_key=None, timeout=None):
        super().__init__(
            base_url=base_url or os.environ.get("QWEN_OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
            api_key=api_key or os.environ.get("QWEN_OPENAI_API_KEY", "EMPTY"),
            model=model or os.environ.get("QWEN_OPENAI_MODEL", "qwen-local"),
            timeout=float(timeout if timeout is not None else os.environ.get("QWEN_OPENAI_TIMEOUT", "180")))

    async def embed(self, text: str) -> list[float]:
        """Generic vLLM /embeddings — NOT the AdapterMLP representation (spec 4.2/5.2)."""
        client = self._ensure_client()
        try:
            resp = await client.embeddings.create(model=self._model, input=text)
        except Exception as e:
            raise ModelClientError(f"{type(e).__name__}: {e}") from e
        return list(resp.data[0].embedding)
