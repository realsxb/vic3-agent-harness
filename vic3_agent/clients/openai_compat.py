"""Shared OpenAI-compatible ModelClient base (lazy openai). Real backends only — gated."""
import time


class ModelClientError(Exception):
    """A real model client failed (missing openai, API error, etc.) — fail-clear, no silent fallback."""


class OpenAICompatibleClient:
    def __init__(self, base_url, api_key, model, timeout=180.0):
        self._base_url, self._api_key, self._model = base_url, api_key, model
        self._timeout = float(timeout)
        self._client = None

    def _ensure_client(self):
        if self._client is None:
            try:
                import openai
            except Exception as e:
                raise ModelClientError(f"openai not available: {e}") from e
            self._client = openai.AsyncOpenAI(
                base_url=self._base_url, api_key=self._api_key, timeout=self._timeout)
        return self._client

    @staticmethod
    def _strip_meta(messages: list[dict]) -> list[dict]:
        return [{k: v for k, v in m.items() if k != "meta"} for m in messages]

    @staticmethod
    def _text_from(resp) -> str:
        return resp.choices[0].message.content or ""

    @staticmethod
    def _usage_from(resp, latency_ms: float) -> dict:
        u = getattr(resp, "usage", None)
        return {"prompt_tokens": int(getattr(u, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(u, "completion_tokens", 0) or 0),
                "latency_ms": latency_ms}

    async def generate(self, messages: list[dict], temperature: float = 0.0):
        client = self._ensure_client()
        sent = self._strip_meta(messages)
        t0 = time.monotonic()
        try:
            resp = await client.chat.completions.create(
                model=self._model, messages=sent, temperature=temperature)
        except Exception as e:
            raise ModelClientError(f"{type(e).__name__}: {e}") from e
        latency_ms = round((time.monotonic() - t0) * 1000.0, 6)
        return self._text_from(resp), self._usage_from(resp, latency_ms)
