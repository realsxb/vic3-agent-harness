"""Route generate() to sub-clients by messages[0]['meta']['route'] (spec 4.4)."""
from vic3_agent.clients.openai_compat import ModelClientError


class CompositeModelClient:
    def __init__(self, slm, llm):
        self.slm, self.llm = slm, llm

    async def generate(self, messages: list[dict], temperature: float = 0.0):
        route = messages[0].get("meta", {}).get("route", "LLM")   # missing/unknown -> LLM
        client = self.slm if route == "SLM" else self.llm
        if client is None:
            raise ModelClientError(f"no model client configured for route {route!r}")
        return await client.generate(messages, temperature)
