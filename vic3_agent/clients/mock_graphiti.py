# vic3_agent/clients/mock_graphiti.py
from __future__ import annotations
from pathlib import Path
from vic3_agent.clients.fixtures import FixtureResolver
from vic3_agent.runtime.models import EpisodeWrite, EpisodeAck, Episode, MemoryResult

class MockGraphitiClient:
    def __init__(self, memory_index: Path):
        self._fx = FixtureResolver(memory_index)
        self._store: dict[str, list[Episode]] = {}
        self._n = 0

    async def write_episode(self, episode: EpisodeWrite) -> EpisodeAck:
        self._n += 1
        ep = Episode(uuid=f"ep-{self._n:04d}", name=episode.name,
                     episode_body=episode.episode_body, group_id=episode.group_id,
                     reference_time=episode.reference_time)
        self._store.setdefault(episode.group_id, []).append(ep)
        return EpisodeAck(status="queued", message="Episode queued", group_id=episode.group_id)

    async def search_memory(self, query: str, group_ids: list[str], max_facts: int = 10,
                            include_nodes: bool = True, valid_at_after: str | None = None,
                            valid_at_before: str | None = None) -> MemoryResult:
        result = MemoryResult.model_validate(self._fx.resolve(query))
        gids = set(group_ids)
        result.facts = [f for f in result.facts if f.group_id in gids][:max_facts]
        if not result.facts:
            result.causal_chain_summary = ""
        return result

    async def get_recent_episodes(self, group_id: str, last_n: int = 10) -> list[Episode]:
        return list(self._store.get(group_id, []))[-last_n:]
