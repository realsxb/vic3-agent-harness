# vic3_agent/tools/memory_tools.py
from __future__ import annotations
from vic3_agent.runtime.models import Contract, EpisodeWrite, EpisodeAck, MemoryResult
from vic3_agent.tools.base import BaseTool

class SearchIn(Contract):
    query: str
    group_ids: list[str]
    max_facts: int = 10
    include_nodes: bool = True
    valid_at_after: str | None = None
    valid_at_before: str | None = None

class MemoryWriteEpisodeTool(BaseTool):
    name, description = "memory.write_episode", "Write an episode to temporal memory"
    input_model, output_model = EpisodeWrite, EpisodeAck
    def __init__(self, client): self.client = client
    async def _execute(self, args, ctx):
        return await self.client.write_episode(args)

class MemorySearchTool(BaseTool):
    name, description = "memory.search", "Search temporal memory facts"
    input_model, output_model = SearchIn, MemoryResult
    def __init__(self, client): self.client = client
    async def _execute(self, args, ctx):
        return await self.client.search_memory(args.query, args.group_ids, args.max_facts,
                                               args.include_nodes, args.valid_at_after, args.valid_at_before)
