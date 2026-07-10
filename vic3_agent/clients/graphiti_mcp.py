# vic3_agent/clients/graphiti_mcp.py
from __future__ import annotations
from vic3_agent.runtime.models import EpisodeAck, MemoryResult, Episode

def normalize_add(payload: dict, group_id: str) -> EpisodeAck:
    # real add_memory payload = {"message": "...queued..."} (no status) -> synthesize status="queued"
    return EpisodeAck(status="queued", message=payload.get("message", ""), group_id=group_id)

def normalize_facts(payload: dict) -> MemoryResult:
    # facts = EdgeResult dicts; MemoryFact reads uuid/fact/group_id (extras tolerated, model is extra="allow").
    # causal_chain_summary stays "" — Graphiti produces none; scorer uses the facts path (no pseudo-summary).
    facts = [f for f in (payload.get("facts") or []) if isinstance(f, dict)]
    return MemoryResult(facts=facts, nodes=[], causal_chain_summary="")

def normalize_episodes(payload: dict) -> list[Episode]:
    out: list[Episode] = []
    for ep in (payload.get("episodes") or []):
        if isinstance(ep, dict):
            out.append(Episode(uuid=ep.get("uuid", ""), name=ep.get("name", ""),
                               episode_body=ep.get("content", ""), group_id=ep.get("group_id", ""),
                               reference_time=ep.get("created_at") or ""))   # ingestion time; not the event time
    return out

import asyncio, time
from vic3_agent.clients.mcp_stdio import McpStdioClient, McpError
from vic3_agent.clients.graphiti_config import LaunchSpec


class GraphitiDrainTimeout(McpError):
    """A group's queued episodes did not finish processing within drain_timeout."""

class GraphitiMcpClient:
    """Real GraphitiClient over ONE lazy persistent stdio connection. Drain-then-search."""
    def __init__(self, launch: LaunchSpec, timeout: float | None = None,
                 drain_timeout: float = 60.0, drain_poll_interval: float = 1.0):
        self._launch = launch
        self._timeout = timeout if timeout is not None else (launch.timeout or 30.0)
        self._drain_timeout = drain_timeout
        self._drain_poll = drain_poll_interval
        self._client: McpStdioClient | None = None
        self._lock = asyncio.Lock()
        self._queued: dict[str, int] = {}
        self._baseline: dict[str, int] = {}

    async def _call(self, name: str, args: dict) -> dict:
        async with self._lock:                          # single lock; never held across a public method
            if self._client is None:
                self._client = McpStdioClient(self._launch.python, [self._launch.script, *self._launch.args],
                    cwd=self._launch.cwd, env=self._launch.env, timeout=self._timeout)
                self._client.start(); self._client.initialize()
            sc = await asyncio.to_thread(self._client.call_tool, name, args)
        payload = sc.get("result", sc)                  # unwrap Union wrapper; flat for get_status
        if isinstance(payload, dict) and payload.get("error"):
            raise McpError(f"graphiti tool error: {payload['error']}")   # NOT silently swallowed
        return payload

    async def _episodes(self, gid: str, max_episodes: int) -> list:
        return (await self._call("get_episodes", {"group_ids": [gid], "max_episodes": max_episodes})).get("episodes") or []

    async def write_episode(self, ep) -> "EpisodeAck":
        gid = ep.group_id
        if gid not in self._baseline:                                   # capture baseline once, BEFORE add
            self._baseline[gid] = len(await self._episodes(gid, 1000))
        payload = await self._call("add_memory", {
            "name": ep.name, "episode_body": ep.episode_body, "group_id": gid,
            "source": ep.source, "source_description": ep.source_description,
            "reference_time": ep.reference_time, "previous_episode_uuids": ep.previous_episode_uuids,
            "saga": ep.saga, "saga_previous_episode_uuid": ep.saga_previous_episode_uuid})
        self._queued[gid] = self._queued.get(gid, 0) + 1
        return normalize_add(payload, gid)

    async def _drain(self, gid: str) -> None:
        if self._queued.get(gid, 0) == 0:               # no queued writes (incl. "__decoy__") -> no poll
            return
        target = self._baseline.get(gid, 0) + self._queued[gid]
        drain_max = max(target + 50, 1000)
        deadline = time.monotonic() + self._drain_timeout
        while True:
            processed = len(await self._episodes(gid, drain_max))
            if processed >= target:
                return
            if time.monotonic() >= deadline:            # checked BEFORE sleeping
                raise GraphitiDrainTimeout(f"group {gid!r} not drained in {self._drain_timeout}s "
                                           f"({processed}/{target})")
            await asyncio.sleep(self._drain_poll)       # fixed interval (no backoff)

    async def search_memory(self, query, group_ids, max_facts=10, include_nodes=True,
                            valid_at_after=None, valid_at_before=None) -> "MemoryResult":
        for gid in group_ids:
            await self._drain(gid)
        args = {"query": query, "group_ids": group_ids, "max_facts": max_facts}
        if valid_at_after is not None: args["valid_at_after"] = valid_at_after
        if valid_at_before is not None: args["valid_at_before"] = valid_at_before
        return normalize_facts(await self._call("search_memory_facts", args))   # include_nodes -> NO search_nodes call

    async def get_recent_episodes(self, group_id, last_n=10) -> "list[Episode]":
        return normalize_episodes(await self._call("get_episodes", {"group_ids": [group_id], "max_episodes": last_n}))

    # concrete-only helpers (not on the port) — smoke command
    async def search_nodes(self, query, group_ids):
        return await self._call("search_nodes", {"query": query, "group_ids": group_ids})
    async def get_status(self):
        return await self._call("get_status", {})       # flat payload (non-Union)

    async def aclose(self):
        async with self._lock:
            if self._client is not None:
                self._client.close(); self._client = None

    async def __aenter__(self): return self
    async def __aexit__(self, *exc): await self.aclose()
