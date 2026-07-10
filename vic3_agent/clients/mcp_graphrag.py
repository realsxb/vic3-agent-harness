# vic3_agent/clients/mcp_graphrag.py
from __future__ import annotations
from vic3_agent.runtime.models import RagResult, ConceptResult

# current live server emits "concept"; wider set is compat tolerance for older doc shapes
_CONCEPT_TYPES = {"concept", "player_concept", "official_concept"}

def normalize_explain(result: dict) -> RagResult:
    terms = result.get("summary_terms") or []
    names = [t["canonical_name"] for t in terms if isinstance(t, dict) and t.get("canonical_name")]
    return RagResult(
        normalized_concepts=names,
        summary_terms=names,
        official_context=result.get("official_context") or [],
        player_context=result.get("player_context") or [],
        evidence_quotes=result.get("evidence_quotes") or [],
        source_ids=result.get("source_ids") or [],
        wiki_block_ids=result.get("wiki_block_ids") or [],
        warnings=result.get("warnings") or [],
        concept_terms=terms,                  # extra key: raw dicts preserved (RagResult is extra="allow")
    )

def normalize_retrieve(result: dict) -> RagResult:
    bundle = result.get("grounding_bundle") or []
    names = [(e.get("title") or e.get("id")) for e in bundle
             if isinstance(e, dict) and e.get("result_type") in _CONCEPT_TYPES and (e.get("title") or e.get("id"))]
    return RagResult(
        normalized_concepts=names,
        summary_terms=names,
        warnings=result.get("warnings") or [],
        grounding_bundle=bundle,              # extra
    )

def normalize_lookup(result: dict) -> ConceptResult:
    matches = result.get("matches") or []
    names = [m["canonical_name"] for m in matches if isinstance(m, dict) and m.get("canonical_name")]
    summary = (matches[0].get("short_definition") or "") if matches and isinstance(matches[0], dict) else ""
    return ConceptResult(
        normalized_concepts=names,
        summary=summary,
        warnings=result.get("warnings") or [],
        match_status=result.get("match_status"),   # extra
    )

import asyncio
from vic3_agent.clients.mcp_stdio import McpStdioClient
from vic3_agent.clients.graphrag_config import LaunchSpec

class MCPGraphRAGClient:
    """Real GraphRAGClient over ONE persistent stdio connection (lazy, lock-serialized)."""
    def __init__(self, launch: LaunchSpec, timeout: float = 30.0):
        self._launch = launch
        self._timeout = timeout
        self._client: McpStdioClient | None = None
        self._lock = asyncio.Lock()

    async def _call(self, name: str, args: dict) -> dict:
        async with self._lock:                              # the ONLY lock; never held across a public method
            if self._client is None:                        # lazy init-once (lock makes it safe)
                self._client = McpStdioClient(self._launch.python,
                    [self._launch.script, *self._launch.args],
                    cwd=self._launch.cwd, env=self._launch.env, timeout=self._timeout)
                self._client.start(); self._client.initialize()
            return await asyncio.to_thread(self._client.call_tool, name, args)

    async def explain(self, query, top_k=8, evidence_top_k=5, wiki_top_k=5,
                      player_corpus_variant="current") -> RagResult:
        sc = await self._call("rag.explain", {"query": query, "player_corpus_variant": player_corpus_variant})
        rag = normalize_explain(sc.get("result") or {})
        if not rag.normalized_concepts:                     # synthesis fallback (constraint 6) — SECOND _call
            fb = normalize_retrieve((await self._call("rag.retrieve", {"query": query})).get("result") or {})
            rag.normalized_concepts = fb.normalized_concepts
            rag.summary_terms = fb.normalized_concepts
        return rag

    async def retrieve(self, query, top_k=8) -> RagResult:
        return normalize_retrieve((await self._call("rag.retrieve", {"query": query})).get("result") or {})

    async def lookup(self, term) -> ConceptResult:
        return normalize_lookup((await self._call("concept.lookup", {"term": term})).get("result") or {})

    # optional concrete-only helpers (NOT on the GraphRAGClient port) — used by the smoke command
    async def search(self, query) -> ConceptResult:
        return normalize_lookup((await self._call("concept.search", {"query": query})).get("result") or {})
    async def get(self, concept_id) -> ConceptResult:
        return normalize_lookup((await self._call("concept.get", {"concept_id": concept_id})).get("result") or {})

    async def aclose(self) -> None:
        async with self._lock:
            if self._client is not None:
                self._client.close()        # idempotent
                self._client = None

    async def __aenter__(self):
        return self
    async def __aexit__(self, *exc):
        await self.aclose()
