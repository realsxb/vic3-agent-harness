# vic3_agent/clients/mock_graphrag.py
from __future__ import annotations
from pathlib import Path
from vic3_agent.clients.fixtures import FixtureResolver
from vic3_agent.runtime.models import RagResult, ConceptResult

class MockGraphRAGClient:
    def __init__(self, rag_index: Path, concept_index: Path):
        self._rag = FixtureResolver(rag_index)
        self._concepts = FixtureResolver(concept_index)

    async def explain(self, query: str, top_k: int = 8, evidence_top_k: int = 5,
                      wiki_top_k: int = 5, player_corpus_variant: str = "current") -> RagResult:
        return RagResult.model_validate(self._rag.resolve(query))

    async def retrieve(self, query: str, top_k: int = 8) -> RagResult:
        return RagResult.model_validate(self._rag.resolve(query))

    async def lookup(self, term: str) -> ConceptResult:
        return ConceptResult.model_validate(self._concepts.resolve(term))
