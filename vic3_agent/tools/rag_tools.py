# vic3_agent/tools/rag_tools.py
from __future__ import annotations
from vic3_agent.runtime.models import Contract, RagResult, ConceptResult
from vic3_agent.tools.base import BaseTool

class ExplainIn(Contract):
    query: str
    top_k: int = 8
    evidence_top_k: int = 5
    wiki_top_k: int = 5
    player_corpus_variant: str = "current"
class RetrieveIn(Contract):
    query: str
    top_k: int = 8
class LookupIn(Contract):
    term: str

class RagExplainTool(BaseTool):
    name, description = "rag.explain", "Explain a query via GraphRAG"
    input_model, output_model = ExplainIn, RagResult
    def __init__(self, client): self.client = client
    async def _execute(self, args, ctx):
        return await self.client.explain(args.query, args.top_k, args.evidence_top_k,
                                         args.wiki_top_k, args.player_corpus_variant)

class RagRetrieveTool(BaseTool):
    name, description = "rag.retrieve", "Retrieve evidence cards (registered; unexercised in SP1)"
    input_model, output_model = RetrieveIn, RagResult
    def __init__(self, client): self.client = client
    async def _execute(self, args, ctx):
        return await self.client.retrieve(args.query, args.top_k)

class ConceptLookupTool(BaseTool):
    name, description = "concept.lookup", "Look up a term/slang -> concept"
    input_model, output_model = LookupIn, ConceptResult
    def __init__(self, client): self.client = client
    async def _execute(self, args, ctx):
        return await self.client.lookup(args.term)
