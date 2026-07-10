# scripts/smoke_graphrag.py
from __future__ import annotations
import asyncio, json, sys
from pathlib import Path
from vic3_agent.clients.graphrag_config import resolve_launch_spec
from vic3_agent.clients.mcp_graphrag import MCPGraphRAGClient

async def _amain(base_dir: str = ".") -> int:
    res = resolve_launch_spec(base_dir)
    if res.spec is None:
        print(f"GRAPHRAG SMOKE SKIP ({res.reason})")
        return 0
    client = MCPGraphRAGClient(res.spec)
    try:
        rag = await client.explain("economic vampire")         # default player_corpus_variant="current"
        rt = await client.retrieve("economic vampire")
        concept = await client.lookup("LF")
        out_dir = Path(base_dir) / "results" / "graphrag_smoke"
        out_dir.mkdir(parents=True, exist_ok=True)
        sample = {"explain_concepts": rag.normalized_concepts[:10],
                  "retrieve_concepts": rt.normalized_concepts[:10],
                  "lookup_concepts": concept.normalized_concepts[:10],
                  "lookup_summary": concept.summary[:200]}
        (out_dir / "sample.json").write_text(json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8")
        print("explain.normalized_concepts:", rag.normalized_concepts[:10])
        print("retrieve.normalized_concepts:", rt.normalized_concepts[:10])
        print("lookup.normalized_concepts:", concept.normalized_concepts[:10])
        print("GRAPHRAG SMOKE PASS")
        return 0
    finally:
        await client.aclose()

def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "."
    raise SystemExit(asyncio.run(_amain(base)))

if __name__ == "__main__":
    main()
