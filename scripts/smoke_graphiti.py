# scripts/smoke_graphiti.py
from __future__ import annotations
import asyncio, json, sys
from pathlib import Path
from vic3_agent.clients.graphiti_config import resolve_launch_spec
from vic3_agent.clients.graphiti_mcp import GraphitiMcpClient
from vic3_agent.runtime.models import EpisodeWrite

async def _amain(base_dir: str = ".") -> int:
    res = resolve_launch_spec(base_dir)
    if res.spec is None:
        print(f"GRAPHITI SMOKE SKIP ({res.reason})")
        return 0
    kw = {}
    if res.spec.timeout is not None: kw["timeout"] = res.spec.timeout
    if res.spec.drain_timeout is not None: kw["drain_timeout"] = res.spec.drain_timeout
    if res.spec.drain_poll is not None: kw["drain_poll_interval"] = res.spec.drain_poll
    client = GraphitiMcpClient(res.spec, **kw)
    gid = "smoke_graphiti_demo"
    try:
        for i, body in enumerate(["player overbuilt construction sectors", "treasury went from +5k to -20k"]):
            await client.write_episode(EpisodeWrite(name=f"t{i}", episode_body=body, group_id=gid,
                                                    reference_time="1836-01-01T00:00:00Z"))
        mr = await client.search_memory("why is the budget negative?", [gid], max_facts=10)
        out_dir = Path(base_dir) / "results" / "graphiti_smoke"; out_dir.mkdir(parents=True, exist_ok=True)
        sample = {"facts": [f.fact for f in mr.facts][:10], "causal_chain_summary": mr.causal_chain_summary}
        (out_dir / "sample.json").write_text(json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8")
        print("search facts:", sample["facts"])
        print("GRAPHITI SMOKE PASS")
        return 0
    finally:
        await client.aclose()

def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "."
    raise SystemExit(asyncio.run(_amain(base)))

if __name__ == "__main__":
    main()
