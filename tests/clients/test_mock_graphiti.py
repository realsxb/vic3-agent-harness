# tests/clients/test_mock_graphiti.py
import json
from vic3_agent.clients.mock_graphiti import MockGraphitiClient
from vic3_agent.runtime.models import EpisodeWrite

def _mem(tmp_path):
    d = tmp_path / "memory"; d.mkdir(parents=True, exist_ok=True)
    (d / "index.json").write_text(json.dumps({"why radicals": "m.json"}), encoding="utf-8")
    (d / "m.json").write_text(json.dumps({
        "facts": [{"uuid": "f1", "fact": "tax increase caused radicals", "group_id": "case_memory_001"}],
        "causal_chain_summary": "deficit then tax then radicals",
    }), encoding="utf-8")
    return MockGraphitiClient(d / "index.json")

async def test_write_then_recent_is_group_isolated(tmp_path):
    c = _mem(tmp_path)
    ack = await c.write_episode(EpisodeWrite(name="t1", episode_body="x",
                                             group_id="case_memory_001", reference_time="1836-01-01T00:00:00Z"))
    assert ack.status == "queued"
    assert len(await c.get_recent_episodes("case_memory_001")) == 1
    assert await c.get_recent_episodes("case_other") == []

async def test_search_filters_by_group(tmp_path):
    c = _mem(tmp_path)
    hit = await c.search_memory("why radicals", ["case_memory_001"])
    assert len(hit.facts) == 1 and hit.causal_chain_summary != ""
    decoy = await c.search_memory("why radicals", ["__decoy__"])
    assert decoy.facts == [] and decoy.causal_chain_summary == ""

async def test_episode_uuids_are_deterministic(tmp_path):
    c = _mem(tmp_path)
    await c.write_episode(EpisodeWrite(name="a", episode_body="x", group_id="g", reference_time="t"))
    await c.write_episode(EpisodeWrite(name="b", episode_body="y", group_id="g", reference_time="t"))
    assert [e.uuid for e in await c.get_recent_episodes("g")] == ["ep-0001", "ep-0002"]
