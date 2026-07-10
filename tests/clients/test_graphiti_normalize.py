# tests/clients/test_graphiti_normalize.py
import json
from pathlib import Path
from vic3_agent.clients.graphiti_mcp import normalize_add, normalize_facts, normalize_episodes

FIX = Path(__file__).parent / "fixtures" / "recorded"
def _load(n): return json.loads((FIX / n).read_text(encoding="utf-8"))

def test_normalize_add_synthesizes_queued_status():
    ack = normalize_add(_load("graphiti_add.json"), "case_memory_001")
    assert ack.status == "queued" and "queued" in ack.message and ack.group_id == "case_memory_001"

def test_normalize_facts_edge_to_memoryfact_empty_summary():   # req 8
    mr = normalize_facts(_load("graphiti_facts.json"))
    assert mr.causal_chain_summary == ""                       # never synthesized
    assert [f.fact for f in mr.facts] == ["tax increase caused radicals"]
    assert mr.facts[0].group_id == "case_memory_001"

def test_normalize_episodes_content_to_episode_body():
    eps = normalize_episodes(_load("graphiti_episodes.json"))
    assert eps[0].episode_body == "政府财政从 +5k 变成 -20k"     # Graphiti field 'content' -> episode_body
    assert eps[0].uuid == "ep1" and eps[0].reference_time == "1836-06-01T00:00:00Z"

def test_fixture_note_key_is_ignored():
    assert normalize_add(_load("graphiti_add.json"), "g").status == "queued"
