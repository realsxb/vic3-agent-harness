# tests/clients/test_mcp_graphrag_normalize.py
import json
from pathlib import Path
from vic3_agent.clients.mcp_graphrag import normalize_explain, normalize_retrieve, normalize_lookup

FIX = Path(__file__).parent / "fixtures" / "recorded"
def _load(name): return json.loads((FIX / name).read_text(encoding="utf-8"))

def test_normalize_explain_maps_canonical_names_and_preserves_raw():
    r = normalize_explain(_load("explain.json"))
    assert r.normalized_concepts == ["Laissez-Faire"]
    assert r.summary_terms == ["Laissez-Faire"]
    assert r.model_dump()["concept_terms"][0]["canonical_name"] == "Laissez-Faire"  # raw preserved (extra)
    assert r.source_ids == ["player_source#wooden_iron"]

def test_normalize_retrieve_uses_title_not_canonical_name():
    r = normalize_retrieve(_load("retrieve.json"))
    assert r.normalized_concepts == ["economic vampire"]   # title of the result_type=="concept" entry

def test_normalize_lookup():
    c = normalize_lookup(_load("lookup.json"))
    assert c.normalized_concepts == ["Laissez-Faire"] and c.summary == "economic-system law (LF)"

def test_normalize_lookup_ambiguous_order_preserved():
    assert normalize_lookup(_load("lookup_ambiguous.json")).normalized_concepts == ["First", "Second"]

def test_normalize_lookup_empty_is_none_safe():
    c = normalize_lookup({"matches": [], "match_status": "not_found"})
    assert c.normalized_concepts == [] and c.summary == ""

def test_fixture_note_key_is_ignored():
    assert isinstance(normalize_explain(_load("explain.json")).normalized_concepts, list)
