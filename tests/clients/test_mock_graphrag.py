# tests/clients/test_mock_graphrag.py
import json
import pytest
from vic3_agent.clients.fixtures import FixtureResolver
from vic3_agent.clients.mock_graphrag import MockGraphRAGClient
from vic3_agent.runtime.errors import FixtureMissing

def _write(dirpath, index, payloads):
    dirpath.mkdir(parents=True, exist_ok=True)
    (dirpath / "index.json").write_text(json.dumps(index), encoding="utf-8")
    for fn, obj in payloads.items():
        (dirpath / fn).write_text(json.dumps(obj), encoding="utf-8")

def test_resolver_normalizes_key(tmp_path):
    _write(tmp_path, {"hello world": "a.json"}, {"a.json": {"normalized_concepts": ["A"]}})
    assert FixtureResolver(tmp_path / "index.json").resolve("  Hello   WORLD ")["normalized_concepts"] == ["A"]

def test_resolver_missing_raises(tmp_path):
    _write(tmp_path, {}, {})
    with pytest.raises(FixtureMissing):
        FixtureResolver(tmp_path / "index.json").resolve("nope")

async def test_explain_and_lookup(tmp_path):
    rag, concepts = tmp_path / "rag", tmp_path / "rag" / "concepts"
    _write(rag, {"q": "r.json"}, {"r.json": {"normalized_concepts": ["Taxation Laws", "Bureaucracy"]}})
    _write(concepts, {"种田": "c.json"},
           {"c.json": {"normalized_concepts": ["Construction Sector"], "summary": "peaceful dev"}})
    client = MockGraphRAGClient(rag / "index.json", concepts / "index.json")
    assert (await client.explain("q")).normalized_concepts[0] == "Taxation Laws"
    assert (await client.lookup("种田")).normalized_concepts == ["Construction Sector"]
