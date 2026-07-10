# tests/datasets/test_smoke_datasets.py
import json
from vic3_agent.runtime.models import parse_case

SUITE = {"planning_cases.jsonl": 3, "retrieval_cases.jsonl": 2,
         "slang_cases.jsonl": 2, "memory_cases.jsonl": 2}

def _load(repo_root, name):
    p = repo_root / "datasets" / "smoke" / name
    return [parse_case(json.loads(line)) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

def test_each_smoke_file_parses_with_expected_count(repo_root):
    for name, n in SUITE.items():
        cases = _load(repo_root, name)
        assert len(cases) == n, name

def test_each_file_has_at_least_one_intentional_failure(repo_root):
    for name in SUITE:
        cases = _load(repo_root, name)
        assert any(c.metadata.intentional_failure for c in cases), name

def test_fixture_indexes_point_to_existing_payloads(repo_root):
    base = repo_root / "datasets" / "fixtures"
    for index in [base / "rag" / "index.json",
                  base / "rag" / "concepts" / "index.json",
                  base / "memory" / "index.json"]:
        mapping = json.loads(index.read_text(encoding="utf-8"))
        for fname in mapping.values():
            payload = index.parent / fname
            assert payload.exists(), payload
            json.loads(payload.read_text(encoding="utf-8"))  # valid JSON
