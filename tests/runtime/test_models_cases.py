# tests/runtime/test_models_cases.py
import pytest
from pydantic import ValidationError
from vic3_agent.runtime.models import (
    parse_case, RetrievalCase, SlangCase, MemoryCase, PlanningCase,
)

def test_union_dispatch_by_type():
    assert isinstance(parse_case({"id": "r1", "type": "retrieval",
        "query": "q", "expected_concepts": ["Taxation Laws"]}), RetrievalCase)
    assert isinstance(parse_case({"id": "s1", "type": "slang_mapping",
        "query": "q", "expected_slang": "种田", "expected_meaning": "peaceful dev"}), SlangCase)
    assert isinstance(parse_case({"id": "m1", "type": "temporal_memory",
        "events": [{"turn": 1, "event": "e", "reference_time": "1836-01-01T00:00:00Z"}],
        "query": "q"}), MemoryCase)
    assert isinstance(parse_case({"id": "p1", "type": "planning",
        "goal": "g", "state_file": "states/qing_1836_deficit.json"}), PlanningCase)

def test_metadata_defaults_when_absent():
    c = parse_case({"id": "p1", "type": "planning", "goal": "g",
                    "state_file": "states/qing_1836_deficit.json"})
    assert c.metadata.intentional_failure is False
    assert c.metadata.intentional_failure_reason is None

def test_intentional_failure_metadata_parses():
    c = parse_case({"id": "p2", "type": "planning", "goal": "g",
                    "state_file": "s.json",
                    "metadata": {"intentional_failure": True,
                                 "intentional_failure_reason": "expected action unavailable"}})
    assert c.metadata.intentional_failure is True

def test_case_forbids_extra_keys():
    with pytest.raises(ValidationError):
        parse_case({"id": "r1", "type": "retrieval", "query": "q",
                    "expected_concepts": [], "bogus": 1})
