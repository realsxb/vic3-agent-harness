import json
from vic3_agent.runtime.models import parse_case

def _load(repo_root):
    p = repo_root / "datasets" / "smoke_dot" / "planning_cases.jsonl"
    return [parse_case(json.loads(l)) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

def test_three_planning_dot_cases(repo_root):
    cases = _load(repo_root)
    assert [c.id for c in cases] == ["dot_chain_001", "dot_parallel_001", "dot_repair_001"]
    assert all(c.type == "planning" for c in cases)

def test_dot_index_resolves_each_goal(repo_root):
    from vic3_agent.clients.fixtures import FixtureResolver
    r = FixtureResolver(repo_root / "datasets" / "fixtures" / "dot" / "index.json")
    for goal in ("dot chain demo", "dot parallel demo", "dot repair demo"):
        script = r.resolve(goal)
        assert "decompose" in script and "synthesize" in script
