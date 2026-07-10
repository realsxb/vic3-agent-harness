from vic3_agent.clients.fixtures import FixtureResolver

def test_existing_goal_fixtures_resolve_and_qing_has_radicals(repo_root):
    r = FixtureResolver(repo_root / "datasets" / "fixtures" / "dot" / "index.json")
    qing = r.resolve("稳定财政，同时不要继续增加激进派")
    assert "radicals" in qing["synthesize"]["rationale"]
    assert {a["action_id"] for a in qing["synthesize"]["actions"]} ==         {"reduce_construction", "build_tools_workshop", "build_coal_mine"}
    coal = r.resolve("解决普鲁士的煤炭短缺")
    assert any(a["action_id"] == "build_coal_mine" for a in coal["synthesize"]["actions"])
