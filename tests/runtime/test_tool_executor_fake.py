import pytest
from vic3_agent.runtime.tool_executor import (
    FakeToolExecutor, ToolNotWhitelisted, READ_WHITELIST)

def test_read_whitelist_is_exactly_the_six_read_tools():
    assert READ_WHITELIST == {
        "rag.explain", "rag.retrieve", "concept.lookup",
        "memory.search", "game.read_state", "game.list_actions"}
    for forbidden in ("dot.plan_and_execute", "game.apply_action", "memory.write_episode"):
        assert forbidden not in READ_WHITELIST

async def test_fake_returns_canned_for_whitelisted_tool():
    ex = FakeToolExecutor(canned={"memory.search": {"facts": [], "causal_chain_summary": ""}})
    assert await ex.call("memory.search", {"query": "x"}) == {"facts": [], "causal_chain_summary": ""}

async def test_fake_missing_canned_returns_empty_dict():
    ex = FakeToolExecutor(canned={})
    assert await ex.call("rag.explain", {"query": "x"}) == {}

async def test_fake_rejects_non_whitelisted_tool():
    ex = FakeToolExecutor(canned={})
    for bad in ("dot.plan_and_execute", "game.apply_action", "memory.write_episode"):
        with pytest.raises(ToolNotWhitelisted):
            await ex.call(bad, {})

def test_fake_descriptors_expose_whitelisted_names():
    names = {d["name"] for d in FakeToolExecutor(canned={}).descriptors()}
    assert names == READ_WHITELIST
