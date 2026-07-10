import json
import pytest
from vic3_agent.clients.fake_model import FakeModelClient
from vic3_agent.runtime.errors import FixtureMissing

def _fixtures(tmp_path):
    d = tmp_path / "dot"; d.mkdir()
    (d / "index.json").write_text(json.dumps({"my goal": "g1.json"}), encoding="utf-8")
    (d / "g1.json").write_text(json.dumps({
        "decompose": [{"subtask_id": 1, "title": "t", "type": "analysis", "description": "d",
                       "required_context": [], "allowed_tools": [], "expected_output": "o",
                       "depends_on": [], "tool_calls": []}],
        "dependency": ["subtask 1 -> subtask 1", "subtask 1 -> subtask 2"],
        "solve:1": "answer one",
        "synthesize": {"actions": [], "rationale": "r", "risk_assessment": "ok"},
    }), encoding="utf-8")
    return d

def _meta(stage, goal="my goal", **kw):
    return [{"role": "system", "content": "p", "meta": {"stage": stage, "goal": goal, **kw}}]

async def test_decompose_returns_json_array_string(tmp_path):
    fm = FakeModelClient(_fixtures(tmp_path))
    text, usage = await fm.generate(_meta("decompose"))
    assert json.loads(text)[0]["subtask_id"] == 1
    assert usage == {"prompt_tokens": 0, "completion_tokens": 0}

async def test_solve_key_uses_subtask_id_and_ignores_route(tmp_path):
    fm = FakeModelClient(_fixtures(tmp_path))
    text, _ = await fm.generate(_meta("solve", subtask_id=1, route="LLM"))
    assert text == "answer one"

async def test_synthesize_returns_json_object_string(tmp_path):
    fm = FakeModelClient(_fixtures(tmp_path))
    text, _ = await fm.generate(_meta("synthesize"))
    assert json.loads(text)["rationale"] == "r"

async def test_dependency_list_returns_attempts_in_order_then_clamps(tmp_path):
    fm = FakeModelClient(_fixtures(tmp_path))
    a, _ = await fm.generate(_meta("dependency"))
    b, _ = await fm.generate(_meta("dependency"))
    c, _ = await fm.generate(_meta("dependency"))
    assert a == "subtask 1 -> subtask 1"
    assert b == "subtask 1 -> subtask 2"
    assert c == "subtask 1 -> subtask 2"

async def test_goal_is_normalized_for_lookup(tmp_path):
    fm = FakeModelClient(_fixtures(tmp_path))
    text, _ = await fm.generate(_meta("decompose", goal="  MY   Goal  "))
    assert json.loads(text)[0]["subtask_id"] == 1

async def test_missing_goal_raises_fixture_missing(tmp_path):
    fm = FakeModelClient(_fixtures(tmp_path))
    with pytest.raises(FixtureMissing):
        await fm.generate(_meta("decompose", goal="unknown goal"))

async def test_missing_key_raises_fixture_missing(tmp_path):
    fm = FakeModelClient(_fixtures(tmp_path))
    with pytest.raises(FixtureMissing):
        await fm.generate(_meta("solve", subtask_id=99))
