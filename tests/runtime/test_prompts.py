import pytest
from vic3_agent.runtime.prompts import load_prompt

@pytest.mark.parametrize("name", ["decompose", "dependency", "subagent_solve", "synthesize_action_plan"])
def test_prompt_loads_nonempty(name):
    text = load_prompt(name)
    assert isinstance(text, str) and text.strip()

def test_unknown_prompt_raises():
    with pytest.raises(FileNotFoundError):
        load_prompt("does_not_exist")

def test_templates_format_cleanly_with_real_kwargs():
    load_prompt("decompose").format(goal="g")
    load_prompt("dependency").format(nodes=[])
    load_prompt("subagent_solve").format(subtask_id=1, title="t", pred_answers={})
    load_prompt("synthesize_action_plan").format(available_actions=[], forbidden_actions=[], answers={})
