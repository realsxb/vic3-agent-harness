import json
from vic3_agent.runtime.dot_planner import DotPlanner, TaskNode
from vic3_agent.runtime.router import HeuristicRouter
from vic3_agent.runtime.tool_executor import FakeToolExecutor

class _ScriptModel:
    def __init__(self, scripts): self.scripts = scripts
    async def generate(self, messages, temperature=0.0):
        m = messages[0]["meta"]
        key = f"solve:{m['subtask_id']}" if m["stage"] == "solve" else m["stage"]
        return self.scripts[key], {"prompt_tokens": 0, "completion_tokens": 0}

def _planner(decompose, **kw):
    model = _ScriptModel({"decompose": json.dumps(decompose)})
    return DotPlanner(model, FakeToolExecutor(canned={}), HeuristicRouter(), **kw)

def _node(sid, deps=None, typ="analysis"):
    return {"subtask_id": sid, "title": f"n{sid}", "type": typ, "description": "d",
            "required_context": [], "allowed_tools": [], "expected_output": "o",
            "depends_on": deps or [], "tool_calls": []}

async def test_decompose_parses_and_keeps_contiguous_ids():
    nodes = await _planner([_node(1), _node(2, deps=[1])])._decompose_req("g")
    assert [n.subtask_id for n in nodes] == [1, 2]
    assert nodes[1].depends_on == [1]

async def test_non_contiguous_ids_are_renumbered_by_output_order():
    nodes = await _planner([_node(5), _node(9, deps=[5])])._decompose_req("g")
    assert [n.subtask_id for n in nodes] == [1, 2]
    assert nodes[1].depends_on == [1]

async def test_duplicate_ids_renumbered_first_occurrence_wins_in_remap():
    nodes = await _planner([_node(1), _node(1, deps=[1])])._decompose_req("g")
    assert [n.subtask_id for n in nodes] == [1, 2]
    assert nodes[1].depends_on == [1]

async def test_dangling_dep_ref_is_dropped():
    nodes = await _planner([_node(1, deps=[7])])._decompose_req("g")
    assert nodes[0].depends_on == []

async def test_truncation_to_max_subtasks():
    nodes = await _planner([_node(i) for i in range(1, 11)], max_subtasks=3)._decompose_req("g")
    assert [n.subtask_id for n in nodes] == [1, 2, 3]

async def test_empty_decompose_falls_back_to_single_node():
    nodes = await _planner([])._decompose_req("the goal")
    assert len(nodes) == 1 and nodes[0].subtask_id == 1
