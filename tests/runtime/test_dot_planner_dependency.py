from vic3_agent.runtime.dot_planner import DotPlanner, TaskNode
from vic3_agent.runtime.dag_runtime import edges_sorted
from vic3_agent.runtime.router import HeuristicRouter
from vic3_agent.runtime.tool_executor import FakeToolExecutor

class _DepSeqModel:
    """Returns dependency responses in sequence (clamped to last) to drive the repair loop."""
    def __init__(self, dep_responses): self.dep = list(dep_responses); self.i = 0
    async def generate(self, messages, temperature=0.0):
        r = self.dep[min(self.i, len(self.dep) - 1)]; self.i += 1
        return r, {"prompt_tokens": 0, "completion_tokens": 0}

def _nodes(n):
    return [TaskNode(subtask_id=i, title=f"n{i}", type="analysis") for i in range(1, n + 1)]

def _planner(model, **kw):
    return DotPlanner(model, FakeToolExecutor(canned={}), HeuristicRouter(), **kw)

async def test_builds_acyclic_dag_first_try():
    dag, valid = await _planner(_DepSeqModel(["subtask 1 -> subtask 2"]))._dependency("g", _nodes(2))
    assert valid is True and edges_sorted(dag) == [[1, 2]]

async def test_repairs_cycle_then_succeeds():
    model = _DepSeqModel(["subtask 1 -> subtask 2\nsubtask 2 -> subtask 1",
                          "subtask 1 -> subtask 2"])
    dag, valid = await _planner(model)._dependency("g", _nodes(2))
    assert valid is True and edges_sorted(dag) == [[1, 2]]
    assert model.i == 2

async def test_unrepairable_linearizes_and_flags_invalid():
    model = _DepSeqModel(["subtask 1 -> subtask 2\nsubtask 2 -> subtask 1"])
    dag, valid = await _planner(model, max_repairs=2)._dependency("g", _nodes(2))
    assert valid is False
    assert edges_sorted(dag) == [[1, 2]]
    assert model.i == 3
