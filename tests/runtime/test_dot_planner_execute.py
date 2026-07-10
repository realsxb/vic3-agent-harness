from vic3_agent.runtime.dot_planner import DotPlanner, TaskNode
from vic3_agent.runtime.dag_runtime import build_dag
from vic3_agent.runtime.router import HeuristicRouter
from vic3_agent.runtime.tool_executor import FakeToolExecutor
from vic3_agent.runtime.models import PlanRequest

class _ScriptModel:
    def __init__(self, scripts): self.scripts = scripts
    async def generate(self, messages, temperature=0.0):
        m = messages[0]["meta"]
        key = f"solve:{m['subtask_id']}" if m["stage"] == "solve" else m["stage"]
        return self.scripts[key], {"prompt_tokens": 0, "completion_tokens": 0}

def _req():
    return PlanRequest(user_goal="g", current_context={}, optional_constraints={})

async def _run(nodes, scripts, canned=None):
    p = DotPlanner(_ScriptModel(scripts), FakeToolExecutor(canned or {}), HeuristicRouter())
    dag = build_dag("", len(nodes))
    assignment = {n.subtask_id: p.router.route(n.model_dump()) for n in nodes}
    return await p._execute(_req(), nodes, dag, assignment)

async def test_records_tool_call_for_allowed_whitelisted_tool():
    node = TaskNode(subtask_id=1, title="t", type="retrieval", allowed_tools=["memory.search"],
                    tool_calls=[{"tool": "memory.search", "args": {"query": "x"}}])
    runs, trace, tool_calls = await _run([node], {"solve:1": "ans1"},
                                         canned={"memory.search": {"facts": []}})
    assert runs[1].status == "ok"
    assert tool_calls == [{"subtask_id": 1, "call_index": 0, "tool": "memory.search",
                           "args": {"query": "x"}, "result_summary": {"facts": []}}]

async def test_tool_not_in_allowed_tools_fails_node_even_if_whitelisted():
    node = TaskNode(subtask_id=1, title="t", type="retrieval", allowed_tools=[],
                    tool_calls=[{"tool": "memory.search", "args": {}}])
    runs, trace, tool_calls = await _run([node], {"solve:1": "ans1"},
                                         canned={"memory.search": {}})
    assert runs[1].status == "failed"
    assert "not allowed" in runs[1].error
    assert tool_calls == []

async def test_subtask_trace_is_sorted_and_routed():
    nodes = [TaskNode(subtask_id=1, title="a", type="analysis"),
             TaskNode(subtask_id=2, title="b", type="retrieval")]
    runs, trace, tool_calls = await _run(nodes, {"solve:1": "A", "solve:2": "B"})
    assert [t.subtask_id for t in trace] == [1, 2]
    assert trace[0].model_route == "SLM" and trace[1].model_route == "LLM"
    assert trace[0].answer == "A" and trace[1].status == "ok"
