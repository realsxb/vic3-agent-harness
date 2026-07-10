import asyncio
import pytest
from vic3_agent.runtime.dag_runtime import build_dag, execute_dag, NodeRun


class _Tracker:
    def __init__(self, delay=0.02):
        self.cur = 0
        self.max = 0
        self.delay = delay
        self.calls = []

    async def solve(self, node_id, route, preds):
        self.cur += 1
        self.max = max(self.max, self.cur)
        self.calls.append((node_id, route, dict(preds)))
        await asyncio.sleep(self.delay)
        self.cur -= 1
        return f"ans{node_id}"


async def test_slm_nodes_are_serialized():
    dag = build_dag("", 2)
    tr = _Tracker()
    runs = await execute_dag(dag, {1: "SLM", 2: "SLM"}, tr.solve)
    assert tr.max == 1
    assert all(runs[n].status == "ok" for n in (1, 2))

async def test_llm_nodes_run_concurrently():
    dag = build_dag("", 2)
    tr = _Tracker()
    await execute_dag(dag, {1: "LLM", 2: "LLM"}, tr.solve)
    assert tr.max == 2

async def test_predecessor_answers_are_passed():
    dag = build_dag("subtask 1 -> subtask 2", 2)
    tr = _Tracker(delay=0)
    runs = await execute_dag(dag, {1: "SLM", 2: "SLM"}, tr.solve)
    node2_call = next(c for c in tr.calls if c[0] == 2)
    assert node2_call[2] == {1: "ans1"}
    assert runs[2].answer == "ans2"

async def test_failing_node_marks_failed_and_dependents_still_run():
    dag = build_dag("subtask 1 -> subtask 2", 2)
    async def solve(node_id, route, preds):
        if node_id == 1:
            raise RuntimeError("boom")
        return f"ans{node_id}-preds={preds}"
    runs = await execute_dag(dag, {1: "SLM", 2: "SLM"}, solve, max_retries=1)
    assert runs[1].status == "failed"
    assert runs[1].answer.startswith("[failed]") and "boom" in runs[1].error
    assert runs[1].attempts == 2
    assert runs[2].status == "ok"
    assert "[failed]" in runs[2].answer

async def test_raising_slm_node_does_not_deadlock_worker():
    dag = build_dag("", 2)
    async def solve(node_id, route, preds):
        if node_id == 1:
            raise ValueError("slm boom")
        return "ok2"
    runs = await asyncio.wait_for(
        execute_dag(dag, {1: "SLM", 2: "SLM"}, solve), timeout=5.0)
    assert runs[1].status == "failed"
    assert runs[2].status == "ok" and runs[2].answer == "ok2"

async def test_cancellation_shuts_down_worker_cleanly():
    dag = build_dag("", 1)
    async def slow(node_id, route, preds):
        await asyncio.sleep(10)
        return "never"
    task = asyncio.create_task(execute_dag(dag, {1: "SLM"}, slow))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1.0)
    leaked = [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]
    assert leaked == []

async def test_empty_dag_returns_empty_runs():
    dag = build_dag("", 0)
    assert await execute_dag(dag, {}, None) == {}
