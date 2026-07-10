"""Pure-orchestration DAG runtime for the DoT planner.

Adapted + hardened from refersrc/adapterQWEN3/utils/{dag_utils,dag_executor}.py.
Knows nothing about models/tools/Vic3 — operates on integer node ids + a solve_fn.
"""
import asyncio
import re
from dataclasses import dataclass

import networkx as nx

_STEP_RE = re.compile(r'(?i)\b(?:step|sub-?question|sub-?problem|subtask)\s*(?:id_?)?\s*(\d+)\b')


class DagCycleError(ValueError):
    """Raised by build_dag when the dependency edges contain a cycle (repairable upstream)."""


def _parse_step_id(text: str) -> int:
    m = _STEP_RE.search(text)
    if not m:
        raise ValueError(f"cannot parse step id from: {text!r}")
    return int(m.group(1))


def build_dag(edge_text: str, num_nodes: int) -> nx.DiGraph:
    """Parse 'subtask i -> subtask j' lines into a 1..num_nodes DiGraph.

    Drops self-edges; raises DagCycleError on a cycle; returns the transitive reduction.
    """
    g = nx.DiGraph()
    g.add_nodes_from(range(1, num_nodes + 1))
    for line in edge_text.strip().splitlines():
        if "->" not in line:
            continue
        left, right = line.split("->", 1)
        src, dst = _parse_step_id(left), _parse_step_id(right)
        if not (1 <= src <= num_nodes and 1 <= dst <= num_nodes):
            raise ValueError(f"edge references node outside 1..{num_nodes}: {line!r}")
        if src != dst:
            g.add_edge(src, dst)
    if not nx.is_directed_acyclic_graph(g):
        raise DagCycleError(f"cyclic dependency graph: {sorted(g.edges)}")
    if g.number_of_edges() == 0:
        return g
    tr = nx.transitive_reduction(g)
    tr.add_nodes_from(range(1, num_nodes + 1))   # reduction drops isolated nodes; restore them
    return tr


def edges_sorted(dag: nx.DiGraph) -> list[list[int]]:
    """Deterministic [[src,dst]] edge list, ascending."""
    return [[int(s), int(d)] for s, d in sorted(dag.edges)]


@dataclass
class NodeRun:
    """Per-node execution record (first-class traceability)."""
    status: str = "pending"      # pending -> running -> ok | failed
    route: str = "SLM"
    answer: str = ""
    attempts: int = 0
    error: str | None = None


async def _run_solve(solve_fn, node_id, route, preds, max_retries):
    """Call solve_fn with retries. Catches Exception (never raises for solve errors) so the
    SLM worker can't be killed / deadlocked. CancelledError (BaseException) still propagates."""
    last_err = None
    for attempt in range(1, max_retries + 2):     # initial try + max_retries retries
        try:
            ans = await solve_fn(node_id, route, preds)
            return ("ok", ans, attempt, None)
        except Exception as e:                    # noqa: BLE001 - solve errors -> failed node
            last_err = f"{type(e).__name__}: {e}"
    return ("failed", f"[failed] {last_err}", max_retries + 1, last_err)


async def execute_dag(dag, assignment, solve_fn, *, max_retries=1) -> dict:
    """Run the DAG: one serialized local (SLM) worker + concurrent cloud (LLM) tasks.
    Returns {node_id: NodeRun}. solve_fn(node_id:int, route:str, pred_answers:dict) -> str."""
    runs = {n: NodeRun(route=assignment.get(n, "SLM")) for n in dag.nodes}
    if not dag.nodes:
        return runs
    answers: dict = {}
    completion: asyncio.Queue = asyncio.Queue()
    local_queue: asyncio.Queue = asyncio.Queue()
    cloud_tasks: set = set()

    async def local_worker():
        while True:
            item = await local_queue.get()
            if item is None:
                return
            node_id, route, preds = item
            res = await _run_solve(solve_fn, node_id, route, preds, max_retries)
            await completion.put((node_id, res))

    async def cloud_worker(node_id, route, preds):
        res = await _run_solve(solve_fn, node_id, route, preds, max_retries)
        await completion.put((node_id, res))

    worker = asyncio.create_task(local_worker())

    def schedule(node_id):
        runs[node_id].status = "running"
        preds = {p: answers[p] for p in dag.predecessors(node_id)}
        if runs[node_id].route == "LLM":
            t = asyncio.create_task(cloud_worker(node_id, "LLM", preds))
            cloud_tasks.add(t)
            t.add_done_callback(cloud_tasks.discard)
        else:
            local_queue.put_nowait((node_id, "SLM", preds))

    try:
        ready = sorted(n for n in dag.nodes if dag.in_degree(n) == 0)
        scheduled = set(ready)
        for n in ready:
            schedule(n)
        in_flight = len(ready)
        while in_flight:
            node_id, (status, answer, attempts, error) = await completion.get()
            r = runs[node_id]
            r.status, r.answer, r.attempts, r.error = status, answer, attempts, error
            answers[node_id] = answer
            in_flight -= 1
            for succ in sorted(dag.successors(node_id)):
                if succ not in scheduled and all(p in answers for p in dag.predecessors(succ)):
                    scheduled.add(succ)
                    schedule(succ)
                    in_flight += 1
        return runs
    finally:
        for t in list(cloud_tasks):
            t.cancel()
        worker.cancel()                  # interrupt an in-flight SLM solve_fn so cancellation returns promptly
        local_queue.put_nowait(None)     # (idle worker also exits via the sentinel on normal completion)
        await asyncio.gather(worker, *cloud_tasks, return_exceptions=True)
