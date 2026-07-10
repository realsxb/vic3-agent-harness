"""Real Division-of-Thoughts planner behind the frozen dot.plan_and_execute contract (spec 3,7)."""
import json
from pydantic import BaseModel, Field
from vic3_agent.runtime.models import (PlanRequest, PlanResult, ActionPlan, ActionItem,
                                       SubtaskTrace, RoutingStats, Validation)
from vic3_agent.runtime.dag_runtime import build_dag, execute_dag, edges_sorted
from vic3_agent.runtime.prompts import load_prompt


class TaskNode(BaseModel):
    subtask_id: int
    title: str
    type: str
    description: str = ""
    required_context: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    expected_output: str = ""
    depends_on: list[int] = Field(default_factory=list)
    tool_calls: list[dict] = Field(default_factory=list)


class SubtaskToolError(Exception):
    """A subtask tried a tool outside its own allowed_tools (or the global whitelist)."""


class DotPlanner:
    def __init__(self, model, tools, router, *, max_subtasks=8, max_retries=1, max_repairs=2):
        self.model, self.tools, self.router = model, tools, router
        self.max_subtasks, self.max_retries, self.max_repairs = max_subtasks, max_retries, max_repairs
        self._tok_local = 0
        self._tok_cloud = 0

    @staticmethod
    def _toks(usage: dict) -> int:
        return usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)

    def _msg(self, stage, goal, content, **meta):
        return [{"role": "system", "content": content, "meta": {"stage": stage, "goal": goal, **meta}}]

    def _renumber(self, nodes: list[TaskNode]) -> list[TaskNode]:
        old_to_new: dict[int, int] = {}
        for i, n in enumerate(nodes, start=1):
            old_to_new.setdefault(n.subtask_id, i)        # first occurrence wins
        out = []
        for i, n in enumerate(nodes, start=1):
            deps = []
            for d in n.depends_on:
                nd = old_to_new.get(d)
                if nd is not None and nd != i:
                    deps.append(nd)
            out.append(n.model_copy(update={"subtask_id": i, "depends_on": sorted(set(deps))}))
        return out

    async def _decompose_req(self, goal: str) -> list[TaskNode]:
        content = load_prompt("decompose").format(goal=goal)
        text, usage = await self.model.generate(self._msg("decompose", goal, content, route="LLM"))
        self._tok_cloud += self._toks(usage)
        raw = json.loads(text)
        nodes = [TaskNode.model_validate(d) for d in raw][: self.max_subtasks]
        if not nodes:
            nodes = [TaskNode(subtask_id=1, title="solve", type="analysis", description=goal)]
        return self._renumber(nodes)

    async def _dependency(self, goal, nodes):
        num = len(nodes)
        content = load_prompt("dependency").format(nodes=[n.model_dump() for n in nodes])
        for _ in range(self.max_repairs + 1):            # initial try + max_repairs
            text, usage = await self.model.generate(self._msg("dependency", goal, content, route="LLM"))
            self._tok_cloud += self._toks(usage)
            try:
                return build_dag(text, num), True
            except ValueError:                           # DagCycleError (cycle) or out-of-range edge
                continue
        chain = "\n".join(f"subtask {i} -> subtask {i + 1}" for i in range(1, num))
        return build_dag(chain, num), False

    async def _execute(self, req, nodes, dag, assignment):
        by_id = {n.subtask_id: n for n in nodes}
        descriptor_names = {d["name"] for d in self.tools.descriptors()}
        tool_calls_map: dict = {}
        usage_map: dict = {}

        async def solve_fn(node_id, route, pred_answers):
            node = by_id[node_id]
            content = load_prompt("subagent_solve").format(
                subtask_id=node_id, title=node.title, pred_answers=pred_answers)
            text, usage = await self.model.generate(
                self._msg("solve", req.user_goal, content, subtask_id=node_id, route=route))
            usage_map[node_id] = usage
            for i, tc in enumerate(node.tool_calls):
                name, targs = tc["tool"], tc.get("args", {})
                if name not in node.allowed_tools or name not in descriptor_names:
                    raise SubtaskToolError(f"tool {name!r} not allowed for subtask {node_id}")
                result = await self.tools.call(name, targs)
                tool_calls_map[(node_id, i)] = {"subtask_id": node_id, "call_index": i,
                                                "tool": name, "args": targs, "result_summary": result}
            return text

        runs = await execute_dag(dag, assignment, solve_fn, max_retries=self.max_retries)
        for nid, usage in usage_map.items():
            if assignment.get(nid) == "SLM":
                self._tok_local += self._toks(usage)
            else:
                self._tok_cloud += self._toks(usage)
        trace = [SubtaskTrace(subtask_id=n.subtask_id, title=n.title, type=n.type,
                              model_route=runs[n.subtask_id].route, status=runs[n.subtask_id].status,
                              answer=runs[n.subtask_id].answer)
                 for n in sorted(nodes, key=lambda x: x.subtask_id)]
        tool_calls = [tool_calls_map[k] for k in sorted(tool_calls_map)]
        return runs, trace, tool_calls

    async def _synthesize_and_enforce(self, req, runs):
        goal = req.user_goal
        gs = req.current_context.get("game_state", {}) or {}
        available_ids = {a["action_id"] for a in gs.get("available_actions", [])}
        forbidden = set(req.optional_constraints.get("forbidden_actions", []))
        answers = {nid: runs[nid].answer for nid in sorted(runs)}
        content = load_prompt("synthesize_action_plan").format(
            available_actions=sorted(available_ids), forbidden_actions=sorted(forbidden), answers=answers)
        candidate, err = None, None
        for _ in range(self.max_repairs + 1):              # initial try + max_repairs
            text, usage = await self.model.generate(self._msg("synthesize", goal, content, route="LLM"))
            self._tok_cloud += self._toks(usage)
            try:
                candidate = ActionPlan.model_validate(json.loads(text))
                break
            except Exception as e:                         # invalid JSON or schema -> repair
                candidate, err = None, f"{type(e).__name__}: {e}"
        if candidate is None:                              # un-repairable -> legal empty fallback
            return ActionPlan(actions=[], rationale=f"[synthesis unrepairable] {err}",
                              risk_assessment="no actions"), False
        kept, dropped = [], []
        for a in candidate.actions:
            if a.action_id in forbidden:
                dropped.append(("forbidden", a.action_id))
            elif a.action_id not in available_ids:
                dropped.append(("unavailable", a.action_id))
            else:
                kept.append(a)
        rationale = candidate.rationale
        if dropped:
            rationale += " | " + ", ".join(f"dropped {why}: {aid}" for why, aid in dropped)
        return ActionPlan(actions=kept, rationale=rationale,
                          risk_assessment=candidate.risk_assessment), True

    async def plan_and_execute(self, req: PlanRequest) -> PlanResult:
        self._tok_local = self._tok_cloud = 0
        nodes = await self._decompose_req(req.user_goal)
        dag, dag_is_valid = await self._dependency(req.user_goal, nodes)
        assignment = {n.subtask_id: self.router.route({
            **n.model_dump(),
            "goal": req.user_goal,
            "all_subtasks": [m.model_dump() for m in nodes],
            "now_subtask": n.model_dump(),
        }) for n in nodes}
        runs, subtask_trace, tool_calls = await self._execute(req, nodes, dag, assignment)
        action_plan, schema_valid = await self._synthesize_and_enforce(req, runs)
        slm = sum(1 for r in runs.values() if r.route == "SLM")
        llm = sum(1 for r in runs.values() if r.route == "LLM")
        total = slm + llm
        final = (f"Proposed {len(action_plan.actions)} action(s): "
                 + ", ".join(a.action_id for a in action_plan.actions))
        if "| dropped" in action_plan.rationale:
            final += " | " + action_plan.rationale.split("| ", 1)[1]
        return PlanResult(
            final_answer=final, action_plan=action_plan, subtask_trace=subtask_trace,
            dag_edges=edges_sorted(dag), tool_calls=tool_calls,
            routing_stats=RoutingStats(slm_count=slm, llm_count=llm,
                                       slm_route_ratio=(slm / total if total else 0.0),
                                       local_tokens=self._tok_local, cloud_tokens=self._tok_cloud),
            validation=Validation(dag_is_valid=dag_is_valid, action_schema_valid=schema_valid,
                                  used_forbidden_action=False))
