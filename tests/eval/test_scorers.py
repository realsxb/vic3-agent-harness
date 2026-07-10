# tests/eval/test_scorers.py
from vic3_agent.runtime.models import (
    parse_case, RunResult, RunTrace, PlanResult, ActionPlan, ActionItem, RoutingStats,
    Validation, VerifyResult, RagResult, ConceptResult, MemoryResult, MemoryFact,
)
from vic3_agent.eval.scorers import score_case

def _trace(metrics=None):
    t = RunTrace(case_id="c", run_id="r")
    if metrics: t.metrics = metrics
    return t

def _plan(actions):
    return PlanResult(final_answer="", action_plan=ActionPlan(actions=actions, rationale="r",
        risk_assessment="x"), routing_stats=RoutingStats(),
        validation=Validation(dag_is_valid=True, action_schema_valid=True, used_forbidden_action=False))

def test_planning_pass():
    case = parse_case({"id":"p","type":"planning","goal":"g","state_file":"s",
        "expected_actions":["reduce_construction"],"expected_reasons":["deficit"]})
    rr = RunResult(case_id="p", run_id="r",
        plan_result=_plan([ActionItem(action_id="reduce_construction", priority=1, reason="deficit")]),
        verify_result=VerifyResult(action_legality_rate=1.0, forbidden_action_violation=False,
            missing_expected_actions=[], matched_expected_reasons=["deficit"], passed=True), trace=_trace())
    out = score_case(case, rr, rr.trace)
    assert out.passed and out.reason is None

def test_planning_fail_missing_action():
    case = parse_case({"id":"p","type":"planning","goal":"g","state_file":"s",
        "expected_actions":["reduce_construction","build_coal_mine"],"expected_reasons":["deficit"]})
    rr = RunResult(case_id="p", run_id="r",
        plan_result=_plan([ActionItem(action_id="reduce_construction", priority=1, reason="deficit")]),
        verify_result=VerifyResult(action_legality_rate=1.0, forbidden_action_violation=False,
            missing_expected_actions=["build_coal_mine"], matched_expected_reasons=["deficit"], passed=True),
        trace=_trace())
    out = score_case(case, rr, rr.trace)
    assert not out.passed and "build_coal_mine" in out.reason

def test_retrieval_pass_and_fail():
    case = parse_case({"id":"r","type":"retrieval","query":"q","expected_concepts":["A","B"]})
    ok = RunResult(case_id="r", run_id="r", rag_result=RagResult(normalized_concepts=["A","B","C"]), trace=_trace())
    bad = RunResult(case_id="r", run_id="r", rag_result=RagResult(normalized_concepts=["A","C"]), trace=_trace())
    assert score_case(case, ok, ok.trace).passed
    assert not score_case(case, bad, bad.trace).passed

def test_slang_pass_and_fail():
    case = parse_case({"id":"s","type":"slang_mapping","query":"q","expected_slang":"种田",
        "expected_meaning":"peaceful dev","expected_concepts":["Construction Sector"]})
    ok = RunResult(case_id="s", run_id="r",
        concept_result=ConceptResult(normalized_concepts=["Construction Sector","X"], summary="peaceful dev"), trace=_trace())
    bad = RunResult(case_id="s", run_id="r",
        concept_result=ConceptResult(normalized_concepts=["A","B","C","D","E","Construction Sector"], summary="peaceful dev"), trace=_trace())
    assert score_case(case, ok, ok.trace).passed
    assert not score_case(case, bad, bad.trace).passed

def test_memory_pass_and_fail():
    case = parse_case({"id":"m","type":"temporal_memory","query":"q",
        "events":[{"turn":2,"event":"deficit happened","reference_time":"t"}],
        "expected_memory_hits":[2],"expected_causal_chain":["deficit then radicals"]})
    tr = _trace({"group_isolation_pass_rate":1.0,"episode_write_success_rate":1.0})
    ok = RunResult(case_id="m", run_id="r", memory_result=MemoryResult(
        facts=[MemoryFact(uuid="f",fact="deficit happened",group_id="case_m")],
        causal_chain_summary="deficit then radicals"), trace=tr)
    assert score_case(case, ok, tr).passed
    tr2 = _trace({"group_isolation_pass_rate":1.0,"episode_write_success_rate":1.0})
    bad = RunResult(case_id="m", run_id="r",
        memory_result=MemoryResult(facts=[], causal_chain_summary=""), trace=tr2)
    assert not score_case(case, bad, tr2).passed
