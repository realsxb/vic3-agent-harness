# vic3_agent/eval/scorers.py
from __future__ import annotations
from vic3_agent.runtime.models import ScoreOutput, RunResult, RunTrace
from vic3_agent.runtime.text import matches, normalize

def _rate(num: int, den: int) -> float:
    return round(num / den, 6) if den else 1.0

def planning_scorer(case, rr: RunResult, trace: RunTrace) -> ScoreOutput:
    plan, verify = rr.plan_result, rr.verify_result
    planned = [a.action_id for a in plan.action_plan.actions] if plan else []
    expected = case.expected_actions
    coverage = _rate(sum(1 for a in expected if a in planned), len(expected))
    schema_valid = bool(plan and plan.validation.action_schema_valid)
    dag_ok = bool(plan and plan.validation.dag_is_valid)
    legality = verify.action_legality_rate if verify else 0.0
    forbidden = verify.forbidden_action_violation if verify else True
    missing = verify.missing_expected_actions if verify else list(expected)
    matched = set(verify.matched_expected_reasons) if verify else set()
    reasons_ok = all(r in matched for r in case.expected_reasons)
    metrics = {"action_legality_rate": legality, "coverage": coverage,
               "dag_validity": 1.0 if dag_ok else 0.0,
               "forbidden_action_violation": 1.0 if forbidden else 0.0}
    passed = bool(schema_valid and legality == 1.0 and not forbidden and coverage == 1.0 and reasons_ok)
    reason = None
    if not passed:
        if missing: reason = f"missing expected action {missing[0]}"
        elif forbidden: reason = "used a forbidden action"
        elif legality != 1.0: reason = "plan contains an illegal action"
        elif not reasons_ok:
            reason = "unmatched expected reason: " + next(r for r in case.expected_reasons if r not in matched)
        else: reason = "action schema invalid"
    return ScoreOutput(passed=passed, score=coverage, metrics=metrics, reason=reason)

def retrieval_scorer(case, rr: RunResult, trace: RunTrace) -> ScoreOutput:
    pred = rr.rag_result.normalized_concepts if rr.rag_result else []
    expected = case.expected_concepts
    def rank(e):
        for i, p in enumerate(pred):
            if matches(e, p): return i + 1
        return 0
    hit = sum(1 for e in expected if rank(e) > 0)
    top5 = sum(1 for e in expected if 0 < rank(e) <= 5)
    first = min((rank(e) for e in expected if rank(e) > 0), default=0)
    metrics = {"concept_hit_rate": _rate(hit, len(expected)),
               "recall_at_5": _rate(top5, len(expected)),
               "mrr": round(1.0 / first, 6) if first else 0.0}
    passed = metrics["concept_hit_rate"] == 1.0
    reason = None if passed else "missed concepts: " + ", ".join(e for e in expected if rank(e) == 0)
    return ScoreOutput(passed=passed, score=metrics["concept_hit_rate"], metrics=metrics, reason=reason)

def slang_scorer(case, rr: RunResult, trace: RunTrace) -> ScoreOutput:
    pred = rr.concept_result.normalized_concepts if rr.concept_result else []
    expected = case.expected_concepts
    def _concept_match(e: str, p: str) -> bool:
        return normalize(e) in normalize(p)
    top1 = 1.0 if (pred and any(_concept_match(e, pred[0]) for e in expected)) else 0.0
    top5 = 1.0 if any(_concept_match(e, p) for e in expected for p in pred[:5]) else 0.0
    summary = rr.concept_result.summary if rr.concept_result else ""
    rag_terms = " ".join(rr.rag_result.summary_terms) if rr.rag_result else ""
    meaning_ok = matches(case.expected_meaning, summary) or matches(case.expected_meaning, rag_terms)
    metrics = {"slang_top1_accuracy": top1, "slang_top5_accuracy": top5,
               "meaning_matched": 1.0 if meaning_ok else 0.0}
    passed = bool(top5 == 1.0 and meaning_ok)
    reason = None if passed else ("expected concept not in top-5" if top5 != 1.0 else "expected_meaning not matched")
    return ScoreOutput(passed=passed, score=top5, metrics=metrics, reason=reason)

def memory_scorer(case, rr: RunResult, trace: RunTrace) -> ScoreOutput:
    facts = [f.fact for f in (rr.memory_result.facts if rr.memory_result else [])]
    summary = rr.memory_result.causal_chain_summary if rr.memory_result else ""
    by_turn = {e.turn: e.event for e in case.events}
    hit = sum(1 for t in case.expected_memory_hits if any(matches(by_turn.get(t, ""), f) for f in facts))
    chain = sum(1 for c in case.expected_causal_chain
                if matches(c, summary) or any(matches(c, f) for f in facts))
    hit_rate = _rate(hit, len(case.expected_memory_hits))
    chain_rate = _rate(chain, len(case.expected_causal_chain))
    isolation = float(trace.metrics.get("group_isolation_pass_rate", 1.0))
    write_rate = float(trace.metrics.get("episode_write_success_rate", 1.0))
    metrics = {"temporal_memory_hit_rate": hit_rate, "causal_chain_hit_rate": chain_rate,
               "group_isolation_pass_rate": isolation, "episode_write_success_rate": write_rate}
    passed = bool(hit_rate == 1.0 and chain_rate >= 0.5 and isolation == 1.0)
    reason = None
    if not passed:
        reason = ("missing expected memory hit" if hit_rate != 1.0
                  else "causal chain hit rate below 0.5" if chain_rate < 0.5
                  else "group isolation failed")
    return ScoreOutput(passed=passed, score=hit_rate, metrics=metrics, reason=reason)

SCORERS = {"planning": planning_scorer, "retrieval": retrieval_scorer,
           "slang_mapping": slang_scorer, "temporal_memory": memory_scorer}

def score_case(case, run_result: RunResult, trace: RunTrace) -> ScoreOutput:
    return SCORERS[case.type](case, run_result, trace)
