from vic3_agent.runtime.router import HeuristicRouter, AlwaysSLM, AlwaysLLM

def test_heuristic_routes_retrieval_to_llm():
    assert HeuristicRouter().route({"type": "retrieval"}) == "LLM"

def test_heuristic_routes_non_retrieval_to_slm():
    assert HeuristicRouter().route({"type": "analysis"}) == "SLM"
    assert HeuristicRouter().route({"type": "action"}) == "SLM"
    assert HeuristicRouter().route({}) == "SLM"

def test_always_variants():
    assert AlwaysSLM().route({"type": "retrieval"}) == "SLM"
    assert AlwaysLLM().route({"type": "analysis"}) == "LLM"
