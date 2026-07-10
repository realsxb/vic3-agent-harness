#!/usr/bin/env python3
"""Committed stdlib fake of the vic3-graphrag stdio MCP server (offline SP2 tests).
Line-delimited JSON-RPC: initialize / tools/list / tools/call. tools/call honors
arguments["_mode"] to drive scenarios. Diagnostics (none here) go to stderr. One JSON line per request."""
import json, sys, time

PROTO = "2025-06-18"
TOOLS = ["concept.lookup", "concept.search", "concept.get", "rag.retrieve", "rag.explain"]

def _sc(result, status="ok", error=None):
    return {"status": status, "result": result, "error": error}

EXPLAIN_OK = {
    "summary_terms": [{"concept_id": "player_concept#economic_vampire",
                       "canonical_name": "economic vampire",
                       "short_definition": "player slang for a foreign-investment dynamic"}],
    "official_context": [{"block_id": "b#1", "title": "ideologies", "snippet": "..."}],
    "player_context": [{"chunk_id": "c#1", "source_id": "s#1",
                        "player_corpus_variant": "current", "snippet": "..."}],
    "evidence_quotes": [], "source_ids": ["s#1"], "wiki_block_ids": [], "warnings": [],
}
RETRIEVE_OK = {
    "grounding_bundle": [
        {"result_type": "concept", "id": "player_concept#economic_vampire",
         "title": "economic vampire", "score": 0.9, "rank": 1,
         "match_reasons": [], "refs": {"concept_id": "player_concept#economic_vampire"}},
        {"result_type": "player_chunk", "id": "player_chunk#x", "title": None,
         "score": 0.5, "rank": 2, "match_reasons": [], "refs": {}},
    ],
    "concept_results": [], "player_results": [], "wiki_results": [], "warnings": [],
}
LOOKUP_OK = {"query": "LF", "normalized_query": "lf", "match_status": "exact_unique",
             "matches": [{"concept_id": "player_concept#laissez_faire", "canonical_name": "Laissez-Faire",
                          "concept_type": "player_concept", "short_definition": "economic-system law (LF)"}]}
LOOKUP_AMBIGUOUS = {"query": "x", "normalized_query": "x", "match_status": "ambiguous",
                    "matches": [{"concept_id": "c#1", "canonical_name": "First", "short_definition": "d1"},
                                {"concept_id": "c#2", "canonical_name": "Second", "short_definition": "d2"}]}

def _write(obj):
    sys.stdout.write(json.dumps(obj) + "\n"); sys.stdout.flush()

def _result_for(name, args):
    if name == "rag.explain":
        empty = args.get("_mode") == "empty_terms" or args.get("query") == "needs_fallback"
        return _sc({**EXPLAIN_OK, "summary_terms": []} if empty else EXPLAIN_OK)
    if name == "rag.retrieve":
        return _sc(RETRIEVE_OK)
    if name in ("concept.lookup", "concept.search", "concept.get"):
        return _sc(LOOKUP_AMBIGUOUS if args.get("_mode") == "ambiguous" else LOOKUP_OK)
    return _sc({}, status="error", error={"code": -32601, "message": f"unknown tool {name}"})

def _handle_call(req_id, params):
    args = (params.get("arguments") or {})
    mode = args.get("_mode")
    if mode == "delay":
        time.sleep(5.0)
    if mode == "stray":
        _write({"jsonrpc": "2.0", "id": -1, "result": {"stray": True}})  # wrong id -> client id-mismatch
    sc = _result_for(params.get("name"), args)
    result = {"structuredContent": sc, "content": [{"type": "text", "text": json.dumps(sc)}],
              "isError": (mode == "is_error") or (sc["status"] == "error")}
    if mode == "missing_sc":
        result.pop("structuredContent")
    if mode == "tool_error":
        result["structuredContent"] = _sc({}, status="error", error={"code": 1, "message": "forced"})
        result["isError"] = False
    _write({"jsonrpc": "2.0", "id": req_id, "result": result})

def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        method, req_id = msg.get("method"), msg.get("id")
        if method == "notifications/initialized" or req_id is None:
            continue  # notification: no response
        if method == "initialize":
            _write({"jsonrpc": "2.0", "id": req_id, "result": {
                "protocolVersion": PROTO, "capabilities": {},
                "serverInfo": {"name": "vic3-graphrag", "version": "fake"}}})
        elif method == "tools/list":
            _write({"jsonrpc": "2.0", "id": req_id, "result": {
                "tools": [{"name": n, "annotations": {"readOnlyHint": True}} for n in TOOLS]}})
        elif method == "tools/call":
            _handle_call(req_id, msg.get("params") or {})
        else:
            _write({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "method not found"}})

if __name__ == "__main__":
    main()
