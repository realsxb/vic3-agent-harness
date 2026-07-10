#!/usr/bin/env python3
"""Committed stdlib fake of the Graphiti FastMCP-over-stdio server (offline SP3 tests).
Mirrors FastMCP wrapping: Union-typed tools emit structuredContent={"result": payload};
get_status emits FLAT {status,message}. Simulates the async per-group queue: add_memory -> pending;
get_episodes reveals at most ONE pending->processed per call. Sentinels (no _mode needed from the client):
group_id containing 'never' is never processed (drain timeout); any arg containing 'ERR' returns an
ErrorResponse {"result":{"error":...}} (isError False, no status). One JSON line per request; logs->stderr."""
import json, sys

PROTO = "2024-11-05"   # != client's offered 2025-06-18, to exercise the §4 generalization
TOOLS = ["add_memory", "search_memory_facts", "get_episodes", "search_nodes", "get_status"]
_pending, _processed, _seq = {}, {}, [0]

def _w(obj):
    sys.stdout.write(json.dumps(obj) + "\n"); sys.stdout.flush()

def _ep(name, body, gid):
    _seq[0] += 1
    return {"uuid": f"ep-{_seq[0]:04d}", "name": name, "content": body, "group_id": gid,
            "created_at": "1836-01-01T00:00:00Z", "source": "text", "source_description": ""}

def _emit(req_id, sc):
    _w({"jsonrpc": "2.0", "id": req_id,
        "result": {"structuredContent": sc, "content": [{"type": "text", "text": json.dumps(sc)}], "isError": False}})

def _handle_call(req_id, params):
    name, args = params.get("name"), (params.get("arguments") or {})
    if args.get("_mode") == "error" or "ERR" in json.dumps(args, ensure_ascii=False):
        return _emit(req_id, {"result": {"error": "forced error"}})       # Union ErrorResponse, wrapped
    gids = args.get("group_ids") or ([args["group_id"]] if args.get("group_id") else [])
    gids = gids if isinstance(gids, list) else [gids]
    never = args.get("_mode") == "never_processed" or any("never" in str(g) for g in gids)
    if name == "add_memory":
        gid = (args.get("group_id") or "main")
        if not never:
            _pending.setdefault(gid, []).append(_ep(args.get("name", ""), args.get("episode_body", ""), gid))
        _emit(req_id, {"result": {"message": f"Episode '{args.get('name','')}' queued for processing in group '{gid}'"}})
    elif name == "get_episodes":
        for g in gids:
            if _pending.get(g):
                _processed.setdefault(g, []).append(_pending[g].pop(0))   # reveal ONE per call
        eps = [e for g in gids for e in _processed.get(g, [])]
        _emit(req_id, {"result": {"message": "ok", "episodes": eps[: args.get("max_episodes", 10)]}})
    elif name == "search_memory_facts":
        facts = [{"uuid": f"f-{e['uuid']}", "name": "FACT", "fact": e["content"], "source_node_uuid": "n1",
                  "target_node_uuid": "n2", "group_id": g, "valid_at": "1837-01-01T00:00:00Z"}
                 for g in gids for e in _processed.get(g, [])]
        _emit(req_id, {"result": {"message": "ok", "facts": facts}})
    elif name == "search_nodes":
        _emit(req_id, {"result": {"message": "ok", "nodes": []}})
    elif name == "get_status":
        _emit(req_id, {"status": "ok", "message": "fake graphiti up"})     # FLAT (non-Union)
    else:
        _emit(req_id, {"result": {"error": f"unknown tool {name}"}})

def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            m = json.loads(line)
        except json.JSONDecodeError:
            continue
        method, mid = m.get("method"), m.get("id")
        if method == "notifications/initialized" or mid is None:
            continue
        if method == "initialize":
            _w({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": PROTO, "capabilities": {},
                "serverInfo": {"name": "Graphiti Agent Memory", "version": "fake"}}})
        elif method == "tools/list":
            _w({"jsonrpc": "2.0", "id": mid, "result": {
                "tools": [{"name": n, "annotations": {"readOnlyHint": n != "add_memory"}} for n in TOOLS]}})
        elif method == "tools/call":
            _handle_call(mid, m.get("params") or {})
        else:
            _w({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "method not found"}})

if __name__ == "__main__":
    main()
