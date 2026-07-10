# Recorded vic3-graphrag fixtures (sanitized)

Each `*.json` is a `structuredContent.result` captured from the read-only `vic3-graphrag`
MCP server, trimmed to only the fields the normalizers read. No secrets, no absolute paths,
no large corpus excerpts. The `_fixture_note` key is documentation (JSON has no comments) and
is ignored by the normalizers. Re-capture with `scripts/smoke_graphrag.py` against a real server.

The `graphiti_*.json` fixtures are unwrapped `structuredContent.result` payloads from Graphiti's FastMCP server (SP3). They are produced by `scripts/smoke_graphiti.py` against a real Graphiti server and sanitized before committing.
