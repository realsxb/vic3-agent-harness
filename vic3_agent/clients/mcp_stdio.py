# vic3_agent/clients/mcp_stdio.py
from __future__ import annotations
import json, os, queue, subprocess, threading

class McpError(Exception): ...
class McpUnavailable(McpError): ...   # spawn/initialize failure -> callers SKIP
class McpTimeout(McpError): ...

class McpStdioClient:
    def __init__(self, command, args, cwd=None, env=None, timeout=30.0,
                 protocol_version="2025-06-18", client_name="vic3-agent",
                 expected_server_name=None):
        self._cmd = [command, *args]
        self._cwd, self._env, self._timeout = cwd, env, timeout
        self._proto, self._client_name = protocol_version, client_name
        self._expected_name = expected_server_name
        self.server_protocol = None
        self._proc = None
        self._out: queue.Queue = queue.Queue()
        self._err: list[str] = []
        self._id = 0

    def start(self) -> None:
        full_env = {**os.environ, **self._env} if self._env else None
        try:
            self._proc = subprocess.Popen(
                self._cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                cwd=self._cwd, env=full_env, text=True, encoding="utf-8", bufsize=1)
        except OSError as exc:
            raise McpUnavailable(f"failed to start server: {exc}") from exc
        threading.Thread(target=self._pump_out, daemon=True).start()
        threading.Thread(target=self._pump_err, daemon=True).start()

    def _pump_out(self):
        for line in self._proc.stdout:
            self._out.put(line)
        self._out.put(None)

    def _pump_err(self):
        for line in self._proc.stderr:
            self._err.append(line)

    def _stderr(self):
        return "".join(self._err).strip()

    def _send(self, msg):
        try:
            self._proc.stdin.write(json.dumps(msg) + "\n"); self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise McpUnavailable(f"server stdin closed: {exc}; stderr: {self._stderr()}") from exc

    def _recv(self):
        try:
            line = self._out.get(timeout=self._timeout)
        except queue.Empty:
            raise McpTimeout(f"no response within {self._timeout}s; stderr: {self._stderr()}")
        if line is None:
            raise McpUnavailable(f"server closed stdout; stderr: {self._stderr()}")
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            raise McpError(f"invalid JSON from server: {exc}: {line!r}") from exc

    def request(self, method, params=None):
        self._id += 1
        msg = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            msg["params"] = params
        self._send(msg)
        resp = self._recv()
        if resp.get("id") != self._id:                       # id-correlation guard (stray-line safety)
            raise McpError(f"response id {resp.get('id')!r} != request id {self._id}")
        return resp

    def initialize(self):
        try:
            resp = self.request("initialize", {"protocolVersion": self._proto, "capabilities": {},
                                               "clientInfo": {"name": self._client_name, "version": "0"}})
        except McpTimeout as exc:
            raise McpUnavailable(f"initialize timed out: {exc}") from exc
        result = resp.get("result") or {}
        name = (result.get("serverInfo") or {}).get("name")
        if not name:                                          # require a non-empty server name
            raise McpUnavailable(f"missing serverInfo.name: {name!r}")
        if self._expected_name is not None and name != self._expected_name:
            raise McpUnavailable(f"unexpected serverInfo.name: {name!r} (wanted {self._expected_name!r})")
        self.server_protocol = result.get("protocolVersion")  # accept & store negotiated proto (no equality assert)
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return result

    def list_tools(self):
        return (self.request("tools/list").get("result") or {}).get("tools") or []

    def call_tool(self, name, arguments):
        resp = self.request("tools/call", {"name": name, "arguments": arguments})
        if "error" in resp or "result" not in resp:                       # (1)
            raise McpError(f"tools/call error: {resp.get('error')}")
        result = resp["result"]
        sc = result.get("structuredContent")
        if not isinstance(sc, dict):                                      # (2)
            raise McpError(f"missing structuredContent (isError={result.get('isError')})")
        if result.get("isError") is True:                                 # (3)
            raise McpError(f"tool isError: {sc.get('error') or 'unknown'}")
        if sc.get("status") == "error":                                   # (4)
            raise McpError(f"tool status=error: {sc.get('error')}")
        return sc

    def close(self):
        if self._proc is None:
            return
        try:
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill(); self._proc.wait()
        self._proc = None

    def __enter__(self):
        return self
    def __exit__(self, *exc):
        self.close()
