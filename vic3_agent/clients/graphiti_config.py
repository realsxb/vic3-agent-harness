# vic3_agent/clients/graphiti_config.py
from __future__ import annotations
import json, os, shlex, shutil
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class LaunchSpec:
    python: str
    script: str
    args: list[str]
    cwd: str | None
    env: dict
    timeout: float | None = None         # -> GraphitiMcpClient(timeout=...)
    drain_timeout: float | None = None   # -> GraphitiMcpClient(drain_timeout=...)
    drain_poll: float | None = None      # -> GraphitiMcpClient(drain_poll_interval=...)

@dataclass(frozen=True)
class Resolution:
    spec: LaunchSpec | None
    source: str           # "env" | "config" | "none"
    reason: str | None

CONFIG_REL = Path("configs/mcp_graphiti.json")

def _resolve_python(python: str) -> str | None:
    p = Path(python)
    return str(p.resolve()) if p.is_file() else shutil.which(python)

def _f(x):
    try:
        return float(x) if x not in (None, "") else None
    except (TypeError, ValueError):
        return None

def _validate(python, script, args, cwd, env, source, timeout=None, drain_timeout=None, drain_poll=None) -> Resolution:
    rp = _resolve_python(python or "")
    if rp is None:
        return Resolution(None, source, f"python {python!r} not found (not a file, not on PATH)")
    if not (script and Path(script).is_file()):
        return Resolution(None, source, f"script {script!r} does not exist")
    return Resolution(LaunchSpec(rp, str(Path(script)), list(args or []), cwd, dict(env or {}),
                                 _f(timeout), _f(drain_timeout), _f(drain_poll)), source, None)

def _from_env() -> Resolution | None:
    py, sc = os.environ.get("VIC3_GRAPHITI_PYTHON"), os.environ.get("VIC3_GRAPHITI_SCRIPT")
    if not py or not sc:
        return None
    env = {}
    raw = os.environ.get("VIC3_GRAPHITI_ENV")
    if raw:
        try:
            env = json.loads(raw)
        except json.JSONDecodeError:
            return Resolution(None, "env", "VIC3_GRAPHITI_ENV is invalid JSON")
    return _validate(py, sc, shlex.split(os.environ.get("VIC3_GRAPHITI_ARGS", "")),
                     os.environ.get("VIC3_GRAPHITI_CWD") or None, env, "env",
                     os.environ.get("VIC3_GRAPHITI_TIMEOUT"),
                     os.environ.get("VIC3_GRAPHITI_DRAIN_TIMEOUT"), os.environ.get("VIC3_GRAPHITI_DRAIN_POLL"))

def _from_config(base: Path) -> Resolution | None:
    path = base / CONFIG_REL
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return Resolution(None, "config", f"{path} is invalid JSON: {exc}")
    return _validate(data.get("python", ""), data.get("script", ""), data.get("args", []),
                     data.get("cwd"), data.get("env", {}), "config",
                     data.get("timeout"), data.get("drain_timeout"), data.get("drain_poll"))

def resolve_launch_spec(base_dir="." ) -> Resolution:
    base = Path(base_dir)
    for res in (_from_env(), _from_config(base)):
        if res is not None:
            return res
    return Resolution(None, "none",
                      "no launch config: set VIC3_GRAPHITI_PYTHON + VIC3_GRAPHITI_SCRIPT, or create "
                      "configs/mcp_graphiti.json (see configs/mcp_graphiti.example.json)")
