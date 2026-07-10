# vic3_agent/clients/graphrag_config.py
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

@dataclass(frozen=True)
class Resolution:
    spec: LaunchSpec | None
    source: str            # "env" | "config" | "none"
    reason: str | None

CONFIG_REL = Path("configs/mcp_graphrag.json")

def _resolve_python(python: str) -> str | None:
    p = Path(python)
    if p.is_file():
        return str(p.resolve())
    return shutil.which(python)   # None if not on PATH

def _validate(python, script, args, cwd, env, source) -> Resolution:
    rp = _resolve_python(python or "")
    if rp is None:
        return Resolution(None, source, f"python {python!r} not found (not a file, not on PATH)")
    if not (script and Path(script).is_file()):
        return Resolution(None, source, f"script {script!r} does not exist")
    return Resolution(LaunchSpec(rp, str(Path(script)), list(args or []), cwd, dict(env or {})), source, None)

def _from_env() -> Resolution | None:
    py, sc = os.environ.get("VIC3_GRAPHRAG_PYTHON"), os.environ.get("VIC3_GRAPHRAG_SCRIPT")
    if not py or not sc:
        return None
    return _validate(py, sc, shlex.split(os.environ.get("VIC3_GRAPHRAG_ARGS", "")),
                     os.environ.get("VIC3_GRAPHRAG_CWD") or None, {}, "env")

def _from_config(base: Path) -> Resolution | None:
    path = base / CONFIG_REL
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return Resolution(None, "config", f"{path} is invalid JSON: {exc}")
    return _validate(data.get("python", ""), data.get("script", ""), data.get("args", []),
                     data.get("cwd"), data.get("env", {}), "config")

def resolve_launch_spec(base_dir="." ) -> Resolution:
    base = Path(base_dir)
    for res in (_from_env(), _from_config(base)):
        if res is not None:
            return res
    return Resolution(None, "none",
                      "no launch config: set VIC3_GRAPHRAG_PYTHON + VIC3_GRAPHRAG_SCRIPT, or create "
                      "configs/mcp_graphrag.json (see configs/mcp_graphrag.example.json)")
