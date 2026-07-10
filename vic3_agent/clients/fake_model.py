"""Deterministic, fixture-driven ModelClient for offline DoT runs (spec 5.1).

Keys off messages[0]['meta'] (the DotPlanner's control message). The real SP5 model reads
'content' and ignores 'meta'; this fake reads only 'meta'.
"""
import json
from pathlib import Path
from vic3_agent.clients.fixtures import FixtureResolver
from vic3_agent.runtime.errors import FixtureMissing
from vic3_agent.runtime.text import normalize

_USAGE = {"prompt_tokens": 0, "completion_tokens": 0}


class FakeModelClient:
    def __init__(self, fixtures_dir):
        self._resolver = FixtureResolver(Path(fixtures_dir) / "index.json")
        self._counter: dict = {}

    async def generate(self, messages: list[dict], temperature: float = 0.0):
        meta = messages[0]["meta"]
        stage, goal = meta["stage"], meta["goal"]
        script = self._resolver.resolve(goal)                 # FixtureMissing if no slug
        key = f"solve:{meta['subtask_id']}" if stage == "solve" else stage
        if key not in script:
            raise FixtureMissing(f"no '{key}' in fixture for goal {normalize(goal)!r}")
        value = script[key]
        if stage in ("decompose", "synthesize"):
            return json.dumps(value), dict(_USAGE)           # JSON content -> string
        if isinstance(value, list):                          # per-attempt sequence (repair)
            ckey = (normalize(goal), key)
            idx = min(self._counter.get(ckey, 0), len(value) - 1)
            self._counter[ckey] = self._counter.get(ckey, 0) + 1
            return value[idx], dict(_USAGE)
        return value, dict(_USAGE)
