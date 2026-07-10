# vic3_agent/clients/fixtures.py
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from vic3_agent.runtime.errors import FixtureMissing
from vic3_agent.runtime.text import normalize

class FixtureResolver:
    """Resolve a payload dict from a normalized string key via an index.json."""
    def __init__(self, index_path: Path):
        index_path = Path(index_path)
        self._dir = index_path.parent
        raw = json.loads(index_path.read_text(encoding="utf-8"))
        self._index: dict[str, str] = {normalize(k): v for k, v in raw.items()}  # normalize keys on load

    def resolve(self, key: str) -> dict[str, Any]:
        nkey = normalize(key)
        fname = self._index.get(nkey)
        if fname is None:
            raise FixtureMissing(f"no fixture for key: {nkey!r}")
        return json.loads((self._dir / fname).read_text(encoding="utf-8"))
