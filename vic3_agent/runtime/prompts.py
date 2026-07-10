from functools import lru_cache
from pathlib import Path

_DIR = Path(__file__).resolve().parents[1] / "prompts"


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    """Load vic3_agent/prompts/<name>.md (SP5 uses the text; the FakeModelClient ignores it)."""
    return (_DIR / f"{name}.md").read_text(encoding="utf-8")
