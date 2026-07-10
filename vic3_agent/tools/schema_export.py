# vic3_agent/tools/schema_export.py
from __future__ import annotations
import json
from pathlib import Path
from vic3_agent.tools.game_tools import (
    GameReadStateTool, GameListActionsTool, GameApplyActionTool, GameVerifyPlanTool)
from vic3_agent.tools.rag_tools import RagExplainTool, RagRetrieveTool, ConceptLookupTool
from vic3_agent.tools.memory_tools import MemoryWriteEpisodeTool, MemorySearchTool
from vic3_agent.tools.dot_tools import DotPlanAndExecuteTool

TOOL_CLASSES = [
    GameReadStateTool, GameListActionsTool, GameApplyActionTool, GameVerifyPlanTool,
    RagExplainTool, RagRetrieveTool, ConceptLookupTool,
    MemoryWriteEpisodeTool, MemorySearchTool, DotPlanAndExecuteTool,
]

def build_schema() -> dict:
    return {c.name: {"description": c.description,
                     "input_schema": c.input_model.model_json_schema(),
                     "output_schema": c.output_model.model_json_schema()}
            for c in TOOL_CLASSES}

def write_schema(out: str = "configs/tools.schema.json") -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(
        json.dumps(build_schema(), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8")
