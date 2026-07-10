# vic3_agent/tools/base.py
from __future__ import annotations
from abc import ABC, abstractmethod
from pydantic import BaseModel, ValidationError
from vic3_agent.runtime.errors import ToolInputError, ToolOutputError, ToolExecutionError
from vic3_agent.runtime.models import ToolCall
from vic3_agent.runtime.trace import TraceRecorder, iso

class BaseTool(ABC):
    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]

    @abstractmethod
    async def _execute(self, args: BaseModel, ctx) -> BaseModel: ...

    async def run(self, args: dict, ctx) -> dict:
        rec = TraceRecorder(ctx.trace)
        call_id = ctx.id_factory.new_id()
        started = ctx.clock.now()

        def emit(status, args_dump, result_dump, error):
            ended = ctx.clock.now()
            rec.record(ToolCall(
                tool_call_id=call_id, tool=self.name,
                started_at=iso(started), ended_at=iso(ended),
                args=args_dump, result_summary=result_dump,
                status=status, error=error,
                latency_ms=round((ended - started).total_seconds() * 1000.0, 6),
            ))

        try:
            parsed = self.input_model.model_validate(args)
        except ValidationError as e:
            emit("error", args if isinstance(args, dict) else {"raw": str(args)},
                 {}, f"input validation: {e.error_count()} errors")
            raise ToolInputError(str(e)) from e

        try:
            raw = await self._execute(parsed, ctx)
        except Exception as e:
            emit("error", parsed.model_dump(), {}, f"execution: {type(e).__name__}: {e}")
            raise ToolExecutionError(str(e)) from e

        try:
            validated = self.output_model.model_validate(
                raw if isinstance(raw, dict) else raw.model_dump())
        except ValidationError as e:
            emit("error", parsed.model_dump(), {}, f"output validation: {e.error_count()} errors")
            raise ToolOutputError(str(e)) from e

        out = validated.model_dump()
        emit("ok", parsed.model_dump(), out, None)
        return out
