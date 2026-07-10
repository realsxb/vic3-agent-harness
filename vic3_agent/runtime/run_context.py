# vic3_agent/runtime/run_context.py
from __future__ import annotations
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Protocol
from vic3_agent.runtime.models import RunTrace

class Clock(Protocol):
    def now(self) -> datetime: ...

class IdFactory(Protocol):
    def new_id(self) -> str: ...

class SystemClock:
    def now(self) -> datetime:
        return datetime.now(timezone.utc)

class UuidFactory:
    def new_id(self) -> str:
        return str(uuid.uuid4())

class FixedClock:
    """Deterministic clock: advances by step on each now()."""
    def __init__(self, start: datetime, step: timedelta = timedelta(milliseconds=1)):
        self._t = start
        self._step = step
    def now(self) -> datetime:
        t = self._t
        self._t = self._t + self._step
        return t

class CounterIdFactory:
    def __init__(self, prefix: str = "id-"):
        self._prefix, self._n = prefix, 0
    def new_id(self) -> str:
        self._n += 1
        return f"{self._prefix}{self._n:04d}"

@dataclass
class RunContext:
    case_id: str
    run_id: str
    clock: Clock
    id_factory: IdFactory
    reference_time: str
    trace: RunTrace
    turn_id: int = 0

    @property
    def memory_group_id(self) -> str:
        return f"case_{self.case_id}"

    @property
    def saga_id(self) -> str:
        return f"run_{self.run_id}_{self.case_id}"

    @classmethod
    def new(cls, case_id: str, run_id: str, clock: Clock, id_factory: IdFactory,
            reference_time: str = "1836-01-01T00:00:00Z", user_goal: str = "") -> "RunContext":
        return cls(case_id=case_id, run_id=run_id, clock=clock, id_factory=id_factory,
                   reference_time=reference_time,
                   trace=RunTrace(case_id=case_id, run_id=run_id, user_goal=user_goal))
