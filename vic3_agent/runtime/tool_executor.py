"""Whitelist-only, non-recursive tool executors for DoT subtasks (spec 5.2).

FakeToolExecutor   -> offline harness path (canned, no RunContext, byte-stable).
RegistryToolExecutor -> SP5/real-tool path (added in a later task; NOT wired into the harness in SP4).
"""

READ_WHITELIST = {
    "rag.explain", "rag.retrieve", "concept.lookup",
    "memory.search", "game.read_state", "game.list_actions",
}


class ToolNotWhitelisted(Exception):
    """A subtask tried to call a tool outside the read-only whitelist (incl. dot.plan_and_execute)."""


class FakeToolExecutor:
    def __init__(self, canned: dict, whitelist=READ_WHITELIST):
        self._canned = dict(canned)
        self._whitelist = set(whitelist)

    def descriptors(self) -> list[dict]:
        return [{"name": n} for n in sorted(self._whitelist)]

    async def call(self, name: str, args: dict) -> dict:
        if name not in self._whitelist:
            raise ToolNotWhitelisted(name)
        return self._canned.get(name, {})


class RegistryToolExecutor:
    """Whitelist-only adapter over a ToolRegistry, with the per-case RunContext bound at construction.

    SP5/real-tool path — unit-tested only, NOT wired into BenchmarkHarness in SP4.
    """
    def __init__(self, registry, ctx, whitelist=READ_WHITELIST):
        self._registry = registry
        self._ctx = ctx
        self._whitelist = set(whitelist)

    def descriptors(self) -> list[dict]:
        return [s for s in self._registry.public_specs() if s["name"] in self._whitelist]

    async def call(self, name: str, args: dict) -> dict:
        if name not in self._whitelist:
            raise ToolNotWhitelisted(name)
        return await self._registry.call(name, args, self._ctx)
