import inspect
from vic3_agent.ports import ToolExecutor, ModelClient, Router, DotPlanner

def test_toolexecutor_protocol_shape():
    assert hasattr(ToolExecutor, "descriptors") and hasattr(ToolExecutor, "call")
    sig = inspect.signature(ToolExecutor.call)
    assert list(sig.parameters) == ["self", "name", "args"]   # 2-arg, NO ctx
    assert inspect.iscoroutinefunction(ToolExecutor.call)

def test_existing_ports_unchanged():
    assert list(inspect.signature(ModelClient.generate).parameters) == ["self", "messages", "temperature"]
    assert list(inspect.signature(Router.route).parameters) == ["self", "subtask"]
    assert inspect.iscoroutinefunction(DotPlanner.plan_and_execute)
