# tests/test_scaffold.py
import importlib

def test_package_imports():
    for mod in [
        "vic3_agent",
        "vic3_agent.runtime",
        "vic3_agent.ports",
        "vic3_agent.adapters",
        "vic3_agent.clients",
        "vic3_agent.tools",
        "vic3_agent.eval",
    ]:
        assert importlib.import_module(mod) is not None
