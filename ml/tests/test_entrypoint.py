import importlib
import sys


def test_importing_main_module_does_not_run_the_cli(monkeypatch):
    """Windows DataLoader workers (spawn) re-import __main__; that must not start a second training run."""
    calls = []
    monkeypatch.setattr("solarsense_ml.cli.main", lambda: calls.append(1))
    monkeypatch.delitem(sys.modules, "solarsense_ml.__main__", raising=False)
    importlib.import_module("solarsense_ml.__main__")
    assert calls == []
