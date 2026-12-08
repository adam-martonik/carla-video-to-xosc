"""Backward-compatible shim; canonical module is agents.stages.stage10_simulation.environment."""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module("agents.stages.stage10_simulation.environment")
