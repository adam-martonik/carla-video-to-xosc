"""Backward-compatible shim; canonical module is agents.stages.stage04_actor_interpretation.actor_interpretation."""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module("agents.stages.stage04_actor_interpretation.actor_interpretation")
