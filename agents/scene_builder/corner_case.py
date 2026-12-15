"""Backward-compatible shim; canonical module is agents.stages.stage2_corner_case.corner_case."""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module("agents.stages.stage2_corner_case.corner_case")
