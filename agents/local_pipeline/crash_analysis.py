"""Backward-compatible shim; canonical module is agents.stages.stage02_crash_analysis.crash_analysis."""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module("agents.stages.stage02_crash_analysis.crash_analysis")
