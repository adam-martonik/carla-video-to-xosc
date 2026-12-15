"""Backward-compatible shim; canonical module is agents.stages.stage4_imprint.synthetic_traffic."""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module("agents.stages.stage4_imprint.synthetic_traffic")
