"""Stage 11: Check & export (CARLA map loading, simulation check loop, variants, report)."""
from .phase2 import (  # noqa: F401
    _connect_carla,
    _load_map_with_fallback,
    _road_map_signature,
    phase2,
    phase2_variants,
    report,
)
