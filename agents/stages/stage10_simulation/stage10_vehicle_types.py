"""
Canonical vehicle taxonomy, physical dimensions, kinematic limits, sensor mounts,
OpenSCENARIO categories, and CARLA blueprint fallback chains.

Single source of truth imported by scene_spec, vehicle_tracks, vehicle_tracker,
vehicle_classifier, scene_builder, motion_runner, carla_env, xosc_writer,
traj_smoothing, and sensor_suite.
"""

# 12 canonical vehicle classes + pedestrian
VEHICLE_TYPES = (
    "car",
    "hatchback",
    "suv",
    "pickup",
    "van",
    "truck",
    "bus",
    "motorcycle",
    "bike",
    "police",
    "ambulance",
    "firetruck",
)
EGO_TYPES = ("car", "hatchback", "suv", "pickup", "van", "truck", "bus", "motorcycle")
ACTOR_TYPES = VEHICLE_TYPES + ("pedestrian",)

COARSE_TYPES = frozenset({"car", "truck"})
FINE_SUBTYPES = frozenset({"hatchback", "suv", "pickup", "van", "bus", "police", "ambulance", "firetruck"})
EMERGENCY_TYPES = frozenset({"police", "ambulance", "firetruck"})

# Ultralytics / COCO class IDs -> canonical class (bus=5 is kept distinct from truck=7!)
COCO_TO_VTYPE = {
    0: "pedestrian",
    1: "bike",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
COCO_VEHICLE_IDS = (1, 2, 3, 5, 7)
COCO_ALL_IDS = (0, 1, 2, 3, 5, 7)

# Compatibility groups used for tracklet stitching & safe type refinement.
# Pickups, vans, and ambulances bridge passenger & heavy COCO boxes so YOLO flips
# between COCO car (2) and truck (7) across frames do not break track continuity.
_COMPAT_GROUPS = {
    "pedestrian": frozenset({"pedestrian"}),
    "bike":       frozenset({"two_wheeler"}),
    "motorcycle": frozenset({"two_wheeler"}),
    "car":        frozenset({"passenger"}),
    "hatchback":  frozenset({"passenger"}),
    "suv":        frozenset({"passenger"}),
    "police":     frozenset({"passenger"}),
    "pickup":     frozenset({"passenger", "heavy"}),
    "van":        frozenset({"passenger", "heavy"}),
    "ambulance":  frozenset({"passenger", "heavy"}),
    "truck":      frozenset({"heavy"}),
    "bus":        frozenset({"heavy"}),
    "firetruck":  frozenset({"heavy"}),
}

# Physical, kinematic, sensor, OpenSCENARIO, and CARLA blueprint metadata per class.
# Note: carla_blueprints keeps existing stock CARLA 1.0 blueprint IDs first for the
# original 7 classes, followed by CARLA 0.9.x/alternate fallbacks.
TYPE_SPECS = {
    "car": {
        "height_m": 1.48, "height_std_m": 0.14, "width_m": 1.88, "length_m": 4.70, "half_len_m": 2.40,
        "wheelbase_m": 2.80, "track_m": 1.60, "wheel_m": 0.66, "mass_kg": 1500.0, "steer_rad": 0.55,
        "xosc_category": "car",
        "dashcam_mount": (1.20, 0.0, 1.35, -3.0),
        "sensor_envelope": (2.35, 0.95, 1.48, 1.15, 1.35),
        "kinematic_limits": {"max_speed": 45.0, "max_accel": 4.5, "max_decel": 9.5, "max_jerk": 8.0, "max_lat_accel": 6.0},
        "carla_blueprints": (
            "vehicle.dodge.charger",
            "vehicle.dodge.charger_2020",
            "vehicle.tesla.model3",
            "vehicle.lincoln.mkz_2020",
            "vehicle.audi.a2",
        ),
    },
    "hatchback": {
        "height_m": 1.46, "height_std_m": 0.12, "width_m": 1.78, "length_m": 4.10, "half_len_m": 2.10,
        "wheelbase_m": 2.55, "track_m": 1.54, "wheel_m": 0.62, "mass_kg": 1250.0, "steer_rad": 0.58,
        "xosc_category": "car",
        "dashcam_mount": (1.05, 0.0, 1.32, -3.0),
        "sensor_envelope": (2.05, 0.90, 1.46, 1.00, 1.32),
        "kinematic_limits": {"max_speed": 42.0, "max_accel": 4.2, "max_decel": 9.5, "max_jerk": 8.0, "max_lat_accel": 6.0},
        "carla_blueprints": (
            "vehicle.mini.cooper_s_2021",
            "vehicle.mini.cooper",
            "vehicle.citroen.c3",
            "vehicle.seat.leon",
            "vehicle.audi.a2",
            "vehicle.dodge.charger",
        ),
    },
    "suv": {
        "height_m": 1.78, "height_std_m": 0.16, "width_m": 1.98, "length_m": 4.90, "half_len_m": 2.50,
        "wheelbase_m": 2.90, "track_m": 1.70, "wheel_m": 0.76, "mass_kg": 2100.0, "steer_rad": 0.55,
        "xosc_category": "car",
        "dashcam_mount": (1.35, 0.0, 1.65, -3.5),
        "sensor_envelope": (2.45, 1.00, 1.78, 1.30, 1.65),
        "kinematic_limits": {"max_speed": 42.0, "max_accel": 4.0, "max_decel": 9.0, "max_jerk": 8.0, "max_lat_accel": 5.5},
        "carla_blueprints": (
            "vehicle.nissan.patrol",
            "vehicle.nissan.patrol_2021",
            "vehicle.audi.etron",
            "vehicle.jeep.wrangler_rubicon",
            "vehicle.dodge.charger",
        ),
    },
    "pickup": {
        "height_m": 1.88, "height_std_m": 0.18, "width_m": 2.04, "length_m": 5.60, "half_len_m": 2.85,
        "wheelbase_m": 3.55, "track_m": 1.75, "wheel_m": 0.80, "mass_kg": 2500.0, "steer_rad": 0.50,
        "xosc_category": "truck",
        "dashcam_mount": (1.45, 0.0, 1.75, -3.5),
        "sensor_envelope": (2.80, 1.04, 1.88, 1.40, 1.75),
        "kinematic_limits": {"max_speed": 40.0, "max_accel": 3.5, "max_decel": 8.5, "max_jerk": 7.5, "max_lat_accel": 4.8},
        "carla_blueprints": (
            "vehicle.ford.f150",
            "vehicle.tesla.cybertruck",
            "vehicle.nissan.patrol",
            "vehicle.nissan.patrol_2021",
            "vehicle.carlacola.actors",
        ),
    },
    "van": {
        "height_m": 2.18, "height_std_m": 0.25, "width_m": 2.02, "length_m": 5.45, "half_len_m": 2.80,
        "wheelbase_m": 3.40, "track_m": 1.72, "wheel_m": 0.72, "mass_kg": 2400.0, "steer_rad": 0.50,
        "xosc_category": "van",
        "dashcam_mount": (1.75, 0.0, 2.00, -4.0),
        "sensor_envelope": (2.70, 1.02, 2.15, 1.70, 2.00),
        "kinematic_limits": {"max_speed": 38.0, "max_accel": 3.0, "max_decel": 8.0, "max_jerk": 7.0, "max_lat_accel": 4.5},
        "carla_blueprints": (
            "vehicle.sprinter.mercedes",
            "vehicle.mercedes.sprinter",
            "vehicle.volkswagen.t2_2021",
            "vehicle.volkswagen.t2",
            "vehicle.nissan.patrol",
        ),
    },
    "truck": {
        "height_m": 3.15, "height_std_m": 0.55, "width_m": 2.50, "length_m": 7.80, "half_len_m": 4.80,
        "wheelbase_m": 4.50, "track_m": 1.95, "wheel_m": 1.00, "mass_kg": 8000.0, "steer_rad": 0.45,
        "xosc_category": "truck",
        "dashcam_mount": (2.65, 0.0, 2.55, -5.0),
        "sensor_envelope": (3.75, 1.25, 2.85, 2.60, 2.55),
        "kinematic_limits": {"max_speed": 30.0, "max_accel": 2.0, "max_decel": 7.0, "max_jerk": 6.0, "max_lat_accel": 3.5},
        "carla_blueprints": (
            "vehicle.carlacola.actors",
            "vehicle.carlamotors.carlacola",
            "vehicle.carlamotors.european_hgv",
            "vehicle.tesla.cybertruck",
            "vehicle.sprinter.mercedes",
        ),
    },
    "bus": {
        "height_m": 3.20, "height_std_m": 0.35, "width_m": 2.55, "length_m": 10.50, "half_len_m": 5.30,
        "wheelbase_m": 5.50, "track_m": 2.05, "wheel_m": 1.00, "mass_kg": 12000.0, "steer_rad": 0.42,
        "xosc_category": "bus",
        "dashcam_mount": (4.40, 0.0, 2.50, -5.0),
        "sensor_envelope": (5.20, 1.28, 3.10, 4.30, 2.50),
        "kinematic_limits": {"max_speed": 28.0, "max_accel": 1.8, "max_decel": 6.5, "max_jerk": 5.0, "max_lat_accel": 3.2},
        "carla_blueprints": (
            "vehicle.mitsubishi.fusorosa",
            "vehicle.carlamotors.carlacola",
            "vehicle.carlacola.actors",
            "vehicle.sprinter.mercedes",
        ),
    },
    "motorcycle": {
        "height_m": 1.32, "height_std_m": 0.18, "width_m": 0.80, "length_m": 2.15, "half_len_m": 1.10,
        "wheelbase_m": 1.40, "track_m": 0.20, "wheel_m": 0.62, "mass_kg": 250.0, "steer_rad": 0.60,
        "xosc_category": "motorbike",
        "dashcam_mount": (0.45, 0.0, 1.25, -2.0),
        "sensor_envelope": (1.05, 0.40, 1.30, 0.45, 1.25),
        "kinematic_limits": {"max_speed": 50.0, "max_accel": 6.0, "max_decel": 9.0, "max_jerk": 12.0, "max_lat_accel": 6.5},
        "carla_blueprints": (
            "vehicle.harley-davidson.low_rider",
            "vehicle.yamaha.yzf",
            "vehicle.kawasaki.ninja",
            "vehicle.vespa.zx125",
        ),
    },
    "bike": {
        "height_m": 1.30, "height_std_m": 0.22, "width_m": 0.60, "length_m": 1.80, "half_len_m": 0.90,
        "wheelbase_m": 1.00, "track_m": 0.20, "wheel_m": 0.68, "mass_kg": 15.0, "steer_rad": 0.60,
        "xosc_category": "bicycle",
        "dashcam_mount": (0.35, 0.0, 1.25, -2.0),
        "sensor_envelope": (0.90, 0.30, 1.25, 0.35, 1.25),
        "kinematic_limits": {"max_speed": 15.0, "max_accel": 2.0, "max_decel": 4.5, "max_jerk": 6.0, "max_lat_accel": 3.0},
        "carla_blueprints": (
            "vehicle.diamondback.century",
            "vehicle.bh.crossbike",
            "vehicle.gazelle.omafiets",
        ),
    },
    "police": {
        "height_m": 1.56, "height_std_m": 0.16, "width_m": 1.92, "length_m": 4.95, "half_len_m": 2.50,
        "wheelbase_m": 2.95, "track_m": 1.64, "wheel_m": 0.68, "mass_kg": 1850.0, "steer_rad": 0.55,
        "xosc_category": "car",
        "dashcam_mount": (1.25, 0.0, 1.40, -3.0),
        "sensor_envelope": (2.45, 0.96, 1.56, 1.20, 1.40),
        "kinematic_limits": {"max_speed": 50.0, "max_accel": 5.0, "max_decel": 9.8, "max_jerk": 8.5, "max_lat_accel": 6.2},
        "carla_blueprints": (
            "vehicle.dodge.charger_police_2020",
            "vehicle.dodge.charger_police",
            "vehicle.dodge.charger",
        ),
    },
    "ambulance": {
        "height_m": 2.45, "height_std_m": 0.25, "width_m": 2.15, "length_m": 5.90, "half_len_m": 2.95,
        "wheelbase_m": 3.60, "track_m": 1.78, "wheel_m": 0.76, "mass_kg": 3400.0, "steer_rad": 0.48,
        "xosc_category": "van",
        "dashcam_mount": (1.85, 0.0, 2.15, -4.0),
        "sensor_envelope": (2.95, 1.08, 2.45, 1.80, 2.15),
        "kinematic_limits": {"max_speed": 40.0, "max_accel": 3.2, "max_decel": 8.0, "max_jerk": 7.0, "max_lat_accel": 4.5},
        "carla_blueprints": (
            "vehicle.ford.ambulance",
            "vehicle.sprinter.mercedes",
            "vehicle.mercedes.sprinter",
            "vehicle.carlacola.actors",
        ),
    },
    "firetruck": {
        "height_m": 3.10, "height_std_m": 0.35, "width_m": 2.50, "length_m": 8.50, "half_len_m": 4.50,
        "wheelbase_m": 4.80, "track_m": 2.00, "wheel_m": 1.00, "mass_kg": 11000.0, "steer_rad": 0.42,
        "xosc_category": "truck",
        "dashcam_mount": (3.10, 0.0, 2.60, -5.0),
        "sensor_envelope": (4.25, 1.25, 3.05, 3.00, 2.60),
        "kinematic_limits": {"max_speed": 32.0, "max_accel": 2.2, "max_decel": 7.0, "max_jerk": 5.5, "max_lat_accel": 3.5},
        "carla_blueprints": (
            "vehicle.carlamotors.firetruck",
            "vehicle.carlamotors.carlacola",
            "vehicle.carlacola.actors",
            "vehicle.sprinter.mercedes",
        ),
    },
    "pedestrian": {
        "height_m": 1.72, "height_std_m": 0.14, "width_m": 0.60, "length_m": 0.60, "half_len_m": 0.40,
        "wheelbase_m": 0.0, "track_m": 0.0, "wheel_m": 0.0, "mass_kg": 75.0, "steer_rad": 0.0,
        "xosc_category": "pedestrian",
        "dashcam_mount": (0.20, 0.0, 1.55, -2.0),
        "sensor_envelope": (0.35, 0.30, 1.72, 0.20, 1.55),
        "kinematic_limits": {"max_speed": 3.5, "max_accel": 2.0, "max_decel": 4.0, "max_jerk": 10.0, "max_lat_accel": 4.0},
        "carla_blueprints": ("walker.pedestrian.0001",),
    },
}

# Synonyms mapped to canonical ACTOR_TYPES
VEHICLE_SYNONYMS = {
    "motorbike": "motorcycle",
    "scooter": "motorcycle",
    "moped": "motorcycle",
    "bicycle": "bike",
    "cyclist": "bike",
    "pickup": "pickup",
    "pickup_truck": "pickup",
    "ute": "pickup",
    "bus": "bus",
    "coach": "bus",
    "school_bus": "bus",
    "transit_bus": "bus",
    "shuttle": "bus",
    "lorry": "truck",
    "semi": "truck",
    "semi_truck": "truck",
    "box_truck": "truck",
    "flatbed": "truck",
    "tractor_trailer": "truck",
    "minivan": "van",
    "mpv": "van",
    "cargo_van": "van",
    "panel_van": "van",
    "suv": "suv",
    "crossover": "suv",
    "jeep": "suv",
    "4x4": "suv",
    "hatchback": "hatchback",
    "compact": "hatchback",
    "compact_car": "hatchback",
    "station_wagon": "suv",
    "wagon": "car",
    "sedan": "car",
    "coupe": "car",
    "saloon": "car",
    "taxi": "car",
    "cab": "car",
    "vehicle": "car",
    "police": "police",
    "police_car": "police",
    "cop_car": "police",
    "cruiser": "police",
    "patrol_car": "police",
    "ambulance": "ambulance",
    "ems": "ambulance",
    "paramedic": "ambulance",
    "firetruck": "firetruck",
    "fire_truck": "firetruck",
    "fire_engine": "firetruck",
    "pedestrian": "pedestrian",
    "person": "pedestrian",
    "walker": "pedestrian",
}

# Convenience derived dicts used across modules (with "jeep" legacy alias preserved)
VEHICLE_BLUEPRINTS = {k: TYPE_SPECS[k]["carla_blueprints"][0] for k in VEHICLE_TYPES}
VEHICLE_BLUEPRINTS["jeep"] = TYPE_SPECS["suv"]["carla_blueprints"][0]

DASHCAM_MOUNTS = {k: TYPE_SPECS[k]["dashcam_mount"] for k in VEHICLE_TYPES}
DASHCAM_MOUNTS["jeep"] = TYPE_SPECS["suv"]["dashcam_mount"]

VEHICLE_DIMENSIONS = {k: TYPE_SPECS[k]["sensor_envelope"] for k in VEHICLE_TYPES}
VEHICLE_DIMENSIONS["jeep"] = TYPE_SPECS["suv"]["sensor_envelope"]

VEHICLE_HALF_LEN = {k: TYPE_SPECS[k]["half_len_m"] for k in VEHICLE_TYPES}
VEHICLE_HALF_LEN["jeep"] = TYPE_SPECS["suv"]["half_len_m"]

KINEMATIC_LIMITS = {k: dict(TYPE_SPECS[k]["kinematic_limits"]) for k in ACTOR_TYPES}
KINEMATIC_LIMITS["jeep"] = dict(TYPE_SPECS["suv"]["kinematic_limits"])

XOSC_SPECS = {
    k: {
        "length": TYPE_SPECS[k]["length_m"],
        "width": TYPE_SPECS[k]["width_m"],
        "height": TYPE_SPECS[k]["height_m"],
        "wheelbase": TYPE_SPECS[k]["wheelbase_m"],
        "track": TYPE_SPECS[k]["track_m"],
        "wheel": TYPE_SPECS[k]["wheel_m"],
        "mass": TYPE_SPECS[k]["mass_kg"],
        "steer": TYPE_SPECS[k]["steer_rad"],
        "category": TYPE_SPECS[k]["xosc_category"],
    }
    for k in ACTOR_TYPES
}


def canonical_type(vtype, default="car"):
    """Normalize any vehicle type alias into a canonical ACTOR_TYPES string."""
    raw = str(vtype or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not raw:
        return default
    if raw in TYPE_SPECS:
        return raw
    if raw in VEHICLE_SYNONYMS:
        return VEHICLE_SYNONYMS[raw]
    for tok in sorted(VEHICLE_SYNONYMS, key=len, reverse=True):
        if tok in raw:
            return VEHICLE_SYNONYMS[tok]
    return default


def spec_for(vtype):
    """Return TYPE_SPECS dict for any canonical or alias vehicle type."""
    return TYPE_SPECS.get(canonical_type(vtype, "car"), TYPE_SPECS["car"])


def is_fine_subtype(vtype):
    """True when `vtype` is a fine-grained class that coarse COCO detection cannot emit alone."""
    return canonical_type(vtype, "car") in FINE_SUBTYPES


def classes_compatible(type_a, type_b):
    """True when two observations could belong to the same physical road user (for tracklet stitching)."""
    ca = canonical_type(type_a, "car")
    cb = canonical_type(type_b, "car")
    if ca == cb:
        return True
    ga = _COMPAT_GROUPS.get(ca, frozenset({"passenger"}))
    gb = _COMPAT_GROUPS.get(cb, frozenset({"passenger"}))
    return bool(ga & gb)


def merge_vehicle_type(current, candidate, current_conf=0.5, candidate_conf=0.5):
    """Merge a candidate vehicle type into `current` without downgrading fine subtypes to coarse COCO classes.

    Prevents bugs like a YOLO COCO 'car' track overwriting a VLM/classifier 'suv' or 'van'.
    """
    cur = canonical_type(current, "") if current else ""
    cand = canonical_type(candidate, "") if candidate else ""
    if not cand:
        return cur or "car"
    if not cur:
        return cand
    if cur == cand:
        return cur
    if cur in FINE_SUBTYPES and cand in COARSE_TYPES:
        # Only override a fine passenger class with coarse 'truck' when confidence is very high and incompatible
        if cand == "truck" and cur in ("car", "hatchback") and float(candidate_conf) >= 0.85:
            return cand
        return cur
    if cand in FINE_SUBTYPES and cur in COARSE_TYPES:
        if float(candidate_conf) >= 0.35:
            return cand
        return cur
    return cand if float(candidate_conf) > float(current_conf) + 0.05 else cur


def resolve_carla_blueprint(bp_lib, vtype, prefer_tesla=False):
    """Find the best available CARLA blueprint for `vtype` using ordered fallback chains.

    Works safely across CARLA 0.9.x and CARLA 1.0 blueprint libraries without raising KeyError/RuntimeError.
    """
    ct = canonical_type(vtype, "car")
    if ct == "pedestrian":
        walkers = list(bp_lib.filter("walker.pedestrian.*"))
        return walkers[0] if walkers else bp_lib.find("walker.pedestrian.0001")
    if prefer_tesla and ct in ("car", "hatchback"):
        tbps = list(bp_lib.filter("vehicle.tesla.model3"))
        if tbps:
            return tbps[0]
    candidates = list(spec_for(ct)["carla_blueprints"])
    # Ensure a universal passenger fallback is always at the tail
    for tail in ("vehicle.dodge.charger", "vehicle.tesla.model3"):
        if tail not in candidates:
            candidates.append(tail)
    for bp_name in candidates:
        try:
            matches = list(bp_lib.filter(bp_name))
            if matches:
                return matches[0]
        except Exception:
            pass
        try:
            bp = bp_lib.find(bp_name)
            if bp is not None:
                return bp
        except Exception:
            pass
    # Ultimate safety net: any vehicle blueprint in the loaded library
    any_veh = list(bp_lib.filter("vehicle.*"))
    if any_veh:
        return any_veh[0]
    raise RuntimeError("No vehicle blueprint available in CARLA blueprint library for type %r" % (vtype,))
