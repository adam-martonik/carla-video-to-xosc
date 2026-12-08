"""
Occlusion-only static structure spawner for CARLA 1.0 OpenDRIVE maps.

Per SCENARIO_RULES.md (Rule 4 — Surroundings = Road Geometry Only):
  - Decorative cities, buildings, trees, bushes, rocks, poles, fences, and off-road parked lots are
    NEVER spawned by default.
  - Only explicitly designated essential sightline occlusion structures (`road_plan["occlusion_structures"]`)
    are placed, and every spawned mesh is verified using its actual UE5 `bounding_box` (center offset +
    rotated extents) to stay strictly clear of every drivable lane, shoulder, fork branch, and junction box.
"""
import math
import os

from agents.stages.stage10_simulation.stage10_road_frame import RoadFrame

LANE_WIDTH = 3.5
MIN_ROAD_CLEARANCE_M = 2.5

# Optional verified static wall/occluder mesh fallbacks when an explicit occlusion structure omits mesh_candidates
OCCLUDER_DEFAULT_MESHES = (
    "/Game/Carla/Static/Wall/SM_WallBarrier.SM_WallBarrier",
    "/Game/Carla/Static/Dynamic/Construction/SM_ConcreteFence01.SM_ConcreteFence01",
)


def _lane_width(road_plan):
    w = (road_plan or {}).get("lane_width_m")
    try:
        wf = float(w) if w is not None else LANE_WIDTH
    except (TypeError, ValueError):
        wf = LANE_WIDTH
    return max(2.8, min(4.2, wf))


def _road_half_extents(road_plan, s):
    """Return `(right_edge_d, left_edge_d)` in road frame at longitudinal station `s` (including shoulder)."""
    rp = road_plan or {}
    lw = _lane_width(rp)
    lanes = int(rp.get("lanes", 2) or 2)
    one_way = bool(rp.get("one_way", False))
    sh = float(rp.get("shoulder_m", 3.0) or 3.0)
    secs = rp.get("sections") or []
    if secs:
        sc = next((x for x in secs if s < float(x["s1"])), secs[-1])
        right_d = -(int(sc["m"]) + int(sc["n"])) * lw
        left_d = (-int(sc["m"]) * lw) if one_way else (int(rp.get("lanes_opposite", lanes)) * lw)
    else:
        right_d = -lanes * lw
        left_d = 0.0 if one_way else lanes * lw
    # Account for diverging fork branch extra lateral footprint
    fk = rp.get("fork")
    if fk and s >= float(fk.get("s_b", 1e9)):
        div_d = float(fk.get("diverge_d_m", 10.0))
        if fk.get("side") == "left":
            left_d += div_d + 2.0 * lw
        else:
            right_d -= div_d + 2.0 * lw
    return right_d - sh, left_d + sh


def point_clears_road(road_plan, x_carla, y_carla, margin=MIN_ROAD_CLEARANCE_M):
    """True when CARLA world point `(x_carla, y_carla)` lies strictly outside all drivable lanes, shoulders,
    fork branches, and crossroad arms/junction box by at least `margin` metres."""
    rp = road_plan or {}
    m = float(margin)
    cl = rp.get("centerline")
    wx, wy = float(x_carla), -float(y_carla)  # SUMO net frame (x east, y north)
    if cl and len(cl) >= 2:
        rf = RoadFrame(cl)
        s, d = rf.to_sd(wx, wy)
        if s < -m or s > rf.length + m:
            return True
        rd, ld = _road_half_extents(rp, s)
        return (d <= rd - m) or (d >= ld + m)
    # Crossroad centered at (100, 100) in SUMO frame
    lw = _lane_width(rp)
    lanes = int(rp.get("lanes", 2) or 2)
    arm_w = lanes * lw + float(rp.get("shoulder_m", 3.0) or 3.0)
    cx, cy = 100.0, 100.0
    return abs(wx - cx) >= arm_w + m and abs(wy - cy) >= arm_w + m


def box_clears_road(road_plan, cx_carla, cy_carla, half_x, half_y, yaw_carla_deg, margin=MIN_ROAD_CLEARANCE_M):
    """True when the rotated 2D footprint of a static actor (sampled across center, edge midpoints, and corners)
    stays strictly clear of every drivable lane, shoulder, fork branch, and crossroad arm."""
    hx = max(abs(float(half_x)), 0.1)
    hy = max(abs(float(half_y)), 0.1)
    rad = math.radians(float(yaw_carla_deg))
    c, s = math.cos(rad), math.sin(rad)
    # Sample 3x3 grid over footprint so even a wide mesh spanning across a narrow road cannot straddle it
    for fx in (-1.0, 0.0, 1.0):
        for fy in (-1.0, 0.0, 1.0):
            lx, ly = fx * hx, fy * hy
            px = float(cx_carla) + lx * c - ly * s
            py = float(cy_carla) + lx * s + ly * c
            if not point_clears_road(road_plan, px, py, margin=margin):
                return False
    return True


def plan_scenery_placements(road_plan, max_props=24):
    """Return carriageway-safe static placements ONLY for explicit essential sightline occlusion structures
    (`road_plan["occlusion_structures"]`). Decorative buildings, trees, foliage, rocks, poles, fences, and
    parking lots are NEVER spawned.

    Each returned item has `{"category": "occluder", "mesh_candidates", "x", "y", "z", "yaw", "half_x", "half_y"}`
    in CARLA coordinates `(x, y_carla, z, yaw_carla)`."""
    rp = road_plan or {}
    if os.environ.get("AS_NO_SCENERY", "0").strip() == "1":
        return []
    raw_occ = rp.get("occlusion_structures") or []
    if not isinstance(raw_occ, (list, tuple)) or not raw_occ:
        return []
    items = []
    for rec in raw_occ:
        if not isinstance(rec, dict) or len(items) >= max_props:
            continue
        try:
            x = float(rec["x"])
            y = float(rec["y"])
            z = float(rec.get("z", 0.0) or 0.0)
            yaw = float(rec.get("yaw", 0.0) or 0.0)
        except (KeyError, TypeError, ValueError):
            continue
        if str(rec.get("coord_frame", "carla")).strip().lower() == "sumo":
            y = -y
            yaw = -yaw
        hx = float(rec.get("half_x", 1.5) or 1.5)
        hy = float(rec.get("half_y", 1.5) or 1.5)
        if not box_clears_road(rp, x, y, hx, hy, yaw, margin=MIN_ROAD_CLEARANCE_M):
            continue
        cands = rec.get("mesh_candidates")
        if isinstance(cands, (list, tuple)) and cands:
            mesh_cands = tuple(str(m) for m in cands if str(m).strip())
        elif rec.get("mesh"):
            mesh_cands = (str(rec["mesh"]),) + OCCLUDER_DEFAULT_MESHES
        else:
            mesh_cands = OCCLUDER_DEFAULT_MESHES
        items.append({
            "category": "occluder",
            "mesh_candidates": mesh_cands,
            "x": round(x, 2),
            "y": round(y, 2),
            "z": round(z, 2),
            "yaw": round(yaw, 1),
            "half_x": round(hx, 2),
            "half_y": round(hy, 2),
        })
    return items


def _actor_world_box_clears_road(road_plan, actor, tf, margin=MIN_ROAD_CLEARANCE_M):
    """Verify a spawned CARLA actor's ACTUAL UE5 `bounding_box` (including mesh pivot offset) stays strictly
    clear of all drivable lanes, shoulders, fork branches, and crossroad arms."""
    try:
        bb = actor.bounding_box
        ex = float(getattr(bb.extent, "x", 0.0) or 0.0)
        ey = float(getattr(bb.extent, "y", 0.0) or 0.0)
        bl = getattr(bb, "location", None)
        bx = float(getattr(bl, "x", 0.0) or 0.0) if bl is not None else 0.0
        by = float(getattr(bl, "y", 0.0) or 0.0) if bl is not None else 0.0
    except Exception:
        ex, ey, bx, by = 1.5, 1.5, 0.0, 0.0
    yaw = float(tf.rotation.yaw)
    rad = math.radians(yaw)
    c, s = math.cos(rad), math.sin(rad)
    # Transform local bounding-box center offset into CARLA world space
    cx = float(tf.location.x) + bx * c - by * s
    cy = float(tf.location.y) + bx * s + by * c
    return box_clears_road(road_plan, cx, cy, max(ex, 0.5), max(ey, 0.5), yaw, margin=margin)


def spawn_scenery(world, bp_lib, road_plan, spawned_ids):
    """Spawn ONLY explicitly planned sightline occlusion structures in CARLA, verifying every actor's actual
    UE5 mesh bounding box against the road footprint and immediately destroying any encroaching mesh.
    Returns `(n_placed, n_failed)`."""
    placements = plan_scenery_placements(road_plan)
    if not placements:
        return 0, 0
    import carla
    base_bps = [b for b in bp_lib.filter("static.prop.*") if b.has_attribute("mesh_path")]
    if not base_bps:
        return 0, 0
    bp = base_bps[0]
    if bp.has_attribute("role_name"):
        bp.set_attribute("role_name", "road_scenery")
    cmap = world.get_map()
    placed = failed = 0
    valid_cache = {}
    for item in placements:
        chosen_mp = None
        for mp in item["mesh_candidates"]:
            if valid_cache.get(mp) is False:
                continue
            chosen_mp = mp
            break
        if chosen_mp is None:
            continue
        try:
            bp.set_attribute("mesh_path", chosen_mp)
        except Exception:
            valid_cache[chosen_mp] = False
            continue
        wp = cmap.get_waypoint(carla.Location(item["x"], item["y"], 0.0), project_to_road=True) if cmap is not None else None
        gz = float(wp.transform.location.z) if wp is not None else 0.0
        tf = carla.Transform(
            carla.Location(item["x"], item["y"], gz + float(item.get("z", 0.0))),
            carla.Rotation(yaw=float(item["yaw"])),
        )
        act = world.try_spawn_actor(bp, tf)
        if act is not None:
            if not _actor_world_box_clears_road(road_plan, act, tf, margin=MIN_ROAD_CLEARANCE_M):
                try:
                    act.destroy()
                except Exception:
                    pass
                failed += 1
                continue
            valid_cache[chosen_mp] = True
            spawned_ids.append(act.id)
            placed += 1
        else:
            failed += 1
    return placed, failed
