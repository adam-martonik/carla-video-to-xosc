"""Roadside barrier placement (offsets, gore barriers, mesh style) and spawning.

Moved verbatim from the former agents/motion_runner.py."""
import math
import os

from agents.stages.stage5_simulation.road_frame import RoadFrame
from agents.stages.stage5_simulation.constants import BARRIER_MESH_CANDIDATES
from agents.stages.stage5_simulation.kinematics import _fork_disp
from agents.stages.stage5_simulation.road_plan import lane_gap, lane_width


def barrier_offsets(road_plan, s=None):
    """Lateral offsets d (+ = left) of the outer barrier lines: just outside the shoulder, on the ego carriageway's outer edges.
    When the lane count changes along the road (road_plan["sections"]), the offsets follow the section at distance s, and on a
    diverging fork (road_plan["fork"]) the branch-side outer barrier follows the outer edge of the branch instead of cutting
    across its driving lanes."""
    if not road_plan:
        return []
    lw = lane_width(road_plan)
    lanes, shoulder = int(road_plan.get("lanes", 2)), float(road_plan.get("shoulder_m", 3.0))
    left_m = 0
    secs = road_plan.get("sections")
    if secs and s is not None:
        sc = next((x for x in secs if s < float(x["s1"])), secs[-1])
        lanes, left_m = int(sc["m"]) + int(sc["n"]), int(sc["m"])
    fork = road_plan.get("fork")
    div_d, _ = _fork_disp(fork, s) if (fork and s is not None) else (0.0, 0.0)
    out = []
    if road_plan.get("edge_right") == "barrier":
        if fork and s is not None and s >= float(fork["s_b"]) and fork.get("side") == "right" and fork.get("leave_j"):
            right_edge = (max(fork["leave_j"]) + 1) * lw + div_d
            out.append(-(right_edge + shoulder + 0.3))
        else:
            out.append(-(lanes * lw + shoulder + 0.3))
    if road_plan.get("edge_left") == "barrier" and road_plan.get("one_way"):
        if fork and s is not None and s >= float(fork["s_b"]) and fork.get("side") == "left" and fork.get("leave_j"):
            left_edge = -min(fork["leave_j"]) * lw + div_d
            out.append(left_edge + shoulder + 0.3)
        else:
            out.append(-left_m * lw + shoulder + 0.3)    # with two carriageways the left side is the median: no barrier
    return out


def split_of(road_plan):
    """(distance s, side) at which a road of its own leaves the ego road in a road network, or None. Other plans describe it as "fork"."""
    plan = road_plan or {}
    if plan.get("fork") or not plan.get("lane_lines"):
        return None
    return next(((float(sc["s0"]), sc["branch"].get("side")) for sc in plan.get("sections") or [] if sc.get("branch")), None)


def gore_barrier_specs(road_plan, s):
    """Optional gore divider barrier offset (d, z_hint) between the ego road and a diverging branch once lateral separation
    exceeds safe clearance (>= 3.2 m), or None before clearance is reached."""
    fork = (road_plan or {}).get("fork")
    split = split_of(road_plan)
    if split and s is not None and s >= split[0]:
        lw, out = lane_width(road_plan), 1.0 if split[1] == "left" else -1.0
        sc = next((x for x in road_plan["sections"] if s < float(x["s1"])), road_plan["sections"][-1])
        edge = -int(sc["m"]) * lw if split[1] == "left" else -(int(sc["m"]) + int(sc["n"])) * lw
        gap = lane_gap(road_plan, *RoadFrame(road_plan["centerline"]).to_xy(s, edge + out * 1.6), 0.0)
        return (edge + out * 0.7, 0.2) if gap is None or gap >= 1.5 else None
    if not fork or s is None or s < float(fork.get("s_b", 1e9)):
        return None
    div_d, _ = _fork_disp(fork, s)
    if div_d < 3.2:
        return None
    lw = lane_width(road_plan)
    secs = road_plan.get("sections") or []
    sc = next((x for x in secs if s < float(x["s1"])), secs[-1]) if secs else {"m": 0, "n": int(road_plan.get("lanes", 2))}
    if fork.get("side") == "left":
        return (-int(sc["m"]) * lw + 0.7, 0.2)
    return (-(int(sc["m"]) + int(sc["n"])) * lw - 0.7, 0.2)


def resolve_barrier_style(road_plan, side="right"):
    """Resolve the roadside barrier style ('jersey', 'guardrail', or 'none') for `side` ('right'|'left'|'gore'),
    honouring optional `AS_BARRIER_STYLE` env override."""
    env_style = str(os.getenv("AS_BARRIER_STYLE", "") or "").strip().lower()
    if env_style in BARRIER_MESH_CANDIDATES:
        return env_style
    rp = road_plan or {}
    if side == "gore":
        for k in ("barrier_right", "barrier_left", "barrier_style"):
            v = str(rp.get(k, "") or "").strip().lower()
            if v in ("jersey", "guardrail"):
                return v
            if v == "none" and k == "barrier_style":
                return "none"
        return "jersey" if (rp.get("edge_right") == "barrier" or rp.get("edge_left") == "barrier") else "none"
    edge_key = "edge_right" if side == "right" else "edge_left"
    bar_key = "barrier_right" if side == "right" else "barrier_left"
    if rp.get(edge_key) != "barrier":
        return "none"
    val = str(rp.get(bar_key, rp.get("barrier_style", "")) or "").strip().lower()
    if val in BARRIER_MESH_CANDIDATES:
        return val
    return "jersey"


def _prepare_barrier_blueprint(bp_lib, style, world=None):
    """Build a static-prop blueprint configured with a realistic highway jersey-barrier or metal-guardrail mesh
    and probe its bounding box so segments align seamlessly along the road. Returns `(bp, seg_len, yaw_off, z_off)`
    or `None` when `style == 'none'` or no realistic mesh is available (never falls back to wooden sawhorses)."""
    import carla
    candidates = BARRIER_MESH_CANDIDATES.get(style) or ()
    if not candidates:
        return None
    base_bps = list(bp_lib.filter("static.prop.streetbarrier"))
    if not base_bps:
        base_bps = [b for b in bp_lib.filter("static.prop.*") if b.has_attribute("mesh_path")]
    if not base_bps or not base_bps[0].has_attribute("mesh_path"):
        return None
    for mesh_path in candidates:
        bp = base_bps[0]
        try:
            bp.set_attribute("mesh_path", mesh_path)
            if bp.has_attribute("role_name"):
                bp.set_attribute("role_name", "road_barrier")
        except Exception:
            continue
        if world is None:
            return bp, 4.0, 0.0, 0.0
        probe = world.try_spawn_actor(bp, carla.Transform(carla.Location(0.0, 0.0, 200.0), carla.Rotation()))
        if probe is None:
            continue
        try:
            bb = probe.bounding_box
            ex, ey, ez = float(bb.extent.x), float(bb.extent.y), float(bb.extent.z)
            bz = float(bb.location.z)
        except Exception:
            ex, ey, ez, bz = 2.0, 0.3, 0.5, 0.5
        finally:
            try:
                probe.destroy()
            except Exception:
                pass
        if max(ex, ey) < 0.25 or ez < 0.15:
            continue
        if ey > ex * 1.25:
            yaw_off = 90.0
            seg_len = max(1.6, min(8.0, 2.0 * ey * 0.96))
        else:
            yaw_off = 0.0
            seg_len = max(1.6, min(8.0, 2.0 * ex * 0.96))
        # Align mesh bottom cleanly with ground surface
        bottom_rel = bz - ez
        z_off = max(0.0, -bottom_rel) if bottom_rel < -0.05 else 0.0
        return bp, round(seg_len, 2), yaw_off, round(z_off, 2)
    return None


def driven_through(tracks, x, y, heading, half_len):
    """Whether a vehicle drives where a barrier segment at (x, y) would stand. tracks: kinematic tracks [[t, x, y, heading, speed]]."""
    c, s = math.cos(math.radians(heading)), math.sin(math.radians(heading))
    for rows in tracks or ():
        for q in rows:
            dx, dy = q[1] - x, q[2] - y
            if abs(dx * c + dy * s) < half_len + 2.4 and abs(-dx * s + dy * c) < 1.3:
                return True
    return False


def spawn_barriers(world, bp_lib, road_plan, spawned_ids, step=None, tracks=()):
    """tracks: where vehicles were measured; no barrier stands in their way.
    Spawn realistic concrete Jersey barriers or metal guardrails along road edges marked 'barrier'
    (plus gore dividers on diverging forks when barriers are enabled). Skips spawning when style is 'none'
    or no realistic mesh is available — never spawns wooden construction sawhorses."""
    import carla
    offsets = barrier_offsets(road_plan)
    fork, split = (road_plan or {}).get("fork"), split_of(road_plan)
    if (not offsets and not fork) or not (road_plan or {}).get("centerline"):
        return 0, 0
    frame = RoadFrame(road_plan["centerline"])
    cmap = world.get_map() if hasattr(world, "get_map") else None
    placed = failed = 0
    bp_cache = {}

    def _get_spec(style):
        if style not in bp_cache:
            bp_cache[style] = _prepare_barrier_blueprint(bp_lib, style, world=world)
        return bp_cache[style]

    def _place(s_, d, bp_spec, z_hint=0.0, room=1.0):
        nonlocal placed, failed
        bp, _, yaw_off, z_off = bp_spec
        x, y = frame.to_xy(s_, d)
        gap = lane_gap(road_plan, x, y, z_hint)
        if gap is not None and gap < room:            # another road joins or crosses here
            return
        if driven_through(tracks, x, y, frame.heading(s_), 0.5 * bp_spec[1]):
            return
        z_use = z_hint + z_off
        if cmap is not None:
            try:
                wp = cmap.get_waypoint(carla.Location(x, -y, z_hint), project_to_road=True)
                if wp is not None and math.hypot(wp.transform.location.x - x, wp.transform.location.y - (-y)) < 6.5:
                    z_use = wp.transform.location.z + z_off
            except Exception:
                pass
        tf = carla.Transform(carla.Location(x, -y, z_use), carla.Rotation(yaw=-frame.heading(s_) + yaw_off))
        p = world.try_spawn_actor(bp, tf)
        if p is None:
            failed += 1
        else:
            placed += 1
            spawned_ids.append(p.id)

    for i in range(len(offsets)):
        is_left_line = (i == 1) or (i == 0 and road_plan.get("edge_right") != "barrier" and road_plan.get("edge_left") == "barrier")
        side_name = "left" if is_left_line else "right"
        style = resolve_barrier_style(road_plan, side_name)
        bp_spec = _get_spec(style)
        if bp_spec is None:
            continue
        line_step = float(step) if step is not None else bp_spec[1]
        s_ = 0.0
        while s_ <= frame.length:
            if split and s_ >= split[0] and split[1] == side_name:      # the other road is on this side: see the gore below
                break
            here = barrier_offsets(road_plan, s_)
            d = here[i] if len(here) == len(offsets) else offsets[i]
            z_hint = 0.0
            if fork and s_ >= float(fork["s_b"]):
                if (is_left_line and fork.get("side") == "left") or ((not is_left_line) and fork.get("side") == "right"):
                    _, z_br = _fork_disp(fork, s_)
                    z_hint = z_br
            _place(s_, d, bp_spec, z_hint)
            s_ += line_step
    if fork or (split and offsets):
        gore_style = resolve_barrier_style(road_plan, "gore")
        bp_gore = _get_spec(gore_style)
        if bp_gore is not None:
            gore_step = float(step) if step is not None else bp_gore[1]
            s_ = float(fork["s_b"]) if fork else split[0]
            while s_ <= frame.length:
                gb = gore_barrier_specs(road_plan, s_)
                if gb is not None:
                    _place(s_, gb[0], bp_gore, max(0.0, gb[1] - 0.2), room=1.0 if fork else 0.6)
                s_ += gore_step
    return placed, failed
