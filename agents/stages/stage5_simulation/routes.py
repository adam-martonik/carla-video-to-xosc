"""Scene object loading and route construction (polylines, map routes, straight-road sanitising).

Moved verbatim from the former agents/motion_runner.py."""
import ast
import math

from agents.stages.stage5_simulation.road_plan import lane_width
from agents.stages.stage5_simulation.kinematics import _fork_disp


def read_objects(obj_fn):
    """*_scene_obj.txt holds two printed dict literals: agents and static objects (CARLA frame)."""
    dicts = []
    for line in open(obj_fn, encoding="utf-8"):
        line = line.strip()
        if line.startswith("{"):
            dicts.append(ast.literal_eval(line))
    if not dicts:
        raise ValueError("no object dictionaries found in " + obj_fn)
    return dicts[0], (dicts[1] if len(dicts) > 1 else {})


class _RoutePoint:
    """Minimal stand-in for a map waypoint: the route follower only needs transform.location."""

    def __init__(self, loc):
        import types
        self.transform = types.SimpleNamespace(location=loc)


def polyline_shift(spec):
    """Shift (dx, dy) in the SUMO frame that the timing search applies to a polyline route (along its first segment)."""
    pts = spec.get("polyline")
    off = float(spec.get("offset_m", 0.0))
    if not pts or not off or len(pts) < 2:
        return 0.0, 0.0
    dx, dy = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
    d = math.hypot(dx, dy) or 1.0
    return dx / d * off, dy / d * off


def _to_carla(p):
    return (float(p[0]), -float(p[1]))


def extend_route_along_frame(route, target_xy_carla, road_frame, route_point_cls=_RoutePoint, loc_cls=None, step=2.0):
    """Extend a CARLA waypoint route that stops early at a road-section change along `road_frame` at its lane offset."""
    if not route or road_frame is None:
        return route
    if loc_cls is None:
        loc_cls = type(route[-1].transform.location)
    last_loc = route[-1].transform.location
    tx, ty = float(target_xy_carla[0]), float(target_xy_carla[1])
    if math.hypot(tx - last_loc.x, ty - last_loc.y) <= 15.0:
        return route
    s_last, d_last = road_frame.to_sd(last_loc.x, -last_loc.y)
    s_tgt, _ = road_frame.to_sd(tx, -ty)
    if s_tgt <= s_last + 10.0:
        return route
    s_ = s_last + step
    s_cap = min(s_tgt, road_frame.length - 2.0)
    while s_ <= s_cap:
        rx, ry = road_frame.to_xy(s_, d_last)
        route.append(route_point_cls(loc_cls(rx, -ry, 0.0)))
        s_ += step
    return route


def sanitize_straight_route(route, start_xy_carla, target_xy_carla, road_frame, route_point_cls=_RoutePoint, loc_cls=None, step=2.0, road_plan=None):
    """Ensure a straight-road route stays in its starting lane (rebuilding along `road_frame` if CARLA's OpenDRIVE
    waypoint graph jumps laterally > 2 m onto a shoulder or neighbouring lane) and reaches the target. Waypoints following
    a diverging fork branch in `road_plan['fork']` are preserved instead of being flattened back onto `d0`."""
    if road_frame is None:
        return route
    if loc_cls is None and route:
        loc_cls = type(route[-1].transform.location)
    s0, d0 = road_frame.to_sd(float(start_xy_carla[0]), -float(start_xy_carla[1]))
    s_tgt, _ = road_frame.to_sd(float(target_xy_carla[0]), -float(target_xy_carla[1]))
    fork = (road_plan or {}).get("fork")
    jumped = not route
    if route:
        for wp in route:
            loc = wp.transform.location
            sw, dw = road_frame.to_sd(loc.x, -loc.y)
            if abs(dw - d0) > 2.0:
                on_branch = False
                if fork and sw >= float(fork.get("s_b", 1e9)) and fork.get("leave_j"):
                    div_d, _ = _fork_disp(fork, sw)
                    sign = 1.0 if fork.get("side") == "left" else -1.0
                    br_ds = [-(j + 0.5) * lane_width(road_plan) + sign * div_d for j in fork["leave_j"]]
                    on_branch = any(abs(dw - bd) <= 2.0 for bd in br_ds)
                if not on_branch:
                    jumped = True
                    break
    if jumped and loc_cls is not None and s_tgt > s0 + 5.0:
        out = []
        s_ = s0
        s_cap = min(s_tgt, road_frame.length - 2.0)
        while s_ <= s_cap:
            rx, ry = road_frame.to_xy(s_, d0)
            out.append(route_point_cls(loc_cls(rx, -ry, 0.0)))
            s_ += step
        return out
    return extend_route_along_frame(route, target_xy_carla, road_frame, route_point_cls, loc_cls, step)


def build_route(cmap, start_loc, targets, step=2.0, look=15, max_len=800.0):
    """Waypoint route from start_loc through the target points. At every fork the branch is chosen by following
    each candidate `look` steps ahead and keeping the one that ends closest to the current target."""
    import carla
    import math as _m
    wp = cmap.get_waypoint(start_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
    route, length = [wp], 0.0
    if wp.is_junction:
        # Inside a junction several connecting lanes overlap. Pick the one that passes through the start position
        # and leads toward the first target, then continue from its exit.
        tgt0 = carla.Location(targets[0][0], targets[0][1], 0.0)
        best, best_d = None, 1e9
        for entry, _exit in wp.get_junction().get_waypoints(carla.LaneType.Driving):
            poly, w = [entry], entry
            while w.is_junction:
                n = w.next(step)
                if not n:
                    break
                w = n[0]
                poly.append(w)
            near = min(range(len(poly)), key=lambda k: poly[k].transform.location.distance(start_loc))
            if poly[near].transform.location.distance(start_loc) > 2.5:
                continue
            tail = w
            for _ in range(look):
                n = tail.next(step)
                if not n:
                    break
                tail = n[0]
            d = tail.transform.location.distance(tgt0)
            if d < best_d:
                best, best_d = poly[near:], d
        if best:
            route = best
            wp = route[-1]
    for tx, ty in targets:
        tgt = carla.Location(tx, ty, 0.0)
        while length < max_len:
            nxt = wp.next(step)
            if not nxt:
                break
            if len(nxt) > 1:
                best, best_d = None, 1e9
                for cand in nxt:
                    w = cand
                    for _ in range(look):
                        n = w.next(step)
                        if not n:
                            break
                        w = n[0]
                    d = w.transform.location.distance(tgt)
                    if d < best_d:
                        best, best_d = cand, d
                wp = best
            else:
                wp = nxt[0]
            route.append(wp)
            length += step
            if wp.transform.location.distance(tgt) < step * 1.5:
                break
    return route
