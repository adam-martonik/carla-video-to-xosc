"""
The measured vehicles of the scene on their measured paths (measured.py).

follow_measured: the vehicles of the corner case. Nothing brings them together: when two measured paths touch, the contact happens on its
own, and when they stay apart further than the measurement is uncertain, no contact is expected and the reason is reported.
restore_measured: the other vehicles, after the lanes had their say. A vehicle that could not be put on a lane, or only far from where it
was seen, goes where it was seen, unless that would run into another one.
"""
import math

from agents.stages.stage4_imprint import measured
from agents.stages.stage4_imprint.colors import color_rgb
from agents.stages.stage4_imprint.constants import VEHICLE_HALF_WID
from agents.stages.stage4_imprint.deconflict import _height_at, _sample_actor_poses, obb_overlap_2d, pose_functions
from agents.stages.stage4_imprint.kinematics import _ego_travel
from agents.stages.stage4_imprint.vehicle_types import VEHICLE_HALF_LEN

AFTER_S = 5.0               # simulated after the event
EARLY_S, LATE_S = 1.5, 2.5  # a contact this much before or after the time of the crash is the crash
UNSEEN_S = 2.5              # a path may be continued this long to the crash
MAX_FIX_M = 2.5
CLEAR_M = 0.8               # closer than this the simulation takes it for an impact
OFF_M = 1.2                 # a replayed vehicle this far from its measured path (mean) is not where it was seen
FAR_M = 15.0                # ... and this far off it is another vehicle that nobody saw
TRACK_TAIL_S = 3.0
HARD, EASY = 7.0, 3.5       # m/s^2, full braking, and for who stands in front


# ------------------------------------------------------------------------------------------------ the ego car
def ego_timeline(ctx):
    """The other vehicles were measured from the ego car, so it has to be where it was at every time: its distance [[t, m]] in the plan."""
    p, case = ctx.plan_agents["v1"], ctx.case
    if p.get("mode") != "drive" or ctx.stop_behaviours or ctx.road.bent or p.get("start") or p.get("stop_at_s") is not None:
        return
    travel = _ego_travel(p, case.v_e)
    p["timeline"] = [[round(0.5 * i, 1), round(travel(0.5 * i), 2)] for i in range(int(2 * (case.T + AFTER_S + TRACK_TAIL_S)) + 2)]


def has_measurements(ctx):
    return bool(ctx.spec.get("replay")) or any((a.get("measured") or {}).get("path") for a in ctx.spec["actors"])


def seen_places(ctx, but=()):
    """Where the other measured vehicles were while they were seen: {id: (type, {number of the time step: (x, y, heading)})}. What nobody saw
    of a vehicle has to keep clear of that."""
    out = {}
    for r in ctx.spec.get("replay") or []:
        if r["id"] in but or r["id"] in ctx.waiting or r["kind"] == "parked" or not measured.usable(r["path"], r.get("path_error_m")):
            continue
        txy = [p for p in measured.to_xy(ctx.road, ctx.lane_start, ctx.s_ego, r["path"]) if p[0] >= 0.0]
        if len(txy) < 2:
            continue
        rows = measured.follow(ctx.road, txy, txy[-1][0] + 0.4, r.get("reversing") or ())
        if rows:
            out[r["id"]] = (r["type"], {i: tuple(q[1:4]) for i, q in enumerate(rows) if txy[0][0] <= q[0] <= txy[-1][0]})
    return out


def _body(pose, vtype):
    return tuple(pose) + (VEHICLE_HALF_LEN.get(vtype, 2.4), VEHICLE_HALF_WID.get(vtype, 0.95))


# ------------------------------------------------------------------------------------------------ the corner case
def _seen(actor, T):
    """Measured path and error of a crash vehicle, when it was followed up to the event."""
    m = (actor or {}).get("measured") or {}
    path = m.get("path")
    if not measured.usable(path, m.get("path_error_m")) or path[0][0] > T - 0.5 or path[-1][0] < T - UNSEEN_S:
        return None
    return path


def _put(ctx, vid, rows, seen_until=None):
    ctx.agents[vid].update({"x": rows[0][1], "y": rows[0][2], "heading": rows[0][3]})
    old = ctx.plan_agents.get(vid) or {}
    plan = {"mode": "drive", "speed_kmh": round(abs(rows[0][4]) * 3.6, 1), "already_moving": abs(rows[0][4]) > 0.8, "avoid": False,
            "kinematic_track": rows}
    color = old.get("color") or next((a.get("color") for a in ctx.actors if ctx.idmap.get(a["id"]) == vid), None)
    if color:
        plan["color"] = color
    if seen_until is not None:
        plan["measured_until"] = round(seen_until, 2)
    ctx.plan_agents[vid] = plan


def _came_to_rest(actor, T):
    """(where it stood after the crash [s, d], when, error) of a vehicle that nobody saw before it, or None."""
    m = (actor or {}).get("measured") or {}
    p, error = m.get("path") or [], m.get("path_error_m")
    if len(p) < 3 or error is None or error > measured.MAX_ERROR_M or not T - 0.5 <= p[0][0] <= T + LATE_S:
        return None
    for i in range(len(p) - 1):
        rest = p[i:]
        if rest[-1][0] - rest[0][0] >= 1.0 and max(math.dist(q[1:3], rest[-1][1:3]) for q in rest) <= 1.0:
            mid = sorted(q[1] for q in rest)[len(rest) // 2], sorted(q[2] for q in rest)[len(rest) // 2]
            return (mid, rest[0][0], error) if rest[0][0] <= T + 4.0 else None
    return None


def _meet(ctx, rows_a, type_a, vid_b, v_b, T, t_end, rest=None):
    """Track of a crash vehicle whose approach nobody saw: along its lane with its own speed, so early that it is where the measured one is
    at the time of the crash. rest: where it was seen to stand after the crash (_came_to_rest), so it was braking and no faster than it takes
    to get there. None when their ways do not meet."""
    road, b = ctx.road, ctx.agents[vid_b]
    s0, d0 = road.frame.to_sd(b["x"], b["y"])
    off = measured.wrap(b["heading"] - road.lane_heading(s0))
    if 40.0 < abs(off) < 140.0:
        return None
    sign = 1.0 if abs(off) <= 40.0 else -1.0
    v = max(v_b, 3.0)
    s_rest = None
    if rest:
        _, x, y = measured.to_xy(road, ctx.lane_start, ctx.s_ego, [[0.0] + list(rest[0])])[0]
        s_rest = road.frame.to_sd(x, y)[0]

    def rows_for(s_T):
        if s_rest is None:
            v_T = v
        else:
            v_T = min(v, math.sqrt(2.0 * HARD * max(sign * (s_rest - s_T) + rest[2], 0.5)))

        def gone(q):
            """(distance from the place of the crash, speed) q seconds after it."""
            if s_rest is None:
                return v * q, v
            if q >= 0.0:
                q = min(q, v_T / HARD)
                return v_T * q - 0.5 * HARD * q * q, v_T - HARD * q
            brakes = min(-q, (v - v_T) / HARD)
            return -(v_T * brakes + 0.5 * HARD * brakes * brakes + v * (-q - brakes)), v_T + HARD * brakes
        out = []
        for i in range(int(round(t_end / measured.DT)) + 1):
            t = round(measured.DT * i, 2)
            dist, speed = gone(t - T)
            s = max(2.0, min(s_T + sign * dist, road.end_s - 2.0))
            x, y = road.frame.to_xy(s, d0)
            out.append([t, round(x, 2), round(y, 2), round(measured.wrap(road.lane_heading(s) + (0.0 if sign > 0 else 180.0)), 1), round(speed, 2)])
        return out
    best = None
    s_a = road.frame.to_sd(*measured.pose_at(rows_a, T)[:2])[0]
    for k in range(-24, 25):
        rows = rows_for(s_a + 0.5 * k)
        t, gap, _ = measured.approach_of(lambda q: measured.pose_at(rows_a, q), type_a, lambda q: measured.pose_at(rows, q), b["type"],
                                         0.0, T + LATE_S)
        if gap == 0.0 and (best is None or (abs(t - T), abs(k)) < best[0]):
            best = ((abs(t - T), abs(k)), rows)
    return best[1] if best and best[0][0] <= EARLY_S else None


def _tracks(ctx, t_end):
    """(track(actor, path, shift) -> kinematic track or None, pose of the ego car at a time)."""
    road, T = ctx.road, ctx.case.T
    ego = pose_functions({"v1": ctx.agents["v1"]}, {"v1": ctx.plan_agents["v1"]}, road, t_end)["v1"]
    others = seen_places(ctx)

    def track(actor, p, shift=(0.0, 0.0), clear=measured.WALL_CLEAR_M):
        """On its path. Before it was seen: clear of the ego car, and of as many others as possible where those were seen."""
        drift, best = max(0.5, min(T + LATE_S - p[-1][0], UNSEEN_S)), None
        txy = measured.inside_walls(road, measured.to_xy(road, ctx.lane_start, ctx.s_ego, p), actor["type"], actor["measured"].get("path_error_m"), clear)
        for before in measured.BEFORE:
            r = measured.follow(road, txy, t_end, (actor["measured"].get("reversing") or ()),
                                shift, drift, before=before)
            if r is None:
                continue
            if p[0][0] <= 0.0:
                return r
            room = measured.approach_of(ego, ctx.agents["v1"]["type"], lambda t: measured.pose_at(r, t), actor["type"], 0.0, p[0][0])[1]
            if room < 0.3:
                continue
            hits = sum(any(i < len(r) and r[i][0] < p[0][0] and obb_overlap_2d(_body(r[i][1:4], actor["type"]), _body(q, vt)) for i, q in at.items())
                       for vt, at in others.values()) + (100 if room < CLEAR_M else 0) + (50 if measured.was_in_view(ego, r, p[0][0]) else 0)
            if best is None or hits < best[0]:
                best = hits, r
            if hits == 0:
                break
        return best and best[1]
    return track, ego


def _into_the_wall(ctx):
    """The vehicle that hits a barrier: on its measured path, and expected to touch the first barrier which that leads to, as far as the
    measurement can be wrong. Where it leads to none, no contact is made up."""
    case, road, a = ctx.case, ctx.road, ctx.case.hits_roadside
    T, t_end, vid = case.T, round(case.T + AFTER_S + TRACK_TAIL_S, 1), ctx.idmap.get(a["id"])
    if vid not in ctx.agents or ctx.spec.get("variant"):
        return
    path = _seen(a, T)
    track, _ = _tracks(ctx, t_end)
    rows = track(a, path) if path else None
    if rows is None:
        ctx.incomplete.append("%s hits the side of the road, but its way there was not followed: no contact is made up" % a["id"])
        ctx.notes.append(ctx.incomplete[-1])
        return
    note, t0, t1 = "%s follows its measured path" % a["id"], max(T - EARLY_S, 0.0), T + LATE_S
    error = float(a["measured"].get("path_error_m") or 0.5)
    allowed = min(0.5 + 2.0 * error, MAX_FIX_M)
    look = lambda r: measured.reach_wall(measured.walls_near(road, r, t0, t1), r, a["type"], t0, t1, T, allowed)
    hit = look(rows)
    if hit and 0.0 < hit[2] <= allowed:
        f = 1.0 + 0.1 / hit[2]
        moved = track(a, path, (hit[3][0] * f, hit[3][1] * f), clear=-0.1)
        again = look(moved) if moved is not None else None
        if again and again[2] == 0.0:
            note += ", moved by %.1f m (it was measured to about %.1f m)" % (hit[2] + 0.1, allowed)
            rows, hit = moved, again
    _put(ctx, vid, rows, path[-1][0])
    if hit and hit[2] == 0.0:
        x, y, _ = measured.pose_at(rows, hit[1])
        ctx.expect = {"type": "collision", "with": "roadside", "actors": [vid], "time_s": hit[1], "window_s": 1.5, "contact": "any",
                      "at": [round(x, 1), round(y, 1)]}
        note += ", into the barrier %s at t = %.1f s" % ({"gore": "between the two roads"}.get(hit[0], "on the " + hit[0]), hit[1])
    else:
        why = "the measured path of %s %s: no contact is made up" % (a["id"], "stays %.1f m from the nearest barrier" % hit[2] if hit else "leads to no barrier")
        ctx.incomplete.append(why)
        note += "; " + why
    ctx.notes.append(note)


def follow_measured(ctx):
    """Put the vehicles of the corner case on their measured paths and expect what these show."""
    case = ctx.case
    if has_measurements(ctx):
        ego_timeline(ctx)
    if case.hits_roadside is not None:
        _into_the_wall(ctx)
        return
    ev, ev2 = case.ev_actor, case.ev2 if case.third_party else None
    if ev is None or case.event["type"] not in ("collision", "near_miss"):
        return
    if case.agg_dt is not None or case.agg_long_m is not None or abs(case.t_shift) > 1e-6 or ctx.spec.get("variant"):
        return                                                  # a variant of what was seen
    both = [a for a in (ev, ev2) if a is not None]
    if any(a["type"] == "pedestrian" or a["id"] not in ctx.idmap for a in both):
        return
    if not ctx.incomplete and len((ctx.expect or {}).get("actors") or []) >= 2 and all(ctx.idmap[a["id"]] in ctx.agents for a in both):
        _follow_pair(ctx, ev, ev2)
        return
    if any(_seen(a, case.T) is None for a in both):
        return
    # the estimate found no way for them to meet on these lanes. It is not needed: their ways were measured
    saved = ctx.expect, list(ctx.incomplete), dict(ctx.agents), dict(ctx.plan_agents)
    pair = [ctx.idmap[ev["id"]], ctx.idmap[ev2["id"]]] if ev2 is not None else ["v1", ctx.idmap[ev["id"]]]
    ctx.expect = {"type": case.event["type"], "actors": pair, "time_s": round(case.T, 2), "window_s": 1.5, "contact": "any", "max_dist_m": 6.0}
    parts = {("v1" if k == "ego" else ctx.idmap.get(k)): v for k, v in (case.event.get("contact_parts") or {}).items()}
    if case.event["type"] == "collision" and set(parts) & set(pair):
        ctx.expect["contact_parts"] = {k: v for k, v in parts.items() if k in pair}
    ctx.incomplete.clear()
    for a in both:
        ctx.agents[ctx.idmap[a["id"]]] = dict(ctx.agents.get(ctx.idmap[a["id"]]) or {"type": a["type"], "x": 0.0, "y": 0.0, "heading": 0.0})
    if not _follow_pair(ctx, ev, ev2):
        ctx.expect, ctx.incomplete[:] = saved[:2]
        for now, old in ((ctx.agents, saved[2]), (ctx.plan_agents, saved[3])):
            now.clear()
            now.update(old)


def _follow_pair(ctx, ev, ev2):
    """follow_measured() for a vehicle that meets the ego car or another one. True when they follow what was measured."""
    case = ctx.case
    path, rest = _seen(ev, case.T), None
    if path is None:
        if (ev.get("measured") or {}).get("path"):
            ctx.notes.append("%s: not seen clearly up to the event, its way there is an estimate" % ev["id"])
        return
    road, T, t_end = ctx.road, case.T, round(case.T + AFTER_S + TRACK_TAIL_S, 1)
    vid = ctx.idmap[ev["id"]]

    track, ego = _tracks(ctx, t_end)
    rows = track(ev, path)
    if rows is None:
        ctx.notes.append("%s: no place on the road at t = 0 for its measured path, its way is an estimate" % ev["id"])
        return
    note = "%s follows its measured path" % ev["id"]
    if ev2 is not None:
        vid_b, path_b = ctx.idmap[ev2["id"]], _seen(ev2, T)
        rows_b = track(ev2, path_b) if path_b else None
        if rows_b is None:
            rest = _came_to_rest(ev2, T)
            rows_b = _meet(ctx, rows, ev["type"], vid_b, ev2["speed_kmh"] / 3.6, T, t_end, rest)
            if rows_b is None:
                ctx.notes.append("%s was not seen before the crash and its lane does not meet the measured path of %s: both are estimates"
                                 % (ev2["id"], ev["id"]))
                return
            note += "; how %s got there was not seen, it keeps to its lane" % ev2["id"]
        else:
            note += ", and so does %s" % ev2["id"]
        pose_b, type_b = (lambda t: measured.pose_at(rows_b, t)), ctx.agents[vid_b]["type"]
        name_b = ev2["id"]
    else:
        vid_b, rows_b = "v1", None
        pose_b, type_b = ego, ctx.agents["v1"]["type"]
        name_b = "the ego car"

    t0, t1 = max(T - 3.0, 0.0), T + LATE_S
    look = lambda r: measured.approach_of(pose_b, type_b, lambda t: measured.pose_at(r, t), ctx.agents[vid]["type"], t0, t1)
    t_c, gap, move = look(rows)
    expect = ctx.expect
    moved_by = 0.0
    if expect["type"] == "collision":
        error = float(ev["measured"].get("path_error_m") or 0.5)
        allowed = min(0.5 + 2.0 * error + 0.3 * max(t_c - path[-1][0], 0.0), MAX_FIX_M)
        if 0.0 < gap <= allowed:                                # as far as the measurement can be wrong
            f = 1.0 + 0.2 / gap
            fixed = track(ev, path, (move[0] * f, move[1] * f))
            if fixed is not None:
                t_f, gap_f, _ = look(fixed)
                if gap_f == 0.0:
                    moved_by, rows, t_c, gap = gap + 0.2, fixed, t_f, 0.0
        want = [(expect.get("contact_parts") or {}).get(v) for v in (vid_b, vid)]

        def fits(r, t):
            """Clearly: also a moment earlier and later (the simulated bodies are not exactly these)."""
            return all(measured.zones_fit(measured.hit_zones(pose_b(q), type_b, measured.pose_at(r, q), ctx.agents[vid]["type"]), want)
                       for q in (t - 0.06, t, t + 0.06))
        if gap == 0.0:
            # Within the error of the measurement: the place from which it hits the part that was seen to be hit, at the moment at which it
            # was seen to happen. Two cars that pass each other closely first touch on paper wherever the paths are a few centimetres off.
            # How far away a vehicle is was read from how large it looks: along the road the error grows with the distance.
            at, ego_at = measured.pose_at(rows, T), ego(T)
            far = [measured.RANGE_ERROR * math.dist(p[:2], ego_at[:2]) for p in ([at, pose_b(T)] if ev2 is not None else [at])]
            across = max(math.hypot(error, float(((ev2 or {}).get("measured") or {}).get("path_error_m") or 0.0)), 0.5)
            along = math.hypot(across, *far)
            late = lambda t: ((t - T) / measured.EVENT_ERROR_S) ** 2
            ux, uy = math.cos(math.radians(at[2])), math.sin(math.radians(at[2]))
            n_a, n_c = int(min(0.5 + 2.0 * along, MAX_FIX_M) / 0.4), int(allowed / 0.4)
            shifts = sorted(((0.4 * i / along) ** 2 + (0.4 * j / across) ** 2, 0.4 * i, 0.4 * j)
                            for i in range(-n_a, n_a + 1) for j in range(-n_c, n_c + 1) if i or j)
            t_0, best = t_c, (moved_by / across) ** 2 + late(t_c) if not any(want) or fits(rows, t_c) else None
            for cost, a, c in shifts:
                if best is not None and cost >= best:
                    break
                r = track(ev, path, (a * ux - c * uy, a * uy + c * ux))
                t_r, gap_r, _ = look(r) if r is not None else (None, 1.0, None)
                if gap_r != 0.0 or abs(t_r - T) > max(abs(t_0 - T), EARLY_S) or (any(want) and not fits(r, t_r)):
                    continue
                if best is None or cost + late(t_r) < best - 0.05:
                    best, moved_by, rows, t_c = cost + late(t_r), math.hypot(a, c), r, t_r
            if moved_by > allowed:
                allowed = min(0.5 + 2.0 * along, MAX_FIX_M)
        if moved_by:
            note += ", moved by %.1f m (it was measured to about %.1f m)" % (moved_by, allowed)
        if gap == 0.0 and t_c < T - EARLY_S:
            ctx.notes.append("%s: its measured path meets %s %.1f s before the crash, its way is an estimate" % (ev["id"], name_b, T - t_c))
            return
        if gap > 0.0:
            why = "the measured paths of %s and %s stay %.1f m apart (at t = %.1f s): no contact is made up" % (ev["id"], name_b, gap, t_c)
            ctx.incomplete.append(why)
            note += "; " + why
            ctx.expect = {"type": "none", "actors": ["v1"], "time_s": round(t_c, 2)}
        else:
            expect.update({"time_s": t_c, "contact": "any"})
    else:
        expect["time_s"] = t_c
        if gap == 0.0:                                          # it was seen to miss
            ctx.notes.append("%s: its measured path touches %s although nothing happened, its way is an estimate" % (ev["id"], name_b))
            return
        if expect.get("max_dist_m") is not None:
            a, b = measured.pose_at(rows, t_c), pose_b(t_c)
            expect["max_dist_m"] = round(max(expect["max_dist_m"], math.hypot(a[0] - b[0], a[1] - b[1]) + 1.5), 1)
    _put(ctx, vid, rows, path[-1][0])
    if rows_b is not None:
        _put(ctx, vid_b, rows_b, path_b[-1][0] if path_b else ev2["measured"]["path"][-1][0] if rest else None)
    ctx.notes.append(note)
    _back_where_seen(ctx, t_end)
    return True


def _back_where_seen(ctx, t_end):
    """Vehicles that stand ahead were put behind the place where a crash vehicle was expected to cross. Now that its way is known, they stand
    where they were seen, or as close to it as that way leaves room."""
    road, tracks = ctx.road, [p["kinematic_track"] for p in ctx.plan_agents.values() if p.get("kinematic_track")]
    types = [ctx.agents[v]["type"] for v, p in ctx.plan_agents.items() if p.get("kinematic_track")]
    for a in ctx.spec["actors"]:
        vid = ctx.idmap.get(a["id"])
        if a.get("track_id") is None or a["relation"] != "ahead" or (ctx.plan_agents.get(vid) or {}).get("mode") != "static":
            continue
        g = ctx.agents[vid]
        s, d = road.frame.to_sd(g["x"], g["y"])
        others = [_body((o["x"], o["y"], o["heading"]), o["type"]) for v, o in ctx.agents.items()
                  if v != vid and not (ctx.plan_agents.get(v) or {}).get("kinematic_track")]
        for i in range(int(max(s - ctx.s_ego - a["distance_m"], 0.0) / 0.5)):
            at = ctx.s_ego + a["distance_m"] + 0.5 * i
            x, y = road.frame.to_xy(at, d)
            h = measured.wrap(g["heading"] + road.lane_heading(at) - road.lane_heading(s))
            own = measured.box(x, y, h, g["type"], (0.2, 0.2))
            me = _body((x, y, h), g["type"])
            if any(obb_overlap_2d(me, o) for o in others) or any(
                    own.intersects(measured.box(*r[1:4], vt)) for rows, vt in zip(tracks, types) for r in rows):
                continue
            g.update({"x": x, "y": y, "heading": h})
            break


# ------------------------------------------------------------------------------------------------ everyone else
def corridors_of(rows, road, s_ego, d_ego, t_end):
    """The places a vehicle on a kinematic track needs, as corridors (d, s(t), t_end, t_start, half width) of one second each."""
    out, t = [], 0.0
    while t < t_end:
        a, b = (road.frame.to_sd(*measured.pose_at(rows, q)[:2]) for q in (t, t + 1.0))
        s_fn = lambda q, t_=t, sa=a[0], sb=b[0]: sa + (sb - sa) * max(0.0, min(q - t_, 1.0)) - s_ego
        out.append((0.5 * (a[1] + b[1]) - d_ego, s_fn, min(t + 1.0, t_end), t, 1.65 + 0.5 * abs(b[1] - a[1])))
        t += 1.0
    return out


def _parked(ctx, r):
    q = sorted(p[1] for p in r["path"])[len(r["path"]) // 2], sorted(p[2] for p in r["path"])[len(r["path"]) // 2]
    return [[0.0, q[0], q[1]], [1.0, q[0], q[1]], [2.0, q[0], q[1]]]


def restore_measured(ctx):
    """Replayed vehicles that are missing, or far from where they were seen, go on their measured paths. First all of these step aside, so
    that none stands in the way of one that is where it was seen; who finds no place returns to its lane, when that is not far off."""
    replay = ctx.spec.get("replay") or []
    if not replay or ctx.spec.get("variant") or ctx.case.agg_dt is not None or abs(ctx.case.t_shift) > 1e-6:
        return
    road, agents, plans, idmap = ctx.road, ctx.agents, ctx.plan_agents, ctx.idmap
    t_end = round(ctx.dur_total_s + TRACK_TAIL_S, 1)
    poses = pose_functions(agents, plans, road, t_end)
    t_event = float(ctx.expect["time_s"]) if ctx.case.event["type"] != "none" else None
    travel = _ego_travel(plans["v1"], ctx.case.v_e)
    keep, queue = {}, []
    for r in replay:
        if r.get("path_error_m") is None or r["id"] in ctx.waiting:
            continue
        vid = idmap.get(r["id"])
        there = vid in agents
        path = _parked(ctx, r) if r["kind"] == "parked" else r["path"]
        txy = measured.to_xy(road, ctx.lane_start, ctx.s_ego, path)
        seen = measured.to_xy(road, ctx.lane_start, ctx.s_ego, r["path"])
        seen = [p for p in seen if p[0] >= 0.0 and (t_event is None or p[0] <= t_event + 1.0)]
        off = (sum(math.dist(poses[vid](t)[:2], (x, y)) for t, x, y in seen) / len(seen)) if there and seen else None
        if there and (off is None or off <= OFF_M and not r.get("reversing")):
            continue
        if there:
            keep[r["id"]] = (vid, agents[vid], plans[vid], off)
        ahead = sorted(abs(p[1] - travel(max(p[0], 0.0))) for p in r["path"])
        if not seen or not measured.usable(path, r.get("path_error_m"), ahead[len(ahead) // 2]):
            continue
        near = min(measured.lane_gap(road, x, y) for _, x, y in seen)
        if near > measured.BESIDE_M:
            if not there:
                ctx.notes.append("%s: drives on another road that was not seen, not replayed" % r["id"])
            continue
        queue.append((r, txy, seen, off))
    for rid, (vid, _, _, _) in keep.items():
        agents.pop(vid), plans.pop(vid), idmap.pop(rid, None)

    grid = [round(0.2 * i, 2) for i in range(int(round(t_end / 0.2)) + 1)]
    fixed = _sample_actor_poses(agents, plans, road, grid, expect=ctx.expect)

    places = seen_places(ctx)

    def conflict(vid, rid=None, seen=None):
        """The first vehicle this one would run into, as {"with", "t"}. seen: (first, last time) it was seen; outside of it, it also has to
        keep clear of where the others were seen."""
        a, track = agents[vid], plans[vid].get("kinematic_track")
        size = VEHICLE_HALF_LEN.get(a["type"], 2.4), VEHICLE_HALF_WID.get(a["type"], 0.95)
        own = [(measured.pose_at(track, t) if track else (a["x"], a["y"], a["heading"])) + size for t in grid]
        for i, t in enumerate(grid):
            if seen and not seen[0] <= t <= seen[1]:
                for other, (vt, at) in places.items():
                    if other != rid and other not in idmap and i in at and obb_overlap_2d(own[i], _body(at[i], vt)):
                        return {"with": other, "t": t}
            for other, rows in fixed.items():
                if obb_overlap_2d(own[i], rows[i][:5]) and abs(_height_at(road, *own[i][:3]) - rows[i][5]) < 2.5:     # not on a bridge
                    return {"with": other, "t": t}
        fixed[vid] = _sample_actor_poses({vid: a}, {vid: plans[vid]}, road, grid)[vid]
        return None

    numbers = [int(v[1:]) for v in agents if v[1:].isdigit()]
    number = max(numbers + [int(k[0][1:]) for k in keep.values()] + [1])
    queue.sort(key=lambda q: (q[0].get("path_error_m") or 0.0, -len(q[2])))

    def place_all(queue):
        """Place them one after the other: ({id: why not}, {id: the vehicle that was in its way only after it was last seen, and for which it
        went beside its path or found no place})."""
        nonlocal number
        why, late = {}, {}
        for r, txy, seen, off in queue:
            old = keep.get(r["id"])
            if old:
                vid = old[0]
            else:
                number += 1
                vid = "v%d" % number
            h = math.radians(road.lane_heading(road.frame.to_sd(*seen[0][1:])[0]))
            error = r.get("path_error_m") or 0.5
            room = min(0.8 + 1.5 * error, MAX_FIX_M if error <= measured.MAX_ERROR_M else 2.0 * MAX_FIX_M)
            shifts = [(0.0, 0.0), (0.0, 0.5), (0.0, -0.5), (0.0, 1.0), (0.0, -1.0), (0.5, 0.0), (-0.5, 0.0), (1.0, 0.0), (-1.0, 0.0)]
            i_shift = i_before = i_after = 0
            placed, stop, hard, first, polite = False, None, True, None, (txy[0][0], txy[-1][0])
            befores = measured.BEFORE
            afters = [(f, True) for f in measured.AFTER] + [(f, False) for f in (1.0, 0.5)]      # the last ones: beside the road it stops there
            if txy[0][0] > 0.5:
                ways = {b: measured.follow(road, txy, t_end, r.get("reversing") or (), before=b) for b in befores}
                befores = sorted(befores, key=lambda b: ways[b] is not None and measured.was_in_view(poses["v1"], ways[b], txy[0][0]))
            while True:
                a, b = shifts[i_shift]
                dx, dy = room * (a * math.cos(h) - b * math.sin(h)), room * (a * math.sin(h) + b * math.cos(h))
                way = measured.inside_walls(road, [(t, x + dx, y + dy) for t, x, y in txy], r["type"], r.get("path_error_m"))
                rows = measured.follow(road, way, t_end, r.get("reversing") or (), stop_s=stop, brakes=HARD if hard else EASY, before=befores[i_before],
                                       after=afters[i_after][0], joins=afters[i_after][1])
                if rows is None:                                    # no such way to where it was first seen
                    t_hit = 0.0
                else:
                    agents[vid] = {"type": r["type"], "x": rows[0][1], "y": rows[0][2], "heading": rows[0][3]}
                    still = all(abs(q[4]) < 0.05 for q in rows)
                    plans[vid] = {"mode": "static", "replay": r["id"]} if still else {
                        "mode": "drive", "speed_kmh": round(abs(rows[0][4]) * 3.6, 1), "already_moving": abs(rows[0][4]) > 0.8, "avoid": False,
                        "replay": r["id"], "kinematic_track": rows}
                    if r.get("color"):
                        plans[vid]["color"] = color_rgb(r["color"])
                    if not plans[vid].get("color"):
                        plans[vid].pop("color", None)
                    hit = conflict(vid, r["id"], polite)
                    if hit is None:
                        placed = True
                        break
                    first, t_hit = first or hit, hit["t"]
                if t_hit < txy[0][0] and i_before + 1 < len(befores):
                    i_before += 1
                elif stop is None and t_hit > txy[-1][0] and i_after + 1 < len(afters):
                    i_after += 1
                elif rows is not None and t_event is not None and t_hit > t_event and (stop is None or stop > t_event - 1.0):
                    stop = min(t_hit, stop or t_hit) - 1.0          # it brakes for the crash in front of it
                elif rows is not None and min(t_hit, stop or t_hit) - 1.0 > txy[-1][0]:
                    stop, i_after, hard = min(t_hit, stop or t_hit) - 1.0, 0, False     # ... or for who stands in front of it, where nobody saw it any more
                elif i_shift + 1 < len(shifts):
                    i_shift, i_before, i_after, stop = i_shift + 1, 0, 0, None
                    hard = True
                elif polite:
                    i_shift, i_before, i_after, stop, polite = 0, 0, 0, None, None
                    hard = True
                else:
                    break
            if first and first["t"] > txy[-1][0] and (i_shift or not placed):
                late[r["id"]] = first["with"]
            if placed:
                idmap[r["id"]] = vid
                ctx.notes[:] = [n for n in ctx.notes if not n.startswith(r["id"] + ":")]
                ctx.notes.append("%s: on its measured path%s" % (r["id"], "" if r["kind"] != "parked" else " (it stands)"))
                continue
            agents.pop(vid, None), plans.pop(vid, None)
            why[r["id"]] = "on its measured path it would " + (
                "run into %s at t=%.1f s" % (first["with"], first["t"]) if first else "have no place at t = 0")
        return why, late

    # Two that only meet where nobody saw them: the one that was placed first has many ways to go on, so it can make room for the other
    state = (agents, plans, idmap, fixed)
    start, notes, n_start, best = [dict(q) for q in state], list(ctx.notes), number, None

    def reset(to, to_notes):
        for now, old in zip(state, to):
            now.clear()
            now.update(old)
        ctx.notes[:] = to_notes
    for _ in range(4):
        reset(start, notes)
        number = n_start
        why, late = place_all(queue)
        if best is None or (len(why), len(late)) < best[0]:
            best = (len(why), len(late)), [dict(q) for q in state], list(ctx.notes), why
        swap = next(((i, j) for i, q in enumerate(queue) for j, w in enumerate(queue[:i])
                     if q[0]["id"] in late and idmap.get(w[0]["id"]) == late[q[0]["id"]]), None)
        if swap is None:
            break
        queue.insert(swap[1], queue.pop(swap[0]))
    why = best[3]
    reset(*best[1:3])
    for rid, (vid, agent, plan, off) in sorted(keep.items(), key=lambda k: k[1][3] or 0.0):
        if rid in idmap:
            continue
        agents[vid], plans[vid] = agent, plan
        if (off or 0.0) <= FAR_M and conflict(vid) is None:
            idmap[rid] = vid
            why.pop(rid, None)
            ctx.notes.append("%s: in its lane, %.0f m from its measured path" % (rid, off or 0.0))
            continue
        agents.pop(vid), plans.pop(vid)
        why.setdefault(rid, "its measured path is not clear")
    for rid, text in why.items():
        ctx.notes[:] = [n for n in ctx.notes if not n.startswith(rid + ":")]
        ctx.notes.append("%s: not replayed, %s" % (rid, text))
