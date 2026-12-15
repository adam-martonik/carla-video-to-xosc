"""
Placement on a way that leads through a junction or roundabout, and crashes between two other road users.

Everything along the ego car's way is measured on the axis (distance s, lane k). A vehicle on another road follows that road's
lanes (lane_net.py), so the angle, the lane count and the shape of the junction do not matter. Nothing seen is changed to make a
crash possible: when two vehicles cannot meet on the road as it is, they are placed as seen and the scene is reported incomplete.
"""
import math

from agents.stages.stage4_imprint.context import DROP
from agents.stages.stage4_imprint.kinematics import _estimate_polyline_arrival_s
from agents.stages.stage4_imprint.lane_net import Way, meet
from agents.stages.stage4_imprint.road_frame import lane_offset
from agents.stages.stage4_imprint.vehicle_types import VEHICLE_HALF_LEN

CROSS = ("cross_left", "cross_right")


def crosses(a):
    return a is not None and a["relation"] in CROSS and a["type"] != "pedestrian"


def pick_junction(ctx):
    """The junction of the case: where the crossing vehicle comes from, otherwise the first one on the way. None: no junction."""
    road = ctx.road
    for a in (ctx.case.ev_actor, ctx.case.ev2):
        if crosses(a):
            j, _ = road.side_road(a["relation"])
            if j:
                return j
    js = road.crossings()
    return js[0] if js else None


def side_way(ctx, a, rank=0):
    """The way of a vehicle that comes from the side road on its side, or None when no such road was seen."""
    _, arm = ctx.road.side_road(a["relation"])
    if arm is None:
        return None
    lane = arm["in"][-1] if a["behavior"] == "turning_left" else arm["in"][min(rank, len(arm["in"]) - 1)]
    return ctx.road.net.way(lane, a["behavior"])


def way_from(ctx, s, k, behavior, back=False):
    """(way, distance on it) of a vehicle at s in lane k of the ego road (back: of the oncoming side) that drives on as it
    behaves at the next junction."""
    road = ctx.road
    x, y = road.opposite_lane_point(s, k) if back else road.lane_point(s, k)
    h = road.lane_heading(s) + (180.0 if back else 0.0)
    hit = road.net.nearest(x, y, h, 12.0)
    if hit is None:
        return None, 0.0
    return road.net.way(hit[0], behavior, hit[1] + 60.0), hit[1]


def ego_way(ctx):
    return ctx.road.lane_way(ctx.lane_idx)


def axis_s(ctx, way, s):
    return ctx.road.frame.to_sd(*way.xy(s))[0]


def _on_way(ctx, way, s):
    """Distance along the ego car's way at s on the axis."""
    return way.along(*ctx.road.lane_point(s, ctx.lane_idx))


def route(way, s0, s1=None):
    """A way as the motion plan stores it: the destination when it is straight, every point otherwise."""
    end = way.length - 3.0 if s1 is None else s1
    if way.is_straight() and all(abs(p[2] - way.pts[0][2]) < 0.01 for p in way.pts):
        return {"path": [[round(c, 2) for c in way.xy(end)]]}
    return {"polyline": [[round(x, 2), round(y, 2)] for x, y in way.part(s0, max(end, s0 + 2.0), 1.0)]}


def agent_on(way, s, a):
    x, y = way.xy(s)
    return {"type": a["type"], "x": x, "y": y, "heading": way.heading(s)}


def travel_time(way, s0, s1, v):
    """Time a vehicle that wants to drive at v needs from s0 to s1 of its way: it slows down for tight bends."""
    if s1 - s0 < 1.0 or way.is_straight():
        return (s1 - s0) / v
    pts = way.part(s0, min(s1 + 20.0, way.length), 1.0)
    step = (min(s1 + 20.0, way.length) - s0) / (len(pts) - 1)
    return _estimate_polyline_arrival_s(pts, None, int(round((s1 - s0) / step)), v_init_ms=v)


def start_for(way, s_meet, t_meet, v):
    """Where on its way a vehicle has to start to be at s_meet at t_meet (below 0: the way is too short for that)."""
    s0 = s_meet - v * t_meet
    if way.is_straight() or travel_time(way, max(s0, 0.0), s_meet, v) <= t_meet + 0.05:
        return s0
    lo, hi = max(s0, 0.0), s_meet
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if travel_time(way, mid, s_meet, v) > t_meet else (lo, mid)
    return 0.5 * (lo + hi)


def drive_to(way, s_meet, t_meet, v, a, stop_line=True):
    """(agent, plan) of a vehicle that is at s_meet of its way at t_meet. When the way is too short for that it waits first."""
    v = max(v, 1.0)
    s0, delay = start_for(way, s_meet, t_meet, v), 0.0
    if s0 < 5.0:
        s0 = 5.0
        delay = max(t_meet - travel_time(way, s0, s_meet, v), 0.0)
    before = [q for q in way.stops if q < s_meet]
    if stop_line and before and not way.ring and s0 > before[0] - 4.0:      # not inside the junction at the start
        s0 = max(before[0] - 4.0, 3.0)
        v = min(max((s_meet - s0) / max(t_meet, 0.8), 1.0), 15.0)
    plan = {"mode": "drive", "speed_kmh": round(v * 3.6, 1), "already_moving": True, "avoid": False, **route(way, s0)}
    if delay > 0.05:
        plan["start"] = {"type": "time", "t": round(delay, 2)}
    return agent_on(way, s0, a), plan


def ego_start(ctx):
    """(start s, plan entries that differ from simply driving on, time at the conflict point) on a way with a junction."""
    case, road, j = ctx.case, ctx.road, ctx.junction
    ego, ev = case.ego, case.ev_actor
    v_e, T = case.v_e, case.T
    known = road.start_s
    conflict_s = None
    if crosses(ev) and not case.third_party:
        w = side_way(ctx, ev)
        if w is not None:
            e = ego_way(ctx)
            m = meet(e, w)
            if m:
                conflict_s = axis_s(ctx, e, m[0])
                ctx.conflict_at = m[1]
                way_e, at_e = e, m[0]
            else:
                ctx.incomplete.append("the ways of %s and the ego car do not meet at the junction that was seen" % ev["id"])
    ctx.conflict_s = conflict_s
    plan, t_conf = None, T
    if case.third_party and ego["behavior"] == "stopped":
        s0 = known if known is not None else j["s0"] - 4.0
        plan = {"mode": "static"}
    elif ctx.stop_behaviours:
        # the ego car stops short of the conflict point (collision: close enough for contact, near miss: a bit further)
        gap = {"collision": 1.5, "near_miss": 4.0}.get(case.event["type"], 8.0)
        stop_s = conflict_s - gap if conflict_s is not None else j["s0"] - 2.0
        dest, s0 = stop_s, stop_s - ((v_e * v_e / 6.0 if v_e > 3.0 else 0.0) + 14.0)
        if ego["behavior"] == "stopped" and v_e <= 3.0:
            s0, dest = stop_s, stop_s + 6.0
        if known is not None and conflict_s is None:
            s0 = known
            dest = stop_s if stop_s > s0 + 6.0 else s0 + v_e * v_e / 6.0 + 6.0
        plan = {"path": [list(road.lane_point(dest, ctx.lane_idx))], "avoid": False}
    elif conflict_s is not None:                        # the ego car reaches the conflict point at the event time
        s0 = axis_s(ctx, way_e, max(start_for(way_e, at_e, min(T, 95.0 / max(v_e, 1.0)), max(v_e, 1.0)), 0.0))
    elif known is not None:
        s0 = known
    elif ctx.spec.get("variant") and ev is not None and (ev["relation"] == "beside" or ev["behavior"] == "cutting_in"):
        s0 = j["s"] - 90.0
    else:
        s0 = j["s"] - 45.0
    s0 = max(s0, 5.0)
    if conflict_s is not None and not ctx.stop_behaviours:
        t_conf = travel_time(way_e, _on_way(ctx, way_e, s0), at_e, max(v_e, 1.0))
    if known is not None and abs(s0 - known) > 3.0:
        ctx.notes.append("the ego car starts %.0f m %s than measured, so that it is at the junction at the time of the event"
                         % (abs(s0 - known), "further back" if s0 < known else "further on"))
    return s0, plan, t_conf


def place_crossing(ctx, a, vid, is_ev, v_a, beh):
    """A vehicle from a side road. Returns its plan, DROP, or None when no road was seen on that side."""
    case = ctx.case
    way = side_way(ctx, a)
    if way is None:
        return None
    ev_crash = is_ev and case.event["type"] != "none"
    if beh == "stopped" and not ev_crash:
        s = way.stops[0] - 6.0 if way.stops else 0.5 * way.length
        taken = ctx.placed_side.setdefault(a["relation"], [])
        while any(abs(s - q) < 8.5 for q in taken):
            s -= 9.0
        if s < 3.0:
            return DROP
        taken.append(s)
        ctx.agents[vid] = agent_on(way, s, a)
        return {"mode": "static"}
    t = case.T if ev_crash else max(case.T, 2.0) + 1.6 * ctx.n_cross
    ctx.n_cross += 1
    if is_ev and ctx.conflict_s is not None:
        at = ctx.conflict_at
        if case.agg_dt is not None:
            t = max(0.9, ctx.t_ego_conflict + case.agg_dt)
        elif case.event["type"] == "near_miss":
            t = ctx.t_ego_conflict + 1.0
        elif case.event["type"] == "collision":
            t = ctx.t_ego_conflict
    else:
        m = meet(ego_way(ctx), way)
        at = m[1] if m else (way.stops[0] if way.stops else 0.5 * way.length)
    if beh == "stopped":
        ctx.agents[vid] = agent_on(way, at, a)
        return {"mode": "static"}
    retimed = is_ev and (case.agg_dt is not None or abs(case.t_shift) > 1e-6)
    ctx.agents[vid], plan = drive_to(way, at, t, v_a, a, stop_line=retimed)
    if abs(plan["speed_kmh"] - a["speed_kmh"]) < 0.11:
        plan["speed_kmh"] = a["speed_kmh"]
    return plan


def place_turning(ctx, a, vid, is_ev, v_a, beh, s, k):
    """An oncoming vehicle that turns at the junction. The event actor is in the ego car's way at the event time."""
    case = ctx.case
    if ctx.junction is None:
        if beh != "turning_left" or not is_ev or case.third_party or case.event["type"] == "none":
            return None
        drives = case.v_e > 1.0 and not ctx.stop_behaviours
        s_meet = ctx.s_ego + (case.v_e * case.T if drives else (6.0 + case.v_e * case.v_e / 6.0))
        way, s0 = _turns_off(ctx, min(s_meet, ctx.road.end_s - 60.0)), 5.0
    else:
        way, s0 = way_from(ctx, s, k, beh, back=True)
        if way is None or not way.stops:
            return None
    if is_ev and not case.third_party and case.event["type"] != "none":
        e = ego_way(ctx)
        m = meet(e, way)
        if m:
            drives = case.v_e > 1.0 and not ctx.stop_behaviours
            t = travel_time(e, _on_way(ctx, e, ctx.s_ego), m[0], case.v_e) if drives else case.T
            ctx.t_ego_conflict = t
            t += case.agg_dt if case.agg_dt is not None else (1.0 if case.event["type"] == "near_miss" else 0.0)
            ctx.agents[vid], plan = drive_to(way, m[1], max(t, 0.9), v_a, a)
            return plan
        ctx.incomplete.append("the ways of %s and the ego car do not meet at the junction that was seen" % a["id"])
    ctx.agents[vid] = agent_on(way, s0, a)
    return {"mode": "drive", "speed_kmh": a["speed_kmh"], "already_moving": True, "avoid": False, **route(way, s0)}


def _turns_off(ctx, s):
    """The way of an oncoming vehicle that turns left across the road at s, where no side road was seen (a driveway)."""
    road = ctx.road
    d0, d1 = -lane_offset(road.Lw, road.Lw - 1, road.W), road.right_edge_d(s) - (ctx.shoulder_m - 1.5)
    r = min(11.0, d0 - d1)
    sd = [(s + r + 2.0 * i, d0) for i in range(22, 0, -1)]
    for i in range(13):                                     # a quarter turn
        a = 0.5 * math.pi * i / 12
        sd.append((s + r * (1.0 - math.sin(a)), d0 - r * (1.0 - math.cos(a))))
    while sd[-1][1] > d1 + 0.1:
        sd.append((s, max(sd[-1][1] - 2.0, d1)))
    return Way([road.frame.to_xy(q, d) + (0.0,) for q, d in sd])


# ------------------------------------------------------------------------------- a crash between two other road users
def _lane_of(ctx, a):
    k = ctx.lane_idx if a["lane"] == "same" else (ctx.lane_idx + 1 if a["lane"] == "left" else ctx.lane_idx - 1)
    return max(0, min(k, ctx.road.L - 1))


def _across(ctx, a, s):
    """The way of a vehicle that comes from beside a road without a side road there: straight across at distance s."""
    road = ctx.road
    left = 0.0 if road.one_way else road.Lw * road.W
    d0, d1 = left + ctx.shoulder_m - 1.5, road.right_edge_d(s) - (ctx.shoulder_m - 1.5)
    if a["relation"] == "cross_right":
        d0, d1 = d1, d0
    n = max(int(abs(d1 - d0) / 2.0), 4)
    return Way([road.frame.to_xy(s, d0 + (d1 - d0) * i / n) + (0.0,) for i in range(n + 1)])


def _follow(ctx, a, b):
    """Two vehicles that drive the same way: the rear one reaches the front one at the event time, in the lane they share or the
    one that one of them was seen changing into. Returns {id: (agent, plan)}, empty when nothing seen brings them together."""
    road, T = ctx.road, ctx.case.T
    sign = {"ahead": 1.0, "behind": -1.0}
    pos = {q["id"]: ctx.s_ego + sign.get(q["relation"], 0.0) * q["distance_m"] for q in (a, b)}
    rear, front = (a, b) if pos[a["id"]] <= pos[b["id"]] else (b, a)
    v = {q["id"]: (0.0 if q["behavior"] == "stopped" else q["speed_kmh"] / 3.6) for q in (a, b)}
    k = {q["id"]: _lane_of(ctx, q) for q in (a, b)}
    mover = next((q for q in (a, b) if q["behavior"] == "cutting_in"), None)
    same_lane = k[rear["id"]] == k[front["id"]]
    if not same_lane and mover is None:
        return {}
    v_rear = v[rear["id"]]
    v_front = v[front["id"]] * (0.5 if front["behavior"] == "braking" else 1.0)         # mean speed until the event
    if same_lane and v_rear <= v_front + 0.5:
        return {}
    touch = VEHICLE_HALF_LEN.get(rear["type"], 2.4) + VEHICLE_HALF_LEN.get(front["type"], 2.4) if same_lane else 1.0
    s_front = max(pos[front["id"]], 8.0)
    line = Way([tuple(p) + (0.0,) for p in road.frame.pts])

    def rear_start(s):
        return start_for(line, s + v_front * T - touch, T, v_rear)
    s_rear = rear_start(s_front)
    while s_rear < 5.0 and s_front + v_front * T < road.end_s:
        s_front += max(5.0 - s_rear, 0.5)
        s_rear = rear_start(s_front)
    if s_front + v_front * T > road.end_s - 5.0:
        return {}
    out = {}
    for q, other, s0 in ((rear, front, s_rear), (front, rear, s_front)):
        kq, ko, vq = k[q["id"]], k[other["id"]], v[q["id"]]
        x, y = road.lane_point(s0, kq)
        ag = {"type": q["type"], "x": x, "y": y, "heading": road.lane_heading(s0)}
        if vq < 1.0:
            out[q["id"]] = (ag, {"mode": "static"})
            continue
        plan = {"mode": "drive", "speed_kmh": q["speed_kmh"], "already_moving": True, "avoid": False}
        if q is mover and not same_lane:
            d0, d1 = lane_offset(road.L, kq, road.W), lane_offset(road.L, ko, road.W)
            s_a, s_b = s0 + vq * max(T - 1.8, 0.5), s0 + vq * (T + 0.4)
            pts, s = [], s0
            while s < road.end_s:
                f = max(0.0, min(1.0, (s - s_a) / max(s_b - s_a, 1.0)))
                pts.append(road.frame.to_xy(s, d0 + (d1 - d0) * f * f * (3.0 - 2.0 * f)))
                s += 2.0
            plan["polyline"] = [[round(px, 2), round(py, 2)] for px, py in pts]
        else:
            plan["path"] = [road.end_point(kq)]
            if q["behavior"] == "braking":
                plan["stop_at_s"] = round(max(T - 1.5, 1.0), 2)
        out[q["id"]] = (ag, plan)
    return out


def plan_pair(ctx):
    """Both vehicles of a crash between two other road users, timed so that they meet where their ways cross. Fills ctx.pair
    {id: (agent, plan)} and ctx.pair_t; leaves ctx.pair empty and says why when they cannot meet."""
    a, b = ctx.case.ev_actor, ctx.case.ev2
    road, T = ctx.road, ctx.case.T
    if "pedestrian" in (a["type"], b["type"]):
        ctx.incomplete.append("the crash between %s and %s involves a pedestrian and cannot be timed" % (a["id"], b["id"]))
        return
    along = lambda q: q["relation"] in ("ahead", "behind", "beside")
    if along(a) and along(b):
        ctx.pair, ctx.pair_t = _follow(ctx, a, b), T
        if not ctx.pair:
            ctx.incomplete.append("nothing that was seen of %s and %s brings them together" % (a["id"], b["id"]))
        return
    both_cross = crosses(a) and crosses(b)
    ways = []
    for q in (a, b):
        if crosses(q):
            w = side_way(ctx, q, rank=1 if both_cross else 0)
            if w is None:
                ctx.notes.append("%s: no side road was seen on its side, it comes from beside the road" % q["id"])
                w = _across(ctx, q, min(ctx.s_ego + min(max(a["distance_m"], 6.5), 11.0), road.end_s - 10.0))
        elif along(q):
            s = max(5.0, ctx.s_ego - 60.0)
            k = _lane_of(ctx, q) if q["lane"] != "same" else (ctx.lane_idx - 1 if ctx.lane_idx > 0 else ctx.lane_idx + 1)
            if road.clamp_lane(s, k) == ctx.lane_idx and road.L > 1:        # the lane it was seen in is not there: not the ego car's
                k = ctx.lane_idx + 1 if k < ctx.lane_idx or ctx.lane_idx == 0 else ctx.lane_idx - 1
            w = way_from(ctx, s, road.clamp_lane(s, k), q["behavior"])[0]
        else:
            s = min(ctx.s_ego + q["distance_m"], road.end_s)
            w = None if road.one_way else way_from(ctx, s, 0 if q["lane"] == "same" else road.Lw - 1, q["behavior"], back=True)[0]
        ways.append(w)
    m = meet(*ways) if None not in ways else None
    if m is None:
        ctx.incomplete.append("the ways of %s and %s do not meet on the road that was seen" % (a["id"], b["id"]))
        return
    va, vb = max(a["speed_kmh"] / 3.6, 1.0), max(b["speed_kmh"] / 3.6, 1.0)
    t_b = max(1.8, min(T, travel_time(ways[1], 5.0, m[1], vb)))
    ctx.pair = {a["id"]: drive_to(ways[0], m[0], max(t_b + float(ctx.case.agg_dt or 0.0), 1.0), va, a),
                b["id"]: drive_to(ways[1], m[1], t_b, vb, b)}
    ctx.pair_t = t_b
