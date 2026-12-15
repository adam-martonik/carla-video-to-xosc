"""
Replay of the vehicles measured in the video on a road with junctions: every vehicle gets the way through the lane network that
fits its measured path best and drives along it with its measured progress.
"""
import math

from agents.stages.stage4_imprint.colors import color_rgb
from agents.stages.stage4_imprint.kinematics import _interp
from agents.stages.stage4_imprint.lane_net import wrap
from agents.stages.stage4_imprint.road_frame import lane_offset
from agents.stages.stage4_imprint.vehicle_types import VEHICLE_HALF_LEN, VEHICLE_TYPES

END_M = 10.0                # nobody starts closer than this to the end of a road
TURN_COST_M = 1.0           # a way that turns has to fit this much better than one that goes straight on
MAX_V, MIN_V = 14.0, 2.5
KEEP_M, KEEP_S = 8.5, 0.4   # from middle to middle, at rest and for every m/s: closer than this the simulated driver brakes
MOVED_M = 20.0              # a vehicle seen to move this far does not stand anywhere
LONG_S = 8.0                # a vehicle seen for longer than this keeps its own stops and starts


def _ways(net):
    """Every way through the network, from the lanes where vehicles enter it: [(way, turns)]."""
    out, seen = [], set()
    for lane in net.lanes:
        if net.G.in_degree(lane):
            continue
        for beh in ("driving", "turning_left", "turning_right"):
            w = net.way(lane, beh, 400.0)
            if tuple(w.lanes) not in seen and w.length > 2 * END_M:
                seen.add(tuple(w.lanes))
                out.append((w, beh != "driving"))
    return out


def _fit(way, pts):
    """(mean distance of the points from the way, progress along it from the first to the last point). Every metre driven counts the
    same: the time a vehicle waits in front of a junction says nothing about where it goes from there."""
    gap, driven = 0.0, [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - driven[-1][0], p[1] - driven[-1][1]) >= 1.0:
            driven.append(p)
    for x, y in driven:
        s, _ = way.frame.to_sd(x, y)
        px, py = way.xy(s)
        gap += math.hypot(x - px, y - py)
    return gap / len(driven), way.along(*pts[-1]) - way.along(*pts[0])


def _stay_ahead(way, prof, ego):
    """prof [(t, s)] of a vehicle that starts in front of the ego car (ego(t) -> (x, y, heading)) on the same lanes, never closer than
    KEEP_M + KEEP_S * speed: small errors in its measured distance must not make the ego car run into it."""
    out, ahead = [], None
    for t, s in prof:
        x, y, h = ego(t)
        speed = math.dist(ego(t + 0.5)[:2], (x, y)) / 0.5
        e = way.along(x, y)
        px, py = way.xy(e)
        same = math.hypot(x - px, y - py) < 2.0 and abs(wrap(way.heading(e) - h)) < 60.0
        if ahead is None:
            ahead = same and s > e
        if ahead and same:
            s = max(s, e + KEEP_M + KEEP_S * speed)
        out.append((t, min(max(s, out[-1][1]) if out else s, way.length - 2.0)))
    return out


def _rows(way, s_of_t):
    """Kinematic track [[t, x, y, heading, speed]] of a vehicle that is at s on the way at time t."""
    rows = []
    for i, (t, s) in enumerate(s_of_t):
        (ta, sa), (tb, sb) = (s_of_t[i], s_of_t[i + 1]) if i + 1 < len(s_of_t) else (s_of_t[i - 1], s_of_t[i])
        x, y = way.xy(s)
        rows.append([round(t, 2), round(x, 2), round(y, 2), round(way.heading(s), 1), round(min((sb - sa) / max(tb - ta, 1e-3), 15.0), 2)])
    return rows


def replay_on_net(replay, road, lane_idx, s_ego, agents, plan_agents, idmap, corridors=(), duration_s=15.0, t_event_s=None):
    """Adds the measured vehicles to agents / plan_agents. corridors: [(t0, t1, pose(t) -> (x, y, heading), half length, half width)]
    around the vehicles of the crash, where nobody else may be. Returns (notes, {vehicle id: its way})."""
    notes, used = [], {}
    net, lw = road.net, road.W
    ways = _ways(net)
    seen_on = road.measured_frame()
    d_ego = lane_offset(road.L, lane_idx, lw)
    placed = [(float(a["x"]), float(a["y"]), a.get("type", "car"), float(a.get("heading", 90.0)))
              for v, a in agents.items() if float((plan_agents.get(v) or {}).get("spawn_at_s") or 0.0) < 1.5]
    static = [(float(a["x"]), float(a["y"]), a.get("type", "car"), float(a.get("heading", 90.0)))
              for v, a in agents.items() if (plan_agents.get(v) or {}).get("mode") == "static"]
    moving = []
    n = len(agents) + 1

    def occupied(x, y, vtype, h):
        ch, sh = math.cos(math.radians(h)), math.sin(math.radians(h))
        for px, py, ptype, _ in placed:
            need = VEHICLE_HALF_LEN.get(vtype, 2.4) + VEHICLE_HALF_LEN.get(ptype, 2.4) + 1.5
            dx, dy = x - px, y - py
            if abs(dx * ch + dy * sh) < need and abs(-dx * sh + dy * ch) < 2.15:
                return True
        return False

    def in_corridor(txy):
        for t0, t1, pose, half_l, half_w in corridors:
            for t, x, y in txy:
                if t0 <= t <= t1:
                    cx, cy, h = pose(t)
                    ch, sh = math.cos(math.radians(h)), math.sin(math.radians(h))
                    dx, dy = x - cx, y - cy
                    if abs(dx * ch + dy * sh) < half_l and abs(-dx * sh + dy * ch) < half_w:
                        return True
        return False

    def add(r, vtype, x, y, h, plan):
        nonlocal n
        vid = "v%d" % n
        n += 1
        agents[vid] = {"type": vtype, "x": round(x, 2), "y": round(y, 2), "heading": h}
        placed.append((x, y, vtype, h))
        idmap[r["id"]] = vid
        if r.get("color"):
            plan["color"] = color_rgb(r["color"])
        plan_agents[vid] = plan
        return vid

    def park(r, vtype, x, y):
        """A standing vehicle: on the nearest lane, in front of the junction."""
        hit = net.nearest(x, y, None, lw + 6.0)
        if hit is None or abs(hit[2]) > 0.5 * lw + 4.0:
            notes.append("%s: stands beside every road that was seen, not replayed" % r["id"])
            return
        lane, s, _ = hit
        f = net.frames[lane]
        s = min(s, f.length - 2.5) if net.G.out_degree(lane) else s
        s = max(s, 2.5) if net.G.in_degree(lane) else s
        for shift in (0.0, -7.5, -15.0, 7.5, -22.5):
            q = s + shift
            if not 2.0 <= q <= f.length - 2.0:
                continue
            xq, yq = f.to_xy(q)
            h = f.heading(q)
            if in_corridor([(0.5 * i, xq, yq) for i in range(int(duration_s * 2) + 1)]) or occupied(xq, yq, vtype, h):
                continue
            add(r, vtype, xq, yq, h, {"mode": "static", "replay": r["id"]})
            static.append((xq, yq, vtype, h))
            return
        notes.append("%s: no free place where it stands, not replayed" % r["id"])

    for r in replay:
        path = [p for p in r["path"] if p[0] >= -0.5]
        if len(path) < 2:
            continue
        if t_event_s is not None:               # the camera shakes after a crash: what it measures then is not used
            before = [p for p in path if float(p[0]) <= float(t_event_s) - 0.2]
            path = before if len(before) >= 2 else path
        ts = [float(p[0]) for p in path]
        pts = [seen_on.to_xy(s_ego + float(p[1]), d_ego + float(p[2])) for p in path]
        vtype = r["type"] if r["type"] in VEHICLE_TYPES else "car"
        if t_event_s is not None and ts[0] >= max(float(t_event_s) - 0.3, 3.0):
            notes.append("%s: first seen after the event (t=%.1f s), not replayed" % (r["id"], ts[0]))
            continue
        mid = (sorted(p[0] for p in pts)[len(pts) // 2], sorted(p[1] for p in pts)[len(pts) // 2])
        if r.get("kind") == "parked":
            park(r, vtype, *pts[0])
            continue
        moved = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
        best = None
        for w, turns in ways:
            gap, prog = _fit(w, pts)
            if prog < 1.5 or prog < 0.5 * moved or gap > 0.5 * lw + 4.0:
                continue
            cost = gap + (TURN_COST_M if turns else 0.0)
            if best is None or cost < best[0] - 1e-6:
                best = (cost, w, prog)
        if best is None and moved > MOVED_M:
            notes.append("%s: drives where no road was seen, not replayed" % r["id"])
            continue
        if best is None:                        # it hardly moved, or it only seems to move sideways
            park(r, vtype, *mid)
            continue
        _, way, prog = best
        s_obs = [way.along(*p) for p in pts]
        v = max(MIN_V, min(MAX_V, prog / max(ts[-1] - ts[0], 0.2)))
        s0, v_app = s_obs[0] - v * max(ts[0], 0.0), v
        lo, hi = END_M, way.length - END_M
        if not lo <= s0 <= hi:
            s_c = max(lo, min(hi, s0))
            v_try = (s_obs[0] - s_c) / max(ts[0], 0.25)
            if 0.5 <= v_try <= 16.0:
                s0, v_app = s_c, v_try
            elif lo - 8.0 <= s_obs[0] <= hi and (not way.stops or s_obs[0] < way.stops[0] - 2.0):
                s0, v_app = max(s_obs[0], 2.0), 0.0
            else:
                notes.append("%s: starts beyond the end of its road, not replayed" % r["id"])
                continue
        prof = []
        for i in range(int(round((duration_s + 3.0) / 0.2)) + 1):
            t = round(0.2 * i, 2)
            if t <= ts[0]:
                s = s0 + v_app * t
            elif t <= ts[-1]:                   # measured progress, smoothed with the mean speed, never backwards
                if ts[-1] - ts[0] > LONG_S:
                    reach = min(1.5, t - ts[0], ts[-1] - t)
                    s = sum(_interp(t + 0.25 * reach * q, ts, s_obs) for q in range(-4, 5)) / 9.0
                else:
                    s = 0.5 * _interp(t, ts, s_obs) + 0.5 * (s_obs[0] + v * (t - ts[0]))
                s = max(s, prof[-1][1] + 0.08) if prof else s
            else:
                s = prof[-1][1] + v * 0.2
            prof.append((t, max(2.0, min(s, way.length - 6.0))))
        if t_event_s is None and corridors:
            prof = _stay_ahead(way, prof, corridors[0][2])
        xy = [(t,) + tuple(way.xy(s)) for t, s in prof]
        if in_corridor(xy):
            notes.append("%s: in the way of a crash vehicle, not replayed" % r["id"])
            continue
        if occupied(xy[0][1], xy[0][2], vtype, way.heading(prof[0][1])):
            notes.append("%s: another vehicle stands where it starts, not replayed" % r["id"])
            continue
        rows = _rows(way, prof)
        vid = add(r, vtype, rows[0][1], rows[0][2], rows[0][3],
                  {"mode": "drive", "speed_kmh": round(rows[0][4] * 3.6, 1), "already_moving": bool(rows[0][4] > 0.8), "avoid": False,
                   "replay": r["id"], "kinematic_track": rows})
        used[vid] = way
        moving.append({"vid": vid, "way": way, "type": vtype, "prof": prof})

    # whoever follows keeps its distance from the vehicle in front on the same lanes
    done = sorted(moving, key=lambda m: m["way"].length - m["prof"][0][1])          # the one closest to the end of its way first
    for i, m in enumerate(done):
        way, half = m["way"], VEHICLE_HALF_LEN.get(m["type"], 2.4)

        def ahead(x, y, h):
            s, d = way.frame.to_sd(x, y)
            px, py = way.xy(s)
            ok = math.hypot(x - px, y - py) < 1.8 and abs(wrap(way.heading(s) - h)) < 60.0
            return s if ok else None

        s_start = m["prof"][0][1]
        fixed = [(ahead(x, y, h), vt) for x, y, vt, h in static]
        fixed = [s - half - VEHICLE_HALF_LEN.get(vt, 2.4) - 2.5 for s, vt in fixed if s is not None and s > s_start + 0.5]
        out, prev = [], None
        leads = []
        for ld in done[:i]:
            s = ahead(*_at(ld, 0))
            s_end = ahead(*_at(ld, -1))
            if (s is not None and s > s_start) or (s is None and s_end is not None):
                leads.append(ld)
        for q, (t, s) in enumerate(m["prof"]):
            s = s if prev is None else max(s, prev)
            for lim in fixed:
                s = min(s, lim)
            for ld in leads:
                lim = ahead(*_at(ld, q))
                if lim is not None:
                    s = min(s, lim - half - VEHICLE_HALF_LEN.get(ld["type"], 2.4) - 2.5)
            s = s if prev is None else max(s, prev)
            prev = s
            out.append((t, s))
        m["prof"] = out
        rows = _rows(way, out)
        agents[m["vid"]].update({"x": rows[0][1], "y": rows[0][2], "heading": rows[0][3]})
        plan_agents[m["vid"]].update({"kinematic_track": rows, "speed_kmh": round(rows[0][4] * 3.6, 1), "already_moving": bool(rows[0][4] > 0.8)})
    return notes, used


def _at(m, i):
    s = m["prof"][i][1]
    return m["way"].xy(s) + (m["way"].heading(s),)
