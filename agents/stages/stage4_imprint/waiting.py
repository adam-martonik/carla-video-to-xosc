"""
Vehicles that wait on a side road.

The distance of a vehicle far to the side is measured badly, and the error changes while the ego car comes closer: a row of cars that waits
at a junction seems to drive, mostly along with the ego car. The direction in which each of them was seen is measured well. So when one
fixed place explains all sightings of a vehicle (may_stand, stage 1), it is seen on a road that leads to a junction, and it did not clearly
drive along that road, then it stands there: in the lane, facing the junction, where the lines of sight cross the lane.
"""
import math

from agents.stages.stage4_imprint import measured
from agents.stages.stage4_imprint.colors import color_rgb
from agents.stages.stage4_imprint.deconflict import _sample_actor_poses, obb_overlap_2d
from agents.stages.stage4_imprint.road_frame import lane_offset
from agents.stages.stage4_imprint.vehicle_types import VEHICLE_HALF_LEN
from agents.stages.stage4_imprint.constants import VEHICLE_HALF_WID

RANGE = 0.8                 # log of how far off a measured distance can be
BESIDE_M = 1.0              # a vehicle this far beside the ego car's road is not on it
ALONG_DEG = 35.0            # a motion within this angle of the lane leads along it
CLEAR_LEG_M = 3.0           # ... and is real when it is this long, plus the error of the path ...
CAMERA_SHARE = 0.15         # ... plus this share of what the ego car drove meanwhile
GAP_M = 1.5                 # between two waiting vehicles
ROLL_OUT_MS2 = 3.5          # a crash vehicle comes to rest with about this deceleration
ROOM_M = 0.5                # ... and passes the waiting vehicles at least this far away
BACK_M, BACK_STEP_M = 4.0, 0.5      # how far back a row can begin for that
SAME_FIT = 0.1              # lanes whose misfit (log of the distance, per vehicle) differs by less cannot be told apart


def _crossing(cam, at, line):
    """(distance along the line, range / measured range) where the line of sight from cam through at meets a lane, or None."""
    dx, dy = at[0] - cam[0], at[1] - cam[1]
    s = 0.0
    for a, b in zip(line, line[1:]):
        ex, ey = b[0] - a[0], b[1] - a[1]
        n, det = math.hypot(ex, ey), dx * ey - dy * ex
        if abs(det) > 1e-9:
            far = ((a[0] - cam[0]) * ey - (a[1] - cam[1]) * ex) / det
            on = ((a[0] - cam[0]) * dy - (a[1] - cam[1]) * dx) / det
            if far > 0.0 and 0.0 <= on <= 1.0:
                return s + on * n, far
        s += n
    return None


def _beside_the_road(road, s, d):
    right = road.right_edge_d(s)
    left = -road.section(s)["m"] * road.W if road.one_way else road.Lw * road.W
    return d < right - BESIDE_M or d > left + BESIDE_M


def _drives_along(r, txy, sights, heading):
    """Whether the measured path clearly leads along the lane."""
    seen = [p for p in txy if sights[0][0] - 0.1 <= p[0] <= sights[-1][0] + 0.1]
    if len(seen) < 2:
        return False
    dx, dy = seen[-1][1] - seen[0][1], seen[-1][2] - seen[0][2]
    least = CLEAR_LEG_M + 2.0 * (r.get("path_error_m") or 0.0) + CAMERA_SHARE * abs(sights[-1][1] - sights[0][1])
    off = abs(measured.wrap(math.degrees(math.atan2(dy, dx)) - heading))
    return math.hypot(dx, dy) >= least and min(off, 180.0 - off) <= ALONG_DEG


def _candidates(ctx, r):
    """{(junction, arm): {lane: (distance from the junction, how far off the measured distance is)}} of a vehicle that may wait there."""
    road, out = ctx.road, {}
    sights = r["may_stand"]
    d0 = lane_offset(road.L, ctx.lane_start, road.W)
    mid = sorted(sights, key=lambda q: q[3])[len(sights) // 2]
    if not _beside_the_road(road, ctx.s_ego + mid[2], d0 + mid[3]):
        return out
    cams = measured.to_xy(road, ctx.lane_start, ctx.s_ego, [[t, c, 0.0] for t, c, _, _ in sights])
    ats = measured.to_xy(road, ctx.lane_start, ctx.s_ego, [[t, s, d] for t, _, s, d in sights])
    txy = measured.to_xy(road, ctx.lane_start, ctx.s_ego, r["path"])
    for j in road.crossings():
        for q, arm in enumerate(j["arms"]):
            for lane in arm["in"]:
                line = [p[:2] for p in road.net.lanes[lane]["line"]]
                hits = [_crossing(c[1:], a[1:], line) for c, a in zip(cams, ats)]
                hits = [h for h in hits if h]
                if len(hits) < max(2, 0.6 * len(sights)):
                    continue
                off = sorted(abs(math.log(h[1])) for h in hits)[len(hits) // 2]
                if off > RANGE or _drives_along(r, txy, sights, road.net.lane_heading(lane, end=True)):
                    continue
                length = road.net.frames[lane].length
                out.setdefault((j["id"], q), {})[lane] = length - sorted(h[0] for h in hits)[len(hits) // 2], off
    return out


def _choose_lane(road, cars, crash_poses):
    """The lane in which a row of vehicles waits: the one that fits their distances best. Between neighbouring lanes the distances often cannot
    decide. Then it is the one with the most room beside the paths of the crash vehicles, which nobody in the row was seen to touch."""
    def misfit(lane):
        return sum(c[lane][1] if lane in c else RANGE for _, c in cars) / len(cars)

    def room(lane):
        ends = [road.net.frames[lane].to_xy(max(road.net.frames[lane].length - u, 0.0)) for u in (3.0, 9.0)]
        return min([math.dist(p[:2], e[:2]) for p in crash_poses for e in ends] or [0.0])

    lanes = sorted({lane for _, c in cars for lane in c})
    best = min(misfit(lane) for lane in lanes)
    return min((k for k in lanes if misfit(k) <= best + SAME_FIT), key=lambda k: (-round(room(k), 1), misfit(k)))


def _roll_out(ctx):
    """[(x, y, heading, half length, half width)]: where the crash vehicles still get to after a collision."""
    ex, out = ctx.expect or {}, []
    if ex.get("type") != "collision" or ex.get("time_s") is None:
        return out
    for vid in ex.get("actors") or []:
        rows = [q for q in (ctx.plan_agents.get(vid) or {}).get("kinematic_track") or [] if q[0] >= float(ex["time_s"]) - 0.2]
        size = ctx.agents[vid]["type"] if rows else None
        far = rows[0][4] ** 2 / (2.0 * ROLL_OUT_MS2) if rows else 0.0
        gone, last = 0.0, None
        for q in rows:
            gone += math.dist(q[1:3], last[1:3]) if last else 0.0
            last = q
            out.append((q[1], q[2], q[3], VEHICLE_HALF_LEN.get(size, 2.4) + ROOM_M, VEHICLE_HALF_WID.get(size, 0.95) + ROOM_M))
            if gone >= far:
                break
    return out


def _same_one(a, b):
    """Two rows of sightings of the same vehicle: at the same place, one after the other."""
    (ra, ua), (rb, ub) = a, b
    ta, tb = ra["may_stand"], rb["may_stand"]
    apart = ta[-1][0] <= tb[0][0] + 0.15 or tb[-1][0] <= ta[0][0] + 0.15
    return apart and abs(ua - ub) < VEHICLE_HALF_LEN.get(ra["type"], 2.4) + VEHICLE_HALF_LEN.get(rb["type"], 2.4)


def place_waiting(ctx, t_end):
    """Put the vehicles that wait on side roads into their lanes. Returns the ids of the replayed vehicles that are dealt with."""
    if ctx.spec.get("variant") or not ctx.road.crossings():
        return set()
    road, agents, plans = ctx.road, ctx.agents, ctx.plan_agents
    rows, done = {}, set()
    for r in ctx.spec.get("replay") or []:
        if not r.get("may_stand") or r.get("reversing"):
            continue
        cand = _candidates(ctx, r)
        if cand:
            arm = min(cand, key=lambda k: min(off for _, off in cand[k].values()))
            rows.setdefault(arm, []).append((r, cand[arm]))
    grid = [0.2 * i for i in range(int(t_end / 0.2) + 1)]
    others = _sample_actor_poses(agents, plans, road, grid, expect=ctx.expect)
    crash = set((ctx.expect or {}).get("actors") or []) if (ctx.expect or {}).get("type") == "collision" else set()
    crash_poses = [p for v in sorted(crash & set(others)) for p in others[v]]
    rest = _roll_out(ctx)
    number = max([int(v[1:]) for v in agents if v[1:].isdigit()] + [1])
    for cars in rows.values():
        lane = _choose_lane(road, cars, crash_poses)            # they wait one behind the other
        line = sorted(((r, c[lane][0]) for r, c in cars if lane in c), key=lambda q: q[1])
        kept = []
        for r, u in line:
            twin = next((k for k in kept if _same_one(k, (r, u))), None)
            if twin is None:
                kept.append((r, u))
                continue
            first, second = sorted((twin, (r, u)), key=lambda q: -len(q[0]["may_stand"]))
            kept[kept.index(twin)] = first
            done.add(second[0]["id"])
            ctx.notes.append("%s: the same vehicle as %s, seen again" % (second[0]["id"], first[0]["id"]))
        frame, front = road.net.frames[lane], 0.5
        for r, u in kept:
            half = VEHICLE_HALF_LEN.get(r["type"], 2.4)
            u = max(u, front + half)
            s = frame.length - u
            if s < half:
                continue
            x, y = frame.to_xy(s)
            h = frame.heading(s)
            wid = VEHICLE_HALF_WID.get(r["type"], 0.95)
            back = 0.0
            while back < BACK_M and s - BACK_STEP_M > half and any(obb_overlap_2d((x, y, h, half, wid), p) for p in rest):
                back, s, u = back + BACK_STEP_M, s - BACK_STEP_M, u + BACK_STEP_M
                (x, y), h = frame.to_xy(s), frame.heading(s)
            me = (x, y, h, half, wid)
            if any(obb_overlap_2d(me, p[:5]) for track in others.values() for p in track):
                continue                                    # somebody drives there: it is handled like the other vehicles
            number += 1
            vid = "v%d" % number
            agents[vid] = {"type": r["type"], "x": x, "y": y, "heading": h}
            plans[vid] = {"mode": "static", "replay": r["id"]}
            if r.get("color"):
                plans[vid]["color"] = color_rgb(r["color"])
            ctx.idmap[r["id"]] = vid
            done.add(r["id"])
            front = u + half + GAP_M
            ctx.notes.append("%s: waits on the side road, where it was seen" % r["id"])
    return done
