"""
A motion that a vehicle can drive, as close as possible to where it was measured.

Measured points jump by some decimetres, and nothing in them says where the vehicle faces. Driven as they are, vehicles jerk, turn on the spot
and slide sideways. Here speed and steering are looked for that lead past these points: the rear wheels only roll, the front wheels turn only
so far and so fast, and the speed changes as it does in traffic. Around the event the points count more than the comfort, and who was hit is
pushed: from then on it goes as it was measured.
"""
import math

import numpy as np

from agents.stages.stage4_imprint.lane_net import wrap
from agents.stages.stage4_imprint.deconflict import check_plan_conflicts, pose_functions
from agents.stages.stage4_imprint.measured import approach_of, hit_zones, pose_at, reach_wall, walls_near, zones_fit
from agents.stages.stage4_imprint.vehicle_types import VEHICLE_HALF_LEN

POINT_M = 0.25              # how far beside its points a vehicle may well drive ...
EXACT_M = 0.06              # ... and while it matters
ACC, JERK = 3.0, 8.0        # m/s^2, m/s^3: usual changes of the speed
YAW_ACC = 0.35              # rad/s^2, usual
STEER_RATE = 0.10           # 1/(m s), usual change of the curvature
LOCK = 0.65                 # rad, the front wheels turn no further
STANDS_M, STANDS_S = 0.25, 0.8      # within this far for this long, a vehicle stands
EXACT_S = 1.5               # before the event
FADE_S = 1.0                # after a crash: time to get from the driven place to the measured one
TIGHTER = (1.0, 0.5, 0.25)  # shares of POINT_M that are tried
MOST_M = 2.5                # further from its points it does not drive where it was seen
ASIDE = [(0.0, 0.0)] + [(m * a, m * b) for m in (0.4, 0.8) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))]     # m, where another one is in the way
SAME_S, SAME_M = 0.2, 0.3   # the event stays as it was: so much earlier or later, so much nearer or further


def _standing(p, dt):
    """Steps (from point k to k + 1) in which the vehicle stands."""
    n, out = len(p), np.zeros(len(p) - 1, bool)
    i = 0
    while i < n - 1:
        j = i
        while j + 1 < n and np.hypot(*(p[j + 1] - p[i])) <= STANDS_M:
            j += 1
        if (j - i) * dt >= STANDS_S - 1e-6:
            out[i:j] = True
            i = j
        else:
            i += 1
    return out


def _start(p, back, axle, dt, h0):
    """First guess: direction of the way over at least 2 m, speed along it."""
    n = len(p)
    h = np.full(n, np.nan)
    for k in range(n):
        a = next((i for i in range(k, -1, -1) if np.hypot(*(p[i] - p[k])) >= 1.0), 0)
        b = next((i for i in range(k, n) if np.hypot(*(p[i] - p[k])) >= 1.0), n - 1)
        d = p[b] - p[a]
        if np.hypot(*d) >= 0.8:
            h[k] = math.atan2(d[1], d[0]) + (math.pi if back[min(k, n - 2)] else 0.0)
    known = np.flatnonzero(~np.isnan(h))
    if not len(known):
        h[:] = h0
    else:
        h[known] = np.unwrap(h[known])
        h = np.interp(np.arange(n), known, h[known])
    rear = p - axle * np.stack([np.cos(h), np.sin(h)], 1)
    step = np.diff(rear, axis=0)
    mid = 0.5 * (h[1:] + h[:-1])
    v = (step[:, 0] * np.cos(mid) + step[:, 1] * np.sin(mid)) / dt
    v = np.where(back, np.minimum(v, 0.0), np.maximum(v, 0.0))
    return rear[0], h, v


def _roll(q, n, dt):
    """Rear axle and direction at every point for q = (x, y, direction at the start, speeds, curvatures), and their derivatives."""
    m = n - 1
    v, c = q[3:3 + m], q[3 + m:]
    h = q[2] + np.concatenate([[0.0], np.cumsum(v * c * dt)])
    mid = h[:-1] + 0.5 * v * c * dt
    cs, sn = np.cos(mid), np.sin(mid)
    x = q[0] + np.concatenate([[0.0], np.cumsum(v * dt * cs)])
    y = q[1] + np.concatenate([[0.0], np.cumsum(v * dt * sn)])
    turn = np.zeros((m, len(q)))                                # derivative of the turn in every step
    i = np.arange(m)
    turn[i, 3 + i], turn[i, 3 + m + i] = c * dt, v * dt
    dh = np.zeros((n, len(q)))
    dh[:, 2] = 1.0
    dh[1:] += np.cumsum(turn, 0)
    dmid = dh[:-1] + 0.5 * turn
    sx, sy = -(v * dt * sn)[:, None] * dmid, (v * dt * cs)[:, None] * dmid
    sx[i, 3 + i] += dt * cs
    sy[i, 3 + i] += dt * sn
    dx, dy = np.zeros((n, len(q))), np.zeros((n, len(q)))
    dx[:, 0] = dy[:, 1] = 1.0
    dx[1:] += np.cumsum(sx, 0)
    dy[1:] += np.cumsum(sy, 0)
    return x, y, h, dx, dy, dh


def _fit(rows, vtype, exact, point_m):
    """The kinematic track [[t, x, y, heading, speed]] as the vehicle can drive it. exact: (from, to), the time in which it has to be where
    it was measured. A track on which it only stands, and one that cannot be driven, comes back as it is."""
    n = len(rows)
    if n < 4:
        return rows
    raw = np.array([r[:5] for r in rows], float)
    t, p = raw[:, 0], raw[:, 1:3]
    dt = float(t[1] - t[0])
    if np.max(np.abs(np.diff(t) - dt)) > 0.011 or np.max(np.hypot(*(p - p[0]).T)) < 0.5:
        return rows
    axle = 0.6 * VEHICLE_HALF_LEN.get(vtype, 2.4)
    m = n - 1
    still = _standing(p, dt)
    back = np.minimum(raw[:-1, 4], raw[1:, 4]) < -0.05
    (x0, y0), h, v = _start(p, back, axle, dt, math.radians(raw[0, 3]))
    c_max = math.tan(LOCK) / (2.0 * axle)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(np.abs(v) > 0.5, np.diff(h) / np.where(np.abs(v) > 0.5, v * dt, 1.0), 0.0)
    v[still], c = 0.0, np.clip(c, -0.8 * c_max, 0.8 * c_max)
    q = np.concatenate([[x0, y0, h[0]], v, c])
    free = np.ones(len(q), bool)
    free[3:3 + m][still] = False

    near = np.full(n, point_m)
    if exact:
        near[(t >= exact[0] - 1e-6) & (t <= exact[1] + 1e-6)] = min(EXACT_M, point_m)
    eye = np.eye(m)
    d1, d2 = np.diff(eye, axis=0) / dt, np.diff(eye, 2, axis=0) / dt ** 2

    def look(q):
        x, y, h, dx, dy, dh = _roll(q, n, dt)
        v, c = q[3:3 + m], q[3 + m:]
        cs, sn = np.cos(h), np.sin(h)
        res = [(x + axle * cs - p[:, 0]) / near, (y + axle * sn - p[:, 1]) / near]
        jac = [(dx - (axle * sn)[:, None] * dh) / near[:, None], (dy + (axle * cs)[:, None] * dh) / near[:, None]]

        def add(r, jv=None, jc=None):
            j = np.zeros((len(r), len(q)))
            if jv is not None:
                j[:, 3:3 + m] = jv
            if jc is not None:
                j[:, 3 + m:] = jc
            res.append(r), jac.append(j)
        a, b = d1 / ACC, d2 / JERK
        add(a @ v, a), add(b @ v, b)
        a = d1 / YAW_ACC
        add(a @ (v * c), a * c, a * v)
        a = d1 / STEER_RATE
        add(a @ c, None, a)
        over = np.abs(c) - 0.95 * c_max                         # the front wheels are at their stop
        add(np.maximum(over, 0.0) * 400.0, None, np.diag(np.where(over > 0.0, np.sign(c) * 400.0, 0.0)))
        wrong = np.where(back, np.maximum(v, 0.0), np.minimum(v, 0.0))      # it only goes the way it was seen to go
        add(wrong * 20.0, np.diag(np.where(wrong != 0.0, 20.0, 0.0)))
        add(c * 0.5, None, 0.5 * eye)
        return np.concatenate(res), np.concatenate(jac)[:, free]

    res, jac = look(q)
    cost, damp = float(res @ res), 1e-2
    for _ in range(60):
        normal, grad = jac.T @ jac, jac.T @ res
        step = np.zeros(len(q))
        step[free] = -np.linalg.solve(normal + damp * np.diag(np.diag(normal) + 1e-6), grad)
        new = q + step
        res_n, jac_n = look(new)
        cost_n = float(res_n @ res_n)
        if cost_n < cost:
            done = cost - cost_n < 1e-4 * cost
            q, res, jac, cost, damp = new, res_n, jac_n, cost_n, max(damp * 0.2, 1e-7)
            if done:
                break
        else:
            damp *= 6.0
            if damp > 1e8:
                break
    x, y, h = _roll(q, n, dt)[:3]
    x, y, v = x + axle * np.cos(h), y + axle * np.sin(h), q[3:3 + m]
    if not np.all(np.isfinite(x + y + h)):
        return rows
    speed = np.concatenate([v, v[-1:]])
    return [[rows[k][0], round(float(x[k]), 3), round(float(y[k]), 3), round(wrap(math.degrees(h[k])), 2), round(float(speed[k]), 3) + 0.0]
            for k in range(n)]


def drive(rows, vtype, exact=None, hit_s=None, point_m=POINT_M):
    """_fit() up to hit_s, the moment of a crash. Afterwards the vehicle goes as it was measured."""
    n = len(rows) if hit_s is None else sum(r[0] <= hit_s + 1e-6 for r in rows)
    out = _fit(rows[:n], vtype, exact, point_m)
    if n < len(rows):
        last, raw = out[-1], rows[n - 1]
        dx, dy, dh = last[1] - raw[1], last[2] - raw[2], wrap(last[3] - raw[3])
        for r in rows[n:]:
            f = max(0.0, 1.0 - (r[0] - raw[0]) / FADE_S)
            out.append([r[0], round(r[1] + f * dx, 3), round(r[2] + f * dy, 3), round(wrap(r[3] + f * dh), 2), r[4]])
    return out


def _event(ctx):
    """What the expected event looks like with the tracks as they are: (time, gap, touched parts), or None without one."""
    expect, plans = ctx.expect or {}, ctx.plan_agents
    actors = expect.get("actors") or []
    if expect.get("type") not in ("collision", "near_miss") or not any((plans.get(v) or {}).get("kinematic_track") for v in actors):
        return None
    T = float(expect["time_s"])
    t0, t1 = max(T - 1.5, 0.0), T + 1.5
    if expect.get("with") == "roadside":
        rows, vtype = plans[actors[0]]["kinematic_track"], ctx.agents[actors[0]]["type"]
        hit = reach_wall(walls_near(ctx.road, rows, t0, t1), rows, vtype, t0, t1, T, 1.0)
        return hit and (hit[1], hit[2], (hit[0],))
    if len(actors) < 2:
        return None
    pair = {v: ctx.agents[v] for v in actors[:2]}
    at = pose_functions(pair, {v: plans[v] for v in pair}, ctx.road, t1 + 1.0)
    pose = {v: (lambda t, k=plans[v]["kinematic_track"]: pose_at(k, t)) if plans[v].get("kinematic_track") else at[v] for v in pair}
    (a, b), types = pair, [pair[v]["type"] for v in pair]
    t, gap, _ = approach_of(pose[a], types[0], pose[b], types[1], t0, t1)
    return t, gap, hit_zones(pose[a](t), types[0], pose[b](t), types[1]) if gap == 0.0 else None


def _same(now, then, want=()):
    """want: the parts that were seen to touch."""
    if now is None or then is None:
        return now is then
    if abs(now[0] - then[0]) > SAME_S or abs(now[1] - then[1]) > SAME_M or (now[1] == 0.0) != (then[1] == 0.0):
        return False
    return now[2] is None or zones_fit(now[2], want if any(want) and zones_fit(then[2], want) else then[2])


def make_drivable(ctx):
    """Every vehicle on a kinematic track drives it like a vehicle, as long as the event stays the same and it runs into nobody new."""
    expect = ctx.expect or {}
    T = float(expect["time_s"]) if expect.get("type") in ("collision", "near_miss") else None
    conflicts = lambda: {frozenset((c["a"], c["b"])) for c in
                         check_plan_conflicts(ctx.agents, ctx.plan_agents, expect=expect, road=ctx.road, duration_s=ctx.dur_total_s)}
    event, before = _event(ctx), conflicts()
    want = [(expect.get("contact_parts") or {}).get(v) for v in (expect.get("actors") or [])[:2]]
    for vid in sorted(ctx.plan_agents, key=lambda v: v not in (expect.get("actors") or [])):
        plan, agent = ctx.plan_agents[vid], ctx.agents.get(vid)
        rows = plan.get("kinematic_track")
        if not rows or agent is None or agent["type"] in ("pedestrian", "bike"):
            continue
        takes_part = T is not None and vid in (expect.get("actors") or [])
        hit_s = event[0] if takes_part and event and event[1] == 0.0 else None
        old = {k: agent[k] for k in ("x", "y", "heading")}, {k: plan[k] for k in ("speed_kmh", "already_moving") if k in plan}
        for share, (dx, dy) in [(f, ASIDE[0]) for f in TIGHTER] + ([] if takes_part else [(1.0, a) for a in ASIDE[1:]]):
            at = [[r[0], r[1] + dx, r[2] + dy] + list(r[3:]) for r in rows] if dx or dy else rows
            new = drive(at, agent["type"], (T - EXACT_S, T + 0.4) if takes_part else None, hit_s, share * POINT_M)
            if new is rows or new == rows:
                break
            if max(math.dist(p[1:3], q[1:3]) for p, q in zip(rows, new)) > MOST_M:
                continue
            plan["kinematic_track"] = new
            agent.update({"x": new[0][1], "y": new[0][2], "heading": new[0][3]})
            plan.update({"speed_kmh": round(abs(new[0][4]) * 3.6, 1), "already_moving": abs(new[0][4]) > 0.8})
            if (not takes_part or _same(_event(ctx), event, want)) and conflicts() <= before:
                break
            plan["kinematic_track"] = rows
            agent.update(old[0]), plan.update(old[1])
        else:
            ctx.notes.append("%s: cannot be driven exactly as it was measured, it follows the measured points" % (plan.get("replay") or vid))
