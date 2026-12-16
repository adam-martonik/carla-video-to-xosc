"""
What the detections say about the motion of one vehicle, beyond its smoothed track: how far the track is from them, the path of a
crash vehicle (also when the tracker lost it on the way), and when a vehicle drives backwards.

A vehicle that does something odd is not corrected into a normal one. It only has to be clear that it really moved: the distance of
every vehicle contains the error of the ego car's own speed, so a standing car seems to creep while the ego car drives past it.
"""
import math

import numpy as np

STEP_S = 0.5                # motion is looked at over this long
MOVING_MS = 0.6             # slower than this is standing
TURNED_DEG = 110.0          # a vehicle that goes on at this angle to where it went before did not turn round, it changed gear
LEG_M = 2.0                 # a leg of the motion has to be this long ...
EGO_SHARE = 0.15            # ... plus this share of what the ego car drove meanwhile
MAX_REVERSE_MS = 5.5        # on average; what goes back faster than this is another vehicle or a wrong label
BROADSIDE = 1.5             # width / height of the box of a car seen from its side
CLEAR_M = 1.5               # a track that is further from its detections than this does not show which way a vehicle went


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def meas_std(frame):
    """Uncertainty (m) of one detection."""
    if frame.get("std") is not None:
        return float(frame["std"])
    z = float(frame.get("Z") or 0.0)
    return max(1.6, 0.10 * z) if frame.get("clipped") else max(0.45, 0.03 * z)


def track_error(tr):
    """Typical distance (m) between a smoothed track and its detections, or None without detections."""
    f = tr.get("frames") or []
    t = tr.get("t") or []
    if len(f) < 3 or len(t) < 2 or not tr.get("s") or not tr.get("d"):
        return None
    ft = np.array([float(q["t"]) for q in f])
    ds = np.interp(ft, t, tr["s"]) - np.array([float(q["s"]) for q in f])
    dd = np.interp(ft, t, tr["d"]) - np.array([float(q["d"]) for q in f])
    return round(float(np.median(np.hypot(ds, dd))), 2)


def measured_path(parts, t_v0, k_d=1.0):
    """([[t, s, d]], error in m) of one vehicle in simulation time, from the tracks it was seen as (in the order of time). Several parts are
    smoothed as one motion, so that it also has a path where the tracker had lost it."""
    from agents.stages.stage1_perception import traj_smoothing
    parts = [p for p in parts if p and len(p.get("t") or []) >= 2 and p.get("s") and p.get("d")]
    if not parts:
        return None, None
    if len(parts) == 1 or any(not p.get("frames") for p in parts):
        t = [x for p in parts for x in p["t"]]
        s = [x for p in parts for x in p["s"]]
        d = [x for p in parts for x in p["d"]]
        errors = [e for e in (track_error(p) for p in parts) if e is not None]
        error = max(errors) if errors else None
    else:
        frames = sorted((f for p in parts for f in p["frames"]), key=lambda f: f["t"])
        frames = [f for i, f in enumerate(frames) if i == 0 or f["t"] - frames[i - 1]["t"] > 1e-4]
        vtype = parts[-1].get("type")
        sm = traj_smoothing.smooth_trajectory(
            [f["t"] for f in frames], [f["s"] for f in frames], [f["d"] for f in frames],
            vtype=vtype if vtype in traj_smoothing.LIMITS else "car", dt=0.1,
            meas_std=np.array([meas_std(f) for f in frames]), process_std=1.5)
        t, s, d = list(sm["times"]), list(sm["x"]), list(sm["y"])
        error = track_error({"frames": frames, "t": t, "s": s, "d": d})
    rows = []
    for i, (ti, si, di) in enumerate(zip(t, s, d)):
        if (i % 2 == 0 or i == len(t) - 1) and (not rows or ti - t_v0 > rows[-1][0] + 0.05):
            rows.append([round(float(ti) - t_v0, 2), round(float(si), 2), round(float(di) * k_d, 2)])
    return (rows, error) if len(rows) >= 2 else (None, None)


STAND_STEP_S = 0.4          # sightings handed on
SIGHT_STD = 0.02            # rad, direction in which a vehicle is seen
SIGHT_MAX = 0.04            # ... further off than this, typically, it did not stand there
SIZE_STD = 0.10             # of its distance from one picture to the next
SIZE_MAX = 0.15
SCALE_STD, SCALE_MAX = 0.3, 1.0     # log of how much nearer or further all of it can be: what hides half of a car hides its size too


def sightings_if_standing(tr, until=None):
    """[[t, s of the camera, s, d]]: from where and in which direction a vehicle was seen, when one fixed place explains all of that; None
    otherwise. Its direction is measured well and its distance is not: a row of waiting cars far to the side seems to drive, although
    every one of them is always seen in the direction of the same spot. Whether it stood is decided where the roads are known."""
    f = [q for q in tr.get("frames") or [] if (until is None or q["t"] < until) and q.get("X") is not None and float(q["Z"]) > 1.0]
    if len(f) < 4:
        return None
    t, x, z = (np.array([float(q[k]) for q in f]) for k in ("t", "X", "Z"))
    cam = np.array([float(q["s"]) for q in f]) - z
    if cam[-1] - cam[0] < 2.0:                          # without a second point of view everything can stand
        return None
    look, best = np.arctan2(x, z), None
    for s in np.arange(cam.max() + 2.0, cam.max() + 120.0, 0.5):
        w = 1.0 / (s - cam)
        at = float(np.sum(np.tan(look) * w) / np.sum(w * w))
        grow = np.log(np.hypot(s - cam, at)) - np.log(np.hypot(z, x))
        scale = float(np.sum(grow) / SIZE_STD ** 2 / (len(f) / SIZE_STD ** 2 + 1.0 / SCALE_STD ** 2))
        a, b = np.arctan2(at, s - cam) - look, grow - scale
        cost = float(np.sum((a / SIGHT_STD) ** 2) + np.sum((b / SIZE_STD) ** 2) + (scale / SCALE_STD) ** 2)
        if best is None or cost < best[0]:
            best = cost, float(np.sqrt(np.mean(a ** 2))), float(np.sqrt(np.mean(b ** 2))), scale
    if best[1] > SIGHT_MAX or best[2] > SIZE_MAX or abs(best[3]) > SCALE_MAX:
        return None
    out = []
    for q, c in zip(f, cam):
        if not out or q["t"] - out[-1][0] >= STAND_STEP_S or q is f[-1]:
            out.append([round(float(q["t"]), 2), round(float(c), 2), round(float(q["s"]), 2), round(float(q["d"]), 2)])
    return out


def ego_speed_from_standing(obs, f, height_m, frame_w, after):
    """[(t, m/s)]: the ego car's speed from how fast it comes near a vehicle that stands. obs: what the detector saw of one that crashed into
    something at the side of the road; from `after` on, as long as it is seen from its side and does not move sideways, it is not driving."""
    rows = []
    for o in obs:
        x1, y1, x2, y2 = o["box"]
        if o["t"] < after or x1 < 4 or x2 > frame_w - 4 or y2 - y1 < 12 or (x2 - x1) < BROADSIDE * (y2 - y1):
            continue
        z = f * height_m / (y2 - y1)
        rows.append((float(o["t"]), z, (0.5 * (x1 + x2) - 0.5 * frame_w) * z / f))
    if len(rows) < 8 or rows[-1][0] - rows[0][0] < 1.5:
        return []
    t, z, x = np.array(sorted(rows)).T
    if abs(np.polyfit(t, x, 1)[0]) > 1.0:
        return []
    out = []
    for q in np.arange(t[0] + 0.75, t[-1] - 0.75 + 1e-6, 0.5):
        m = np.abs(t - q) <= 0.75
        if m.sum() >= 5:
            out.append((round(float(q), 2), round(max(-float(np.polyfit(t[m], z[m], 1)[0]), 0.0), 2)))
    return out


def motion_legs(tr):
    """[{"t0", "t1", "heading" (deg, 0 along the ego road), "length", "speed"}]: the stretches a vehicle drives in one go. Where it goes
    back along its own path a new one begins."""
    t = np.asarray(tr.get("t") or [], dtype=float)
    if len(t) < 3 or t[-1] - t[0] < STEP_S or not tr.get("s") or not tr.get("d"):
        return []
    s, d = np.asarray(tr["s"], dtype=float), np.asarray(tr["d"], dtype=float)
    ego = s - np.asarray(tr["z"], dtype=float) if len(tr.get("z") or []) == len(s) else np.zeros(len(s))
    grid = np.arange(t[0], t[-1] + 1e-6, STEP_S)
    gs, gd, ge = np.interp(grid, t, s), np.interp(grid, t, d), np.interp(grid, t, ego)
    legs, cur = [], None
    for i in range(len(grid) - 1):
        ds, dd = gs[i + 1] - gs[i], gd[i + 1] - gd[i]
        if math.hypot(ds, dd) < MOVING_MS * STEP_S:
            continue
        h = math.degrees(math.atan2(dd, ds))
        if cur is None or abs(_wrap(h - cur["last"])) > TURNED_DEG:
            cur = {"i0": i, "last": h}
            legs.append(cur)
        cur["i1"], cur["last"] = i + 1, h
    noise = track_error(tr) or 0.0
    out = []
    for g in legs:
        a, b = g["i0"], g["i1"]
        length = math.hypot(gs[b] - gs[a], gd[b] - gd[a])
        if length < LEG_M + 2.0 * noise + EGO_SHARE * abs(ge[b] - ge[a]):
            continue
        h = math.degrees(math.atan2(gd[b] - gd[a], gs[b] - gs[a]))
        if out and abs(_wrap(h - out[-1]["heading"])) <= TURNED_DEG:      # only noise in between: it goes on
            out[-1].update({"t1": float(grid[b]), "length": out[-1]["length"] + length})
            continue
        out.append({"t0": float(grid[a]), "t1": float(grid[b]), "heading": h, "length": length})
    for g in out:
        g["speed"] = g["length"] / max(g["t1"] - g["t0"], 0.1)
    return out


def reversing_spans(tr, ego_side=None, until=None):
    """[[t0, t1]] (video time) in which a vehicle drives backwards. Two things show it: it goes back along its own path without turning
    round, or it moves against the way it faces. Which way it faces was judged from one picture, so that alone counts only for a vehicle
    seen straight from behind or from the front, in lanes where vehicles face that way (ego_side(d): whether d is on the ego car's side of
    the road). until: what happens after this time (a crash) is not driving."""
    legs = [g for g in motion_legs(tr) if until is None or g["t0"] < until]
    if not legs or (track_error(tr) or 0.0) > CLEAR_M:
        return []
    yaw = tr.get("orientation_yaw_deg")
    against = [yaw is not None and abs(_wrap(g["heading"] - float(yaw))) > 120.0 for g in legs]
    if len(legs) == 1:
        along = abs(_wrap(legs[0]["heading"])) < 30.0 or abs(_wrap(legs[0]["heading"])) > 150.0
        faces = {0.0: True, 180.0: False}.get(abs(float(yaw)) if yaw is not None else None)
        own = ego_side is None or ego_side(float(np.median(tr["d"]))) == faces
        back = [against[0] and along and faces is not None and own]
    else:                                       # it alternates; the way it faces decides, otherwise the longer way was forwards
        even = sum(g["length"] for g in legs[0::2])
        odd = sum(g["length"] for g in legs[1::2])
        first_back = against[0] if yaw is not None and against[0] != against[1] else even < odd
        back = [first_back == (i % 2 == 0) for i in range(len(legs))]
    return [[g["t0"], g["t1"] if until is None else min(g["t1"], until)] for g, b in zip(legs, back) if b and g["speed"] <= MAX_REVERSE_MS]


def drives_against_traffic(tr):
    """Whether a vehicle really comes towards the ego car: seen from the front and moving. (On a one-way road most that seem to do so are
    standing, and the ego car's speed is a little off.)"""
    yaw = tr.get("orientation_yaw_deg")
    legs = motion_legs(tr)
    return bool(legs) and yaw is not None and abs(_wrap(float(yaw))) > 120.0 and all(abs(_wrap(g["heading"])) > 120.0 for g in legs)
