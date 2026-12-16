"""
The path the ego car drove, from the picture and the printed speed, and the roundabout that shows in it.

How the camera turned between two frames is the rotation that most of the tracked points agree on: what is far away moves only when
the camera turns, what is near moves on its own and drops out. Turn and speed together give the path in metres. Who drives through a
roundabout goes round its middle in one long even bend, so the path tells its size, where it lies and where the car left it.
"""
import math

ANALYSIS_FPS = 15.0
WIDTH = 854
STILL_PX = 0.25                     # median movement between two frames of a car that stands
RING_R_M = (6.0, 40.0)              # radius of the path inside a roundabout
RING_TURN_DEG = 60.0                # a car that turns by less may as well follow a bend or turn off at a junction
RING_ARC_M = 22.0                   # a left turn at a plain junction is shorter
JUNCTION = 0.70                     # the roads that meet there have to be seen as well
PASSED = 0.60                       # answers for a road that leaves the ring on the outside
SMOOTH_S = 1.0


def _rotation(a, b):
    import numpy as np
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    return vt.T @ d @ u.T


def _turn(p, q, f, w, h, rng):
    """Degrees to the left that the camera turned while the points p (px) moved to q."""
    import numpy as np
    rays = []
    for v in (p, q):
        r = np.c_[(v[:, 0] - 0.5 * w) / f, (v[:, 1] - 0.5 * h) / f, np.ones(len(v))]
        rays.append(r / np.linalg.norm(r, axis=1)[:, None])
    a, b = rays
    best = None
    for _ in range(80):
        pick = rng.choice(len(a), 3, replace=False)
        near = np.linalg.norm(a @ _rotation(a[pick], b[pick]).T - b, axis=1) < 1.2 / f
        if best is None or near.sum() > best.sum():
            best = near
    if best.sum() < 12:
        return None
    r = _rotation(a[best], b[best])
    return math.degrees(math.atan2(r[0, 2], r[2, 2]))


def headings(video, hfov_deg, t0=0.0, t1=None):
    """[(t, degrees turned to the left since t0, whether the car moved)] of the camera car; [] when the video cannot be read."""
    import cv2
    import numpy as np
    from agents.stages.stage1_perception.road_curve import _content_crop
    cap = cv2.VideoCapture(video)
    fps, n = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n < 2:
        return []
    crop = _content_crop(cap, n)
    step = max(int(round(fps / ANALYSIS_FPS)), 1)
    first, last = int(t0 * fps), n if t1 is None else min(n, int(t1 * fps) + 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    clahe, rng = cv2.createCLAHE(4.0, (8, 8)), np.random.RandomState(0)          # dusk: bring out what little there is to see
    lk = {"winSize": (21, 21), "maxLevel": 4}
    prev, out, total = None, [], 0.0
    for i in range(first, last):
        if not cap.grab():
            break
        if (i - first) % step:
            continue
        ok, fr = cap.retrieve()
        if not ok:
            break
        if crop is not None:
            fr = fr[crop[0]:crop[1], crop[2]:crop[3]]
        h, w = int(fr.shape[0] * WIDTH / fr.shape[1]), WIDTH
        g = clahe.apply(cv2.cvtColor(cv2.resize(fr, (w, h)), cv2.COLOR_BGR2GRAY))
        moved = False
        if prev is not None:
            mask = np.zeros_like(g)
            mask[int(0.15 * h):int(0.80 * h), int(0.06 * w):int(0.94 * w)] = 255
            p = cv2.goodFeaturesToTrack(prev, 500, 0.01, 8, mask=mask)
            if p is not None and len(p) >= 20:
                q, s1, _ = cv2.calcOpticalFlowPyrLK(prev, g, p, None, **lk)
                back, s2, _ = cv2.calcOpticalFlowPyrLK(g, prev, q, None, **lk)
                ok = (s1[:, 0] == 1) & (s2[:, 0] == 1) & (np.linalg.norm((back - p)[:, 0], axis=1) < 0.7)
                p, q = p[ok][:, 0], q[ok][:, 0]
                if len(p) >= 20:
                    moved = float(np.median(np.linalg.norm(q - p, axis=1))) > STILL_PX
                    if moved:
                        turn = _turn(p, q, 0.5 * w / math.tan(math.radians(0.5 * hfov_deg)), w, h, rng)
                        total += turn if turn is not None and abs(turn) < 6.0 else 0.0
        out.append((i / fps, total, moved))
        prev = g
    cap.release()
    return out


def drive(heads, speed_at):
    """[(t, s, x, y, heading)] every 0.1 s: the path in metres, from (0, 0) along +x; speed_at(t) in m/s."""
    import numpy as np
    t = np.array([q[0] for q in heads])
    h = np.array([q[1] for q in heads])
    k = max(int(round(SMOOTH_S / max(float(np.median(np.diff(t))), 1e-3))) | 1, 1)
    pad = np.r_[np.full(k // 2, h[0]), h, np.full(k // 2, h[-1])]
    h = np.convolve(pad, np.ones(k) / k, "valid")
    out, s, x, y = [], 0.0, 0.0, 0.0
    for tq in np.arange(t[0], t[-1], 0.1):
        hq = float(np.interp(tq, t, h))
        out.append((round(float(tq), 2), s, x, y, hq))
        ds = 0.1 * max(float(speed_at(tq)), 0.0)
        s, x, y = s + ds, x + ds * math.cos(math.radians(hq)), y + ds * math.sin(math.radians(hq))
    return out


def _bend(path, sign):
    """(first, last) index of the longest stretch that bends to one side (sign 1: left) as tightly as a roundabout, or None."""
    import numpy as np
    s = np.array([p[1] for p in path])
    h = sign * np.array([p[4] for p in path])
    tight = []
    for i in range(len(path)):
        a, b = np.searchsorted(s, s[i] - 3.0), min(np.searchsorted(s, s[i] + 3.0), len(path) - 1)
        tight.append(s[b] - s[a] > 2.0 and (h[b] - h[a]) / (s[b] - s[a]) > math.degrees(1.0 / RING_R_M[1]))
    best, i = None, 0
    while i < len(path):
        if not tight[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(path) and (tight[j + 1] or any(tight[j + 1:np.searchsorted(s, s[j] + 4.0)])):
            j += 1
        if best is None or h[j] - h[i] > h[best[1]] - h[best[0]]:
            best = (i, j)
        i = j + 1
    return best


def roundabout(path, rows):
    """The roundabout that the ego car drove through, or None.
    path: drive(); rows: the answers of road_layout for frames of the drive, denser inside the bend (asked_at()).
    {"offset_m", "exit_offset_m" (how far its middle lies to the left of the line on which the car came and of the one on which it left),
    "t_in", "t_out", "s_m" (path length up to its middle), "radius_m" (of the path), "exit_deg" (0 straight on, 90 left), "passed"
    [(deg, t)] (the roads the car passed before it left), "clockwise"}"""
    import numpy as np
    s = np.array([p[1] for p in path])
    for sign in (1.0, -1.0):
        hit = _bend(path, sign)
        if hit is None:
            continue
        a, b = path[hit[0]], path[hit[1]]
        turn, arc = sign * (b[4] - a[4]), b[1] - a[1]
        if turn < RING_TURN_DEG or arc < RING_ARC_M:
            continue
        before = [r for r in rows if r["t"] <= b[0] and a[1] - 60.0 <= float(np.interp(r["t"], [p[0] for p in path], s)) and r.get("junction", 0.0) >= JUNCTION]
        if not before:
            continue
        mid = [p for p in path[hit[0]:hit[1] + 1] if 0.15 * arc <= p[1] - a[1] <= 0.85 * arc]
        x, y = np.array([p[2] for p in mid]), np.array([p[3] for p in mid])
        (cx, cy, c), *_ = np.linalg.lstsq(np.c_[2 * x, 2 * y, np.ones(len(x))], x * x + y * y, rcond=None)
        r = math.sqrt(max(c + cx * cx + cy * cy, 0.0))
        if not RING_R_M[0] <= r <= RING_R_M[1]:
            continue
        h_in = float(np.median([p[4] for p in path if a[1] - 30.0 <= p[1] <= a[1] - 10.0] or [a[4]]))
        h_out = float(np.median([p[4] for p in path if b[1] + 3.0 <= p[1] <= b[1] + 18.0] or [b[4]]))
        ux, uy = math.cos(math.radians(h_in)), math.sin(math.radians(h_in))
        _, s0, x0, y0, _ = next(p for p in path if p[1] >= a[1] - 20.0)         # still on the straight approach
        left_of = lambda q, deg: -(cx - q[2]) * math.sin(math.radians(deg)) + (cy - q[3]) * math.cos(math.radians(deg))
        leaves = next((p for p in path if p[1] >= b[1] + 10.0), path[-1])
        out = {"offset_m": round(float(left_of((0, 0, x0, y0), h_in)), 1), "exit_offset_m": round(float(left_of(leaves, h_out)), 1), "t_in": a[0], "t_out": b[0], "s_m": round(float(s0 + (cx - x0) * ux + (cy - y0) * uy), 1), "radius_m": round(r, 1),
               "exit_deg": round(wrap(h_out - h_in), 0), "clockwise": sign < 0.0, "heading_in": h_in, "from": (s0, x0, y0), "passed": []}
        # a road that leaves the ring lies straight outwards from where the car is beside it
        near = []
        for row in sorted(rows, key=lambda q: q["t"]):
            if not a[0] <= row["t"] <= b[0]:
                continue
            h = float(np.interp(row["t"], [p[0] for p in path], [p[4] for p in path]))
            deg = wrap(h - h_in - sign * 90.0)
            side = "right" if sign > 0 else "left"
            far = (sign * (deg - out["exit_deg"])) % 360.0                       # how far round, seen from the exit
            if row.get("leaves_" + side, 0.0) >= PASSED and 40.0 <= far <= 320.0 and abs(wrap(deg - 180.0)) >= 40.0:
                near.append((row["leaves_" + side], deg, row["t"]))
        while near:
            p, deg, t = max(near)
            out["passed"].append((round(deg, 0), t))
            near = [q for q in near if abs(wrap(q[1] - deg)) > 45.0]
        out["passed"].sort(key=lambda q: q[1])
        return out
    return None


def _long_bend(path):
    """(start, end) time of a bend that may be a roundabout, or None."""
    for sign in (1.0, -1.0):
        hit = _bend(path, sign) if path else None
        if hit and sign * (path[hit[1]][4] - path[hit[0]][4]) >= RING_TURN_DEG:
            return path[hit[0]][0], path[hit[1]][0]
    return None


def turns_at(path):
    """When the ego car turns off its road or into a roundabout, or None."""
    hit = _long_bend(path)
    return hit[0] if hit else None


def leaves_at(path, before_m=20.0):
    """When the ego car comes so close to that bend that the picture shows the lines of the other road, or None."""
    t = turns_at(path)
    if t is None:
        return None
    s = next(p[1] for p in path if p[0] >= t)
    return next(p[0] for p in path if p[1] >= s - before_m)


def asked_at(path):
    """Times (s) at which to look for roads that leave a possible roundabout; [] when the path has no such bend."""
    hit = _long_bend(path)
    if hit is None:
        return []
    a, b = hit
    n = min(max(int((b - a) / 0.6), 4), 16)
    return [round(a + (b - a) * (i + 0.5) / n, 2) for i in range(n)]


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def in_approach_frame(path, ring, t, ahead, left):
    """(s, d) of something that is `ahead` and `left` m from the ego car at time t, on the straight line of the approach."""
    import numpy as np
    ts = [p[0] for p in path]
    x, y, h = (float(np.interp(t, ts, [p[k] for p in path])) for k in (2, 3, 4))
    c, s = math.cos(math.radians(h)), math.sin(math.radians(h))
    x, y = x + ahead * c - left * s, y + ahead * s + left * c
    s0, x0, y0 = ring["from"]
    c, s = math.cos(math.radians(ring["heading_in"])), math.sin(math.radians(ring["heading_in"]))
    return s0 + (x - x0) * c + (y - y0) * s, -(x - x0) * s + (y - y0) * c
