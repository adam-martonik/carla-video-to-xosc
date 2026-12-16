"""
A bridge that the ego car drives under, measured from its edges in the picture.

An edge that crosses the road at height h (m above the camera) and is Z metres ahead appears y = f h / Z pixels above the horizon. While
the car drives on at an even speed v, 1 / y falls in a straight line and is zero when the car is below the edge. From several frames:

  where it is    the time when 1 / y is zero; it needs neither the speed nor the lens of the camera
  its angle      at right angles to the road the edge keeps its slope in the picture; at any other angle the slope grows with y
  its height     v / (f * slope of the line), only when the speed was measured

How wide it is cannot be told this way: a deck shows several edges one behind the other, and which is the front one is not certain.

A bridge that crosses only the road beside is never passed, and the car may brake or turn in front of it (measure_beside). Its deck has an
upper and a lower edge, and one bridge standing still has to explain both of them in all frames: that is looked for, over the place where its
line meets the road of the ego car, its angle and its height. The angle is good for about 10 degrees, the place only for about 15 % of its
distance: a higher bridge further away looks nearly the same. So the two are always given together. Only frames from a level road are used:
on a ramp the camera looks up and stands higher, both by an unknown amount. How far the bridge goes on is where its edges end in the picture;
in frames where they run out of it nothing is said.
"""
import math

from agents.stages.stage1_perception.common import log

LOOK_BACK_S, STEP_S = 3.0, 0.1
MIN_TIMES = 8                       # an edge has to be followed over this many frames
FIT = 0.06                          # how far y may be off its line, relative
SAME_HEIGHT = 0.15                  # lines whose steepness differs by less belong to edges at one height
CLEARANCE_M = (4.5, 9.0)            # what a bridge over a road can have
DECK_M = 1.5                        # from the lowest edge up to the road on top
LOOK_M, LOOK_STEPS = 80.0, 24       # a bridge beside the road is watched over the last metres of the approach
SHARE = 0.95                        # places that explain nearly as much as the best one are as good
SAME_ANGLE_DEG = 25.0               # they have to agree on the angle this well
USUAL_CLEARANCE_M = 5.5             # of places that are as good, those with a usual height are taken
NOD = 9.0                           # px, in a picture 960 wide, by which the horizon moves while the car brakes
EXPLAINED = 0.12                    # share of the width of the picture that both edges have to be seen along, on average


def edges(video, t, w, h, vx, vy):
    """[(y above the horizon at column vx, slope, length)] of the long, rather flat edges near column vx above the horizon, in px."""
    import cv2
    import numpy as np
    from agents.stages.stage1_perception import video_events
    frames = video_events.grab_frames(video, [t], width=int(w))
    if not frames:
        return []
    g = cv2.imdecode(np.frombuffer(frames[0], np.uint8), cv2.IMREAD_GRAYSCALE)
    found = cv2.createLineSegmentDetector().detect(cv2.GaussianBlur(g, (3, 3), 0))[0]
    out = []
    for x0, y0, x1, y1 in (found[:, 0] if found is not None else []):
        if x1 < x0:
            x0, y0, x1, y1 = x1, y1, x0, y0
        n = math.hypot(x1 - x0, y1 - y0)
        if n < 0.06 * w or abs(y1 - y0) > 0.6 * (x1 - x0) or x0 > vx + 0.1 * w or x1 < vx - 0.1 * w:
            continue
        k = (y1 - y0) / (x1 - x0)
        y = vy - (y0 + k * (vx - x0))
        if y > 0.04 * h:
            out.append((float(y), float(k), float(n)))
    return out


def _follow(obs, passed):
    """Lines 1 / y = a (T - t) that an edge follows: [{"a", "T", "n", "pts"}], best first."""
    fits = []
    for i, (t1, y1, *_ ) in enumerate(obs):
        for t2, y2, *_ in obs[i + 1:]:
            if t2 - t1 < 0.6:
                continue
            a = (1.0 / y1 - 1.0 / y2) / (t2 - t1)
            if a <= 0.0:
                continue
            end = t1 + 1.0 / (a * y1)
            if not passed - 0.3 <= end <= passed + 3.0:
                continue
            pts = {}
            for o in obs:
                y = 1.0 / (a * (end - o[0])) if end - o[0] > 0.05 else None
                if y and abs(o[1] - y) < FIT * y and (o[0] not in pts or abs(o[1] - y) < abs(pts[o[0]][1] - y)):
                    pts[o[0]] = o
            if len(pts) >= MIN_TIMES:
                fits.append({"a": a, "T": end, "n": len(pts), "pts": sorted(pts.values())})
    fits.sort(key=lambda m: -m["n"])
    out = []
    for m in fits:                                              # the same edge, found from other pairs of frames
        if all(abs(m["T"] - q["T"]) > 0.12 or abs(m["a"] / q["a"] - 1.0) > 0.15 for q in out):
            out.append(_refine(m))
    return out[:8]


def _refine(m):
    import numpy as np
    t = np.array([p[0] for p in m["pts"]])
    y = np.array([p[1] for p in m["pts"]])
    k, c = np.polyfit(t, 1.0 / y, 1, w=y)                       # an error of one pixel counts the same everywhere
    if k < 0.0 and abs(-c / k - m["T"]) < 0.5:
        m = {**m, "a": float(-k), "T": float(-c / k)}
    return m


def interpret(obs, passed, f, speed=None, cam_h=1.3):
    """What the edges [(t, y, slope, length)] say about the bridge whose edge left the picture at the time `passed`, or None.
    {"t_under", "angle_deg", "height_m"}; the last two are None when they cannot be told. speed: m/s, only when it was measured."""
    import numpy as np
    fits = _follow(obs, passed)
    if not fits:
        return None
    best = max(m["n"] for m in fits)
    fits = [m for m in fits if m["n"] >= max(MIN_TIMES, 0.7 * best)]
    lowest = max(m["a"] for m in fits)
    low = [m for m in fits if m["a"] > lowest * (1.0 - SAME_HEIGHT)]
    out = {"t_under": round(float(np.median([m["T"] for m in low])), 2), "angle_deg": None, "height_m": None}
    m = max(low, key=lambda m: m["n"])
    y, k = np.array([p[1] for p in m["pts"]]), np.array([p[2] for p in m["pts"]])
    if y.max() > 1.8 * y.min():
        grow = float(np.polyfit(y, k, 1)[0]) * f                # tangent of the angle off the square
        out["angle_deg"] = round(90.0 + math.degrees(math.atan(grow)), 0)
    if speed:
        clear = cam_h + speed / (f * m["a"])
        if CLEARANCE_M[0] <= clear <= CLEARANCE_M[1]:
            out["height_m"] = round(clear + DECK_M, 1)
    return out


def measure(video, passed, camera, speed=None):
    """interpret() for the frames before the time `passed`. None when no edge could be followed."""
    obs = []
    t = max(passed - LOOK_BACK_S, 0.05)
    while t <= passed + 0.3:
        obs += [(round(t, 2), *e) for e in edges(video, round(t, 2), camera["w"], camera["h"], camera["vx"], camera["vy"])]
        t += STEP_S
    out = interpret(obs, passed, camera["f"], speed, camera["H"])
    log("bridge at %.1f s: %s" % (passed, out or "no edge could be followed"))
    return out


def _pieces(video, times, w, h, vy):
    """[(index of the time, x0, y0, x1, y1, length)] of all long, rather flat edges above the horizon, in px."""
    import cv2
    import numpy as np
    from agents.stages.stage1_perception import video_events
    out = []
    for i, t in enumerate(times):
        frames = video_events.grab_frames(video, [t], width=int(w))
        if not frames:
            continue
        g = cv2.imdecode(np.frombuffer(frames[0], np.uint8), cv2.IMREAD_GRAYSCALE)
        found = cv2.createLineSegmentDetector().detect(cv2.GaussianBlur(g, (3, 3), 0))[0]
        for x0, y0, x1, y1 in (found[:, 0] if found is not None else []):
            if x1 < x0:
                x0, y0, x1, y1 = x1, y1, x0, y0
            n = math.hypot(x1 - x0, y1 - y0)
            if n >= 0.036 * w and abs(y1 - y0) <= 0.35 * (x1 - x0) and max(y0, y1) <= vy + 0.01 * h:
                out.append((i, float(x0), float(y0), float(x1), float(y1), n))
    return out


def beside(pieces, cams, camera, where):
    """{"at_m", "angle_deg", "height_m", "reach_m"} of the bridge that explains the edges [(index, x0, y0, x1, y1, length)], or None when they leave it
    open. cams: [(x, y, heading in rad)] of the camera per index; where["at"](s) -> (x, y, heading in deg) of the road s metres from its
    start, for the range where["from"] .. where["to"]; where["side"]: "left" or "right", the side on which the bridge goes on.
    reach_m: how far from the road the bridge ends there, None when that is not in view."""
    import numpy as np
    if len(pieces) < 2 * MIN_TIMES:
        return None
    seg, cams = np.asarray(pieces, float), np.asarray(cams, float)
    idx, n_t = seg[:, 0].astype(int), len(cams)
    cam, f, w = cams[idx], camera["f"], camera["w"]
    scale = w / 960.0
    pitch = np.arange(-NOD, NOD + 0.1, 3.0) * scale
    look = [np.arctan((seg[:, k] - camera["vx"]) / f) for k in (1, 3)]
    rays = [(np.cos(cam[:, 2] - a), np.sin(cam[:, 2] - a), np.cos(a)) for a in look]

    def explained(e0, e1):
        out = np.zeros((n_t, len(pitch)))
        for q, d in enumerate(pitch):
            ok = (np.abs(e0 - d) < 2.0 * scale) & (np.abs(e1 - d) < 2.0 * scale)
            out[:, q] = np.minimum(np.bincount(idx[ok], seg[ok, 5], n_t), 0.35 * w)
        return out

    found = []
    for s in np.arange(where["from"], where["to"], 5.0):
        px, py, head = where["at"](float(s))
        for angle in np.arange(30.0, 151.0, 5.0):
            a = math.radians(head + angle)
            nx, ny = -math.sin(a), math.cos(a)
            dist = (px - cam[:, 0]) * nx + (py - cam[:, 1]) * ny
            per_m = []                                          # px above the horizon for every metre above the camera
            for dx, dy, co in rays:
                across = dx * nx + dy * ny
                r = np.where(np.abs(across) > 1e-6, dist / np.where(np.abs(across) > 1e-6, across, 1.0), -1.0)
                per_m.append(np.where((r > 3.0) & (r < 600.0), f / np.maximum(r * co, 1.0), np.nan))
            for clear in np.arange(CLEARANCE_M[0], CLEARANCE_M[1] - 0.9, 0.5):
                rows = []
                for edge in (clear, clear + 1.5, clear + 2.0, clear + 2.5, clear + 3.0):
                    up = edge - camera["H"]
                    rows.append(explained(seg[:, 2] - (camera["vy"] - up * per_m[0]), seg[:, 4] - (camera["vy"] - up * per_m[1])))
                for top in rows[1:]:
                    both = np.minimum(rows[0], top)
                    score = 2.0 * both + 0.3 * np.abs(rows[0] - top) - np.abs(pitch) / scale
                    k = score.argmax(1)
                    found.append((float(score.max(1).sum()), float(s), float(angle), float(both[np.arange(n_t), k].mean()), float(clear) + DECK_M))
    if not found:
        return None
    found.sort(reverse=True)
    good = [q for q in found if q[0] >= SHARE * found[0][0]]
    angles = [q[2] for q in good]
    low, high = np.percentile(angles, [10, 90])
    if found[0][3] < EXPLAINED * w or high - low > SAME_ANGLE_DEG:
        return None
    nearest = min(abs(q[4] - DECK_M - USUAL_CLEARANCE_M) for q in good)
    good = [q for q in good if abs(q[4] - DECK_M - USUAL_CLEARANCE_M) <= nearest + 0.5]
    out = {k: round(float(np.median([q[i] for q in good])), n) for k, i, n in (("at_m", 1, 1), ("angle_deg", 2, 0), ("height_m", 4, 1))}

    # where its edges end
    px, py, head = where["at"](out["at_m"])
    a = math.radians(head + out["angle_deg"])
    ux, uy = math.cos(a), math.sin(a)
    sign = -1.0 if where.get("side") == "right" else 1.0
    ahead, along = [], []
    for dx, dy, co in rays:
        across = dy * ux - dx * uy
        r = ((py - cam[:, 1]) * ux - (px - cam[:, 0]) * uy) / np.where(np.abs(across) > 1e-6, across, 1e-6)
        ahead.append(r * co)
        along.append(sign * ((cam[:, 0] + r * dx - px) * ux + (cam[:, 1] + r * dy - py) * uy))
    ends = []
    low = out["height_m"] - DECK_M - camera["H"]
    for i in range(n_t):
        best = None
        for d in pitch:
            ok = np.zeros(len(seg), bool)
            for up in (low, low + 1.5, low + 2.0, low + 2.5, low + 3.0):
                on = [np.abs(seg[:, c] - camera["vy"] + up * f / np.maximum(z, 1.0) - d) < 2.0 * scale for c, z in zip((2, 4), ahead)]
                ok |= on[0] & on[1]
            ok &= (idx == i) & (ahead[0] > 3.0) & (ahead[1] > 3.0)
            if ok.any() and (best is None or seg[ok, 5].sum() > best[0]):
                best = (seg[ok, 5].sum(), ok)
        if best and (seg[best[1], 1].min() > 0.03 * w if sign > 0.0 else seg[best[1], 3].max() < 0.97 * w):
            ends.append(float(max(along[0][best[1]].max(), along[1][best[1]].max())))
    out["reach_m"] = round(float(np.median(ends)), 0) if len(ends) >= MIN_TIMES and np.median(ends) > 10.0 else None
    return out


def measure_beside(video, t0, t1, camera, s_at, centerline, level_to=None, side="left"):
    """beside() for a bridge that was in view from t0 to t1. s_at(t): how far the ego car has come; centerline: its road, from s = 0 on;
    level_to: where the ramp begins on which it climbs, or None; side: of the road which the bridge crosses."""
    import numpy as np
    from agents.stages.stage1_perception.road_frame import RoadFrame
    times = np.arange(t0, t1, 0.05)
    way = np.array([s_at(t) for t in times])
    if level_to is not None:
        times, way = times[way <= level_to], way[way <= level_to]
    if not len(times) or way[-1] - max(way[0], 0.0) < 0.5 * LOOK_M:
        return None                                             # from one place its distance cannot be told
    # as many looks on every metre: a car that stands sees the same again and again
    marks = np.linspace(max(way[0], way[-1] - LOOK_M, 0.0), way[-1], LOOK_STEPS)
    times = sorted({round(float(times[min(int(np.searchsorted(way, m)), len(times) - 1)]), 2) for m in marks})
    frame = RoadFrame([tuple(p[:2]) for p in centerline]) if centerline else RoadFrame([(0.0, 0.0), (1000.0, 0.0)])
    at = lambda s: (*frame.to_xy(s), frame.heading(s))
    cams = [(*at(s_at(t))[:2], math.radians(at(s_at(t))[2])) for t in times]
    out = beside(_pieces(video, times, camera["w"], camera["h"], camera["vy"]), cams, camera,
                 {"at": at, "from": float(way[-1]) + 10.0, "to": min(float(way[-1]) + 250.0, frame.length - 1.0), "side": side})
    log("bridge beside the road, seen until %.1f s: %s" % (t1, out or "its place cannot be told"))
    return out
