"""
A bridge that the ego car drives under, measured from its edges in the picture.

An edge that crosses the road at height h (m above the camera) and is Z metres ahead appears y = f h / Z pixels above the horizon. While
the car drives on at an even speed v, 1 / y falls in a straight line and is zero when the car is below the edge. From several frames:

  where it is    the time when 1 / y is zero; it needs neither the speed nor the lens of the camera
  its angle      at right angles to the road the edge keeps its slope in the picture; at any other angle the slope grows with y
  its height     v / (f * slope of the line), only when the speed was measured

How wide it is cannot be told this way: a deck shows several edges one behind the other, and which is the front one is not certain.
"""
import math

from agents.stages.stage1_perception.common import log

LOOK_BACK_S, STEP_S = 3.0, 0.1
MIN_TIMES = 8                       # an edge has to be followed over this many frames
FIT = 0.06                          # how far y may be off its line, relative
SAME_HEIGHT = 0.15                  # lines whose steepness differs by less belong to edges at one height
CLEARANCE_M = (4.5, 9.0)            # what a bridge over a road can have
DECK_M = 1.5                        # from the lowest edge up to the road on top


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
