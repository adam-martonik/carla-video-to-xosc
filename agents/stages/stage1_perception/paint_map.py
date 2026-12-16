"""
Painted lines along the way of the ego car: where it changes lanes, and where the road splits.

Every frame is laid onto the ground with the position AND the heading of the car at that moment, and only its near, sharp part is used.
The result is straightened along the ego path: rows are metres driven (s), columns metres to the left (d). In that map
  - a line that slides across d = 0 is a lane change of the ego car,
  - one line that becomes two, which drift apart by more than a lane, is the nose of a split.
No model is asked. A camera that does not look along the road, or a car that stands still, gives no map (None).
"""
import copy
import math

import numpy as np

DS, DD = 0.5, 0.1
HALF_M = 14.0
Z_NEAR, Z_FAR = 3.5, 20.0
FRAME_EVERY_M = 0.8
MIN_PAINT = 0.14             # share of looks at a cell that saw paint
MIN_LINE_M = 25.0
MAX_GAP_M = 16.0             # dashes, and cars that hide a line
CHANGE = 0.7                  # share of a lane that a line has to move sideways under the car
NOSE_M = 1.2                 # two lines this close are one line that splits
SOLID = 0.85                 # a line with fewer holes than this is no dashed one
CROSSED_M = 30.0             # the surface is still one road this far behind the place where the ego car drove across the nose
FORK_LANES = 1.2             # lines that drift further apart than this are no added lane


def build(path, cam, speeds, t0, t1, t_start, y_bottom, vo, vx_at=None, vy_at=None):
    """(share of paint per cell [s, d], first s) or None. s counts from t_start, as everywhere in the scene measurement."""
    import cv2
    from agents.stages.stage1_perception import bev_lanes, camera_geom, lane_lines
    if not vo or len(vo.get("t") or []) < 10 or (vo.get("confidence") or 0.0) < 0.5 or (vo.get("moving_frac") or 0.0) < 0.5:
        return None
    if abs(cam.vx - 0.5 * cam.w) > 0.2 * cam.w:
        return None
    T = np.asarray(vo["t"], float)
    keep = (T >= t0) & (T <= t1)
    T, rate = T[keep], np.asarray(vo["yaw_rate"], float)[keep]
    if len(T) < 10:
        return None
    s_of = camera_geom.travel(speeds, t_start)
    s = np.array([s_of(t) for t in T])
    if s[-1] - s[0] < 2.0 * MIN_LINE_M:
        return None
    yaw = np.r_[0.0, np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(T))]
    step = np.diff(s)
    x = np.r_[0.0, np.cumsum(step * np.cos(0.5 * (yaw[1:] + yaw[:-1])))]
    y = np.r_[0.0, np.cumsum(step * np.sin(0.5 * (yaw[1:] + yaw[:-1])))]
    e = np.arange(1.0, Z_FAR + 2.0)                           # the path goes straight on where it ends
    sx, px = np.r_[s, s[-1] + e], np.r_[x, x[-1] + e * math.cos(yaw[-1])]
    py, ph = np.r_[y, y[-1] + e * math.sin(yaw[-1])], np.r_[yaw, np.full(len(e), yaw[-1])]
    s_first = s[0]
    ns, nd = int((s[-1] - s_first + Z_FAR) / DS) + 2, int(round(2 * HALF_M / DD)) + 1
    hits, looks = np.zeros((ns, nd)), np.zeros((ns, nd))
    xr, zr, res = (-HALF_M - 4.0, HALF_M + 4.0), (Z_NEAR, Z_FAR), 0.1
    size = camera_geom.bev_homography(cam, xr, zr, res)[1]
    ii, jj = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
    X, Z = xr[0] + ii * res, zr[1] - jj * res
    zz = Z[:, 0]
    crop = lane_lines._video_crop(path)
    cap = cv2.VideoCapture(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        last = -1e9
        for k in range(len(T)):
            if s[k] - last < FRAME_EVERY_M:
                continue
            last = s[k]
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(T[k] * fps))
            ok, f = cap.read()
            if not ok:
                break
            if crop is not None:
                f = f[crop[0]:crop[1], crop[2]:crop[3]]
            f = cv2.resize(f, (cam.w, int(round(f.shape[0] * cam.w / f.shape[1]))))
            c = copy.copy(cam)
            if vy_at is not None:
                c.vy = vy_at(T[k])
            H = camera_geom.bev_homography(c, xr, zr, res)[0]
            valid = np.zeros(f.shape[:2], np.uint8)
            valid[int(c.vy + 3):int(y_bottom)] = 1
            warp = lambda a: cv2.warpPerspective(a, H, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            paint, valid = warp(bev_lanes._paint_mask(f)) > 127, warp(valid) > 0
            ahead = lambda a: np.interp(s[k] + zz, sx, a)
            rx, ry = ahead(px) - x[k], ahead(py) - y[k]
            side = -rx * math.sin(yaw[k]) + ry * math.cos(yaw[k])
            d = (-X - side[:, None]) * np.cos(ahead(ph) - yaw[k])[:, None]
            a = np.round((s[k] - s_first + Z) / DS).astype(int)
            b = np.round((d + HALF_M) / DD).astype(int)
            u = valid & (a >= 0) & (a < ns) & (b >= 0) & (b < nd)
            w = 1.0 / Z[u]
            np.add.at(looks, (a[u], b[u]), w)
            np.add.at(hits, (a[u], b[u]), w * paint[u])
    finally:
        cap.release()
    return np.where(looks > 0, hits / np.maximum(looks, 1e-9), 0.0), float(s_first)


def _peaks(row):
    """Positions (index) of narrow ridges in one row."""
    out = []
    for j in range(3, len(row) - 3):
        if row[j] >= MIN_PAINT and row[j] >= row[j - 1] and row[j] > row[j + 1]:
            lo, hi = j, j
            while lo > 0 and row[lo - 1] > 0.5 * row[j]:
                lo -= 1
            while hi < len(row) - 1 and row[hi + 1] > 0.5 * row[j]:
                hi += 1
            if (hi - lo) * DD <= 0.9 and not (out and j - out[-1] < 4):
                out.append(0.5 * (lo + hi))
    return out


def trace(paint, s_first):
    """Lines in the map: [{"s": [...], "d": [...]}], each at least MIN_LINE_M long, smooth, and seen over a good part of its length."""
    import cv2
    q = cv2.GaussianBlur(paint.astype(np.float32), (0, 0), sigmaX=1.2, sigmaY=1.5)
    live, done = [], []
    for i in range(q.shape[0]):
        s = s_first + i * DS
        found = [p * DD - HALF_M for p in _peaks(q[i])]
        pairs = []
        for t in live:
            gap = s - t["s"][-1]
            guess = t["d"][-1] + t["slope"] * gap
            pairs += [(abs(d - guess), id(t), k) for k, d in enumerate(found) if abs(d - guess) <= 0.25 + 0.03 * gap]
        by_id, used_t, used_d = {id(t): t for t in live}, set(), set()
        for _, t, k in sorted(pairs):
            if t in used_t or k in used_d:
                continue
            used_t.add(t)
            used_d.add(k)
            t = by_id[t]
            t["s"].append(s)
            t["d"].append(found[k])
            n = next((q_ for q_ in range(len(t["s"])) if t["s"][q_] >= s - 12.0), 0)
            if t["s"][-1] - t["s"][n] >= 4.0:
                t["slope"] = float(np.clip(np.polyfit(t["s"][n:], t["d"][n:], 1)[0], -0.2, 0.2))
        live += [{"s": [s], "d": [d], "slope": 0.0} for k, d in enumerate(found) if k not in used_d]
        done += [t for t in live if s - t["s"][-1] > MAX_GAP_M]
        live = [t for t in live if s - t["s"][-1] <= MAX_GAP_M]
    out = []
    for t in done + live:
        length = t["s"][-1] - t["s"][0]
        if length < MIN_LINE_M or len(t["s"]) * DS < 0.3 * length:
            continue
        jump = np.abs(np.diff(t["d"]))
        if float(np.median(jump)) > 0.12:
            continue
        s, d = np.array(t["s"]), np.array(t["d"])
        i = np.round((s - s_first) / DS).astype(int)                            # dashes are only blurred in q, not in paint
        j = np.clip(np.round((d + HALF_M) / DD).astype(int), 2, paint.shape[1] - 3)
        seen = np.max([paint[i, j + k] for k in range(-2, 3)], axis=0) >= MIN_PAINT
        out.append({"s": s, "d": d, "fill": float(np.sum(seen)) * DS / (length + DS)})
    return out


def at(line, s):
    return float(np.interp(s, line["s"], line["d"])) if line["s"][0] - 1e-6 <= s <= line["s"][-1] + 1e-6 else None


def spacing(lines, default=3.5):
    """Lane width: the usual distance between neighbouring lines."""
    g = []
    for s in np.arange(min((x["s"][0] for x in lines), default=0.0), max((x["s"][-1] for x in lines), default=0.0), 5.0):
        d = sorted(v for v in (at(x, s) for x in lines) if v is not None and abs(v) < 9.0)
        g += [b - a for a, b in zip(d, d[1:]) if 2.7 <= b - a <= 4.3]
    return float(np.median(g)) if len(g) >= 5 else default


def find_split(lines, w):
    """The nose of a split: {"s" (where the lines part), "ego_side", "left", "right" (the two lines)} or None."""
    best = None
    for a in lines:
        for b in lines:
            if a is b:
                continue
            lo, hi = max(a["s"][0], b["s"][0]), min(a["s"][-1], b["s"][-1])
            if hi - lo < MIN_LINE_M:
                continue
            ss = np.arange(lo, hi, 1.0)
            gap = np.interp(ss, a["s"], a["d"]) - np.interp(ss, b["s"], b["d"])       # a is the left one
            near = np.where(np.abs(gap) < NOSE_M)[0]
            if not len(near) or gap[-1] < FORK_LANES * w or len(ss) - near[-1] < 10:
                continue
            after = gap[near[-1]:]
            if np.mean(np.diff(after) >= -0.02) < 0.85:                              # they part steadily
                continue
            size = float(gap[-1])
            if best is None or size > best[0]:
                best = (size, {"s": float(ss[near[-1]]), "s_apart": float(ss[-1]), "left": a, "right": b,
                               "ego_side": "left" if at(a, ss[-1]) + at(b, ss[-1]) < 0 else "right"})
    if best is None:
        return None
    sp = best[1]
    if sp["ego_side"] == "left" and at(sp["left"], sp["s_apart"]) > 0.5 or sp["ego_side"] == "right" and at(sp["right"], sp["s_apart"]) < -0.5:
        return None                                              # still between the lines: it is not known which road it takes
    return sp


def lane_changes(lines, split=None, w=3.5):
    """[(s, +1 left | -1 right)]: lines that the ego car drives across. The two lines of a nose count as one. A line that only comes a little
    way over to the other side is a crack in the road or a car that does not keep to the middle of its lane."""
    out = []
    for ln in lines:
        s, d = ln["s"], ln["d"]
        before, after = d[s < s[0] + 8.0], d[s > s[-1] - 8.0]
        if min(abs(np.median(before)), abs(np.median(after))) < 0.5 or np.median(before) * np.median(after) > 0 or abs(np.median(after) - np.median(before)) < CHANGE * w:
            continue
        i = int(np.where(np.sign(d) != np.sign(np.median(after)))[0][-1])
        cross = 0.5 * (s[i] + s[min(i + 1, len(s) - 1)])             # between two dashes
        nose = split is not None and (ln is split["left"] or ln is split["right"])
        out.append((float(cross), -1 if np.median(after) > 0 else 1, nose))
    noses = [c for c in out if c[2]]
    out = [c[:2] for c in out if not c[2]] + ([(float(np.mean([c[0] for c in noses])), noses[0][1])] if noses else [])
    out.sort()
    merged = []
    for c in out:                                                # one line that was traced in two pieces
        if merged and c[1] == merged[-1][1] and c[0] - merged[-1][0] < 12.0:
            continue
        merged.append(c)
    return merged


def ego_offset(lines, changes, w, split=None, step=2.0):
    """(s, e): how far the ego car is to the left of the lane it started in, from the common drift of the lines. Ends at a whole number
    of lanes. ([], []) when it keeps its lane."""
    if not changes:
        return [], []
    lo, hi = min(x["s"][0] for x in lines), max(x["s"][-1] for x in lines)
    s = np.arange(lo, hi + step, step)
    rate = np.zeros(len(s))
    for i, v in enumerate(s):
        use = lines
        if split and v > split["s"]:
            use = [split[split["ego_side"]]] if split[split["ego_side"]]["s"][-1] >= v else []
        g = []
        for ln in use:
            a, b = at(ln, v - 4.0), at(ln, v + 4.0)
            if a is not None and b is not None and min(abs(a), abs(b)) < 8.0:
                g.append((b - a) / 8.0)
        rate[i] = -float(np.median(g)) if g else 0.0
    active = np.zeros(len(s))                                     # only while it changes lanes; the rest is the curve of the road
    for c, sign in changes:
        active = np.maximum(active, (np.abs(s - c) < 45.0) * (np.sign(rate) == sign))
    rate = rate * active
    total = float(np.sum(rate) * step)
    want = w * sum(c[1] for c in changes)
    if abs(total) < 0.3 * abs(want) or total * want <= 0:
        e = sum(w * sign * np.clip((s - c) / 50.0 + 0.5, 0.0, 1.0) for c, sign in changes)
    else:
        e = np.cumsum(rate) * step * want / total
    return [round(float(v), 1) for v in s], [round(float(v), 2) for v in e]


def lanes_beside(lines, s, d_from, sign, w):
    """Number of lanes between a line at d_from and the edge of the road (sign +1: to the left). The edge is the first solid line, or the
    outermost line that follows without a hole."""
    d = sorted(((at(x, s), x["fill"]) for x in lines if at(x, s) is not None and (at(x, s) - d_from) * sign > 0.6 * w), key=lambda v: abs(v[0] - d_from))
    n, cur = 0, d_from
    for v, fill in d:
        gap = abs(v - cur) / w
        if gap < 0.6:
            continue
        if gap > 2.4:
            break
        n += int(round(gap))
        cur = v
        if fill >= SOLID:
            break
    return n


def read(paint_and_start):
    """What the lines say: {"lane_w", "lane_changes", "offset", "split"}; None without a map."""
    if paint_and_start is None:
        return None
    lines = trace(*paint_and_start)
    if not lines:
        return None
    w = spacing(lines)
    split = find_split(lines, w)
    changes = lane_changes(lines, split, w)
    s, e = ego_offset(lines, changes, w, split)
    out = {"lane_w": round(w, 2), "lines": len(lines), "lane_changes": [{"s": round(a, 1), "lanes": b} for a, b in changes], "offset": {"s": s, "e": e}, "split": None}
    if split:
        counts = {}
        for side, sign, ln in (("left", 1.0, split["left"]), ("right", -1.0, split["right"])):
            c = [lanes_beside(lines, v, at(ln, v), sign, w) for v in np.arange(split["s"] - 40.0, split["s_apart"], 4.0) if at(ln, v) is not None]
            c = [v for v in c if v > 0]
            counts[side] = int(np.percentile(c, 75)) if c else None
        crossed = [c["s"] for c in out["lane_changes"] if c["s"] > split["s"] - 5.0]
        out["split"] = {"s": round(max([split["s"]] + [c + CROSSED_M for c in crossed]), 1), "ego_side": split["ego_side"], "lanes_left": counts["left"], "lanes_right": counts["right"]}
    return out
