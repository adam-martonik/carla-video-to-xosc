"""
A vehicle on its measured path.

While a vehicle was seen it drives where it was measured: across the lanes, on the grass beside the road, backwards. The road is only
asked for what was not seen: the way it came before its first detection and the way it goes on after the last one.
"""
import math

from shapely.geometry import LineString, Polygon
from shapely.ops import nearest_points

from agents.stages.stage4_imprint.constants import VEHICLE_HALF_WID
from agents.stages.stage4_imprint.lane_net import wrap
from agents.stages.stage4_imprint.road_frame import RoadFrame, lane_offset
from agents.stages.stage4_imprint.vehicle_types import VEHICLE_HALF_LEN

DT = 0.2
STILL_MS = 0.7              # slower than this is standing
ENDS_S = 1.0                # speed and direction at both ends of a path are taken over this long
EASE_S = 2.5                # time in which a vehicle comes from, or goes back to, the middle of its lane
ACC, DEC = 3.0, 3.0         # m/s^2, for what was not seen
MAX_ERROR_M = 2.5           # a path further than this from its detections shows no clear motion
MIN_SEEN_S = 0.8
BESIDE_M = 6.0              # a vehicle that never comes closer than this to a lane drives on a road nobody saw
LANE_ERROR_M = 0.9           # how far a vehicle may be measured over the edge of the road and still have been on it: its middle is
WALL_CLEAR_M = 0.2          # between a vehicle and a barrier beside the road
YAW_RATE = 70.0             # deg/s
# What a vehicle did while nobody saw it is open, so it did what does not end in a crash that was not seen either. In the order of trying:
# before it was seen (lanes it comes from: 0 its own, None beside its middle as it was seen, +-1 the next one; share of its speed)
BEFORE = ((0, 1.0), (None, 1.0), (0, 1.15), (0, 0.85), (None, 1.15), (None, 0.85), (1, 1.0), (-1, 1.0), (0, 1.3), (0, 0.7), (1, 0.85), (-1, 0.85),
          (1, 1.15), (-1, 1.15), (1, 1.3), (-1, 1.3), (1, 0.7), (-1, 0.7), (0, 1.6), (0, 0.5), (1, 1.6), (-1, 1.6), (1, 0.5), (-1, 0.5))
AFTER = (1.0, 1.15, 0.85, 1.3, 0.7, 1.6, 0.5, 0.3)        # ... and afterwards (share of its speed)


def usable(path, error=None, dist=0.0):
    """Whether a measured path shows a motion clearly enough to follow it. dist: how far away (m) it was seen; far ones are less exact.
    Without an error nothing says how good the path is, and the lanes decide."""
    return bool(path) and len(path) >= 3 and path[-1][0] - path[0][0] >= MIN_SEEN_S and (error is not None and error <= MAX_ERROR_M + 0.05 * max(dist - 10.0, 0.0))


def to_xy(road, lane_start, s_ego, path):
    """[(t, x, y)] of a measured path [[t, s, d]] (from the start of the ego car, d from the lane in which it starts)."""
    f, d0 = road.measured_frame(), lane_offset(road.L, lane_start, road.W)
    return [(float(t),) + tuple(f.to_xy(s_ego + float(s), d0 + float(d))) for t, s, d in path]


def lane_gap(road, x, y):
    """Distance (m) from the edge of the nearest lane; 0 on it."""
    return road.lane_gap(x, y)


def _on_the_lanes(road, txy, vtype, error):
    """The path without the stretches on which the vehicle sticks out over the edge of the road by no more than the measurement can be wrong.
    A stretch that leads clearly beside the road stays as it was measured, all of it: that vehicle was there. A path that is only usable
    because it was seen from far away (usable) does not show that."""
    e, half, at = min(0.5 + 1.5 * (error or 0.0), LANE_ERROR_M), VEHICLE_HALF_WID.get(vtype, 0.95), []
    for t, x, y in txy:
        s, d = road.frame.to_sd(x, y)
        over_r = road.right_edge_d(s) - (d - half)
        over_l = d + half + road.section(s)["m"] * road.W if road.one_way else 0.0      # with two directions there are lanes on the left
        over = max(over_r, over_l, 0.0)
        if over and lane_gap(road, x, y) >= over + 0.1:
            over = 0.0                                          # on a lane of another road
        at.append((s, d, over, 1.0 if over_r >= over_l else -1.0))
    out, i = [], 0
    while i < len(txy):
        j = i + 1
        while at[i][2] and j < len(txy) and at[j][2] and at[j][3] == at[i][3]:
            j += 1
        share = 1.0 if (error or 0.0) > MAX_ERROR_M else max(0.0, min(1.0, 2.0 - max(q[2] for q in at[i:j]) / e))
        for (t, x, y), (s, d, over, side) in zip(txy[i:j], at[i:j]):
            out.append((t,) + tuple(road.frame.to_xy(s, d + side * over * share)) if over * share else (t, x, y))
        i = j
    return out


def inside_walls(road, txy, vtype, error, clear=WALL_CLEAR_M):
    """The path on the road side of a barrier that was seen, as far as the error of the measurement allows. Whoever was clearly measured
    beyond it was there, and the path stays as it is."""
    txy = _on_the_lanes(road, txy, vtype, error)
    sides = {w for w in road.walls if w == "right" or road.one_way}      # with two directions the left edge is the middle of the road
    if not sides:
        return txy
    room = road.shoulder_m - VEHICLE_HALF_WID.get(vtype, 0.95) - clear
    out, worst = [], 0.0
    for t, x, y in txy:
        s, d = road.frame.to_sd(x, y)
        side = "right" if d < road.right_edge_d(s) else "left" if d > -road.section(s)["m"] * road.W else None
        over = lane_gap(road, x, y) - room if side in sides else 0.0
        if over > 0.0:
            lane, s_l = road.net.nearest(x, y, None, 200.0)[:2]
            px, py = road.net.frames[lane].to_xy(s_l)
            far = math.hypot(px - x, py - y)
            x, y, worst = x + (px - x) * over / far, y + (py - y) * over / far, max(worst, over)
        out.append((t, x, y))
    return out if worst <= min(0.5 + 1.5 * (error or 0.0), MAX_ERROR_M) else txy


def _hermite(txy, t):
    """Position at t on a smooth curve through the measured points."""
    if t <= txy[0][0]:
        return txy[0][1:]
    if t >= txy[-1][0]:
        return txy[-1][1:]
    i = next(k for k in range(len(txy) - 1) if t <= txy[k + 1][0])
    a, b = txy[i], txy[i + 1]
    p, q = txy[i - 1] if i else a, txy[i + 2] if i + 2 < len(txy) else b
    h = b[0] - a[0]
    u = (t - a[0]) / h
    out = []
    for c in (1, 2):
        ma, mb = (b[c] - p[c]) / (b[0] - p[0]), (q[c] - a[c]) / (q[0] - a[0])
        out.append((2 * u ** 3 - 3 * u * u + 1) * a[c] + (u ** 3 - 2 * u * u + u) * h * ma + (3 * u * u - 2 * u ** 3) * b[c] + (u ** 3 - u * u) * h * mb)
    return tuple(out)


def _end_motion(txy, last):
    """(speed, direction in degrees) at the first or last measured point."""
    t_e = txy[-1][0] if last else txy[0][0]
    near = min(ENDS_S, txy[-1][0] - txy[0][0])
    a, b = (_hermite(txy, t_e - near), txy[-1][1:]) if last else (txy[0][1:], _hermite(txy, t_e + near))
    dx, dy = b[0] - a[0], b[1] - a[1]
    return math.hypot(dx, dy) / max(near, 1e-3), math.degrees(math.atan2(dy, dx))


def _lane_at(road, x, y, heading):
    """(lane, distance along it, offset to the left of it) of the lane a vehicle drives in, or None beside the road."""
    hit = road.net.nearest(x, y, heading, 0.5 * road.W + 1.2)
    if hit is None:
        return None
    lane, s, d = hit
    return None if abs(wrap(road.net.lane_heading_at(lane, s) - heading)) > 50.0 else (lane, s, d)


def _way_before(net, lane):
    """The lanes that lead to a lane, as straight as possible: (way, length of the part in front of the lane)."""
    ids = [lane]
    while True:
        h = net.lane_heading(ids[0])
        prev = [a for a in net.G.predecessors(ids[0]) if a not in ids]
        if not prev or net.way_through(ids).length > 600.0:
            break
        ids.insert(0, min(prev, key=lambda a: abs(wrap(net.lane_heading(a, end=True) - h))))
    way = net.way_through(ids)
    return way, way.along(*net.frames[lane].to_xy(0.0))


def _approach(dist, t_end, v):
    """Distance still to go at time t of a vehicle that has to cover `dist` and passes the end at t_end with speed v: function of t.
    None when there is more time than road and it would have to start too hard."""
    if dist >= v * t_end:
        return lambda t: v * (t_end - t)
    u = 2.0 * dist / t_end - v
    if u >= 0.0:
        return lambda t: 0.5 * (v + (u + (v - u) * t / t_end)) * (t_end - t)
    move = 2.0 * dist / v                                       # it stands first
    if move <= 0.0 or v / move > 1.5 * ACC:
        return None
    return lambda t: dist if t <= t_end - move else 0.5 * v / move * ((t - (t_end - move)) + move) * (t_end - t)


def _beside(way, s, d):
    x, y = way.xy(s)
    h = math.radians(way.heading(s))
    return x - d * math.sin(h), y + d * math.cos(h)


def _joined(way, s, d, x, y):
    """(distance along the way, offset, what is left (x, y)) of the place where a seen path and a way meet. s, d: as the lane has it, which is
    its first or last point for a vehicle between two lanes."""
    at = way.along(x, y)
    if abs(at - s) <= 12.0:                                     # else the way passes here twice
        s = at
        (u, w), h = way.xy(s), math.radians(way.heading(s))
        d = -(x - u) * math.sin(h) + (y - w) * math.cos(h)
    u, w = _beside(way, s, d)
    return s, d, (x - u, y - w)


def _smooth(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _eased(v, f, q):
    """Distance in q seconds of a vehicle that changes from speed v to f * v."""
    return v * (f * q + (1.0 - f) * (1.0 - math.exp(-q)))


def _before(road, txy, reverses, how=BEFORE[0]):
    """Function t -> (x, y) for the time before the first detection, or None when the vehicle can have no place at t = 0."""
    t0, x0, y0 = txy[0]
    v, h = _end_motion(txy, last=False)
    if v < STILL_MS or reverses:
        return lambda t: (x0, y0)
    hit = _lane_at(road, x0, y0, h)
    if hit is None:                                             # beside the road: straight on, and no longer than needed to get going
        go = _approach(min(v * v / (2.0 * ACC) + v * 1.0, v * t0), t0, v)
        c, s = math.cos(math.radians(h)), math.sin(math.radians(h))
        return lambda t: (x0 - go(t) * c, y0 - go(t) * s)
    way, ahead = _way_before(road.net, hit[0])
    s0, d0, rest = _joined(way, ahead + hit[1], hit[2], x0, y0)
    side, f = how
    if side is None:
        target = d0
    else:
        target = side * road.W
        if side and lane_gap(road, *_beside(way, s0, target)) > 0.3:
            return None
    want = _eased(v, f, t0)
    if want <= s0 - 3.0:
        go = lambda t: _eased(v, f, t0 - t)
    else:
        go = _approach(max(s0 - 3.0, 0.0), t0, v)
    if go is None:
        return None

    def at(t):
        near = _smooth(1.0 - (t0 - t) / EASE_S)
        x, y = _beside(way, s0 - go(t), target + (d0 - target) * near)
        return x + rest[0] * near, y + rest[1] * near
    return at


JOIN_M = (6.0, 35.0)         # a vehicle beside the lanes gets back on one this far ahead
MEETING_M = 15.0            # this close to where roads meet, the lanes of the map are only roughly where the real ones are


def _where_roads_meet(net, x, y):
    """Whether a roundabout or a turn of a junction is near. Elsewhere a vehicle beside the lanes has left the road."""
    for lane, f in net.frames.items():
        if net.lanes[lane].get("ring"):
            s, _ = f.to_sd(x, y)
            if math.dist(f.to_xy(s), (x, y)) <= MEETING_M:
                return True
    return any(abs(wrap(net.lane_heading(b) - net.lane_heading(a, end=True))) > 30.0 and
               min(math.dist(p[:2], (x, y)) for p in list(via) + [net.lanes[b]["line"][0]]) <= MEETING_M for a, b, via in net.G.edges(data="via"))


def _back_to_a_lane(road, x, y, h):
    """Points from (x, y), heading h, onto the lane ahead that leads the way a vehicle was going, and along it. None when none does."""
    best = None
    for lane, f in road.net.frames.items():
        for i in range(int(f.length / 2.0)):
            u, w = f.to_xy(2.0 * i)
            dist, turn = math.hypot(u - x, w - y), abs(wrap(f.heading(2.0 * i) - h))
            off = abs(wrap(math.degrees(math.atan2(w - y, u - x)) - h))
            if JOIN_M[0] <= dist <= JOIN_M[1] and turn <= 60.0 and off <= 45.0:
                cost = dist + 0.2 * (turn + off)
                if best is None or cost < best[0]:
                    best = cost, lane, 2.0 * i, (u, w), f.heading(2.0 * i), dist
    if best is None:
        return None
    _, lane, s, (u, w), h1, dist = best
    a, b, out = math.radians(h), math.radians(h1), []
    for i in range(20):
        q = i / 20.0
        k0, k1, k2, k3 = 2 * q ** 3 - 3 * q * q + 1, (q ** 3 - 2 * q * q + q) * dist, 3 * q * q - 2 * q ** 3, (q ** 3 - q * q) * dist
        out.append((k0 * x + k1 * math.cos(a) + k2 * u + k3 * math.cos(b), k0 * y + k1 * math.sin(a) + k2 * w + k3 * math.sin(b)))
    way = road.net.way(lane, "driving", s + 600.0)
    return out + [tuple(way.xy(q)) for q in (s + 2.0 * i for i in range(int((way.length - s) / 2.0) + 1))]


def _after(road, txy, reverses, drift_s, f=1.0, joins=False):
    """Function t -> (x, y) for the time after the last detection. For drift_s it goes on exactly as it was last seen."""
    t1, x1, y1 = txy[-1]
    v, h = _end_motion(txy, last=True)
    c, s = math.cos(math.radians(h)), math.sin(math.radians(h))
    if v < STILL_MS:
        return lambda t: (x1, y1)
    braking = lambda t, vb: vb * vb / (2.0 * DEC) if t > vb / DEC else vb * t - 0.5 * DEC * t * t

    def straight(t):
        q = min(t - t1, drift_s)
        rest = braking(t - t1 - q, v)
        return x1 + (v * q + rest) * c, y1 + (v * q + rest) * s
    if reverses:
        return straight
    xd, yd = x1 + v * drift_s * c, y1 + v * drift_s * s
    hit = _lane_at(road, xd, yd, h)
    back = _back_to_a_lane(road, xd, yd, h) if hit is None and joins and v >= 2.0 * STILL_MS and _where_roads_meet(road.net, xd, yd) else None
    if hit is None and back is None:
        return straight
    if back:
        way = RoadFrame(back)
        xy_at, s0, d0, rest, end = (lambda s, d: way.to_xy(s)), 0.0, 0.0, (0.0, 0.0), way.length - 4.0
    else:
        way = road.net.way(hit[0], "driving", hit[1] + 600.0)
        s0, d0, rest = _joined(way, hit[1], hit[2], xd, yd)
        xy_at, end = (lambda s, d: _beside(way, s, d)), way.length - 4.0
    slow = max(end - v * v / (2.0 * DEC), s0)

    def along(t):
        q = t - t1 - drift_s
        if q <= 0.0:
            return x1 + v * (t - t1) * c, y1 + v * (t - t1) * s
        p = s0 + _eased(v, f, q)
        if p > slow:                                            # the road ends
            p = slow + (end - slow) * (1.0 - math.exp(-(p - slow) / max(end - slow, 1.0))) if end > slow else slow
        near = _smooth(1.0 - q / EASE_S)
        x, y = xy_at(p, d0 * near)
        return x + rest[0] * near, y + rest[1] * near
    return along


BACK_M = 5.0                # a vehicle that creeps seems to go back by up to this much: how far away it is was not measured better


def without_backing(txy):
    """The points of a vehicle that was not seen to reverse. Where it seems to go back a little (its distance is uncertain while it creeps or
    stands), it stands in the middle of that instead: on its path it would turn round. A longer way back is a turn and stays."""
    pts, i = [tuple(p) for p in txy], 1
    while i < len(pts) - 1:
        a = next((p for p in reversed(pts[:i]) if math.dist(p[1:], pts[i][1:]) >= 2.0), None)
        if a is None:
            i += 1
            continue
        n = math.dist(a[1:], pts[i][1:])
        ux, uy = (pts[i][1] - a[1]) / n, (pts[i][2] - a[2]) / n
        along = [(p[1] - pts[i][1]) * ux + (p[2] - pts[i][2]) * uy for p in pts]
        end = next((k for k in range(i + 1, len(pts)) if along[k] >= 0.0), len(pts) - 1)
        low = min(along[i:end + 1])
        step = along[i + 1]
        if step >= -0.05 or not -BACK_M <= low or end == len(pts) - 1 and along[end] < 0.5 * low:
            i += 1
            continue
        level = sum(along[i:end]) / (end - i)
        first = i
        while first > 0 and along[first - 1] > level:
            first -= 1
        last = max(k for k in range(i, end + 1) if along[k] <= level)
        for k in range(first, last + 1):
            pts[k] = (pts[k][0], pts[k][1] + (level - along[k]) * ux, pts[k][2] + (level - along[k]) * uy)
        i = end
    return pts


TURN_M = 5.0                # no vehicle turns tighter than this (radius) ...
TURN_DEG = 40.0             # ... by more than the error of a direction


def without_false_start(txy):
    """The points without the first ones, when these need a turn that no vehicle can make. Far away a vehicle is only a few pixels, and how far
    it is jumps; a vehicle that comes closer then seems to go away first."""
    pts = [tuple(p) for p in txy]

    def impossible(p):
        steps, way = [], 0.0
        for a, b in zip(p, p[1:]):
            d = math.dist(a[1:], b[1:])
            if d >= 0.5:
                steps.append((way + 0.5 * d, math.degrees(math.atan2(b[2] - a[2], b[1] - a[1]))))
            way += d
        return bool(steps) and any(abs(wrap(h - steps[0][1])) > math.degrees((s - steps[0][0]) / TURN_M) + TURN_DEG for s, h in steps[1:])
    for k in range(len(pts) - 2):
        if pts[k][0] - pts[0][0] > 1.5 or pts[-1][0] - pts[k][0] < MIN_SEEN_S:
            break
        if not impossible(pts[k:]):
            return pts[k:]
    return pts


EDGE = 0.5                  # (metres to the side) / (metres ahead) from which on a vehicle is at the edge of the picture


def was_in_view(ego, rows, t_first):
    """Whether a vehicle that came into the picture from the side at t_first would have been in the middle of the picture before that, where
    nobody saw it. ego: pose of the ego car at a time. One that was first seen further inside was hidden or too far away before: False."""
    def seen_at(t):
        (x, y, h), (u, v, _) = ego(t)[:3], pose_at(rows, t)
        c, s = math.cos(math.radians(h)), math.sin(math.radians(h))
        return (u - x) * c + (v - y) * s, abs((v - y) * c - (u - x) * s)
    ahead, side = seen_at(t_first)
    if not 0.0 < ahead < 15.0 or side < EDGE * ahead:
        return False
    edge = 0.95 * min(side / ahead, 1.2)
    return any(f > 5.0 and f < 40.0 and d < edge * f for f, d in (seen_at(0.5 * i) for i in range(int(max(t_first - 0.5, 0.0) / 0.5) + 1)))


def follow(road, txy, t_end, reversing=(), shift=(0.0, 0.0), drift_s=0.0, stop_s=None, brakes=7.0, before=BEFORE[0], after=1.0,
           joins=False):
    """Kinematic track [[t, x, y, heading, speed]] of a vehicle from t = 0 to t_end: on its measured points [(t, x, y)] while it was seen,
    along the lanes before and after. The speed is negative where it reverses. shift (x, y) moves the whole path. stop_s: it brakes from
    then on, by `brakes` m/s^2. before, after: what it did unseen (BEFORE, AFTER). joins: last seen beside the lanes where roads meet, it drives on to the
    next one that leads its way instead of stopping there. None when it can have no place at t = 0."""
    txy = [p for p in txy if p[0] >= -0.5]
    if len(txy) < 2:
        return None
    spans = [(a, b) for a, b in reversing or ()]
    if not spans:
        txy = without_backing(without_false_start(txy))
    seen = lambda t: max(txy[0][0], min(t, txy[-1][0]))          # unseen it goes on in the same direction
    backwards = lambda t: any(a - 0.05 <= seen(t) <= b + 0.05 for a, b in spans)
    came = _before(road, txy, backwards(txy[0][0]), before) if txy[0][0] > 0.0 else None
    if txy[0][0] > 0.0 and came is None:
        return None
    goes = _after(road, txy, backwards(txy[-1][0]), drift_s, after, joins)

    def at(t):
        if t < txy[0][0]:
            return came(t)
        return _hermite(txy, t) if t <= txy[-1][0] else goes(t)

    n = int(round(t_end / DT)) + 1
    times = [round(DT * i, 2) for i in range(n)]
    pts = [at(t) for t in times]
    if stop_s is not None:                                      # brakes along the same path
        i0 = max(1, min(int(math.ceil(stop_s / DT)), n - 1))
        cum = [0.0]
        for p, q in zip(pts[i0:], pts[i0 + 1:]):
            cum.append(cum[-1] + math.hypot(q[0] - p[0], q[1] - p[1]))
        v = math.hypot(pts[i0][0] - pts[i0 - 1][0], pts[i0][1] - pts[i0 - 1][1]) / DT
        rest = pts[i0:]
        for i in range(i0, n):
            q = min(times[i] - times[i0], v / brakes)
            dist = min(v * q - 0.5 * brakes * q * q, cum[-1])
            k = next((j for j in range(len(cum) - 1) if dist <= cum[j + 1]), max(len(cum) - 2, 0))
            u = (dist - cum[k]) / max(cum[k + 1] - cum[k], 1e-6) if len(cum) > 1 else 0.0
            a, b = rest[k], rest[min(k + 1, len(rest) - 1)]
            pts[i] = (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)
    pts = [(x + shift[0], y + shift[1]) for x, y in pts]

    # where it faces: the way it moves, or the opposite while it reverses; a standing vehicle keeps facing as before
    face = []
    for i, t in enumerate(times):
        a, b = pts[max(i - 1, 0)], pts[min(i + 1, n - 1)]
        dt = (min(i + 1, n - 1) - max(i - 1, 0)) * DT
        dx, dy = b[0] - a[0], b[1] - a[1]
        moves = math.hypot(dx, dy) / max(dt, 1e-6) >= STILL_MS
        face.append(wrap(math.degrees(math.atan2(dy, dx)) + (180.0 if backwards(t) else 0.0)) if moves else None)
    first = next((h for h in face if h is not None), None)
    if first is None:                                           # it only stands: as the lane it is in
        hit = road.net.nearest(pts[0][0], pts[0][1], None, 12.0)
        first = road.net.lane_heading_at(hit[0], hit[1]) if hit else road.lane_heading(road.frame.to_sd(*pts[0])[0])
    rows, h = [], first
    for i, t in enumerate(times):
        if face[i] is not None:
            h = wrap(h + max(-YAW_RATE * DT, min(YAW_RATE * DT, wrap(face[i] - h))))
        j = min(i, n - 2)
        v = math.hypot(pts[j + 1][0] - pts[j][0], pts[j + 1][1] - pts[j][1]) / DT
        rows.append([t, round(pts[i][0], 2), round(pts[i][1], 2), round(h, 1), round(-v if backwards(t) else v, 2)])
    return rows


# ------------------------------------------------------------------------------------------------ two vehicles
def box(x, y, heading, vtype, grow=(0.0, 0.0)):
    hl, hw = VEHICLE_HALF_LEN.get(vtype, 2.4) + grow[0], VEHICLE_HALF_WID.get(vtype, 0.95) + grow[1]
    c, s = math.cos(math.radians(heading)), math.sin(math.radians(heading))
    return Polygon([(x + a * c - b * s, y + a * s + b * c) for a, b in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))])


def pose_at(rows, t):
    """(x, y, heading) on a kinematic track."""
    q = max(0.0, min(t / DT, len(rows) - 1.0))
    i = min(int(q), len(rows) - 2)
    a, b, u = rows[i], rows[i + 1], q - i
    return a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u, a[3] + wrap(b[3] - a[3]) * u


def approach_of(pose_a, type_a, pose_b, type_b, t0, t1):
    """How two vehicles come together between t0 and t1: (time of the first contact, 0, (0, 0)), or without one (time of the closest
    approach, gap between the bodies, vector (x, y) by which b would have to be moved to touch a)."""
    best = None
    for i in range(int(round((t1 - t0) / 0.1)) + 1):
        t = t0 + 0.1 * i
        a, b = box(*pose_a(t), type_a), box(*pose_b(t), type_b)
        gap = a.distance(b)
        if gap <= 0.0:
            while i and t > t0 + 0.1 * (i - 1) + 0.02 and box(*pose_a(t - 0.02), type_a).intersects(box(*pose_b(t - 0.02), type_b)):
                t -= 0.02
            return round(t, 2), 0.0, (0.0, 0.0)
        if best is None or gap < best[1] - 1e-6:
            p, q = nearest_points(a, b)
            best = (round(t, 2), gap, (p.x - q.x, p.y - q.y))
    return best


WALL_HALF_M = 0.3            # half the thickness of a barrier
EVENT_ERROR_S = 0.6          # how well the moment of the event is known
RANGE_ERROR = 0.05           # share of its distance by which a vehicle may be nearer or further than it looked


def walls_near(road, rows, t0, t1):
    """{"right" | "left" | "gore": outline} of the barriers beside a kinematic track between t0 and t1."""
    s = [road.frame.to_sd(q[1], q[2])[0] for q in rows if t0 <= q[0] <= t1]
    lines = {}
    v = min(s) - 15.0
    while s and v <= max(s) + 15.0:
        for side, d in road.barriers_at(v).items():
            lines.setdefault(side, []).append(road.frame.to_xy(v, d))
        v += 2.0
    return {side: LineString(p).buffer(WALL_HALF_M) for side, p in lines.items() if len(p) >= 2}


def reach_wall(walls, rows, vtype, t0, t1, t_event, error):
    """How a vehicle on a kinematic track comes to a barrier between t0 and t1: (side, time, gap, vector by which it would have to be moved)
    of the contact that fits what was measured best: the place to about `error` (m), the moment t_event to about EVENT_ERROR_S. Gap 0: it
    gets there by itself. None without any barrier."""
    best = None
    for side, wall in walls.items():
        before = None
        for i in range(int(round((t1 - t0) / 0.1)) + 1):
            t = t0 + 0.1 * i
            body = box(*pose_at(rows, t), vtype)
            gap = body.distance(wall)
            if gap > 0.0 or before != 0.0:                      # not while it slides along
                p, q = nearest_points(wall, body)
                key = (gap / error) ** 2 + ((t - t_event) / EVENT_ERROR_S) ** 2
                if best is None or key < best[0]:
                    best = key, (side, round(t, 2), gap, (p.x - q.x, p.y - q.y) if gap > 0.0 else (0.0, 0.0))
            before = gap
    return best and best[1]


ZONES_LIKE = {"front": ("front_left", "front_right"), "rear": ("rear_left", "rear_right"),
              "left_side": ("front_left", "rear_left"), "right_side": ("front_right", "rear_right"),
              "front_left": ("left_side", "front"), "front_right": ("right_side", "front"),
              "rear_left": ("left_side", "rear"), "rear_right": ("right_side", "rear"),
              "side": ("left_side", "right_side", "front_left", "front_right", "rear_left", "rear_right")}


def hit_zones(pose_a, type_a, pose_b, type_b):
    """(part of a, part of b) that touch when the two bodies begin to overlap, named like the contact parts of the event."""
    axes, half = [], []
    for (_, _, h), vt in ((pose_a, type_a), (pose_b, type_b)):
        c, s = math.cos(math.radians(h)), math.sin(math.radians(h))
        axes.append(((c, s), (-s, c)))
        half.append((VEHICLE_HALF_LEN.get(vt, 2.4), VEHICLE_HALF_WID.get(vt, 0.95)))
    dx, dy = pose_b[0] - pose_a[0], pose_b[1] - pose_a[1]
    dot = lambda p, q: p[0] * q[0] + p[1] * q[1]
    depth = lambda u: sum(half[i][j] * abs(dot(axes[i][j], u)) for i in (0, 1) for j in (0, 1)) - abs(dot((dx, dy), u))
    n = min((u for ax in axes for u in ax), key=depth)
    out = []
    for i, sign in ((0, 1.0), (1, -1.0)):
        lon, lat = abs(dot(n, axes[i][0])), abs(dot(n, axes[i][1]))
        ahead, left = sign * dot((dx, dy), axes[i][0]), sign * dot((dx, dy), axes[i][1])
        if lon >= 2.5 * lat:
            out.append("front" if ahead >= 0.0 else "rear")
            continue
        side, far = "left" if left > 0.0 else "right", 1.2 if lat >= 2.5 * lon else 0.8
        out.append("front_" + side if ahead >= far else "rear_" + side if ahead <= -far else side + "_side")
    return tuple(out)


def zones_fit(got, want):
    return all(not w or w == "any" or g == w or g in ZONES_LIKE.get(w, ()) for g, w in zip(got, want))
