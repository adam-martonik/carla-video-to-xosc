"""
Deterministic scene builder: scene spec (agents/scene_spec.py) -> road network, object layout and motion plan
in the file formats the motion runner already uses. No LLM involved, so it cannot fail on a bad reply.

Timing is solved analytically: the actor that is part of the event is placed so that it reaches the conflict
point at the event time (collision: at the same time as the ego car, near miss: about one second later).

Frames: SUMO net frame (x east, y north). Headings: east 0, north 90, west 180, south -90.
CARLA frame = (x, -y), yaw = -heading.
"""
import json
import math
import os
import re
import subprocess

from agents.map_builder import find_netconvert
from agents.road_frame import RoadFrame, lane_offset
from agents.vehicle_types import VEHICLE_HALF_LEN, VEHICLE_TYPES

W = 3.5                 # lane width
S_START = 15.0          # distance along a straight road where the ego car starts
CAR_LEN = 4.8
HALF_J = None           # set per road
TRAFFIC_TYPES = ("car", "suv", "car", "car", "van")
TRAFFIC_LANES = ("ego_lane_ahead", "left_lane", "right_lane", "oncoming")
MAX_TRAFFIC = 12
SHOULDER_M = 3.0


def _write_text(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


# ----------------------------------------------------------------------------------------- road templates
def _extend_centerline(pts, min_length):
    """Extend a centerline along its final heading to at least `min_length` metres."""
    pts = [(float(p[0]), float(p[1])) for p in pts]
    if not min_length or len(pts) < 2:
        return pts
    total = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
    if total >= min_length - 1e-3:
        return pts
    k = len(pts) - 2
    while k > 0 and math.hypot(pts[-1][0] - pts[k][0], pts[-1][1] - pts[k][1]) < 1e-3:
        k -= 1
    dx, dy = pts[-1][0] - pts[k][0], pts[-1][1] - pts[k][1]
    norm = math.hypot(dx, dy) or 1.0
    ux, uy = dx / norm, dy / norm
    rem = float(min_length) - total
    if len(pts) == 2:
        pts.append((pts[-1][0] + rem * ux, pts[-1][1] + rem * uy))
        return pts
    x0, y0 = pts[-1]
    d = 2.0
    while d < rem - 1e-3:
        pts.append((x0 + d * ux, y0 + d * uy))
        d += 2.0
    pts.append((x0 + rem * ux, y0 + rem * uy))
    return pts


class Road:
    """Geometry of the generated road in the net frame."""

    def __init__(self, kind, lanes, centerline=None, one_way=False, sections=None, min_length=None, lane_width=W):
        """sections (straight roads only): [{"s0", "s1", "n", "m"}] along the road, see agents/lane_profile.py. Without them the
        road has `lanes` lanes everywhere. self.L is the widest extent (max m + n); lanes are numbered k = 0 (right-most of that
        extent) .. L - 1, so a lane keeps its index and lateral position in every section. self.Lw: lanes of the opposite direction."""
        self.kind, self.L, self.Lw = kind, lanes, lanes
        self.W = max(2.8, min(4.2, float(lane_width or W)))
        self.one_way = bool(one_way)
        self.sections = None
        if kind == "straight":
            pts = [(float(p[0]), float(p[1])) for p in centerline] if centerline else [(0.0, 0.0), (300.0, 0.0)]
            if min_length is not None:
                pts = _extend_centerline(pts, min_length)
            mx, my = min(p[0] for p in pts), min(p[1] for p in pts)
            # netconvert moves a net so that its centre line starts at x, y >= 0; start there so that no shift is left over
            self.frame = RoadFrame([(x - mx, y - my) for x, y in pts])
            self.length = self.frame.length
            self.end_s = self.length - 10.0
            self.C = None
            self.sections = [{"s0": 0.0, "s1": self.length, "n": lanes, "m": 0}]
            if sections and len(sections) > 1:
                secs = [dict(sc) for sc in sections if sc["s0"] < self.length - 1.0]
                secs[0]["s0"], secs[-1]["s1"] = 0.0, self.length
                if len(secs) > 1:
                    self.sections = secs
                    self.L = max(sc["m"] + sc["n"] for sc in secs)
        else:
            self.end_s = None
            self.frame = None
            self.arm = 100.0
            self.C = (100.0, 100.0)
            self.half_j = lanes * self.W + 4.0

    # lanes along a straight road ---------------------------------------------------------------------
    @property
    def varying(self):
        return bool(self.sections) and (len(self.sections) > 1 or self.sections[0]["m"] != 0)

    def section(self, s):
        for sc in self.sections:
            if s < sc["s1"]:
                return sc
        return self.sections[-1]

    def lanes_at(self, s):
        """Indices k of the lanes that exist at distance s (all of them on a crossroad)."""
        if not self.sections:
            return list(range(self.L))
        sc = self.section(s)
        return list(range(self.L - sc["m"] - sc["n"], self.L - sc["m"]))

    def has_lane(self, s, k):
        return k in self.lanes_at(s)

    def clamp_lane(self, s, k):
        """The existing lane at s nearest to lane k."""
        return min(self.lanes_at(s), key=lambda q: (abs(q - k), q))

    def right_edge_d(self, s):
        """Lateral offset of the right edge of the ego carriageway at s."""
        if not self.sections:
            return -self.L * self.W
        sc = self.section(s)
        return -(sc["m"] + sc["n"]) * self.W

    def end_point(self, k):
        """Route end for a vehicle in lane k: the same lane at the end of the road, or the nearest lane that is left there."""
        return list(self.lane_point(self.end_s, self.clamp_lane(self.end_s, k)))

    def off(self, k):
        """Offset of lane index k (0 = right-most lane of a direction) from the road centre line."""
        return (self.L - 0.5 - k) * self.W

    # lane centre lines: returns (fixed coordinate, direction) -----------------------------------------
    def eastbound_y(self, k):
        return (-self.off(k)) if self.kind == "straight" else self.C[1] - self.off(k)

    def westbound_y(self, k):
        return (self.off(k)) if self.kind == "straight" else self.C[1] + self.off(k)

    def lane_point(self, s, k):
        """Centre of lane k (0 = right-most) of the main carriageway, at distance s along the road (straight roads)."""
        return self.frame.to_xy(s, lane_offset(self.L, k, self.W))

    def lane_heading(self, s):
        return self.frame.heading(s)

    def set_offset(self, ox, oy):
        """Apply the shift netconvert reports (netOffset) to the road frame."""
        self.frame = RoadFrame([(x + ox, y + oy) for x, y in self.frame.pts])

    def opposite_lane_point(self, s, k):
        """Centre of lane k of the opposite carriageway at distance s along the road."""
        k = max(0, min(int(k), self.Lw - 1))
        return self.frame.to_xy(s, -lane_offset(self.Lw, k, self.W))

    def northbound_x(self, k):
        return self.C[0] + self.off(k)

    def southbound_x(self, k):
        return self.C[0] - self.off(k)


SPLIT_GAP_M = 4.0          # half length of the junction where a branch leaves
DIVERGE_LEN_M = 100.0      # a branch moves this far along the road while it pulls away sideways
DIVERGE_D_M = 10.0         # ... by this much (the strip between the ego road and the branch)
RISE_LEN_M = 100.0         # a branch reaches its full height this far after it starts to climb (6 m: ~6 % average)
RISE_START_M = 55.0        # ... which it does only once it has pulled away (about 5.7 m apart), so the
                           # two roads never meet at different heights


def _required_road_length(spec, s_ego0, v_e, T, plan_ego=None):
    """Minimum straight-road length (m) so a split/branch, replayed vehicles, or timing/road variants continue well past the
    simulation end, or None for plain specs without them (keeping legacy 300 m roads unchanged)."""
    road = spec.get("road") or {}
    if road.get("type") != "straight":
        return None
    prof = road.get("lane_profile") or []
    has_branch = any(isinstance(sc, dict) and sc.get("branch") for sc in prof)
    replay = spec.get("replay") or []
    ev = spec.get("event") or {}
    has_variant_ext = bool(
        spec.get("variant") or spec.get("ego_s_start") is not None
        or ev.get("aggressor_time_offset_s") is not None
        or ev.get("aggressor_long_offset_m") is not None
        or ev.get("time_shift_s") is not None
    )
    if not has_branch and not replay and not has_variant_ext:
        return None
    ego = spec.get("ego") or {}
    pe = plan_ego or {"mode": "static" if ego.get("behavior") == "stopped" else "drive",
                      "speed_profile": ego.get("speed_profile")}
    s_ego_t = _ego_travel(pe, v_e)
    t_extra = max(0.0, float(ev.get("aggressor_time_offset_s") or 0.0)) + max(0.0, float(ev.get("time_shift_s") or 0.0))
    s_sim_end = s_ego0 + s_ego_t(T + t_extra + 8.0)
    if not has_branch and not replay:
        need = max(300.0, s_sim_end + 120.0)
        return round(need, 1) if need > 300.5 else None
    need = max(500.0, s_sim_end + 250.0)
    for sc in prof:
        if isinstance(sc, dict) and sc.get("branch") and sc.get("d0") is not None:
            s_b = s_ego0 + float(sc["d0"])
            need = max(need, 550.0, s_b + max(DIVERGE_LEN_M, RISE_START_M + RISE_LEN_M) + 250.0)
    for r in replay:
        path_r = r.get("path") or []
        max_s = max((p[1] for p in path_r), default=0.0)
        if len(path_r) >= 2:
            dt_r = max(float(path_r[-1][0]) - float(path_r[-2][0]), 0.1)
            v_end_r = max(0.0, min(28.0, (float(path_r[-1][1]) - float(path_r[-2][1])) / dt_r))
            rem_t = max(0.0, (T + t_extra + 8.0) - float(path_r[-1][0]))
            max_s = max(max_s, float(path_r[-1][1]) + v_end_r * rem_t)
        if max_s > 0.0:
            need = max(need, min(s_ego0 + max_s + 60.0, 950.0))
    return round(need, 1)


def _smooth(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def split_index(road):
    """Index of the first section that carries a branch, or None."""
    for i, sc in enumerate(road.sections or []):
        if i > 0 and sc.get("branch") and SPLIT_GAP_M + 1.0 < sc["s0"] < road.length - 40.0:
            return i
    return None


def _pieces(road):
    """Road pieces of the ego direction: [(edge id, s0, s1, sections)], one piece without a split, before/after it with one.
    Each piece is one edge with the widest lanes of its sections; lane changes inside a piece go into the OpenDRIVE map."""
    b = split_index(road)
    if b is None:
        return [("eastbound", 0.0, road.length, road.sections)]
    s_b = road.sections[b]["s0"]
    return [("eastbound", 0.0, s_b - SPLIT_GAP_M, road.sections[:b]), ("eastbound_after", s_b + SPLIT_GAP_M, road.length, road.sections[b:])]


def _shape(frame, s0, s1, dfun, zfun=None, step=4.0):
    """'x,y[,z] ...' of the line at lateral offset dfun(s) (and height zfun(s)) from s0 to s1, keeping the frame's vertices."""
    ss = sorted(set([s0, s1] + [c for c in frame.cum if s0 < c < s1] + [s0 + step * i for i in range(1, int((s1 - s0) / step))]))
    pts = []
    for s in ss:
        x, y = frame.to_xy(s, dfun(s))
        pts.append("%.3f,%.3f,%.3f" % (x, y, zfun(s)) if zfun else "%.3f,%.3f" % (x, y))
    return " ".join(pts)


def _fmt_w(w):
    return "%.1f" % w if abs(w - round(w, 1)) < 1e-3 else "%.2f" % w


def _split_net(road):
    """Nodes, edges and connections of a straight road where some lanes leave as a branch of their own (a fork or a flyover).
    Before the split one edge holds every lane; after it the ego road goes on along the road frame and the branch pulls away
    to its side by DIVERGE_D_M and climbs to rise_m. Every lane connects to exactly one lane after the split (no merging),
    so the junction is clean. With a left branch on a two-way road the opposite carriageway follows the branch (the two are
    the main road), so the strip between them stays."""
    fr, secs = road.frame, road.sections
    lw = road.W
    w_str = _fmt_w(lw)
    b = split_index(road)
    a_sec, b_sec = secs[b - 1], secs[b]
    br = b_sec["branch"]
    s_b = b_sec["s0"]
    left = br["side"] == "left"
    leave = list(range(a_sec["m"], b_sec["m"])) if left else list(range(b_sec["m"] + b_sec["n"], a_sec["m"] + a_sec["n"]))
    rise = float(br.get("rise_m", 0.0))
    f = lambda s: DIVERGE_D_M * _smooth((s - s_b) / DIVERGE_LEN_M) * (1.0 if left else -1.0)
    z = lambda s: rise * _smooth((s - s_b - RISE_START_M) / RISE_LEN_M)
    nodes = ['<node id="west" x="%.3f" y="%.3f" type="priority"/>' % fr.pts[0]]
    x, y = fr.to_xy(s_b, -(a_sec["m"] + 0.5 * a_sec["n"]) * lw)
    nodes.append('<node id="split" x="%.3f" y="%.3f" type="priority"/>' % (x, y))
    edges, cons, ext = [], [], {}
    for eid, s0, s1, ps in _pieces(road):
        mP = min(sc["m"] for sc in ps)
        eP = max(sc["m"] + sc["n"] for sc in ps)
        ext[eid] = (mP, eP)
        frm, to = ("west", "split") if eid == "eastbound" else ("split", "east")
        edges.append('<edge id="%s" from="%s" to="%s" numLanes="%d" speed="30.0" width="%s" spreadType="right" shape="%s"/>'
                     % (eid, frm, to, eP - mP, w_str, _shape(fr, s0, s1, lambda s, mP=mP: -mP * lw)))
    x, y = fr.to_xy(fr.length, -(ext["eastbound_after"][0]) * lw)
    nodes.append('<node id="east" x="%.3f" y="%.3f" type="priority"/>' % (x, y))
    j0 = min(leave)
    bshape = _shape(fr, s_b + SPLIT_GAP_M, fr.length, lambda s: -j0 * lw + f(s), z)
    bx, by, bz = map(float, bshape.split()[-1].split(","))
    nodes.append('<node id="branch_end" x="%.3f" y="%.3f" z="%.3f" type="priority"/>' % (bx, by, bz))
    edges.append('<edge id="branch" from="split" to="branch_end" numLanes="%d" speed="30.0" width="%s" spreadType="right" shape="%s"/>'
                 % (len(leave), w_str, bshape))
    local = lambda eid, j: (ext[eid][1] - 1) - j                # SUMO lane 0 is the right-most lane of an edge
    mA, eA = ext["eastbound"]
    for j in range(mA, eA):
        if j in leave:
            cons.append('<connection from="eastbound" to="branch" fromLane="%d" toLane="%d"/>' % (local("eastbound", j), max(leave) - j))
        elif ext["eastbound_after"][0] <= j < ext["eastbound_after"][1]:
            cons.append('<connection from="eastbound" to="eastbound_after" fromLane="%d" toLane="%d"/>'
                        % (local("eastbound", j), local("eastbound_after", j)))
    if not road.one_way:
        if left:                                                # the opposite carriageway follows the branch
            g = lambda s: max(f(s), 0.0)
            hz = lambda s: z(s) if s > s_b else 0.0
            wshape = _shape(fr, 0.0, fr.length, g, hz).split()
            wshape = " ".join(reversed(wshape))
            (ex, ey, ez), (sx, sy, sz) = [tuple(map(float, p.split(","))) for p in (wshape.split()[0], wshape.split()[-1])]
            nodes.append('<node id="wb_from" x="%.3f" y="%.3f" z="%.3f" type="priority"/>' % (ex, ey, ez))
            nodes.append('<node id="wb_to" x="%.3f" y="%.3f" z="%.3f" type="priority"/>' % (sx, sy, sz))
            edges.append('<edge id="westbound" from="wb_from" to="wb_to" numLanes="%d" speed="30.0" width="%s" spreadType="right" shape="%s"/>'
                         % (road.Lw, w_str, wshape))
        else:
            rshape = " ".join("%.3f,%.3f" % p for p in reversed(fr.pts))
            nodes.append('<node id="wb_from" x="%.3f" y="%.3f" type="priority"/>' % fr.pts[-1])
            edges.append('<edge id="westbound" from="wb_from" to="west" numLanes="%d" speed="30.0" width="%s" spreadType="right" shape="%s"/>'
                         % (road.Lw, w_str, rshape))
    return nodes, edges, cons


def xodr_pieces(road):
    """The road pieces whose lanes the OpenDRIVE post-processing rewrites (map_builder.apply_lane_sections): the pieces whose
    lane count changes inside them, with the sections' m relative to the piece's own left-most lane."""
    out = []
    for eid, s0, s1, ps in _pieces(road):
        mP = min(sc["m"] for sc in ps)
        if len(ps) < 2 and ps[0]["m"] == mP:
            continue
        secs = []
        for sc in ps:
            secs.append({"s0": round(max(sc["s0"], s0), 2), "s1": round(min(sc["s1"], s1), 2), "n": sc["n"], "m": sc["m"] - mP})
        out.append({"road": eid, "s0": round(s0, 2), "s1": round(s1, 2), "sections": secs})
    return out


def write_net(road, out_dir, scene_id, signals):
    nod = os.path.join(out_dir, scene_id + ".nod.xml")
    edg = os.path.join(out_dir, scene_id + ".edg.xml")
    net = os.path.join(out_dir, scene_id + ".net.xml")
    L = road.L
    w_str = _fmt_w(road.W)
    cons = []
    if road.kind == "straight" and split_index(road) is not None:
        nodes, edges, cons = _split_net(road)
    elif road.kind == "straight":
        # a lane count that changes along the road goes into the OpenDRIVE map afterwards (map_builder.apply_lane_sections): the
        # net has the widest number of lanes, so netconvert needs no junction where a lane ends
        pts = road.frame.pts
        nodes = ['<node id="west" x="%.3f" y="%.3f" type="priority"/>' % pts[0], '<node id="east" x="%.3f" y="%.3f" type="priority"/>' % pts[-1]]
        shape = " ".join("%.3f,%.3f" % p for p in pts)
        rshape = " ".join("%.3f,%.3f" % p for p in reversed(pts))
        # spreadType right: the lanes lie to the right of the shape, so lane k is exactly at lane_offset(L, k) from the centre line
        edges = ['<edge id="eastbound" from="west" to="east" numLanes="%d" speed="30.0" width="%s" spreadType="right" shape="%s"/>' % (L, w_str, shape)]
        if not road.one_way:
            edges.append('<edge id="westbound" from="east" to="west" numLanes="%d" speed="30.0" width="%s" spreadType="right" shape="%s"/>' % (road.Lw, w_str, rshape))
    else:
        ctype = "traffic_light" if signals and L > 1 else "priority"
        nodes = ['<node id="center" x="0.0" y="0.0" type="%s"/>' % ctype]
        for nid, (x, y) in {"north": (0, 100), "south": (0, -100), "east": (100, 0), "west": (-100, 0)}.items():
            nodes.append('<node id="%s" x="%.1f" y="%.1f" type="priority"/>' % (nid, x, y))
        edges = []
        for nid in ("north", "south", "east", "west"):
            edges.append('<edge id="%s_in" from="%s" to="center" numLanes="%d" speed="15.0" width="%s"/>' % (nid, nid, L, w_str))
            edges.append('<edge id="%s_out" from="center" to="%s" numLanes="%d" speed="15.0" width="%s"/>' % (nid, nid, L, w_str))
    _write_text(nod, '<?xml version="1.0" encoding="UTF-8"?>\n<nodes>\n  ' + "\n  ".join(nodes) + "\n</nodes>\n")
    _write_text(edg, '<?xml version="1.0" encoding="UTF-8"?>\n<edges>\n  ' + "\n  ".join(edges) + "\n</edges>\n")
    cmd = [find_netconvert(), "--node-files=" + nod, "--edge-files=" + edg, "--default.spreadtype", "center",
           "--no-turnarounds", "--output-file=" + net]
    if cons:
        con = os.path.join(out_dir, scene_id + ".con.xml")
        _write_text(con, '<?xml version="1.0" encoding="UTF-8"?>\n<connections>\n  ' + "\n  ".join(cons) + "\n</connections>\n")
        cmd.append("--connection-files=" + con)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not os.path.exists(net):
        raise RuntimeError("netconvert failed: " + res.stderr[-300:])
    if road.kind == "straight":
        with open(net, encoding="utf-8") as f:
            m = re.search(r'netOffset="([-\d.]+),([-\d.]+)"', f.read())
        if m and (abs(float(m.group(1))) > 1e-6 or abs(float(m.group(2))) > 1e-6):
            road.set_offset(float(m.group(1)), float(m.group(2)))
    return net


# ----------------------------------------------------------------------------------------- measured traffic
def traffic_actors(traffic, ego_kmh, T, lane_idx, road, existing, s_ego0=S_START):
    """Extra, non-event vehicles from the per-lane counts measured in the video. Returns (actors, notes).
    Vehicles in front are placed far enough ahead that neither the ego car nor the cutting car reaches them before the event
    has finished (T + 3 s), even when they are slower than the ego car."""
    notes, out = [], []
    n = {k: int(max(0, traffic.get(k, 0))) for k in TRAFFIC_LANES}
    has_cross = any(a["relation"] in ("cross_left", "cross_right") for a in existing)
    if has_cross:
        n["oncoming"] = 0
    while sum(n.values()) > MAX_TRAFFIC:
        n[max(TRAFFIC_LANES, key=lambda k: n[k])] -= 1
    v_e = ego_kmh / 3.6
    v_t_kmh = max(ego_kmh + float(traffic.get("rel_speed_kmh", 0.0)), 0.0)
    base = max(v_e - v_t_kmh / 3.6, 0.0) * (T + 3.0) + 25.0
    if has_cross:
        base = max(base, v_e * T + 35.0)
    room = road.end_s - s_ego0
    taken = {}
    for a in existing:
        taken.setdefault((a["relation"], a["lane"]), []).append(a["distance_m"])
        if a["relation"] == "beside" or a["behavior"] == "cutting_in":
            taken.setdefault(("ahead", "right" if a["lane"] == "right" else "left"), []).append(1.0)

    def add(relation, lane, d0, speed_kmh):
        d = d0
        while any(abs(d - x) < 9.0 for x in taken.get((relation, lane), [])):
            d += 9.0
        if relation == "ahead" and d > room:
            notes.append("traffic: a vehicle in the %s lane would stand beyond the end of the road, dropped" % lane)
            return
        taken.setdefault((relation, lane), []).append(d)
        out.append({"id": "t%d" % (len(out) + 1), "type": TRAFFIC_TYPES[len(out) % len(TRAFFIC_TYPES)], "relation": relation, "lane": lane,
                    "distance_m": d, "speed_kmh": speed_kmh, "behavior": "driving", "color": None})

    for i in range(n["ego_lane_ahead"]):
        add("ahead", "same", base + 12.0 * i, v_t_kmh)
    if n["left_lane"]:
        if not road.has_lane(s_ego0, lane_idx + 1):
            notes.append("traffic: the ego car is in the left-most lane, no left lane for %d vehicle(s)" % n["left_lane"])
        else:
            for i in range(n["left_lane"]):
                add("ahead", "left", base + 12.0 * i, v_t_kmh)
    if n["right_lane"]:
        if not road.has_lane(s_ego0, lane_idx - 1):
            notes.append("traffic: the ego car is in the right-most lane, no right lane for %d vehicle(s)" % n["right_lane"])
        else:
            for i in range(n["right_lane"]):
                add("ahead", "right", base + 12.0 * i, v_t_kmh)
    for i in range(n["oncoming"]):
        add("oncoming", "left" if (road.Lw > 1 and i % 2) else "same", 20.0 + 15.0 * i, 40.0)
    return out, notes


def crossroad_traffic_actors(traffic, ego_kmh, lane_idx, road, existing, ego_y0):
    """Extra non-event vehicles on a crossroad: adjacent lanes queue at the stop line; ego-lane traffic drives beyond the junction."""
    notes, out = [], []
    n = {k: int(max(0, traffic.get(k, 0))) for k in TRAFFIC_LANES}
    while sum(n.values()) > MAX_TRAFFIC:
        n[max(TRAFFIC_LANES, key=lambda k: n[k])] -= 1
    taken = {}
    for a in existing:
        if a["relation"] in ("ahead", "oncoming"):
            taken.setdefault((a["relation"], a["lane"]), []).append(ego_y0 + a["distance_m"])

    def add_y(relation, lane, y0, speed_kmh, behavior, max_y):
        y = y0
        while any(abs(y - x) < 8.5 for x in taken.get((relation, lane), [])):
            y += 9.0
        if y > max_y:
            return
        taken.setdefault((relation, lane), []).append(y)
        out.append({"id": "t%d" % (len(out) + 1), "type": TRAFFIC_TYPES[len(out) % len(TRAFFIC_TYPES)],
                    "relation": relation, "lane": lane, "distance_m": round(y - ego_y0, 2),
                    "speed_kmh": speed_kmh, "behavior": behavior, "color": None})

    y_stop = road.C[1] - road.half_j - 3.0
    y_far_base = road.C[1] + road.half_j + 20.0
    queue_types = ("suv", "car", "van", "car", "suv", "car")
    for i in range(n["ego_lane_ahead"]):
        add_y("ahead", "same", y_far_base + 12.0 * i, max(ego_kmh, 40.0), "driving", road.C[1] + 90.0)
    for key, adj_lane, ok, edge_name in (
        ("left_lane", "left", lane_idx + 1 <= road.L - 1, "left-most"),
        ("right_lane", "right", lane_idx - 1 >= 0, "right-most"),
    ):
        if not n[key]:
            continue
        if not ok:
            notes.append("traffic: the ego car is in the %s lane, no %s lane for %d vehicle(s)" % (edge_name, adj_lane, n[key]))
            continue
        for i in range(n[key]):
            y_slot = y_stop - 7.5 * i
            if y_slot >= ego_y0 + 3.0 and not any(abs(y_slot - x) < 7.0 for x in taken.get(("ahead", adj_lane), [])):
                taken.setdefault(("ahead", adj_lane), []).append(y_slot)
                out.append({"id": "t%d" % (len(out) + 1), "type": queue_types[i % len(queue_types)],
                            "relation": "ahead", "lane": adj_lane, "distance_m": round(y_slot - ego_y0, 2),
                            "speed_kmh": 0.0, "behavior": "stopped", "color": None})
            else:
                add_y("ahead", adj_lane, y_far_base + 12.0 * i, max(ego_kmh, 35.0), "driving", road.C[1] + 90.0)
    for i in range(n["oncoming"]):
        lane = "left" if (road.L > 1 and i % 2) else "same"
        add_y("oncoming", lane, road.C[1] + road.half_j + 8.0 + 10.0 * i, 0.0, "stopped", road.C[1] + 95.0)
    return out, notes


# ----------------------------------------------------------------------------------------- measured vehicles
REPLAY_GAP_M = 5.5           # a replayed vehicle is not spawned closer than this (centre to centre) to one already placed


def _interp(t, ts, vs):
    import numpy as np
    return float(np.interp(t, ts, vs))


CORRIDOR_HALF_D = 1.65       # a replayed vehicle closer than this across the road (< 0.5 lane width) ...
CORRIDOR_HALF_S = 6.0        # ... and this along it to where a crash vehicle will be is in its way


def _in_corridor(times, ss, ds, corridors):
    """Whether a path (sampled at times) comes within half_d / CORRIDOR_HALF_S of a crash vehicle's planned position."""
    for c in corridors:
        d_c, s_c, t_end = c[0], c[1], c[2]
        t_start = c[3] if len(c) > 3 else 0.0
        half_d = c[4] if len(c) > 4 else CORRIDOR_HALF_D
        for t, s_, d_ in zip(times, ss, ds):
            if t_start <= t <= t_end and abs(d_ - d_c) < half_d and abs(s_ - s_c(t)) < CORRIDOR_HALF_S:
                return True
    return False


def enforce_replay_headway(tracks, static_obstacles=(), gap_margin=3.5):
    """Simultaneous time-stepped multi-agent headway + safe-lane-change solver.

    Steps across all timestamps in lock-step rather than a single initial-s pass, dynamically sorting
    front-to-back at every timestep so overtaking, merging, and multi-lane traffic NEVER pass through
    each other. Unsafe lateral merges into occupied target lanes are held smoothly in the current lane
    until longitudinal clearance opens, and longitudinal speeds obey physical accel/decel limits."""
    ACC_MAX, DEC_COMF, DEC_EMERG, V_MAX_ABS = 3.0, 4.5, 7.0, 30.0
    MAX_LAT_SPEED = 1.8
    for is_back in (False, True):
        group = [tr for tr in tracks if bool(tr.get("back")) == is_back]
        if not group:
            continue
        dir_sign = -1.0 if is_back else 1.0
        n_tr = len(group)
        n_t = max((len(tr["ts"]) for tr in group), default=0)
        if n_t == 0:
            continue

        s_meas = [list(tr["ss"]) for tr in group]
        d_meas = [list(tr["ds"]) for tr in group]
        v_cap = []
        init_spd = []
        for idx_tr, cur in enumerate(group):
            ts = cur["ts"]
            active = [k for k in range(len(ts)) if s_meas[idx_tr][k] is not None and d_meas[idx_tr][k] is not None]
            step_spds = []
            for idx_p, idx_c in zip(active, active[1:]):
                dt_raw = max(ts[idx_c] - ts[idx_p], 1e-3)
                sp_raw = dir_sign * (s_meas[idx_tr][idx_c] - s_meas[idx_tr][idx_p]) / dt_raw
                if 0.0 <= sp_raw <= 40.0:
                    step_spds.append(sp_raw)
            if step_spds:
                sp_sorted = sorted(step_spds)
                v_p90 = sp_sorted[min(len(sp_sorted) - 1, int(round(0.90 * (len(sp_sorted) - 1))))]
                v_cap.append(min(max(v_p90 * 1.15, 6.0), V_MAX_ABS))
                v0_cand = step_spds[0]
                if len(step_spds) >= 4:
                    head_med = sorted(step_spds[:4])[2]
                    if head_med > 1.0 and v0_cand > 1.4 * head_med:
                        v0_cand = head_med
                init_spd.append(min(v0_cand, v_cap[-1]))
            else:
                v_cap.append(15.0)
                init_spd.append(0.0)

        s_cur = [None] * n_tr
        d_cur = [None] * n_tr
        v_cur = [0.0] * n_tr
        prev_k = [None] * n_tr
        GIPPS_A = 3.0
        GIPPS_TAU = 0.65

        def _gipps_v(gap, ld_v):
            if gap <= 0.0:
                return 0.0
            at = GIPPS_A * GIPPS_TAU
            return max(0.0, -at + math.sqrt(at * at + ld_v * ld_v + 2.0 * GIPPS_A * gap))

        def _limits_against(cur_idx, s_pos, d_pos, placed_now):
            cur_type = group[cur_idx]["type"]
            s_lim = 1e9 if not is_back else -1e9
            v_safe_min = v_cap[cur_idx]
            v_obs_at_lim = v_cap[cur_idx]
            min_gap = 1e9
            for oth_idx, ls, ld_lat, ld_v in placed_now:
                if abs(ld_lat - d_pos) >= 2.4:
                    continue
                need = VEHICLE_HALF_LEN.get(cur_type, 2.4) + VEHICLE_HALF_LEN.get(group[oth_idx]["type"], 2.4) + gap_margin
                if dir_sign * (ls - s_pos) > -0.5 * need:
                    cand_lim = ls - dir_sign * need
                    if (not is_back and cand_lim < s_lim) or (is_back and cand_lim > s_lim):
                        s_lim = cand_lim
                        v_obs_at_lim = ld_v
                    gap = dir_sign * (ls - s_pos) - need
                    min_gap = min(min_gap, gap)
                    v_safe_min = min(v_safe_min, _gipps_v(gap, max(0.0, ld_v)))
            for st_s, st_d, st_type in static_obstacles:
                if abs(st_d - d_pos) >= 2.4:
                    continue
                need = VEHICLE_HALF_LEN.get(cur_type, 2.4) + VEHICLE_HALF_LEN.get(st_type, 2.4) + gap_margin
                if dir_sign * (st_s - s_pos) > -0.5 * need:
                    cand_lim = st_s - dir_sign * need
                    if (not is_back and cand_lim < s_lim) or (is_back and cand_lim > s_lim):
                        s_lim = cand_lim
                        v_obs_at_lim = 0.0
                    gap = dir_sign * (st_s - s_pos) - need
                    min_gap = min(min_gap, gap)
                    v_safe_min = min(v_safe_min, _gipps_v(gap, 0.0))
            return s_lim, v_safe_min, v_obs_at_lim, min_gap

        def _lateral_blocked(cur_idx, s_pos, d_prev, d_cand, placed_now_map, extra_pad=2.5):
            cur_type = group[cur_idx]["type"]
            hl_c = VEHICLE_HALF_LEN.get(cur_type, 2.4)
            # Check all other active vehicles (using already-updated step-k pose if available, else previous pose)
            for j in range(n_tr):
                if j == cur_idx:
                    continue
                if j in placed_now_map:
                    os_, od_, _ = placed_now_map[j]
                elif s_cur[j] is not None and d_cur[j] is not None:
                    os_, od_ = s_cur[j], d_cur[j]
                else:
                    continue
                # Block a lateral step or lane-change destination that moves INTO lateral conflict with a car beside us
                if abs(d_cand - od_) < 2.45 and abs(d_prev - od_) >= 2.15:
                    hl_o = VEHICLE_HALF_LEN.get(group[j]["type"], 2.4)
                    if abs(s_pos - os_) < hl_c + hl_o + extra_pad:
                        return True
            for st_s, st_d, st_type in static_obstacles:
                if abs(d_cand - st_d) < 2.45 and abs(d_prev - st_d) >= 2.15:
                    hl_o = VEHICLE_HALF_LEN.get(st_type, 2.4)
                    if abs(s_pos - st_s) < hl_c + hl_o + extra_pad:
                        return True
            return False

        for k in range(n_t):
            act_now = [
                i for i in range(n_tr)
                if k < len(group[i]["ts"]) and s_meas[i][k] is not None and d_meas[i][k] is not None
            ]
            if not act_now:
                continue
            # Dynamically sort front-to-back at THIS timestep (using live integrated s_cur for active vehicles)
            act_now.sort(key=lambda i: -dir_sign * (s_cur[i] if s_cur[i] is not None else s_meas[i][k]))
            placed_now = []
            placed_now_map = {}
            for i in act_now:
                cur = group[i]
                if prev_k[i] is None:
                    s0 = s_meas[i][k]
                    d0 = d_meas[i][k]
                    s_lim0, v_safe0, v_obs0, _ = _limits_against(i, s0, d0, placed_now)
                    if (not is_back and s0 >= s_lim0) or (is_back and s0 <= s_lim0):
                        s0 = s_lim0
                        v0 = min(init_spd[i], v_obs0)
                    else:
                        v0 = max(0.0, min(v_cap[i], v_safe0, init_spd[i]))
                    s_cur[i], d_cur[i], v_cur[i], prev_k[i] = s0, d0, v0, k
                    cur["ss"][k], cur["ds"][k] = s0, d0
                    placed_now.append((i, s0, d0, v0))
                    placed_now_map[i] = (s0, d0, v0)
                else:
                    pk = prev_k[i]
                    dt = max(cur["ts"][k] - cur["ts"][pk], 1e-3)
                    d_prev = d_cur[i]
                    d_want = d_meas[i][k]
                    if abs(d_want - d_prev) > 1e-3:
                        # Check BOTH the step AND the full lookahead lane-change destination (next ~2 s) before
                        # leaving the current lane so a vehicle never freezes straddling the lane divider.
                        step_d_raw = d_want - d_prev
                        dir_lat = 1.0 if step_d_raw > 0.0 else -1.0
                        d_dest = d_want
                        for k_la in range(k + 1, min(len(d_meas[i]), k + 11)):
                            d_la = d_meas[i][k_la]
                            if d_la is None:
                                break
                            if dir_lat * (d_la - d_dest) >= -0.05:
                                d_dest = d_la
                            else:
                                break
                        max_step_d = max(MAX_LAT_SPEED * dt, abs(d_meas[i][k] - d_meas[i][pk]) + 0.05)
                        d_cand = d_prev + max(-max_step_d, min(max_step_d, step_d_raw))
                        dest_blocked = abs(d_dest - d_prev) > 0.35 and _lateral_blocked(i, s_cur[i], d_prev, d_dest, placed_now_map, extra_pad=3.5)
                        if dest_blocked or _lateral_blocked(i, s_cur[i], d_prev, d_cand, placed_now_map, extra_pad=2.5):
                            d_use = d_prev
                        else:
                            d_use = d_cand
                    else:
                        d_use = d_prev
                    v_ref = max(0.0, min(v_cap[i], dir_sign * (s_meas[i][k] - s_meas[i][pk]) / dt))
                    err = dir_sign * (s_meas[i][pk] - s_cur[i])
                    v_des = max(0.0, min(v_cap[i], v_ref + max(-3.0, min(3.0, 0.5 * err))))
                    s_lim, v_safe_min, v_obs_at_lim, min_gap = _limits_against(i, s_cur[i], d_use, placed_now)
                    v_target = min(v_des, v_safe_min)
                    dec_lim = DEC_EMERG if min_gap < 4.0 else DEC_COMF
                    v_new = max(0.0, min(v_cap[i], max(v_cur[i] - dec_lim * dt, min(v_cur[i] + ACC_MAX * dt, v_target))))
                    s_new = s_cur[i] + dir_sign * v_new * dt
                    if not is_back:
                        if s_new > s_lim:
                            s_new = s_lim
                            v_new = min(v_new, max(0.0, v_obs_at_lim))
                        s_new = max(s_new, s_cur[i])
                    else:
                        if s_new < s_lim:
                            s_new = s_lim
                            v_new = min(v_new, max(0.0, v_obs_at_lim))
                        s_new = min(s_new, s_cur[i])
                    s_cur[i], d_cur[i], v_cur[i], prev_k[i] = s_new, d_use, v_new, k
                    cur["ss"][k], cur["ds"][k] = s_new, d_use
                    placed_now.append((i, s_new, d_use, v_new))
                    placed_now_map[i] = (s_new, d_use, v_new)
    return tracks


def _ego_travel(plan_ego, v_e):
    """s(t): distance the ego car drives in the simulation, from its speed profile or its constant speed."""
    prof = plan_ego.get("speed_profile")
    if not prof or plan_ego.get("mode") != "drive":
        return (lambda t: v_e * t) if plan_ego.get("mode") == "drive" else (lambda t: 0.0)
    ts = [p[0] for p in prof]
    vs = [p[1] / 3.6 for p in prof]

    def s(t, dt=0.1):
        n = int(max(t, 0.0) / dt)
        total = sum(_interp((k + 0.5) * dt, ts, vs) * dt for k in range(n))
        return total + _interp(n * dt, ts, vs) * (max(t, 0.0) - n * dt)
    return s


def lane_centres(road, s, oncoming=False):
    """Lateral offsets (road frame, + left) of the centres of the lanes that exist at distance s: the ego direction's lanes
    there and, after a fork, the branch's lanes pulled away to their side; the opposite carriageway's lanes for oncoming cars."""
    lw = getattr(road, "W", W)
    if oncoming:
        return [-lane_offset(road.Lw, k, lw) for k in range(road.Lw)] if not road.one_way else []
    out = [lane_offset(road.L, k, lw) for k in road.lanes_at(s)]
    b = split_index(road)
    if b is not None and s > road.sections[b]["s0"]:
        a_sec, b_sec = road.sections[b - 1], road.sections[b]
        br = b_sec["branch"]
        left = br["side"] == "left"
        leave = range(a_sec["m"], b_sec["m"]) if left else range(b_sec["m"] + b_sec["n"], a_sec["m"] + a_sec["n"])
        f = DIVERGE_D_M * _smooth((s - b_sec["s0"]) / DIVERGE_LEN_M) * (1.0 if left else -1.0)
        out += [-(j + 0.5) * lw + f for j in leave]
    return out


def snap_lane(road, s, lat, oncoming=False):
    """A measured lateral position moved to the centre of the nearest lane that exists at s, so that a replayed car neither
    straddles two lanes nor drives where its lane has ended (a measured lane change still happens where the position crosses
    over to the other lane)."""
    cents = lane_centres(road, s, oncoming)
    return min(cents, key=lambda c: abs(c - lat)) if cents else lat


def _on_carriageway(road, s, lat, kind, margin=1.0, shoulder=3.5):
    """Whether a measured vehicle at lateral offset `lat` (road frame, + left) at distance s stands on a road of the scene:
    same direction: on the ego carriageway's lanes (or a diverging branch) there; oncoming: on the opposite carriageway;
    parked: on either or on the outer shoulder beside them. A car on a frontage road or in a yard beyond is not."""
    lw = getattr(road, "W", W)
    if kind == "same":
        cents = lane_centres(road, s, oncoming=False)
        return bool(cents) and min(abs(lat - c) for c in cents) <= 0.5 * lw + max(margin, 1.75)
    if kind == "oncoming":
        cents = lane_centres(road, s, oncoming=True)
        return bool(cents) and min(abs(lat - c) for c in cents) <= 0.5 * lw + max(margin, 2.0)
    right = road.right_edge_d(s)
    left = -road.section(s)["m"] * lw if road.sections else 0.0
    opp = 0.0 if road.one_way else road.Lw * lw
    if road.one_way:
        return right - shoulder - margin <= lat <= left + shoulder + margin
    return right - shoulder - margin <= lat <= max(opp, left) + 1.5


def _smooth_lane_offsets(road, s_list, lat_list, back, hyst=0.7, trans_m=25.0):
    """Snap lateral offsets along a replayed path to lane centres with hysteresis, and ramp any lane switch smoothly over
    `trans_m` metres so that measurement noise never causes abrupt zig-zags."""
    if not s_list:
        return []
    snapped = []
    cur_c = snap_lane(road, s_list[0], lat_list[0], back)
    for s_i, lat_i in zip(s_list, lat_list):
        cents = lane_centres(road, s_i, back)
        if not cents:
            snapped.append(lat_i)
            continue
        stay_c = min(cents, key=lambda c: abs(c - cur_c))
        near_c = min(cents, key=lambda c: abs(c - lat_i))
        if near_c != stay_c and abs(lat_i - near_c) + hyst < abs(lat_i - stay_c):
            cur_c = near_c
        else:
            cur_c = stay_c
        snapped.append(cur_c)
    out = list(snapped)
    for i in range(1, len(snapped)):
        if abs(snapped[i] - snapped[i - 1]) > 1.5:
            c_old, c_new = snapped[i - 1], snapped[i]
            s_mid = s_list[i]
            s_lo = s_mid - 0.5 * trans_m if s_mid - s_list[0] >= 0.5 * trans_m else s_mid
            s_hi = s_lo + trans_m
            for j, s_j in enumerate(s_list):
                if s_lo <= s_j <= s_hi:
                    f = _smooth((s_j - s_lo) / max(s_hi - s_lo, 1e-3))
                    out[j] = c_old + (c_new - c_old) * f
    return out


def _replay_agents(replay, road, lane_idx, s_ego0, agents, plan_agents, idmap, corridors=(), duration_s=15.0, shoulder_m=SHOULDER_M, t_event_s=None):
    """Vehicles measured in the video (agents/vehicle_tracks via spec.replay) replayed along their paths: path [t, s, d] in
    simulation time, metres along the road from the ego start and metres left of the ego lane centre.

    Rule 1 (SCENARIO_RULES.md): EVERY vehicle spawns at t = 0.0 and follows a decided, continuous path across the full
    scenario [0.0, duration_s + 3.0]. No mid-simulation `spawn_at_s` pop-ins and no mid-road despawns.
    Rule 2 & 3: Simultaneous multi-agent headway + lateral-change blocking prevents overtaking/merging overlaps; no blind
    longitudinal teleport-nudging that creates duplicate/phantom vehicles."""
    from agents.scene_spec import color_rgb
    notes = []
    lw = getattr(road, "W", W)
    d_ego = lane_offset(road.L, lane_idx, lw)
    placed_sd = [(*road.frame.to_sd(a["x"], a["y"]), 0.0, a.get("type", "car")) for a in agents.values()]
    static_obs = [(*road.frame.to_sd(a["x"], a["y"]), a.get("type", "car"))
                  for vid_, a in agents.items() if (plan_agents.get(vid_) or {}).get("mode") == "static"]
    b_idx = split_index(road)
    br_sec = road.sections[b_idx] if b_idx is not None else None
    br_prev = road.sections[b_idx - 1] if b_idx is not None else None
    br_left = bool(br_sec and br_sec["branch"]["side"] == "left")
    br_edge_d = (-br_sec["m"] * lw) if (br_sec and br_left) else (-(br_sec["m"] + br_sec["n"]) * lw if br_sec else None)
    leave_j_br = (
        (list(range(br_prev["m"], br_sec["m"])) if br_left else list(range(br_sec["m"] + br_sec["n"], br_prev["m"] + br_prev["n"])))
        if (br_sec is not None and br_prev is not None) else []
    )
    n = len(agents) + 1
    kin_candidates = []
    for r in replay:
        path = [p for p in r["path"] if p[0] >= -0.5]
        if len(path) < 2:
            continue
        ts, ss, ds = [p[0] for p in path], [p[1] for p in path], [p[2] for p in path]
        is_free_path = r["kind"] in ("crossing", "turning")
        # Reclassify longitudinal "turning" tracks (e.g. perspective-drifting oncoming/same-direction cars) as
        # lane-following so they back-extrapolate onto the carriageway at t = 0 instead of hovering free-path.
        if r["kind"] == "turning":
            ds_span_t = abs(ss[-1] - ss[0])
            dd_span_t = abs(ds[-1] - ds[0])
            if ds_span_t >= 15.0 and ds_span_t > 1.8 * max(dd_span_t, 1.0):
                is_free_path = False
        back = (not is_free_path) and (r["kind"] == "oncoming" or (r["kind"] != "parked" and ss[-1] < ss[0]))
        eff_kind = ("oncoming" if back else "same") if (not is_free_path and r["kind"] == "turning") else r["kind"]
        sp = [p for p in r.get("speed") or [] if p[0] >= 0.0]
        v_sp_vals = [float(p[1]) / 3.6 for p in sp if p[1] is not None]
        v_med_sp = sorted(v_sp_vals)[len(v_sp_vals) // 2] if v_sp_vals else None
        v_first = (ss[1] - ss[0]) / max(ts[1] - ts[0], 1e-3)
        if v_sp_vals:
            v0_sp = v_sp_vals[0]
            # Filter noisy edge-frame pinhole speed spikes or far-field near-zero crawls (e.g. Video 2 r55 3.9 km/h)
            if len(v_sp_vals) >= 3 and v_med_sp >= 3.0:
                v_head = sorted(v_sp_vals[:min(4, len(v_sp_vals))])[min(4, len(v_sp_vals)) // 2]
                if v0_sp < 0.45 * v_med_sp or v0_sp > 1.55 * v_med_sp:
                    v0_sp = v_med_sp if (v_head < 0.45 * v_med_sp or v_head > 1.55 * v_med_sp) else v_head
            v_ext = (-1.0 if back else 1.0) * v0_sp
        else:
            v_ext = v_first
        v_ext = max(-28.0, min(28.0, v_ext))
        # Stabilize approaching oncoming cars with far-field perspective drift or near-field exit speed collapse
        # (e.g. Video 2 r55 drifting d=10.2->3.0 and slowing 11.7->0.0->0.6 m/s when exiting camera FOV).
        if eff_kind == "oncoming" and not is_free_path and ss[0] > ss[-1] + 10.0:
            half_ds_o = ds[max(0, len(ds) // 2):]
            tail_ds_o = ds[max(0, (3 * len(ds)) // 4):]
            d_near_o = sorted(tail_ds_o)[len(tail_ds_o) // 2] if tail_ds_o else ds[-1]
            if half_ds_o and (max(half_ds_o) - min(half_ds_o)) < 2.8 and _on_carriageway(road, s_ego0 + ss[0], d_ego + d_near_o, "oncoming"):
                ds = [d_near_o] * len(ds)
            has_rev_s = (ss[-1] > min(ss) + 0.5)
            has_wild_spd = bool(v_sp_vals and v_med_sp >= 4.0 and min(v_sp_vals) < 1.5 and max(v_sp_vals) > 3.0 * max(min(v_sp_vals), 0.1))
            if has_rev_s or has_wild_spd:
                v_onc_clean = max(v_med_sp or 0.0, (ss[0] - min(ss)) / max(ts[-1] - ts[0], 0.5))
                v_onc_clean = max(4.0, min(22.0, v_onc_clean))
                t_mid_o = ts[len(ts) // 2]
                s_mid_o = ss[len(ss) // 2]
                ss = [round(s_mid_o - v_onc_clean * (t_ - t_mid_o), 2) for t_ in ts]
                v_ext = -v_onc_clean
                sp = [[t_, round(v_onc_clean * 3.6, 1)] for t_ in ts]
                v_sp_vals = [v_onc_clean] * len(ts)
                v_med_sp = v_onc_clean
        spawn_t = 0.0
        s_obs0 = s_ego0 + ss[0]
        vtype_r = r["type"] if r["type"] in VEHICLE_TYPES else "car"
        branch_parent_j = None
        free_hold = False

        def _branch_d_rel(sr_val, j_val):
            s_b_val = br_sec["s0"]
            f_val = DIVERGE_D_M * _smooth((max(sr_val, s_b_val) - s_b_val) / DIVERGE_LEN_M) * (1.0 if br_left else -1.0)
            return (-(j_val + 0.5) * lw + f_val) - d_ego

        if eff_kind == "parked":
            # A late-observed low-speed track inside a live travel lane of a one-way freeway (e.g. Video 1 r80
            # seen at t=9 s in slow middle-lane traffic) is NOT a stationary car parked mid-freeway from t=0;
            # keep it as a slow-moving same-direction car in the traffic stream instead of freezing or dropping it.
            sr_pk = s_ego0 + ss[0]
            lat_pk = d_ego + ds[0]
            if road.one_way and ts[0] >= 4.0 and (road.right_edge_d(sr_pk) + 0.5) <= lat_pk <= -0.5:
                eff_kind = "same"
                v_slow_fw = 6.5
                v_ext = v_slow_fw
                ss = [round(ss[0] + v_slow_fw * (t_ - ts[0]), 2) for t_ in ts]
                sp = [[t_, round(v_slow_fw * 3.6, 1)] for t_ in ts]
                s0, d0 = ss[0] - v_ext * ts[0], ds[0]
            else:
                s0, d0 = ss[0], ds[0]
        elif is_free_path:
            # Always spawn at t = 0.0: back-extrapolate if it stays on paved road + shoulder, else hold at entry pose.
            s0, d0 = ss[0], ds[0]
            if ts[0] > 0.0:
                dt01 = max(ts[1] - ts[0], 0.1)
                vs0_fp = max(-15.0, min(15.0, (ss[1] - ss[0]) / dt01))
                vd0_fp = max(-10.0, min(10.0, (ds[1] - ds[0]) / dt01))
                sb_fp = ss[0] - vs0_fp * ts[0]
                db_fp = ds[0] - vd0_fp * ts[0]
                opp_edge_chk = 0.0 if road.one_way else road.Lw * lw
                pad_chk = min(float(shoulder_m), 1.5)
                sr_fp = s_ego0 + sb_fp
                lat_fp = d_ego + db_fp
                if (3.0 <= sr_fp <= road.length - 5.0
                        and (road.right_edge_d(sr_fp) - pad_chk) <= lat_fp <= (opp_edge_chk + pad_chk)):
                    s0, d0 = sb_fp, db_fp
                else:
                    free_hold = True
        elif ts[0] > 0.0:
            s0, d0 = ss[0] - v_ext * ts[0], ds[0]
        else:
            s0, d0 = _interp(0.0, ts, ss), _interp(0.0, ts, ds)

        s_road = s_ego0 + s0
        # Diverging-branch lane association:
        # 1) A car first observed past the fork s_b on a diverging ramp came from its parent lane `leave_j_br` before s_b.
        # 2) A car observed BEFORE s_b in a departing lane `leave_j_br` (e.g. Video 1 r3) should continue cleanly up the
        #    diverging branch past ts[-1] rather than holding a flat d_end that swerves sharply across the gore.
        if br_sec is not None and leave_j_br and not back and not is_free_path and eff_kind != "parked":
            s_b_val = br_sec["s0"]
            if ts[0] > 0.0 and s_obs0 > s_b_val:
                f_obs = DIVERGE_D_M * _smooth((s_obs0 - s_b_val) / DIVERGE_LEN_M) * (1.0 if br_left else -1.0)
                br_c_obs = [-(j + 0.5) * lw + f_obs for j in leave_j_br]
                main_c_obs = [lane_offset(road.L, k, lw) for k in road.lanes_at(s_obs0)]
                lat_obs0 = d_ego + ds[0]
                if br_c_obs and (not main_c_obs or min(abs(lat_obs0 - c) for c in br_c_obs) <= min(abs(lat_obs0 - c) for c in main_c_obs) + 0.5):
                    branch_parent_j = min(leave_j_br, key=lambda j: abs(lat_obs0 - (-(j + 0.5) * lw + f_obs)))
                    d0 = _branch_d_rel(s_road, branch_parent_j)
            else:
                s_end_obs = s_ego0 + ss[-1]
                lat_end_obs = d_ego + ds[-1]
                f_end = DIVERGE_D_M * _smooth((max(s_end_obs, s_b_val) - s_b_val) / DIVERGE_LEN_M) * (1.0 if br_left else -1.0)
                br_c_end = [-(j + 0.5) * lw + f_end for j in leave_j_br]
                if br_c_end and min(abs(lat_end_obs - c) for c in br_c_end) <= 0.55 * lw:
                    branch_parent_j = min(leave_j_br, key=lambda j: abs(lat_end_obs - (-(j + 0.5) * lw + f_end)))

        if corridors and (eff_kind == "parked" or is_free_path):
            v_last = (ss[-1] - ss[-2]) / max(ts[-1] - ts[-2], 1e-3)
            vd_last = (ds[-1] - ds[-2]) / max(ts[-1] - ts[-2], 1e-3) if is_free_path else 0.0
            t_obs0 = max(ts[0], 0.0)
            if eff_kind == "parked":
                obs_t, obs_s, obs_d = [k * 0.5 for k in range(40)], [s0] * 40, [d0] * 40
            else:
                pre_t_fp = [k * 0.25 for k in range(int(t_obs0 / 0.25))] if t_obs0 > 0.0 else []
                if free_hold:
                    pre_s_fp = [ss[0]] * len(pre_t_fp)
                    pre_d_fp = [ds[0]] * len(pre_t_fp)
                else:
                    pre_s_fp = [s0 + (ss[0] - s0) * (t_ / max(t_obs0, 1e-3)) for t_ in pre_t_fp]
                    pre_d_fp = [d0 + (ds[0] - d0) * (t_ / max(t_obs0, 1e-3)) for t_ in pre_t_fp]
                if ts[-1] >= t_obs0:
                    n_obs = max(int((ts[-1] - t_obs0) / 0.25) + 1, 2)
                    in_t = [t_obs0 + (ts[-1] - t_obs0) * k / (n_obs - 1) for k in range(n_obs)]
                    post = [ts[-1] + 0.25 * k for k in range(1, 13)]
                    obs_t = pre_t_fp + in_t + post
                    obs_s = pre_s_fp + [_interp(t_, ts, ss) for t_ in in_t] + [ss[-1] + v_last * (t_ - ts[-1]) for t_ in post]
                    obs_d = pre_d_fp + [_interp(t_, ts, ds) for t_ in in_t] + [ds[-1] + vd_last * (t_ - ts[-1]) for t_ in post]
                else:
                    post = [ts[-1] + 0.25 * k for k in range(1, 13)]
                    obs_t = pre_t_fp + post
                    obs_s = pre_s_fp + [ss[-1] + v_last * (t_ - ts[-1]) for t_ in post]
                    obs_d = pre_d_fp + [ds[-1] + vd_last * (t_ - ts[-1]) for t_ in post]
            if _in_corridor(obs_t, obs_s, obs_d, corridors):
                notes.append("%s: in the way of a crash vehicle before the crash, not replayed" % r["id"])
                continue

        if eff_kind != "parked" and not is_free_path and ts[0] > 0.0:
            def _d_rel_at(sr_chk):
                if branch_parent_j is not None:
                    return _branch_d_rel(sr_chk, branch_parent_j)
                return d0

            def _t0_slot_ok(s0_try, v_try):
                sr = s_ego0 + s0_try
                if not 3.0 <= sr <= road.length - 5.0:
                    return False
                lat_t = d_ego + _d_rel_at(sr)
                if not _on_carriageway(road, sr, lat_t, eff_kind):
                    return False
                lat_snap = snap_lane(road, sr, lat_t, back)
                for ps, pd, pt, ptype in placed_sd:
                    need_gap = VEHICLE_HALF_LEN.get(vtype_r, 2.4) + VEHICLE_HALF_LEN.get(ptype, 2.4) + 3.5
                    if abs(pt) < 1.5 and abs(sr - ps) < need_gap and abs(lat_snap - pd) < 2.4:
                        return False
                if corridors:
                    pre_t = [k * 0.25 for k in range(int(ts[0] / 0.25) + 1)]
                    pre_s = [s0_try + v_try * t_ for t_ in pre_t]
                    pre_d = [_d_rel_at(s_ego0 + s_) for s_ in pre_s]
                    if _in_corridor(pre_t, pre_s, pre_d, corridors):
                        return False
                return True

            if not _t0_slot_ok(s0, v_ext):
                found_t0 = False
                v_ref_abs = abs(v_ext)
                v_lo_c = 0.5 if v_ref_abs < 3.0 else max(1.5, 0.45 * v_ref_abs)
                v_hi_c = min(28.0, max(v_ref_abs * 1.40, v_ref_abs + 3.5))
                # First try small approach-speed refinements near the extrapolated t = 0 start
                if 3.0 <= s_road <= road.length - 5.0:
                    for mag in (2, 4, 6, 8, 10):
                        for delta in (-mag, mag):
                            s0_try = s0 + delta
                            v_try = (ss[0] - s0_try) / max(ts[0], 0.25)
                            v_fwd = -v_try if back else v_try
                            if v_lo_c <= v_fwd <= v_hi_c and _t0_slot_ok(s0_try, v_try):
                                s0, v_ext, s_road = s0_try, v_try, s_ego0 + s0_try
                                if branch_parent_j is not None:
                                    d0 = _branch_d_rel(s_road, branch_parent_j)
                                found_t0 = True
                                break
                        if found_t0:
                            break
                # If extrapolated t = 0 fell off the road entry (or hit a corridor/placed slot), find a valid
                # on-road t = 0 entry slot with a realistic approach speed close to measured speed (never a 2x rocket).
                if not found_t0 and 3.0 <= s_obs0 <= road.length - 5.0:
                    if not back:
                        sr_cands = [c for c in (4.0, 8.0, 14.0, 22.0, 32.0) if c < s_obs0 - 1.0]
                    else:
                        sr_cands = [c for c in (road.length - 6.0, road.length - 12.0, road.length - 20.0, road.length - 30.0) if c > s_obs0 + 1.0]
                    for sr_cand in sr_cands:
                        s0_try = sr_cand - s_ego0
                        v_try = (ss[0] - s0_try) / max(ts[0], 0.25)
                        v_fwd = -v_try if back else v_try
                        if v_lo_c <= v_fwd <= v_hi_c and _t0_slot_ok(s0_try, v_try):
                            s0, v_ext, s_road = s0_try, v_try, sr_cand
                            if branch_parent_j is not None:
                                d0 = _branch_d_rel(s_road, branch_parent_j)
                            found_t0 = True
                            break

        if not 3.0 <= s_road <= road.length - 5.0:
            notes.append("%s: measured start outside the road at t=0, not replayed" % r["id"])
            continue
        if corridors and eff_kind != "parked" and not is_free_path:
            if ts[0] > 0.0 and road.L < 4:
                pre = [k * 0.25 for k in range(int(ts[0] / 0.25) + 1)]
                pre_s_c = [s0 + v_ext * t_ for t_ in pre]
                pre_d_c = [_branch_d_rel(s_ego0 + s_, branch_parent_j) if branch_parent_j is not None else d0 for s_ in pre_s_c]
                if _in_corridor(pre, pre_s_c, pre_d_c, corridors):
                    notes.append("%s: in the way of a crash vehicle before the crash, not replayed" % r["id"])
                    continue
            if road.L < 4 and ts[-1] > ts[0]:
                n_oc = max(int((ts[-1] - ts[0]) / 0.25) + 1, 2)
                oc_t = [ts[0] + (ts[-1] - ts[0]) * k / (n_oc - 1) for k in range(n_oc)]
                oc_s = [_interp(t_, ts, ss) for t_ in oc_t]
                oc_d = [_interp(t_, ts, ds) for t_ in oc_t]
                if _in_corridor(oc_t, oc_s, oc_d, corridors):
                    notes.append("%s: in the way of a crash vehicle before the crash, not replayed" % r["id"])
                    continue
        lat = d_ego + d0
        if not is_free_path and not _on_carriageway(road, s_road, lat, eff_kind):
            d_med = sorted(ds)[len(ds) // 2]
            lat_med = d_ego + d_med
            # Approaching oncoming cars from far away (>35 m) can have far-field curve/perspective drift;
            # their near-field tail (last 25% of observations) gives the true oncoming lane offset.
            tail_ds = ds[max(0, (3 * len(ds)) // 4):]
            d_near = sorted(tail_ds)[len(tail_ds) // 2] if tail_ds else d_med
            lat_near = d_ego + d_near
            if eff_kind != "parked" and _on_carriageway(road, s_road, lat_med, eff_kind):
                d0, lat = d_med, lat_med
            elif eff_kind == "oncoming" and ss[0] > ss[-1] + 10.0 and _on_carriageway(road, s_road, lat_near, eff_kind):
                d0, lat = d_near, lat_near
                ds = [d_near] * len(ds)
            else:
                notes.append("%s: off the roads of the scene (%.1f m across), not replayed" % (r["id"], lat))
                continue
        if is_free_path:
            # Never hold a late post-event free-path vehicle parked mid-lane waiting for an event
            if free_hold and t_event_s is not None and ts[0] >= max(float(t_event_s) - 0.5, 3.5):
                notes.append("%s: post-event free-path entrant (t=%.1f s), not replayed" % (r["id"], ts[0]))
                continue
            opp_edge_fp = 0.0 if road.one_way else road.Lw * lw
            s_span_fp = max(ss) - min(ss)
            start_off_road = not ((road.right_edge_d(s_road) - 1.5) <= lat <= (opp_edge_fp + 1.5))
            if s_span_fp < 1.5 and start_off_road:
                notes.append("%s: off the roads of the scene (%.1f m across), not replayed" % (r["id"], lat))
                continue
            n_on_road = sum(
                1 for s_i, d_i in zip(ss, ds)
                if (road.right_edge_d(s_ego0 + s_i) - 0.5) <= (d_ego + d_i) <= (opp_edge_fp + 0.5)
            )
            if n_on_road < 2 or n_on_road < 0.6 * len(ss):
                notes.append("%s: off the roads of the scene (%.1f m across), not replayed" % (r["id"], lat))
                continue
            pad_fp = min(float(shoulder_m), 1.5)
            lat_lo_fp = road.right_edge_d(s_road) - pad_fp
            lat_hi_fp = opp_edge_fp + pad_fp
            lat0 = max(lat_lo_fp, min(lat_hi_fp, lat))
            x_a, y_a = road.frame.to_xy(s_road, lat0)
            lat1 = max(road.right_edge_d(s_ego0 + ss[1]) - pad_fp, min(opp_edge_fp + pad_fp, d_ego + ds[1]))
            x_b, y_b = road.frame.to_xy(s_ego0 + ss[1], lat1)
            heading = math.degrees(math.atan2(y_b - y_a, x_b - x_a)) if math.hypot(x_b - x_a, y_b - y_a) > 0.05 else road.lane_heading(s_road)
        elif eff_kind == "parked":
            opp_edge = 0.0 if road.one_way else road.Lw * lw
            if road.right_edge_d(s_road) <= lat <= opp_edge:
                on_opp = lat > 0.0 and not road.one_way
                lat0 = snap_lane(road, s_road, lat, oncoming=on_opp)
                heading = road.lane_heading(s_road) + (180.0 if on_opp else 0.0)
            else:
                lat0 = lat
                heading = road.lane_heading(s_road)
        else:
            lat0 = snap_lane(road, s_road, lat, back)
            heading = road.lane_heading(s_road) + (180.0 if back else 0.0)

        def _is_too_close(sr_chk, lat_chk, st_chk):
            for ps, pd, pt, ptype in placed_sd:
                need_gap = VEHICLE_HALF_LEN.get(vtype_r, 2.4) + VEHICLE_HALF_LEN.get(ptype, 2.4) + 3.5
                if abs(st_chk - pt) < 1.5 and abs(sr_chk - ps) < need_gap and abs(lat_chk - pd) < 2.4:
                    return True
            return False

        if _is_too_close(s_road, lat0, 0.0):
            # Never pop in mid-sim and never blind-teleport an overlapping car +9/+15/+22 m (which spawns phantom duplicates).
            notes.append("%s: too close to a vehicle already placed at t=0, not replayed" % r["id"])
            continue
        x0, y0 = road.frame.to_xy(s_road, lat0)
        vid = "v%d" % n
        n += 1
        agents[vid] = {"type": vtype_r, "x": x0, "y": y0, "heading": heading}
        placed_sd.append((s_road, lat0, 0.0, vtype_r))
        idmap[r["id"]] = vid
        if eff_kind == "parked":
            plan = {"mode": "static"}
            static_obs.append((s_road, lat0, vtype_r))
        else:
            pts = [(s0, d0)]
            if branch_parent_j is not None and s_road < br_sec["s0"] < s_obs0:
                s_b_rel = br_sec["s0"] - s_ego0
                pts.append((s_b_rel, _branch_d_rel(br_sec["s0"], branch_parent_j)))
            pts += [(s_, d_) for t_, s_, d_ in zip(ts, ss, ds) if t_ > 0.0]
            s_end, d_end = pts[-1]
            if not is_free_path:
                step = -4.0 if back else 4.0
                s_c = s_end
                while (s_c + step >= 3.0 - s_ego0) if back else (s_c + step <= road.end_s - s_ego0):
                    s_c += step
                    d_c = _branch_d_rel(s_ego0 + s_c, branch_parent_j) if branch_parent_j is not None else d_end
                    pts.append((s_c, d_c))
                dense = [pts[0]]                       # a point every 4 m along the road: a long chord would cut a bend
                for (sa, da), (sb, db) in zip(pts, pts[1:]):
                    n_in = max(int(math.ceil(abs(sb - sa) / 4.0)), 1)
                    dense += [(sa + (sb - sa) * i / n_in, da + (db - da) * i / n_in) for i in range(1, n_in + 1)]
                sm_lats = _smooth_lane_offsets(road, [s_ego0 + s_ for s_, _ in dense], [d_ego + d_ for _, d_ in dense], back)
                poly = [list(road.frame.to_xy(s_ego0 + s_, lat_i)) for (s_, _), lat_i in zip(dense, sm_lats)]
            else:
                poly = [list(road.frame.to_xy(s_ego0 + s_, d_ego + d_)) for s_, d_ in pts]
            v0 = 0.0 if (is_free_path and free_hold and ts[0] > 0.0) else (abs(v_ext) * 3.6 if ts[0] > 0.0 or not sp else sp[0][1])
            prof = [[0.0, round(v0, 1)]] + [p for p in sp if p[0] > 0.0]
            v0 = float(v0)
            plan = {"mode": "drive", "speed_kmh": round(v0, 1), "already_moving": bool(v0 > 3.0), "avoid": True,
                    "polyline": [[round(x, 2), round(y, 2)] for x, y in poly], "speed_profile": prof}
            v_last_obs = (ss[-1] - ss[-2]) / max(ts[-1] - ts[-2], 1e-3)
            vd_last_obs = (ds[-1] - ds[-2]) / max(ts[-1] - ts[-2], 1e-3)
            v_post = v_last_obs if is_free_path else (((-1.0 if back else 1.0) * max(sp[-1][1] / 3.6, 2.0)) if sp else v_last_obs)
            if eff_kind == "oncoming" and not is_free_path and v_med_sp is not None and v_med_sp >= 4.0 and abs(v_post) < 0.4 * v_med_sp:
                v_post = -v_med_sp
            v_post = max(-28.0, min(28.0, v_post))
            vd_post = max(-15.0, min(15.0, vd_last_obs)) if is_free_path else 0.0
            kin_candidates.append({
                "vid": vid, "rid": r["id"], "type": vtype_r, "back": back, "free_path": is_free_path,
                "free_hold": free_hold, "branch_parent_j": branch_parent_j,
                "spawn_t": 0.0, "ts_raw": ts, "ss_raw": ss, "ds_raw": ds, "s0": s0, "d0": d0,
                "v_ext": v_ext, "v_post": v_post, "vd_post": vd_post,
            })
        if r.get("color"):
            plan["color"] = color_rgb(r["color"])
        if isinstance(r.get("signals"), dict):
            plan["signals"] = dict(r["signals"])
        plan["replay"] = r["id"]
        plan_agents[vid] = plan

    if kin_candidates:
        ts_grid = [round(0.2 * i, 2) for i in range(int(round((duration_s + 3.0) / 0.2)) + 1)]
        kin_tracks = []
        free_tracks = []
        for kc in kin_candidates:
            ts_r, ss_r, ds_r = kc["ts_raw"], kc["ss_raw"], kc["ds_raw"]
            if kc.get("free_path"):
                # Keep crossing/turning vehicles on their smoothed (s(t), d(t)) path over the full [0.0 .. T_end]
                # window, clipped to paved road + shoulder and clamped cleanly at the boundary (never despawning).
                s_arr, d_arr = [None] * len(ts_grid), [None] * len(ts_grid)
                t_stop = min(ts_r[-1] + 2.0, duration_s + 2.0)
                opp_edge_g = 0.0 if road.one_way else road.Lw * lw
                pad_g = min(float(shoulder_m), 1.5)
                pad_exit = max(float(shoulder_m) + 2.5, 5.5)
                last_ok_sd = None
                for idx_g, tg in enumerate(ts_grid):
                    if tg <= ts_r[0]:
                        if kc.get("free_hold") or ts_r[0] <= 1e-6:
                            sg, dg = s_ego0 + ss_r[0], d_ego + ds_r[0]
                        else:
                            frac = max(0.0, min(1.0, tg / ts_r[0]))
                            sg = s_ego0 + kc["s0"] + (ss_r[0] - kc["s0"]) * frac
                            dg = d_ego + kc["d0"] + (ds_r[0] - kc["d0"]) * frac
                    elif tg <= ts_r[-1]:
                        sg = s_ego0 + _interp(tg, ts_r, ss_r)
                        dg = d_ego + _interp(tg, ts_r, ds_r)
                    elif tg <= t_stop:
                        sg = s_ego0 + ss_r[-1] + kc["v_post"] * (tg - ts_r[-1])
                        dg = d_ego + ds_r[-1] + kc["vd_post"] * (tg - ts_r[-1])
                    else:
                        sg, dg = (last_ok_sd if last_ok_sd is not None else (s_ego0 + ss_r[-1], d_ego + ds_r[-1]))
                    pad_now = pad_exit if tg > ts_r[-1] else pad_g
                    in_b = 3.0 <= sg <= road.end_s and (road.right_edge_d(sg) - pad_now) <= dg <= (opp_edge_g + pad_now)
                    if in_b:
                        s_arr[idx_g], d_arr[idx_g] = sg, dg
                        last_ok_sd = (sg, dg)
                    elif last_ok_sd is not None:
                        s_arr[idx_g], d_arr[idx_g] = last_ok_sd
                free_tracks.append({"id": kc["rid"], "vid": kc["vid"], "type": kc["type"], "back": False,
                                    "free_path": True, "ts": ts_grid, "ss": s_arr, "ds": d_arr})
                continue
            bpj = kc.get("branch_parent_j")
            d_span = (max(ds_r) - min(ds_r)) if ds_r else 0.0
            on_branch = bpj is not None
            if not on_branch and br_sec is not None and ds_r and ss_r:
                lats_r = [d_ego + dd for dd in ds_r]
                if br_left and any(lt >= br_edge_d - 0.5 * lw for lt in lats_r):
                    on_branch = True
                elif (not br_left) and any(lt <= br_edge_d + 0.5 * lw for lt in lats_r):
                    on_branch = True
            d_flat = sorted(ds_r)[len(ds_r) // 2] if (ds_r and d_span < 2.8 and not on_branch) else None
            # On a curved road, a car first observed far ahead (>= 30 m) that approaches into the near field with
            # steady near-field lane offset suffers far-field perspective drift rather than a real multi-lane swerve
            # (e.g. Video 1 r5 drifting d=1.4 -> 7.1 m on a R=187 m curve): lock to its accurate near-field lane.
            if d_flat is None and not on_branch and not kc["back"] and ds_r and ss_r and len(ds_r) >= 4:
                h_start_r = road.lane_heading(min(s_ego0, road.length - 1.0))
                h_mid_r = road.lane_heading(min(s_ego0 + 120.0, road.length - 1.0))
                road_bend_deg = abs(((h_mid_r - h_start_r + 180.0) % 360.0) - 180.0)
                tail_dr = ds_r[max(0, (2 * len(ds_r)) // 3):]
                if road_bend_deg >= 4.0 and ss_r[0] >= 30.0 and (max(tail_dr) - min(tail_dr)) < 2.2:
                    d_near_c = sorted(tail_dr)[len(tail_dr) // 2]
                    if _on_carriageway(road, s_ego0 + ss_r[-1], d_ego + d_near_c, "same"):
                        d_flat = d_near_c
            s_arr, d_arr = [None] * len(ts_grid), [None] * len(ts_grid)
            act_idx, act_s, act_d = [], [], []
            for idx_g, tg in enumerate(ts_grid):
                if tg <= ts_r[0]:
                    sg = s_ego0 + kc["s0"] + kc["v_ext"] * tg
                    if bpj is not None:
                        s_b_val = br_sec["s0"]
                        f_g = DIVERGE_D_M * _smooth((max(sg, s_b_val) - s_b_val) / DIVERGE_LEN_M) * (1.0 if br_left else -1.0)
                        dg = -(bpj + 0.5) * lw + f_g
                    else:
                        dg = d_ego + (d_flat if d_flat is not None else kc["d0"])
                elif tg <= ts_r[-1]:
                    sg = s_ego0 + _interp(tg, ts_r, ss_r)
                    if bpj is not None:
                        s_b_val = br_sec["s0"]
                        f_g = DIVERGE_D_M * _smooth((max(sg, s_b_val) - s_b_val) / DIVERGE_LEN_M) * (1.0 if br_left else -1.0)
                        dg = -(bpj + 0.5) * lw + f_g
                    else:
                        dg = d_ego + (d_flat if d_flat is not None else _interp(tg, ts_r, ds_r))
                else:
                    sg = s_ego0 + ss_r[-1] + kc["v_post"] * (tg - ts_r[-1])
                    if bpj is not None:
                        s_b_val = br_sec["s0"]
                        f_g = DIVERGE_D_M * _smooth((max(sg, s_b_val) - s_b_val) / DIVERGE_LEN_M) * (1.0 if br_left else -1.0)
                        dg = -(bpj + 0.5) * lw + f_g
                    else:
                        dg = d_ego + (d_flat if d_flat is not None else ds_r[-1])
                # Clamp smoothly to [3.0, road.end_s] so no vehicle disappears mid-scenario; headway queues behind road end
                sg = max(3.0, min(road.end_s, sg))
                act_idx.append(idx_g)
                act_s.append(sg)
                act_d.append(dg)
            if act_idx:
                sm_d = _smooth_lane_offsets(road, act_s, act_d, kc["back"])
                # Apply lateral rate-limiting & gore-guard BEFORE headway solving so lateral shifts cannot undo headway!
                if len(act_idx) >= 2:
                    prev_t_r, prev_s_r, d_cur_r = ts_grid[act_idx[0]], act_s[0], sm_d[0]
                    for j_r in range(1, len(act_idx)):
                        dt_r = max(ts_grid[act_idx[j_r]] - prev_t_r, 1e-3)
                        s_cur_r = act_s[j_r]
                        step_s_r = abs(s_cur_r - prev_s_r)
                        br_dd_r = 0.0
                        if br_sec is not None and s_cur_r > br_sec["s0"]:
                            s_b_r = br_sec["s0"]
                            f0_r = DIVERGE_D_M * _smooth((max(prev_s_r, s_b_r) - s_b_r) / DIVERGE_LEN_M)
                            f1_r = DIVERGE_D_M * _smooth((s_cur_r - s_b_r) / DIVERGE_LEN_M)
                            br_dd_r = abs(f1_r - f0_r)
                        max_dd_r = 0.0 if step_s_r < 0.4 else (min(1.8 * dt_r, 0.22 * step_s_r) + 1.2 * br_dd_r)
                        d_cur_r = d_cur_r + max(-max_dd_r, min(max_dd_r, sm_d[j_r] - d_cur_r))
                        if br_sec is not None and leave_j_br and s_cur_r > br_sec["s0"]:
                            f_cur_r = DIVERGE_D_M * _smooth((s_cur_r - br_sec["s0"]) / DIVERGE_LEN_M)
                            if br_left:
                                main_edge_r = -br_sec["m"] * lw
                                br_inner_r = -(max(leave_j_br) + 1) * lw + f_cur_r
                                if main_edge_r < d_cur_r < br_inner_r:
                                    d_cur_r = sm_d[j_r]
                            else:
                                main_edge_r = -(br_sec["m"] + br_sec["n"]) * lw
                                br_inner_r = -min(leave_j_br) * lw - f_cur_r
                                if br_inner_r < d_cur_r < main_edge_r:
                                    d_cur_r = sm_d[j_r]
                        sm_d[j_r] = d_cur_r
                        prev_t_r, prev_s_r = ts_grid[act_idx[j_r]], s_cur_r
                for idx_g, sg, dg in zip(act_idx, act_s, sm_d):
                    s_arr[idx_g] = sg
                    d_arr[idx_g] = dg
            kin_tracks.append({"id": kc["rid"], "vid": kc["vid"], "type": kc["type"], "back": kc["back"],
                               "free_path": False, "ts": ts_grid, "ss": s_arr, "ds": d_arr})
        if kin_tracks:
            enforce_replay_headway(kin_tracks, static_obstacles=static_obs)
        for kt_d in kin_tracks + free_tracks:
            ts_k, ss_k, ds_k = kt_d["ts"], kt_d["ss"], kt_d["ds"]
            act_k = [i for i in range(len(ts_k)) if ss_k[i] is not None and ds_k[i] is not None]
            vid, rid = kt_d["vid"], kt_d["id"]
            pts_ok = [(t_g, s_g, d_g) for t_g, s_g, d_g in zip(ts_k, ss_k, ds_k)
                      if s_g is not None and d_g is not None]
            if len(pts_ok) < 2:
                notes.append("%s: blocked outside road after headway adjustment, not replayed" % rid)
                agents.pop(vid, None)
                plan_agents.pop(vid, None)
                idmap.pop(rid, None)
                continue
            if corridors and _in_corridor([p[0] for p in pts_ok], [p[1] - s_ego0 for p in pts_ok],
                                          [p[2] - d_ego for p in pts_ok], corridors):
                # Before dropping a real vehicle that grazed a crash corridor, try shifting it cleanly along its own
                # lane (ahead/behind the crash sweep) or one lane outward (NEVER into ego's own lane).
                rescued_pts = None
                if not kt_d.get("free_path") and road.L >= 4:
                    nudge_cands = [
                        (10.0, 0.0), (-10.0, 0.0), (16.0, 0.0), (-16.0, 0.0),
                        (24.0, 0.0), (-24.0, 0.0), (34.0, 0.0), (-34.0, 0.0),
                        (46.0, 0.0), (-46.0, 0.0),
                        (0.0, lw), (0.0, -lw),
                        (12.0, lw), (12.0, -lw), (-12.0, lw), (-12.0, -lw),
                        (24.0, lw), (24.0, -lw), (-24.0, lw), (-24.0, -lw),
                    ]
                    other_tracks = [o for o in kin_tracks if o["vid"] != vid and o["vid"] in agents]
                    other_maps = [
                        (o, {round(t_, 2): (s_, d_) for t_, s_, d_ in zip(o["ts"], o["ss"], o["ds"])
                             if s_ is not None and d_ is not None})
                        for o in other_tracks
                    ]
                    hl_me = VEHICLE_HALF_LEN.get(kt_d["type"], 2.4)
                    for ds_sh, dd_sh in nudge_cands:
                        s0_cand = pts_ok[0][1] + ds_sh
                        if not (3.0 <= s0_cand <= road.end_s - 20.0):
                            continue
                        cand_pts = []
                        ok_c = True
                        for t_g, s_g, d_g in pts_ok:
                            sc_n = max(3.0, min(road.end_s, s_g + ds_sh))
                            cents_n = lane_centres(road, sc_n, oncoming=kt_d["back"])
                            dc_raw = d_g + dd_sh
                            if not cents_n or min(abs(dc_raw - c_) for c_ in cents_n) > 1.2:
                                ok_c = False
                                break
                            dc_n = min(cents_n, key=lambda c_: abs(c_ - dc_raw))
                            if abs(dc_n - d_ego) < 2.0:
                                ok_c = False
                                break
                            cand_pts.append((t_g, sc_n, dc_n))
                        if not ok_c or len(cand_pts) < 2:
                            continue
                        if _in_corridor([p[0] for p in cand_pts], [p[1] - s_ego0 for p in cand_pts],
                                        [p[2] - d_ego for p in cand_pts], corridors):
                            continue
                        # Verify spawn and timestamp-aligned trajectory clearance against static & other vehicles
                        clash = False
                        for st_s, st_d, st_t in static_obs:
                            need_st = hl_me + VEHICLE_HALF_LEN.get(st_t, 2.4) + 2.5
                            if any(abs(st_d - p[2]) < 2.3 and abs(p[1] - st_s) < need_st for p in cand_pts):
                                clash = True
                                break
                        if not clash:
                            for ot, ot_map in other_maps:
                                need_ot = hl_me + VEHICLE_HALF_LEN.get(ot["type"], 2.4) + 2.5
                                for p_c in cand_pts:
                                    op = ot_map.get(round(p_c[0], 2))
                                    if op is not None and abs(op[1] - p_c[2]) < 2.3 and abs(op[0] - p_c[1]) < need_ot:
                                        clash = True
                                        break
                                if clash:
                                    break
                        if not clash:
                            rescued_pts = cand_pts
                            for idx_u, p_u in zip(act_k, cand_pts):
                                ss_k[idx_u], ds_k[idx_u] = p_u[1], p_u[2]
                            break
                if rescued_pts is not None:
                    pts_ok = rescued_pts
                else:
                    notes.append("%s: in the way of a crash vehicle before the crash, not replayed" % rid)
                    agents.pop(vid, None)
                    plan_agents.pop(vid, None)
                    idmap.pop(rid, None)
                    continue
            xys = [road.frame.to_xy(p[1], p[2]) for p in pts_ok]
            _wrap = lambda a: ((a + 180.0) % 360.0) - 180.0
            kt_rows = []
            is_fp = bool(kt_d.get("free_path"))
            for j, (t_g, s_g, d_g) in enumerate(pts_ok):
                x_j, y_j = xys[j]
                if j + 1 < len(pts_ok):
                    dt_j = max(pts_ok[j + 1][0] - t_g, 1e-3)
                    dx_j, dy_j = xys[j + 1][0] - x_j, xys[j + 1][1] - y_j
                else:
                    dt_j = max(t_g - pts_ok[j - 1][0], 1e-3)
                    dx_j, dy_j = x_j - xys[j - 1][0], y_j - xys[j - 1][1]
                step_dist = math.hypot(dx_j, dy_j)
                spd_j = step_dist / dt_j
                h_road = road.lane_heading(s_g) + (180.0 if kt_d["back"] else 0.0)
                if is_fp:
                    if step_dist > 0.08:
                        h_des = math.degrees(math.atan2(dy_j, dx_j))
                    else:
                        h_des = kt_rows[-1][3] if kt_rows else h_road
                    max_yaw_rate = 65.0
                else:
                    if step_dist > 0.1:
                        h_raw = math.degrees(math.atan2(dy_j, dx_j))
                        dh_road = max(-18.0, min(18.0, _wrap(h_raw - h_road)))
                        blend = 1.0 if step_dist >= 0.4 else (step_dist - 0.1) / 0.3
                        h_des = h_road + blend * dh_road
                    else:
                        h_des = h_road
                    max_yaw_rate = 30.0
                if kt_rows:
                    dh = max(-max_yaw_rate * dt_j, min(max_yaw_rate * dt_j, _wrap(h_des - kt_rows[-1][3])))
                    h_j = _wrap(kt_rows[-1][3] + dh)
                else:
                    h_j = _wrap(h_des)
                kt_rows.append([round(t_g, 2), round(x_j, 2), round(y_j, 2), round(h_j, 1), round(spd_j, 2)])
            agents[vid]["x"], agents[vid]["y"], agents[vid]["heading"] = kt_rows[0][1], kt_rows[0][2], kt_rows[0][3]
            plan_agents[vid]["kinematic_track"] = kt_rows
            plan_agents[vid]["speed_kmh"] = round(kt_rows[0][4] * 3.6, 1)
            plan_agents[vid]["already_moving"] = bool(kt_rows[0][4] > 0.8)
    return notes


def _replay_crossroad_agents(replay, road, lane_idx, ego_start, agents, plan_agents, idmap,
                             corridors_2d=(), duration_s=15.0, t_event_s=None):
    """Replay measured dashcam vehicles on a crossroad map.
    Road-frame (s ahead of ego_start, d left of ego lane) maps to SUMO crossroad world coordinates
    (wx = ego_x - d, wy = ego_y0 + s), since ego drives northbound (+y, heading 90 deg)."""
    from agents.scene_spec import color_rgb

    notes = []
    ego_x, ego_y0 = float(ego_start[0]), float(ego_start[1])
    cx, cy = float(road.C[0]), float(road.C[1])
    lw = getattr(road, "W", W)
    arm_w = road.L * lw
    placed_xy = [
        (float(a["x"]), float(a["y"]), float((plan_agents.get(vid_) or {}).get("spawn_at_s") or 0.0),
         a.get("type", "car"), float(a.get("heading", 90.0)))
        for vid_, a in agents.items()
    ]
    n = len(agents) + 1
    _wrap = lambda a: ((a + 180.0) % 360.0) - 180.0
    cr_moving = []     # {"vid", "axis", "lane", "dir_s", "vtype", "pts": [(tg, wx, wy), ...]}
    cr_static = [
        (float(a["x"]), float(a["y"]), a.get("type", "car"))
        for vid_, a in agents.items() if (plan_agents.get(vid_) or {}).get("mode") == "static"
    ]

    def _overlaps_placed_cr(x_c, y_c, t_c, vt_c, h_c):
        """Oriented 2D vehicle footprint check so cars in adjacent 3.5 m lanes are never dropped as 'too close'."""
        hc_rad = math.radians(float(h_c))
        ch, sh = math.cos(hc_rad), math.sin(hc_rad)
        hl_c = VEHICLE_HALF_LEN.get(vt_c, 2.4)
        for px, py, pt, ptype, ph in placed_xy:
            if abs(t_c - pt) >= 1.5:
                continue
            dx, dy = x_c - px, y_c - py
            hl_p = VEHICLE_HALF_LEN.get(ptype, 2.4)
            need_long = hl_c + hl_p + 1.5
            if math.hypot(dx, dy) > need_long + 1.0:
                continue
            along = abs(dx * ch + dy * sh)
            across = abs(-dx * sh + dy * ch)
            if along < need_long and across < 2.15:
                return True
        return False

    def _in_corridor_2d(pts_txy):
        for entry in corridors_2d:
            if len(entry) == 6:
                t_lo, t_hi, fn_xy, h_deg, half_long, half_lat = entry
                hr = math.radians(float(h_deg))
                ch, sh = math.cos(hr), math.sin(hr)
                for tg, wx, wy in pts_txy:
                    if t_lo <= tg <= t_hi:
                        qx, qy = fn_xy(tg)
                        dx, dy = wx - qx, wy - qy
                        along = abs(dx * ch + dy * sh)
                        across = abs(-dx * sh + dy * ch)
                        if along < half_long and across < half_lat:
                            return True
            else:
                t_lo, t_hi, fn_xy, rad = entry
                for tg, wx, wy in pts_txy:
                    if t_lo <= tg <= t_hi:
                        qx, qy = fn_xy(tg)
                        if math.hypot(wx - qx, wy - qy) < rad:
                            return True
        return False

    def _snap_crossroad_static(wx, wy, kind):
        # Snap parked/queued vehicles onto valid north/south or east/west lanes outside the junction box
        if abs(wx - cx) <= arm_w + 2.5 and abs(wy - cy) > road.half_j - 2.0:
            if wx >= cx:
                ks = [road.northbound_x(k) for k in range(road.L)]
                best_x = min(ks, key=lambda xv: abs(xv - wx))
                best_y = min(wy, cy - road.half_j - 2.5) if wy < cy else max(wy, cy + road.half_j + 2.5)
                return best_x, best_y, 90.0
            ks = [road.southbound_x(k) for k in range(road.L)]
            best_x = min(ks, key=lambda xv: abs(xv - wx))
            best_y = max(wy, cy + road.half_j + 2.5) if wy > cy else min(wy, cy - road.half_j - 2.5)
            return best_x, best_y, -90.0
        if abs(wy - cy) <= arm_w + 2.5 and abs(wx - cx) > road.half_j - 2.0:
            if wy <= cy:
                ks = [road.eastbound_y(k) for k in range(road.L)]
                best_y = min(ks, key=lambda yv: abs(yv - wy))
                best_x = min(wx, cx - road.half_j - 2.5) if wx < cx else max(wx, cx + road.half_j + 2.5)
                return best_x, best_y, 0.0
            ks = [road.westbound_y(k) for k in range(road.L)]
            best_y = min(ks, key=lambda yv: abs(yv - wy))
            best_x = max(wx, cx + road.half_j + 2.5) if wx > cx else min(wx, cx - road.half_j - 2.5)
            return best_x, best_y, 180.0
        return None

    def _place_crossroad_static(r_obj, x0_s, y0_s, h0_s, vtype_s):
        nonlocal n
        # Nudge slightly along the lane if another waiting car already occupies the stop-line spot
        hr_s = math.radians(float(h0_s))
        fx_s, fy_s = math.cos(hr_s), math.sin(hr_s)
        chosen = None
        for shift in (0.0, -7.5, -15.0, 7.5, -22.5):
            xc = x0_s + fx_s * shift
            yc = y0_s + fy_s * shift
            if not (cx - 90.0 <= xc <= cx + 90.0 and cy - 90.0 <= yc <= cy + 90.0):
                continue
            # Keep stopped waiting cars strictly outside the central junction box
            if abs(xc - cx) < road.half_j + 1.5 and abs(yc - cy) < road.half_j + 1.5:
                continue
            if _in_corridor_2d([(k * 0.5, xc, yc) for k in range(int(duration_s * 2) + 1)]):
                continue
            if _overlaps_placed_cr(xc, yc, 0.0, vtype_s, h0_s):
                continue
            chosen = (xc, yc)
            break
        if chosen is None:
            return False
        xc, yc = chosen
        vid_s = "v%d" % n
        n += 1
        agents[vid_s] = {"type": vtype_s, "x": round(xc, 2), "y": round(yc, 2), "heading": h0_s}
        placed_xy.append((xc, yc, 0.0, vtype_s, h0_s))
        cr_static.append((xc, yc, vtype_s))
        idmap[r_obj["id"]] = vid_s
        pl_s = {"mode": "static", "replay": r_obj["id"]}
        if r_obj.get("color"):
            pl_s["color"] = color_rgb(r_obj["color"])
        plan_agents[vid_s] = pl_s
        return True

    for r in replay:
        path = [p for p in r["path"] if p[0] >= -0.5]
        if len(path) < 2:
            continue
        # Clip post-crash camera shake observations so crash-induced dashcam pitch/roll never makes
        # background crossroad vehicles suddenly U-turn or fly sideways onto sidewalks.
        if t_event_s is not None:
            pre_path = [p for p in path if float(p[0]) <= float(t_event_s) - 0.2]
            if len(pre_path) >= 2:
                path = pre_path
        ts = [float(p[0]) for p in path]
        xs = [ego_x - float(p[2]) for p in path]
        ys = [ego_y0 + float(p[1]) for p in path]
        vtype_r = r["type"] if r["type"] in VEHICLE_TYPES else "car"
        kind = r.get("kind", "same")

        # Keep inside crossroad map bounds
        if not (cx - 95.0 <= xs[0] <= cx + 95.0 and cy - 95.0 <= ys[0] <= cy + 95.0):
            notes.append("%s: outside crossroad map bounds, not replayed" % r["id"])
            continue
        if t_event_s is not None and ts[0] >= max(float(t_event_s) - 0.3, 3.0):
            notes.append("%s: post-event mid-road spawn (t=%.1f s), not replayed" % (r["id"], ts[0]))
            continue

        if kind == "parked":
            snapped = _snap_crossroad_static(xs[0], ys[0], kind)
            if snapped is None:
                notes.append("%s: parked off crossroad arms, not replayed" % r["id"])
                continue
            if not _place_crossroad_static(r, snapped[0], snapped[1], snapped[2], vtype_r):
                notes.append("%s: blocked or too close on crossroad, not replayed" % r["id"])
            continue

        # Snap EVERY moving crossroad vehicle cleanly onto a valid N/S or E/W arm lane so noisy flat-road
        # camera projection can never send cars drifting diagonally across lanes, sidewalks, or lawns.
        mx = sorted(xs)[len(xs) // 2]
        my = sorted(ys)[len(ys) // 2]
        dx_obs = xs[-1] - xs[0]
        dy_obs = ys[-1] - ys[0]
        dt_obs = max(ts[-1] - ts[0], 0.2)
        on_ns_arm = abs(mx - cx) <= arm_w + 3.0
        on_ew_arm = abs(my - cy) <= arm_w + 3.0 and abs(mx - cx) > road.half_j - 2.0

        lane_axis = None   # ("ns", x_lane, h_deg) or ("ew", y_lane, h_deg)
        if on_ew_arm and not on_ns_arm:
            # East or West cross-street arm
            if my <= cy:
                y_lane = min((road.eastbound_y(k) for k in range(road.L)), key=lambda v_: abs(v_ - my))
                h_lane = 0.0
                fwd_obs = dx_obs
            else:
                y_lane = min((road.westbound_y(k) for k in range(road.L)), key=lambda v_: abs(v_ - my))
                h_lane = 180.0
                fwd_obs = -dx_obs
            # Perpendicular depth-jitter on a waiting cross-street vehicle -> place as clean stopped waiting car
            if fwd_obs < 2.5 or abs(dy_obs) > 0.85 * max(abs(dx_obs), 0.1):
                snapped_w = _snap_crossroad_static(mx, my, "parked")
                if snapped_w is None or not _place_crossroad_static(r, snapped_w[0], snapped_w[1], snapped_w[2], vtype_r):
                    notes.append("%s: waiting cross-street car blocked, not replayed" % r["id"])
                continue
            lane_axis = ("ew", y_lane, h_lane)
        elif on_ns_arm:
            # North or South arm
            if dy_obs >= 2.0 or (abs(dy_obs) < 2.0 and mx >= cx):
                x_lane = min((road.northbound_x(k) for k in range(road.L)), key=lambda v_: abs(v_ - mx))
                h_lane = 90.0
                fwd_obs = dy_obs
            else:
                x_lane = min((road.southbound_x(k) for k in range(road.L)), key=lambda v_: abs(v_ - mx))
                h_lane = -90.0
                fwd_obs = -dy_obs
            if fwd_obs < 1.5:
                snapped_n = _snap_crossroad_static(mx, my, "parked")
                if snapped_n is None or not _place_crossroad_static(r, snapped_n[0], snapped_n[1], snapped_n[2], vtype_r):
                    notes.append("%s: stopped N/S car blocked, not replayed" % r["id"])
                continue
            lane_axis = ("ns", x_lane, h_lane)
        else:
            notes.append("%s: off crossroad arms, not replayed" % r["id"])
            continue

        axis_kind, lane_coord, h_lane = lane_axis
        v_lane = max(2.5, min(14.0, fwd_obs / dt_obs))
        dir_s = 1.0 if h_lane in (0.0, 90.0) else -1.0
        coord_obs0 = xs[0] if axis_kind == "ew" else ys[0]
        # Rule 1: EVERY crossroad vehicle spawns at t = 0.0 with a continuous path across [0.0, duration_s + 3.0].
        lo_lim, hi_lim = (cx - 90.0, cx + 90.0) if axis_kind == "ew" else (cy - 90.0, cy + 90.0)
        lo_exit, hi_exit = (cx - 94.0, cx + 94.0) if axis_kind == "ew" else (cy - 94.0, cy + 94.0)
        center_ax = cx if axis_kind == "ew" else cy
        v_app = v_lane
        coord_t0 = coord_obs0 - dir_s * v_lane * max(0.0, ts[0])
        if not (lo_lim <= coord_t0 <= hi_lim):
            c_clamp = max(lo_lim, min(hi_lim, coord_t0))
            v_try_cr = (coord_obs0 - c_clamp) * dir_s / max(ts[0], 0.25)
            if 0.5 <= v_try_cr <= 16.0:
                coord_t0 = c_clamp
                v_app = v_try_cr
            elif abs(coord_obs0 - center_ax) >= road.half_j + 2.0 and (t_event_s is None or ts[0] < max(float(t_event_s) - 0.5, 3.0)):
                coord_t0 = coord_obs0
                v_app = 0.0
            else:
                notes.append("%s: crossroad start outside arm bounds at t=0, not replayed" % r["id"])
                continue
        ts_grid = [round(0.2 * k, 2) for k in range(int(round((duration_s + 3.0) / 0.2)) + 1)]
        pts_txy = []
        for tg in ts_grid:
            if tg <= ts[0]:
                c_g = coord_t0 + dir_s * v_app * tg
            elif tg <= ts[-1]:
                raw_c = _interp(tg, ts, xs) if axis_kind == "ew" else _interp(tg, ts, ys)
                # Blend smoothed measured progress with monotonic forward lane speed (never reverse/jitter)
                lin_c = coord_obs0 + dir_s * v_lane * (tg - ts[0])
                c_g = 0.5 * raw_c + 0.5 * lin_c
                if pts_txy:
                    prev_c = pts_txy[-1][1] if axis_kind == "ew" else pts_txy[-1][2]
                    c_g = max(c_g, prev_c + 0.4 * 0.2) if dir_s > 0 else min(c_g, prev_c - 0.4 * 0.2)
            else:
                prev_c = pts_txy[-1][1] if (pts_txy and axis_kind == "ew") else (pts_txy[-1][2] if pts_txy else coord_obs0)
                c_g = prev_c + dir_s * v_lane * 0.2
            c_g = max(lo_exit, min(hi_exit, c_g))
            wx, wy = (c_g, lane_coord) if axis_kind == "ew" else (lane_coord, c_g)
            pts_txy.append((tg, wx, wy))
        if len(pts_txy) < 2:
            notes.append("%s: off crossroad arms, not replayed" % r["id"])
            continue
        if _in_corridor_2d(pts_txy):
            notes.append("%s: in the way of a crash vehicle on crossroad, not replayed" % r["id"])
            continue
        x0, y0 = pts_txy[0][1], pts_txy[0][2]
        if _overlaps_placed_cr(x0, y0, 0.0, vtype_r, h_lane):
            notes.append("%s: too close to existing crossroad actor at t=0, not replayed" % r["id"])
            continue
        kt_rows = []
        for j, (tg, wx, wy) in enumerate(pts_txy):
            if j + 1 < len(pts_txy):
                dt_j = max(pts_txy[j + 1][0] - tg, 1e-3)
                step_d = math.hypot(pts_txy[j + 1][1] - wx, pts_txy[j + 1][2] - wy)
            else:
                dt_j = max(tg - pts_txy[j - 1][0], 1e-3)
                step_d = math.hypot(wx - pts_txy[j - 1][1], wy - pts_txy[j - 1][2])
            spd_j = min(step_d / dt_j, 15.0)
            kt_rows.append([round(tg, 2), round(wx, 2), round(wy, 2), round(h_lane, 1), round(spd_j, 2)])
        vid = "v%d" % n
        n += 1
        agents[vid] = {"type": vtype_r, "x": kt_rows[0][1], "y": kt_rows[0][2], "heading": kt_rows[0][3]}
        placed_xy.append((kt_rows[0][1], kt_rows[0][2], 0.0, vtype_r, kt_rows[0][3]))
        idmap[r["id"]] = vid
        plan = {
            "mode": "drive",
            "speed_kmh": round(kt_rows[0][4] * 3.6, 1),
            "already_moving": bool(kt_rows[0][4] > 0.8),
            "avoid": False,
            "replay": r["id"],
            "kinematic_track": kt_rows,
        }
        if r.get("color"):
            plan["color"] = color_rgb(r["color"])
        plan_agents[vid] = plan
        cr_moving.append({"vid": vid, "axis": axis_kind, "lane": lane_coord, "dir_s": dir_s,
                          "h": h_lane, "vtype": vtype_r, "pts": list(pts_txy)})

    # Enforce same-lane headway across crossroad moving & static vehicles so trailing cars yield smoothly
    # instead of ghosting through slower/stopped vehicles ahead in the exact same lane.
    if cr_moving:
        by_lane = {}
        for m in cr_moving:
            by_lane.setdefault((m["axis"], round(m["lane"], 2), m["dir_s"]), []).append(m)
        for (ax_l, lane_c, ds_l), group in by_lane.items():
            # Sort front-to-back along travel direction so lead vehicle clamps first
            def _coord0(m_):
                return m_["pts"][0][1] if ax_l == "ew" else m_["pts"][0][2]
            group.sort(key=lambda m_: -ds_l * _coord0(m_))
            stat_in_lane = [
                (sx if ax_l == "ew" else sy, stype)
                for sx, sy, stype in cr_static
                if abs((sy if ax_l == "ew" else sx) - lane_c) < 1.8
            ]
            for gi, m in enumerate(group):
                hl_m = VEHICLE_HALF_LEN.get(m["vtype"], 2.4)
                # Static obstacles ahead of this car's start position in the same lane
                c0_m = _coord0(m)
                stat_ahead = [(sc, st) for sc, st in stat_in_lane if (sc - c0_m) * ds_l > 0.5]
                leads = group[:gi]
                lead_maps = [{round(p[0], 2): (p[1] if ax_l == "ew" else p[2]) for p in ld["pts"]} for ld in leads]
                new_pts = []
                prev_c = None
                for tg, wx, wy in m["pts"]:
                    cur_c = wx if ax_l == "ew" else wy
                    if prev_c is not None:
                        cur_c = max(cur_c, prev_c) if ds_l > 0 else min(cur_c, prev_c)
                    for sc, st in stat_ahead:
                        gap_min = hl_m + VEHICLE_HALF_LEN.get(st, 2.4) + 2.5
                        lim_c = sc - ds_l * gap_min
                        cur_c = min(cur_c, lim_c) if ds_l > 0 else max(cur_c, lim_c)
                    for ld, lmap in zip(leads, lead_maps):
                        lc = lmap.get(round(tg, 2))
                        if lc is None:
                            continue
                        gap_min = hl_m + VEHICLE_HALF_LEN.get(ld["vtype"], 2.4) + 2.5
                        lim_c = lc - ds_l * gap_min
                        cur_c = min(cur_c, lim_c) if ds_l > 0 else max(cur_c, lim_c)
                    if prev_c is not None:
                        cur_c = max(cur_c, prev_c) if ds_l > 0 else min(cur_c, prev_c)
                    prev_c = cur_c
                    new_pts.append((tg, cur_c, lane_c) if ax_l == "ew" else (tg, lane_c, cur_c))
                m["pts"] = new_pts
                kt_new = []
                for j, (tg, wx, wy) in enumerate(new_pts):
                    if j + 1 < len(new_pts):
                        dt_j = max(new_pts[j + 1][0] - tg, 1e-3)
                        step_d = math.hypot(new_pts[j + 1][1] - wx, new_pts[j + 1][2] - wy)
                    else:
                        dt_j = max(tg - new_pts[j - 1][0], 1e-3)
                        step_d = math.hypot(wx - new_pts[j - 1][1], wy - new_pts[j - 1][2])
                    kt_new.append([round(tg, 2), round(wx, 2), round(wy, 2), round(m["h"], 1), round(min(step_d / dt_j, 15.0), 2)])
                vid_m = m["vid"]
                agents[vid_m]["x"], agents[vid_m]["y"] = kt_new[0][1], kt_new[0][2]
                plan_agents[vid_m]["kinematic_track"] = kt_new
                plan_agents[vid_m]["speed_kmh"] = round(kt_new[0][4] * 3.6, 1)
    return notes


# ---------------------------------------------------------------------- global 2D OBB trajectory deconfliction
VEHICLE_HALF_WID = {
    "car": 0.95, "suv": 1.02, "pickup": 1.05, "van": 1.05, "minivan": 1.02,
    "truck": 1.25, "bus": 1.30, "motorcycle": 0.45, "bicycle": 0.40, "pedestrian": 0.40,
}


def obb_overlap_2d(pose_a, pose_b, margin_long=0.45, margin_lat=0.25):
    """Exact 2D Separating Axis Theorem (SAT) overlap test for two oriented vehicle bounding boxes.
    Each pose is `(x, y, heading_deg, half_len, half_wid[, z])`. Returns False if separated by >= 2.5 m vertically."""
    xa, ya, ha, hla, hwa = float(pose_a[0]), float(pose_a[1]), float(pose_a[2]), float(pose_a[3]), float(pose_a[4])
    xb, yb, hb, hlb, hwb = float(pose_b[0]), float(pose_b[1]), float(pose_b[2]), float(pose_b[3]), float(pose_b[4])
    za = float(pose_a[5]) if len(pose_a) > 5 else 0.0
    zb = float(pose_b[5]) if len(pose_b) > 5 else 0.0
    if abs(za - zb) >= 2.5:
        return False
    a_l, a_w = hla + float(margin_long), hwa + float(margin_lat)
    b_l, b_w = hlb + float(margin_long), hwb + float(margin_lat)
    dx, dy = xb - xa, yb - ya
    r_sum = math.hypot(a_l, a_w) + math.hypot(b_l, b_w)
    if dx * dx + dy * dy >= r_sum * r_sum:
        return False
    ra, rb = math.radians(ha), math.radians(hb)
    ca, sa = math.cos(ra), math.sin(ra)
    cb, sb = math.cos(rb), math.sin(rb)
    for ax, ay in ((ca, sa), (-sa, ca), (cb, sb), (-sb, cb)):
        dist = abs(dx * ax + dy * ay)
        proj_a = a_l * abs(ca * ax + sa * ay) + a_w * abs(-sa * ax + ca * ay)
        proj_b = b_l * abs(cb * ax + sb * ay) + b_w * abs(-sb * ax + cb * ay)
        if dist >= proj_a + proj_b:
            return False
    return True


def _branch_z_at(road, x, y):
    """Return approximate elevation (m) on a climbing diverging branch, else 0.0."""
    if road is None or road.kind != "straight" or road.frame is None:
        return 0.0
    bi = split_index(road)
    if bi is None:
        return 0.0
    b_sec = road.sections[bi]
    br = b_sec.get("branch") or {}
    rise_m = float(br.get("rise_m") or 0.0)
    if abs(rise_m) < 0.2:
        return 0.0
    s_b = float(b_sec["s0"])
    lw = getattr(road, "W", W)
    s_r, d_r = road.frame.to_sd(x, y)
    if s_r <= s_b:
        return 0.0
    br_left = br.get("side") == "left"
    br_edge = (-b_sec["m"] * lw) if br_left else (-(b_sec["m"] + b_sec["n"]) * lw)
    on_br = (d_r > br_edge + 0.5) if br_left else (d_r < br_edge - 0.5)
    if not on_br:
        return 0.0
    return rise_m * _smooth((s_r - s_b - RISE_START_M) / RISE_LEN_M)


def _sample_actor_poses(agents, plan_agents, road, t_grid, expect=None):
    """Sample `(x, y, heading_deg, half_len, half_wid, z)` for every actor at every `t in t_grid`."""
    _wrap = lambda a: ((a + 180.0) % 360.0) - 180.0
    crash_pair = (
        set(expect["actors"][:2])
        if (expect and expect.get("type") == "collision" and expect.get("time_s") is not None and len(expect.get("actors") or []) >= 2)
        else set()
    )
    t_crash_stop = (float(expect["time_s"]) + 0.5) if crash_pair else None

    def _speed_at(p_spec, t_eff):
        prof = p_spec.get("speed_profile")
        if prof:
            pts_t = [float(r[0]) for r in prof]
            pts_v = [float(r[1]) / 3.6 for r in prof]
            return max(0.0, _interp(t_eff, pts_t, pts_v))
        return max(0.0, float(p_spec.get("speed_kmh", 0.0)) / 3.6)

    def _travel_dist(p_spec, t_val, stop_override=None):
        trig = p_spec.get("start") or {}
        t_delay = float(trig.get("t", 0.0)) if trig.get("type") == "time" else 0.0
        stop_at = p_spec.get("stop_at_s")
        if stop_override is not None:
            stop_at = min(float(stop_at), float(stop_override)) if stop_at is not None else float(stop_override)
        t_eff = max(0.0, t_val - t_delay)
        if stop_at is not None:
            t_eff = min(t_eff, max(0.0, float(stop_at) - t_delay))
        if t_eff <= 0.0:
            return 0.0
        if p_spec.get("speed_profile"):
            n_sub = max(1, int(math.ceil(t_eff / 0.1)))
            dt_sub = t_eff / n_sub
            return sum(_speed_at(p_spec, t_delay + (k + 0.5) * dt_sub) * dt_sub for k in range(n_sub))
        return _speed_at(p_spec, t_val) * t_eff

    ego_id = "v1"
    ego_s_fn = None
    ego_stop_ov = t_crash_stop if ego_id in crash_pair else None
    if ego_id in agents and ego_id in plan_agents and road is not None and road.kind == "straight" and road.frame is not None:
        s_e0 = road.frame.to_sd(agents[ego_id]["x"], agents[ego_id]["y"])[0]
        pe = plan_agents[ego_id] or {}
        ego_s_fn = (lambda t_: s_e0 + _travel_dist(pe, t_, stop_override=ego_stop_ov)) if pe.get("mode") == "drive" else (lambda t_: s_e0)

    out = {}
    for aid, a in agents.items():
        p = plan_agents.get(aid) or {}
        if p.get("mode") == "skip":
            continue
        stop_ov = t_crash_stop if aid in crash_pair else None
        vtype = a.get("type", "car")
        hl = VEHICLE_HALF_LEN.get(vtype, 2.4)
        hw = VEHICLE_HALF_WID.get(vtype, 0.95)
        x0, y0, h0 = float(a["x"]), float(a["y"]), float(a["heading"])
        kt = p.get("kinematic_track")
        poses = []
        if kt and len(kt) >= 1:
            kt_t = [float(r[0]) for r in kt]
            for tg in t_grid:
                if tg <= kt_t[0]:
                    x, y, h = float(kt[0][1]), float(kt[0][2]), float(kt[0][3])
                elif tg >= kt_t[-1]:
                    x, y, h = float(kt[-1][1]), float(kt[-1][2]), float(kt[-1][3])
                else:
                    lo, hi = 0, len(kt) - 1
                    while hi - lo > 1:
                        mid = (lo + hi) // 2
                        if kt_t[mid] <= tg:
                            lo = mid
                        else:
                            hi = mid
                    f = (tg - kt_t[lo]) / max(kt_t[hi] - kt_t[lo], 1e-6)
                    x = float(kt[lo][1]) + f * (float(kt[hi][1]) - float(kt[lo][1]))
                    y = float(kt[lo][2]) + f * (float(kt[hi][2]) - float(kt[lo][2]))
                    dh = _wrap(float(kt[hi][3]) - float(kt[lo][3]))
                    h = _wrap(float(kt[lo][3]) + f * dh)
                poses.append((x, y, h, hl, hw, _branch_z_at(road, x, y)))
        elif p.get("mode") == "static":
            z0 = _branch_z_at(road, x0, y0)
            poses = [(x0, y0, h0, hl, hw, z0)] * len(t_grid)
        elif p.get("intercept") and road is not None and road.kind == "straight" and road.frame is not None and ego_s_fn is not None:
            ic = p["intercept"]
            s_ic0 = road.frame.to_sd(x0, y0)[0]
            t_ev = float(ic.get("t_event_s", 5.0))
            lead_s = float(ic.get("lead_s", 1.4))
            d_src, d_dst = float(ic["lane_src_d"]), float(ic["lane_dst_d"])
            t_lc0 = max(0.0, t_ev - lead_s)
            vc = ic.get("cruise_speed_ms")
            lo_m = float(ic.get("long_offset_m", 1.0))
            for tg in t_grid:
                t_u = min(tg, stop_ov) if stop_ov is not None else tg
                sg = (s_ic0 + float(vc) * t_u) if vc is not None else (ego_s_fn(t_u) + lo_m)
                sg = max(1.0, min(road.length - 1.0, sg))
                f_lc = _smooth((t_u - t_lc0) / max(lead_s, 0.4)) if t_u > t_lc0 else 0.0
                dg = d_src + (d_dst - d_src) * f_lc
                x, y = road.frame.to_xy(sg, dg)
                h = road.lane_heading(sg)
                poses.append((x, y, h, hl, hw, _branch_z_at(road, x, y)))
        elif p.get("polyline") and len(p["polyline"]) >= 2:
            poly = [(float(pt[0]), float(pt[1])) for pt in p["polyline"]]
            cum = [0.0]
            for pa_, pb_ in zip(poly, poly[1:]):
                cum.append(cum[-1] + math.hypot(pb_[0] - pa_[0], pb_[1] - pa_[1]))
            total_l = cum[-1]
            for tg in t_grid:
                dist = min(_travel_dist(p, tg, stop_override=stop_ov), total_l)
                lo, hi = 0, len(cum) - 1
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if cum[mid] <= dist:
                        lo = mid
                    else:
                        hi = mid
                seg = max(cum[hi] - cum[lo], 1e-6)
                f = max(0.0, min(1.0, (dist - cum[lo]) / seg))
                x = poly[lo][0] + f * (poly[hi][0] - poly[lo][0])
                y = poly[lo][1] + f * (poly[hi][1] - poly[lo][1])
                dx_, dy_ = poly[hi][0] - poly[lo][0], poly[hi][1] - poly[lo][1]
                h = math.degrees(math.atan2(dy_, dx_)) if math.hypot(dx_, dy_) > 1e-3 else h0
                poses.append((x, y, h, hl, hw, _branch_z_at(road, x, y)))
        elif p.get("mode") in ("drive", "walk") and p.get("path"):
            dest = (float(p["path"][-1][0]), float(p["path"][-1][1]))
            if road is not None and road.kind == "straight" and road.frame is not None and p.get("mode") == "drive":
                s0_a, d0_a = road.frame.to_sd(x0, y0)
                s_dest, _ = road.frame.to_sd(dest[0], dest[1])
                dir_a = 1.0 if s_dest >= s0_a else -1.0
                max_trav = abs(s_dest - s0_a)
                for tg in t_grid:
                    trav = min(_travel_dist(p, tg, stop_override=stop_ov), max_trav)
                    sg = max(1.0, min(road.length - 1.0, s0_a + dir_a * trav))
                    x, y = road.frame.to_xy(sg, d0_a)
                    h = road.lane_heading(sg) + (180.0 if dir_a < 0 else 0.0)
                    poses.append((x, y, h, hl, hw, _branch_z_at(road, x, y)))
            else:
                dx_, dy_ = dest[0] - x0, dest[1] - y0
                dist_tot = math.hypot(dx_, dy_)
                ux, uy = (dx_ / dist_tot, dy_ / dist_tot) if dist_tot > 1e-4 else (math.cos(math.radians(h0)), math.sin(math.radians(h0)))
                h_use = math.degrees(math.atan2(uy, ux)) if dist_tot > 1e-4 else h0
                v_walk = float(p.get("speed_ms", 1.4)) if p.get("mode") == "walk" else None
                trig = p.get("start") or {}
                t_delay = float(trig.get("t", 0.0)) if trig.get("type") == "time" else 0.0
                for tg in t_grid:
                    trav = min(v_walk * max(0.0, tg - t_delay), dist_tot) if v_walk is not None else min(_travel_dist(p, tg, stop_override=stop_ov), dist_tot)
                    x, y = x0 + ux * trav, y0 + uy * trav
                    poses.append((x, y, h_use, hl, hw, 0.0))
        else:
            poses = [(x0, y0, h0, hl, hw, _branch_z_at(road, x0, y0))] * len(t_grid)
        out[aid] = poses
    return out


def check_plan_conflicts(agents, plan_agents, expect=None, road=None, duration_s=None, dt=0.2,
                         margin_long=0.45, margin_lat=0.25):
    """Check every non-expected actor pair across `[0.0, duration_s]` for 2D OBB intersections.
    Returns list of `{"a": aid, "b": bid, "t": t_first, "dist_m": d}` dicts (empty == conflict-free)."""
    if not agents or len(agents) < 2:
        return []
    t_max = float(duration_s) if duration_s is not None else 15.0
    for p in (plan_agents or {}).values():
        kt = (p or {}).get("kinematic_track")
        if kt:
            t_max = max(t_max, float(kt[-1][0]))
    t_grid = [round(dt * k, 2) for k in range(int(round(t_max / dt)) + 1)]
    expected_pair = (
        frozenset(expect["actors"][:2])
        if (expect and expect.get("type") == "collision" and len(expect.get("actors") or []) >= 2)
        else frozenset()
    )
    poses_by_id = _sample_actor_poses(agents, plan_agents, road, t_grid, expect=expect)
    aids = sorted(poses_by_id.keys())
    conflicts = []
    for i in range(len(aids)):
        aid = aids[i]
        pa_list = poses_by_id[aid]
        ta_type = (agents.get(aid) or {}).get("type", "car")
        for j in range(i + 1, len(aids)):
            bid = aids[j]
            if frozenset((aid, bid)) == expected_pair:
                continue
            tb_type = (agents.get(bid) or {}).get("type", "car")
            if ta_type == "pedestrian" and tb_type == "pedestrian":
                continue
            pb_list = poses_by_id[bid]
            for k, tg in enumerate(t_grid):
                if obb_overlap_2d(pa_list[k], pb_list[k], margin_long=margin_long, margin_lat=margin_lat):
                    d_c = math.hypot(pa_list[k][0] - pb_list[k][0], pa_list[k][1] - pb_list[k][1])
                    conflicts.append({"a": aid, "b": bid, "t": tg, "dist_m": round(d_c, 2)})
                    break
    return conflicts


def deconflict_all_trajectories(agents, plan_agents, idmap, expect, road, duration_s, notes):
    """Enforce Rule 2 across ALL actors in the built scenario before writing files:
    no two vehicles may intersect/overlap at any t in [0, duration_s] unless they are the designated
    expected collision pair.

    Never deletes ego (`v1`) or event actors (`expect["actors"]`) or non-replay scripted actors.
    For crossroad perpendicular conflicts inside the junction box, tries holding the lower-priority
    replay car at the stop line until clear before falling back to removing the conflicting replay car."""
    protected = {"v1"}
    if expect and expect.get("actors"):
        protected.update(expect["actors"])

    def _priority(aid):
        if aid in protected:
            return (0, 0)
        p = plan_agents.get(aid) or {}
        if not p.get("replay"):
            return (1, 0)
        if p.get("mode") == "static":
            return (2, 0)
        kt = p.get("kinematic_track") or []
        # Longer moving tracks / earlier actors have higher priority than shorter tracks
        return (3, -len(kt), aid)

    def _try_crossroad_yield(loser, winner, t_conflict):
        if road is None or road.kind != "crossroad":
            return False
        pl = plan_agents.get(loser) or {}
        kt = pl.get("kinematic_track")
        if not kt or len(kt) < 3:
            return False
        cx, cy = float(road.C[0]), float(road.C[1])
        half_j = float(road.half_j)
        # Determine axis and travel direction from first/last points
        dx_tot = float(kt[-1][1]) - float(kt[0][1])
        dy_tot = float(kt[-1][2]) - float(kt[0][2])
        if abs(dx_tot) < 1.0 and abs(dy_tot) < 1.0:
            return False
        is_ew = abs(dx_tot) >= abs(dy_tot)
        dir_s = 1.0 if (dx_tot if is_ew else dy_tot) >= 0.0 else -1.0
        center = cx if is_ew else cy
        c0 = float(kt[0][1]) if is_ew else float(kt[0][2])
        stop_c = center - dir_s * (half_j + 3.5)
        # Only yield if the car actually starts BEFORE the stop line and crosses into the junction
        if (stop_c - c0) * dir_s < 1.0:
            return False
        # Hold the vehicle at/before stop_c for the rest of the scenario (clean waiting car at red/yield line)
        new_kt = []
        stopped = False
        for row in kt:
            tg, wx, wy, h_d, spd = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4])
            c_cur = wx if is_ew else wy
            if not stopped and (c_cur - stop_c) * dir_s >= 0.0:
                stopped = True
            if stopped:
                c_use = stop_c
                spd_use = 0.0
            else:
                c_use = c_cur
                spd_use = spd
            nx, ny = (round(c_use, 2), round(wy, 2)) if is_ew else (round(wx, 2), round(c_use, 2))
            new_kt.append([round(tg, 2), nx, ny, round(h_d, 1), round(spd_use, 2)])
        old_kt = pl["kinematic_track"]
        pl["kinematic_track"] = new_kt
        still = [c for c in check_plan_conflicts(agents, plan_agents, expect=expect, road=road, duration_s=duration_s)
                 if c["a"] == loser or c["b"] == loser]
        if not still:
            pl["speed_kmh"] = round(new_kt[0][4] * 3.6, 1)
            notes.append("%s: yielded at crossroad stop line to avoid intersecting %s at t=%.1f s"
                         % (pl.get("replay") or loser, winner, t_conflict))
            return True
        pl["kinematic_track"] = old_kt
        return False

    def _try_straight_shift(loser, winner, t_conflict):
        if road is None or road.kind != "straight":
            return False
        pl = plan_agents.get(loser) or {}
        kt = pl.get("kinematic_track")
        if not kt or len(kt) < 2:
            return False
        sd_orig = [road.frame.to_sd(float(r[1]), float(r[2])) for r in kt]
        s_min_o, s_max_o = min(p[0] for p in sd_orig), max(p[0] for p in sd_orig)
        is_back_l = sd_orig[-1][0] < sd_orig[0][0] - 1.0
        old_kt = pl["kinematic_track"]
        old_ag = dict(agents[loser])
        for ds_sh in (10.0, -10.0, 18.0, -18.0, 26.0, -26.0, 36.0, -36.0, 48.0, -48.0):
            if not (3.0 <= sd_orig[0][0] + ds_sh <= road.end_s - 20.0):
                continue
            new_kt = []
            ok_sh = True
            for row, (s_o, d_o) in zip(kt, sd_orig):
                sn = max(3.0, min(road.end_s, s_o + ds_sh))
                cents_s = lane_centres(road, sn, oncoming=is_back_l)
                if not cents_s or min(abs(d_o - c_) for c_ in cents_s) > 1.5:
                    ok_sh = False
                    break
                dn = min(cents_s, key=lambda c_: abs(c_ - d_o))
                xn, yn = road.frame.to_xy(sn, dn)
                hn = road.lane_heading(sn) + (180.0 if is_back_l else 0.0)
                new_kt.append([row[0], round(xn, 2), round(yn, 2), round(hn, 1), row[4]])
            if not ok_sh:
                continue
            pl["kinematic_track"] = new_kt
            agents[loser]["x"] = new_kt[0][1]
            agents[loser]["y"] = new_kt[0][2]
            agents[loser]["heading"] = new_kt[0][3]
            still = [c for c in check_plan_conflicts(agents, plan_agents, expect=expect, road=road, duration_s=duration_s)
                     if c["a"] == loser or c["b"] == loser]
            if not still:
                notes.append("%s: shifted %+.0f m along lane to avoid intersecting %s at t=%.1f s"
                             % (pl.get("replay") or loser, ds_sh, winner, t_conflict))
                return True
        pl["kinematic_track"] = old_kt
        agents[loser].update(old_ag)
        return False

    yielded = set()
    for _ in range(max(len(agents), 1) + 4):
        conflicts = check_plan_conflicts(agents, plan_agents, expect=expect, road=road, duration_s=duration_s)
        rep_conflicts = [
            c for c in conflicts
            if (plan_agents.get(c["a"]) or {}).get("replay") or (plan_agents.get(c["b"]) or {}).get("replay")
        ]
        if not rep_conflicts:
            break
        c0 = rep_conflicts[0]
        a_id, b_id, t_c = c0["a"], c0["b"], c0["t"]
        if _priority(a_id) <= _priority(b_id):
            winner, loser = a_id, b_id
        else:
            winner, loser = b_id, a_id
        if not (plan_agents.get(loser) or {}).get("replay"):
            winner, loser = loser, winner
        if not (plan_agents.get(loser) or {}).get("replay"):
            break
        if loser not in yielded and _try_crossroad_yield(loser, winner, t_c):
            yielded.add(loser)
            continue
        if loser not in yielded and _try_straight_shift(loser, winner, t_c):
            yielded.add(loser)
            continue
        rid = (plan_agents.get(loser) or {}).get("replay")
        agents.pop(loser, None)
        plan_agents.pop(loser, None)
        if rid:
            idmap.pop(rid, None)
        notes.append("%s: trajectory conflicted with %s at t=%.1f s, removed to guarantee non-intersection"
                     % (rid or loser, winner, t_c))
    return notes


# ----------------------------------------------------------------------------------------- the builder
def _road_with_profile(spec, road, s_ego0, d_event, ev_actor, min_length=None):
    """Straight road whose lane count follows spec.road.lane_profile (distances from the ego start, agents/lane_profile.py).
    Returns (road, ego lane index k, note). The ego lane is the measured one (counted from the left) when it exists at the start;
    a car that merges into the ego lane needs its source lane beside the ego car at the start and at the event."""
    prof = spec["road"]["lane_profile"]
    big = 1e9
    secs = [{"s0": s_ego0 + (sc["d0"] if sc["d0"] is not None else -big), "s1": s_ego0 + (sc["d1"] if sc["d1"] is not None else big),
             "n": int(sc["n"]), "m": int(sc.get("m", 0)), **({"branch": dict(sc["branch"])} if sc.get("branch") else {})}
            for sc in prof]
    lw_spec = spec["road"].get("lane_width_m")
    new = Road("straight", spec["road"]["lanes_per_direction"], spec["road"].get("centerline"), spec["road"].get("one_way", False), min_length=min_length, lane_width=lw_spec)
    secs = [sc for sc in secs if sc["s1"] > 1.0 and sc["s0"] < new.length - 1.0]
    # Defensive geometric invariant: after a diverging branch, the continuing road cannot regrow lanes into the branch side.
    bi_p = next((i for i in range(1, len(secs)) if secs[i].get("branch")), None)
    if bi_p is not None:
        b_s = secs[bi_p]
        b_sd = b_s["branch"].get("side")
        for sc in secs[bi_p + 1:]:
            if b_sd == "left" and sc["m"] < b_s["m"]:
                cut = b_s["m"] - sc["m"]
                sc["m"] = b_s["m"]
                sc["n"] = max(1, sc["n"] - cut)
            elif b_sd == "right":
                r_lim = b_s["m"] + b_s["n"]
                if sc["m"] >= r_lim:
                    sc["m"] = max(0, r_lim - 1)
                    sc["n"] = 1
                elif sc["m"] + sc["n"] > r_lim:
                    sc["n"] = max(1, r_lim - sc["m"])
        mi = bi_p
        while mi + 1 < len(secs):
            if not secs[mi + 1].get("branch") and secs[mi]["n"] == secs[mi + 1]["n"] and secs[mi]["m"] == secs[mi + 1]["m"]:
                secs[mi]["s1"] = secs[mi + 1]["s1"]
                secs.pop(mi + 1)
            else:
                mi += 1
    if len(secs) < 2:
        return road, (0 if spec["ego"]["lane"] == "right" or road.L == 1 else road.L - 1), \
            "lane profile: the count does not change on the simulated stretch"
    lo = min(sc["m"] for sc in secs)
    for sc in secs:
        sc["m"] -= lo
    new = Road("straight", spec["road"]["lanes_per_direction"], spec["road"].get("centerline"), spec["road"].get("one_way", False), secs, min_length=min_length, lane_width=lw_spec)
    ks = new.lanes_at(s_ego0)
    idx = spec["ego"].get("lane_index")
    k = new.L - 1 - (idx - lo) if idx is not None else None
    if k not in ks:
        k = min(ks) if spec["ego"]["lane"] == "right" or len(ks) == 1 else max(ks)
    if ev_actor is not None and (ev_actor["relation"] == "beside" or ev_actor["behavior"] == "cutting_in"):
        step = 1 if ev_actor["lane"] != "right" else -1
        ok = [q for q in ks if new.has_lane(s_ego0, q + step) and new.has_lane(s_ego0 + d_event, q + step) and new.has_lane(s_ego0 + d_event, q)]
        if not ok:
            has_branch = any(sc.get("branch") for sc in secs)
            ev_sec = new.section(s_ego0 + d_event)
            # When the profile contains a diverging branch (or has >= 2 lanes at the event and only section 0 lacked the
            # source lane due to a narrow start), repair the section widths so the diverging road is preserved instead of
            # discarding the entire lane_profile.
            if has_branch or ev_sec["n"] >= 2:
                repaired = [dict(sc) for sc in secs]
                ev_idx = next((i for i, sc in enumerate(repaired) if (s_ego0 + d_event) < sc["s1"]), len(repaired) - 1)
                if repaired[ev_idx]["n"] < 2:
                    # Widen post-split ego road to 2 lanes on the non-branch side so the cut-in fits alongside the fork
                    b_i = next((i for i, sc in enumerate(repaired) if sc.get("branch")), None)
                    b_side = repaired[b_i]["branch"]["side"] if b_i is not None else ("right" if step > 0 else "left")
                    for sc in repaired[ev_idx:]:
                        if sc["n"] < 2:
                            if b_side == "left":
                                sc["n"] = 2
                            else:
                                sc["m"] = max(0, sc["m"] - (2 - sc["n"]))
                                sc["n"] = 2
                # Ensure section 0 covers the event section's lanes so both ego and the cutting car have lanes from s_ego0
                e_m, e_end = repaired[ev_idx]["m"], repaired[ev_idx]["m"] + repaired[ev_idx]["n"]
                s0_m = min(repaired[0]["m"], e_m)
                s0_end = max(repaired[0]["m"] + repaired[0]["n"], e_end)
                if s0_end - s0_m <= 6:
                    repaired[0]["m"], repaired[0]["n"] = s0_m, s0_end - s0_m
                lo_r = min(sc["m"] for sc in repaired)
                for sc in repaired:
                    sc["m"] -= lo_r
                if max(sc["m"] + sc["n"] for sc in repaired) <= 6:
                    cand = Road("straight", spec["road"]["lanes_per_direction"], spec["road"].get("centerline"),
                                spec["road"].get("one_way", False), repaired, min_length=min_length, lane_width=lw_spec)
                    ks_r = cand.lanes_at(s_ego0)
                    ok_r = [q for q in ks_r if cand.has_lane(s_ego0, q + step) and cand.has_lane(s_ego0 + d_event, q + step) and cand.has_lane(s_ego0 + d_event, q)]
                    if ok_r:
                        new, ks, ok = cand, ks_r, ok_r
                        k = new.L - 1 - (idx - lo_r) if idx is not None else None
                        if k not in ks:
                            k = min(ks) if spec["ego"]["lane"] == "right" or len(ks) == 1 else max(ks)
        if not ok:                      # the crash matters more than the lane count: keep the road the crash needs
            return road, (0 if spec["ego"]["lane"] == "right" or road.L == 1 else road.L - 1), \
                "lane profile dropped: no lane on the %s of the ego car for %s's merge at the event" % (
                    "left" if step > 0 else "right", ev_actor["id"])
        lane_off = max(1, int(((ev_actor.get("measured") or {}).get("lane_offset")) or 1))
        if lane_off >= 2:
            ok_multi = [q for q in ok if new.has_lane(s_ego0, q + step * lane_off) and new.has_lane(s_ego0 + d_event, q + step * lane_off)]
            if ok_multi:
                ok = ok_multi
        if k not in ok:
            k = min(ok, key=lambda q: abs(q - k))
    note = "lane profile: %s lanes along the road, ego in lane %d of %d from the left at the start" % (
        " -> ".join("%d" % sc["n"] if i == 0 else "%d (from %.0f m)" % (sc["n"], sc["s0"] - s_ego0) for i, sc in enumerate(new.sections)),
        new.L - k - new.section(s_ego0)["m"], len(ks))
    return new, k, note


def _estimate_polyline_arrival_s(pts_xy, speed_profile, target_idx, v_init_ms=None):
    """Estimate the realistic CARLA RouteFollower travel time (s) from pts_xy[0] to pts_xy[target_idx],
    accounting for RouteFollower's 15-waypoint curvature lookahead (A_LAT=3.0 m/s^2) and accel/decel limits."""
    if not pts_xy or target_idx <= 0:
        return 0.0
    n = len(pts_xy)
    tgt = min(int(target_idx), n - 1)
    A_LAT, ACC, DEC = 3.0, 3.0, 3.5

    def _prof_v(t_):
        if not speed_profile:
            return float(v_init_ms or 6.0)
        if t_ <= speed_profile[0][0]:
            return float(speed_profile[0][1]) / 3.6
        for (t0, v0), (t1, v1) in zip(speed_profile, speed_profile[1:]):
            if t_ <= t1:
                return (float(v0) + (float(v1) - float(v0)) * (t_ - t0) / max(t1 - t0, 1e-6)) / 3.6
        return float(speed_profile[-1][1]) / 3.6

    def _curve_v(idx_i):
        end = min(idx_i + 15, n - 2)
        worst = 0.0
        for k in range(idx_i, end):
            ax, ay = pts_xy[k]
            bx, by = pts_xy[k + 1]
            cx, cy = pts_xy[k + 2]
            h1 = math.atan2(by - ay, bx - ax)
            h2 = math.atan2(cy - by, cx - bx)
            dh = abs((h2 - h1 + math.pi) % (2.0 * math.pi) - math.pi)
            ds = 0.5 * (math.hypot(bx - ax, by - ay) + math.hypot(cx - bx, cy - by))
            worst = max(worst, dh / max(ds, 0.5))
        return max(3.0, math.sqrt(A_LAT / worst)) if worst > 1e-3 else 1e9

    spd = float(v_init_ms) if v_init_ms is not None else _prof_v(0.0)
    t_acc = 0.0
    for i in range(tgt):
        seg = math.hypot(pts_xy[i + 1][0] - pts_xy[i][0], pts_xy[i + 1][1] - pts_xy[i][1])
        if seg <= 1e-4:
            continue
        rem = seg
        while rem > 1e-4:
            dt_step = 0.05
            v_des = min(_prof_v(t_acc), _curve_v(i))
            if v_des < spd:
                spd = max(v_des, spd - DEC * dt_step)
            else:
                spd = min(v_des, spd + ACC * dt_step)
            spd = max(spd, 2.0)
            step_d = spd * dt_step
            if step_d >= rem:
                t_acc += rem / spd
                rem = 0.0
            else:
                t_acc += dt_step
                rem -= step_d
    return t_acc


def build(spec, out_dir, scene_id="video_interpreter_0000_split"):
    os.makedirs(out_dir, exist_ok=True)
    notes = []
    ego = spec["ego"]
    event = spec["event"]
    v_e = ego["speed_kmh"] / 3.6
    actors = spec["actors"]
    # several actors given at (almost) the same place would overlap: keep a spacing of 9 m within the same lane and direction
    groups = {}
    for a in actors:                                   # an actor beside/merging occupies its lane at the ego position
        if a["relation"] == "beside" or a["behavior"] == "cutting_in":
            groups[("ahead", "right" if a["lane"] == "right" else "left")] = 1.0
    for a in sorted(actors, key=lambda a: a["distance_m"]):
        key = (a["relation"], a["lane"])
        if a["relation"] in ("ahead", "behind", "oncoming"):
            last = groups.get(key)
            # Stopped adjacent-lane intersection queues sit bumper-to-bumper (~6.3 m center-to-center) rather than 9 m apart
            min_sp_a = 6.3 if (spec["road"]["type"] == "crossroad" and a.get("behavior") == "stopped" and a.get("lane") != "same") else 9.0
            if last is not None and a["distance_m"] < last + min_sp_a:
                a["distance_m"] = last + min_sp_a
            groups[key] = a["distance_m"]
    ev_actor = next((a for a in actors if a["id"] == event.get("actor_id")), None) if event["type"] != "none" else None
    ev2 = next((a for a in actors if a["id"] == event.get("actor2_id")), None) if ev_actor is not None else None
    third_party = ev_actor is not None and ev2 is not None and ev2 is not ev_actor
    straight_tp_cross = (
        third_party
        and spec["road"]["type"] == "straight"
        and ev_actor["relation"] in ("cross_left", "cross_right")
        and ev2["relation"] in ("behind", "beside")
    )
    straight_tp_ltap = (
        straight_tp_cross
        and not spec["road"].get("one_way", False)
        and ev_actor["relation"] == "cross_left"
        and ev_actor.get("behavior") == "turning_left"
    )
    crossroad_tp_straight = (
        third_party
        and spec["road"]["type"] == "crossroad"
        and ev_actor["relation"] in ("cross_left", "cross_right")
        and ev2["relation"] in ("behind", "beside")
    )
    agg_dt = float(event["aggressor_time_offset_s"]) if event.get("aggressor_time_offset_s") is not None else None
    agg_long_m = float(event["aggressor_long_offset_m"]) if event.get("aggressor_long_offset_m") is not None else None
    t_shift = float(event.get("time_shift_s") or 0.0)
    t_ev_meas = ((ev_actor.get("measured") or {}).get("t_event_s")) if (ev_actor is not None and not third_party) else None
    if t_ev_meas is not None:
        T = min(max(float(t_ev_meas), 3.0), 12.0)
    else:
        T = min(max(event["time_s"], 3.0), 8.0) if ev_actor is not None else 6.0       # simulated time of the event
    if spec.get("ego_s_start") is not None:
        s_ego0_est = float(spec["ego_s_start"])
    elif straight_tp_cross:
        v_c2_est = max(ev2["speed_kmh"] / 3.6, 1.0)
        if straight_tp_ltap:
            t_c2_need = 6.2 + max(t_shift, 0.0) + max(-(agg_dt or 0.0), 0.0)
            s_ego0_est = max(65.0, round(v_c2_est * t_c2_need + 12.0, 1))
        elif agg_dt is not None or abs(t_shift) > 1e-6:
            t_c2_need = 3.2 + max(t_shift, 0.0) + max(-(agg_dt or 0.0), 0.0)
            s_ego0_est = max(65.0, round(v_c2_est * t_c2_need + 10.0, 1))
        else:
            s_ego0_est = 65.0
    elif agg_long_m is not None and agg_long_m < -5.0:
        s_ego0_est = max(S_START, round(abs(agg_long_m) + 10.0, 1))
    else:
        s_ego0_est = S_START
    min_len = _required_road_length(spec, s_ego0_est, v_e, T)
    lw_spec = spec["road"].get("lane_width_m")
    road = Road(spec["road"]["type"], spec["road"]["lanes_per_direction"], spec["road"].get("centerline"), spec["road"].get("one_way", False), min_length=min_len, lane_width=lw_spec)
    lane_idx = 0 if ego["lane"] == "right" or road.L == 1 else road.L - 1
    if (straight_tp_cross or crossroad_tp_straight) and road.L < 2:
        road = Road(spec["road"]["type"], 2, spec["road"].get("centerline"), spec["road"].get("one_way", False), min_length=min_len, lane_width=lw_spec)
        lane_idx = 0 if ego["lane"] == "right" else road.L - 1
    if road.kind == "straight" and spec["road"].get("lane_profile") and not (third_party and not straight_tp_cross):
        s_ego0 = s_ego0_est
        ego_trav_est = _ego_travel({"mode": "static" if ego["behavior"] == "stopped" else "drive",
                                    "speed_profile": ego.get("speed_profile")}, v_e)(T)
        road, lane_idx, pnote = _road_with_profile(spec, road, s_ego0, ego_trav_est, ev_actor, min_length=min_len)
        notes.append(pnote)
    if third_party and not straight_tp_cross and not crossroad_tp_straight:
        # the crash is between two other road users: they meet in the junction while the ego car passes by
        if spec["road"]["type"] == "straight":
            notes.append("third-party crash needs a junction: road changed to crossroad")
            road = Road("crossroad", spec["road"]["lanes_per_direction"], lane_width=lw_spec)
        ev_actor.update({"relation": "cross_left", "behavior": "driving", "type": ev_actor["type"] if ev_actor["type"] != "pedestrian" else "car"})
        ev2.update({"relation": "cross_right", "behavior": "turning_left", "type": ev2["type"] if ev2["type"] != "pedestrian" else "car"})
    has_straight_cross = (road.kind == "straight" and (straight_tp_cross or (not third_party and any(
        a["relation"] in ("cross_left", "cross_right") and a["type"] != "pedestrian" for a in actors))))
    shoulder_m = 6.0 if has_straight_cross else SHOULDER_M
    net = write_net(road, out_dir, scene_id, spec["road"]["traffic_signals"])      # first: netconvert may shift the road frame
    tr = spec.get("traffic") or {}
    agents, plan_agents = {}, {}             # id -> {type, x, y, heading}; id -> plan spec
    expect = None

    # ---- ego geometry ---------------------------------------------------------------------------------
    s_ego = s_ego0_est
    if road.kind == "straight":
        heading = road.lane_heading(s_ego)
        end_pt = road.end_point(lane_idx)
    else:
        ego_x = road.northbound_x(lane_idx)
        heading = 90.0
        along = lambda p: p[1]
        ego_xy = None
        end_pt = [ego_x, road.C[1] + 90.0]

    stop_behaviours = ego["behavior"] in ("slow_to_stop", "stopped")
    miss_needs_avoid = (
        event["type"] == "miss"
        and ev_actor is not None
        and (
            ev_actor["relation"] == "ahead"
            or ((ev_actor["relation"] == "beside" or ev_actor["behavior"] == "cutting_in") and (agg_long_m or 0.0) > 3.0)
        )
    )
    plan_ego = {"mode": "drive", "speed_kmh": ego["speed_kmh"], "already_moving": ego["speed_kmh"] > 3 and ego["behavior"] != "stopped",
                "avoid": ev_actor is None or event["type"] == "near_miss" or third_party or miss_needs_avoid}
    if ev_actor is not None and (ev_actor["relation"] == "beside" or ev_actor["behavior"] == "cutting_in"):
        if not miss_needs_avoid:
            plan_ego["avoid"] = False

    # conflict point with the event actor (for crossing actors on a crossroad)
    conflict = None
    if ev_actor is not None and road.kind == "crossroad" and ev_actor["relation"] in ("cross_left", "cross_right") \
            and ev_actor["type"] != "pedestrian" and not crossroad_tp_straight:
        ay = road.eastbound_y(0) if ev_actor["relation"] == "cross_left" else road.westbound_y(0)
        conflict = (ego_x, ay)
    elif ev_actor is not None and ev_actor["type"] == "pedestrian":
        conflict = None

    # ---- ego start and path ---------------------------------------------------------------------------
    if road.kind == "crossroad":
        if crossroad_tp_straight and ego["behavior"] == "stopped":
            y0 = road.C[1] - road.half_j - 4.0
            plan_ego = {"mode": "static"}
            t_ego_conflict = T
        elif stop_behaviours:
            # the ego car stops short of the conflict point (collision: close enough for contact, near miss: a bit further)
            gap = {"collision": 1.5, "near_miss": 4.0}.get(event["type"], 8.0) if conflict else (road.half_j + 2.0)
            stop_y = (conflict[1] - gap) if conflict else (road.C[1] - road.half_j - 2.0)
            brake_dist = v_e * v_e / (2 * 3.0)
            d_start = brake_dist + 14.0 if v_e > 3 else 14.0
            y0 = stop_y - d_start
            if ego["behavior"] != "stopped" or v_e > 3:
                plan_ego["path"] = [[ego_x, stop_y]]
            else:
                plan_ego["path"] = [[ego_x, stop_y + 6.0]]
                y0 = stop_y
            plan_ego["avoid"] = False
            t_ego_conflict = T
        else:
            if conflict:
                T_eff = min(T, 95.0 / max(v_e, 1.0))          # the ego car reaches the conflict point at the event time
                y0 = conflict[1] - v_e * T_eff
                t_ego_conflict = T_eff
            elif spec.get("variant") and ev_actor is not None and (ev_actor["relation"] == "beside" or ev_actor["behavior"] == "cutting_in"):
                y0 = road.C[1] - 90.0
                t_ego_conflict = T
            else:
                y0 = road.C[1] - 45.0
                t_ego_conflict = T
            plan_ego["path"] = [end_pt]
            if ego["behavior"] == "turn_left":
                plan_ego["path"] = [[road.C[0] - 60.0, road.C[1] + road.off(1 if road.L > 1 else 0)]]
            elif ego["behavior"] == "turn_right":
                plan_ego["path"] = [[road.C[0] + 60.0, road.C[1] - road.off(0)]]
        y0 = max(y0, road.C[1] - 95.0)
        if not stop_behaviours and conflict is not None and not third_party:
            t_ego_conflict = (conflict[1] - y0) / max(v_e, 1.0)
        agents["v1"] = {"type": ego["type"], "x": ego_x, "y": y0, "heading": 90.0}
    else:
        x0, y0 = road.lane_point(s_ego, lane_idx)
        plan_ego["path"] = [end_pt]
        t_ego_conflict = T
        agents["v1"] = {"type": ego["type"], "x": x0, "y": y0, "heading": road.lane_heading(s_ego)}
        if (straight_tp_cross or spec.get("ego_s_start") is not None) and ego["behavior"] == "stopped":
            plan_ego = {"mode": "static"}
        elif stop_behaviours:
            stop_s = s_ego + v_e * v_e / (2 * 3.0) + 6.0
            plan_ego["path"] = [list(road.lane_point(stop_s, lane_idx))]
            plan_ego["avoid"] = False
    if ego.get("color"):
        plan_ego["color"] = ego["color"]
    if ego.get("speed_profile") and plan_ego.get("mode") == "drive":
        plan_ego["speed_profile"] = ego["speed_profile"]          # the ego speed the video overlay printed, in sim time
    plan_agents["v1"] = plan_ego
    ego_start = (agents["v1"]["x"], agents["v1"]["y"])
    # Rule 3: Never invent synthetic traffic actors when measured video replay tracks are present.
    if any(tr.get(k, 0) for k in TRAFFIC_LANES) and not spec.get("replay"):
        if road.kind == "straight":
            extra, tnotes = traffic_actors(tr, ego["speed_kmh"], T, lane_idx, road, actors, s_ego0=s_ego)
        else:
            extra, tnotes = crossroad_traffic_actors(tr, ego["speed_kmh"], lane_idx, road, actors, ego_start[1])
        actors = actors + extra
        notes += tnotes

    # ---- other actors ---------------------------------------------------------------------------------
    idmap = {}
    n_cross = 0
    placed_bg_s = {}
    placed_adj_y = {}
    tp_cross_s = (s_ego + min(max(ev_actor["distance_m"], 6.5), 11.0)) if straight_tp_cross else None
    tp_k2 = (max(lane_idx - 1, 0) if ev2["lane"] == "right" else min(lane_idx + 1, road.L - 1)) if (straight_tp_cross or crossroad_tp_straight) else None
    if straight_tp_cross:
        tp_k2 = road.clamp_lane(tp_cross_s, tp_k2)
    tp_t_cross = None
    tp_t_c2 = None
    tp_c1_delay = 0.0
    tp_ltap_sd = None
    tp_ltap_prof = None
    if straight_tp_cross:
        d_left_tp = (0.0 if road.one_way else road.Lw * W) + shoulder_m - 1.5
        d_right_tp = road.right_edge_d(tp_cross_s) - (shoulder_m - 1.5)
        d_start_tp = d_left_tp if ev_actor["relation"] == "cross_left" else d_right_tp
        d_conf_tp = lane_offset(road.L, tp_k2)
        if straight_tp_ltap:
            # Oncoming Left-Turn Across Path (LTAP): start driving normally in the inner oncoming lane
            # (d = +0.5*W, westbound) for 10 m, then execute a smooth 90-degree cubic-Bezier left turn
            # across both eastbound lanes through (tp_cross_s, d_conf_tp) and onto the right shoulder.
            d_opp = 0.5 * W
            r_turn = 11.0
            l_straight = 10.0
            s_turn = tp_cross_s + r_turn
            s_start_ltap = s_turn + l_straight
            # Segment 1: straight oncoming approach
            seg1 = [(s_start_ltap - 2.0 * j, d_opp) for j in range(int(l_straight / 2.0))]
            # Segment 2: smooth cubic Bezier from (s_turn, d_opp) heading (-1,0) to (tp_cross_s, d_conf_tp) heading (0,-1)
            p0 = (s_turn, d_opp)
            p1 = (tp_cross_s + 5.5, d_opp)
            p2 = (tp_cross_s, d_opp - 0.55 * (d_opp - d_conf_tp))
            p3 = (tp_cross_s, d_conf_tp)
            n_arc = 10
            seg2 = []
            for j in range(n_arc + 1):
                u = j / n_arc
                um = 1.0 - u
                sb = um**3 * p0[0] + 3 * um**2 * u * p1[0] + 3 * um * u**2 * p2[0] + u**3 * p3[0]
                db = um**3 * p0[1] + 3 * um**2 * u * p1[1] + 3 * um * u**2 * p2[1] + u**3 * p3[1]
                seg2.append((sb, db))
            # Segment 3: continue cleanly past the conflict point onto the right shoulder
            n_exit = max(int(abs(d_right_tp - d_conf_tp) / 2.0), 3)
            seg3 = [(tp_cross_s, d_conf_tp + (d_right_tp - d_conf_tp) * j / n_exit) for j in range(1, n_exit + 1)]
            tp_ltap_sd = seg1 + seg2 + seg3
            v_turn = max(ev_actor["speed_kmh"] / 3.6, 4.5)
            v_app = max(v_turn * 1.45, 30.0 / 3.6)
            arc_len = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(seg2, seg2[1:]))
            t_seg1_est = l_straight / v_app
            t_seg2_est = arc_len / max(v_turn, 3.0)
            tp_ltap_prof = [
                [0.0, round(v_app * 3.6, 1)],
                [round(max(t_seg1_est - 0.2, 0.2), 2), round(v_app * 3.6, 1)],
                [round(t_seg1_est + 0.55 * t_seg2_est, 2), round(v_turn * 3.6, 1)],
                [round(t_seg1_est + t_seg2_est + 4.0, 2), round(v_turn * 3.6, 1)],
            ]
            # Predict exact arrival at (tp_cross_s, d_conf_tp) under CARLA RouteFollower's curve_speed() limit
            # so c2 arrives at the conflict point simultaneously instead of 2+ seconds early.
            ltap_xy_est = [road.frame.to_xy(sb, db) for sb, db in tp_ltap_sd]
            tp_t_cross = _estimate_polyline_arrival_s(ltap_xy_est, tp_ltap_prof, len(seg1) + len(seg2) - 1, v_init_ms=v_app)
            tp_ltap_prof[-1][0] = round(tp_t_cross + 3.5, 2)
        else:
            tp_t_cross = abs(d_start_tp - d_conf_tp) / max(ev_actor["speed_kmh"] / 3.6, 1.0)
        if agg_dt is None and abs(t_shift) < 1e-6:
            tp_t_c2 = tp_t_cross
            tp_c1_delay = 0.0
        else:
            dt_tp = float(agg_dt or 0.0)
            tp_t_c2 = max(tp_t_cross + t_shift, 1.8)
            t_c1_tp = tp_t_c2 + dt_tp
            if t_c1_tp < tp_t_cross:
                shift_up = tp_t_cross - t_c1_tp
                t_c1_tp = tp_t_cross
                tp_t_c2 += shift_up
            tp_c1_delay = max(0.0, t_c1_tp - tp_t_cross)
    cr_tp_ay = cr_tp_px = cr_tp_t_c2 = cr_tp_t_c1 = None
    if crossroad_tp_straight:
        left_cr = ev_actor["relation"] == "cross_left"
        cr_tp_ay = road.eastbound_y(0) if left_cr else road.westbound_y(0)
        cr_tp_px = road.northbound_x(tp_k2)
        v_c2_cr = max(ev2["speed_kmh"] / 3.6, 1.0)
        max_t_c2 = (cr_tp_ay - (road.C[1] - 95.0)) / v_c2_cr
        cr_tp_t_c2 = max(1.8, min(T, max_t_c2))
        cr_tp_t_c1 = max(1.0, cr_tp_t_c2 + float(agg_dt or 0.0))
    for n, a in enumerate(actors, start=2):
        vid = "v%d" % n
        idmap[a["id"]] = vid
        is_ev = a is ev_actor
        v_a = a["speed_kmh"] / 3.6
        beh = a["behavior"]
        spec_p = None
        lane_k = lane_idx if a["lane"] == "same" else (min(lane_idx + 1, road.L - 1) if a["lane"] == "left" else max(lane_idx - 1, 0))
        if a["type"] == "pedestrian":
            # crosses the ego path ahead of the ego car, from the side given by the relation
            side = 1.0 if a["relation"] != "cross_right" else -1.0
            ped_dist = a["distance_m"]
            if is_ev and agg_dt is not None and agg_dt < 0.0 and ego["behavior"] == "cruise" and v_e > 1.0:
                min_walk_t = (road.L * W + 1.5) / 1.4
                ped_dist = max(ped_dist, v_e * (min_walk_t - agg_dt + 0.5))
            if road.kind == "straight":
                ps = min(s_ego + ped_dist, road.end_s - 10.0)
                y_edge = road.L * W + 1.5
                start, dest = road.frame.to_xy(ps, -side * y_edge), road.frame.to_xy(ps, side * y_edge)
                agents[vid] = {"type": "pedestrian", "x": start[0], "y": start[1], "heading": road.lane_heading(ps) + 90.0 * side}
                walk = abs(lane_offset(road.L, lane_idx) - (-side * y_edge))
            else:
                py = min(ego_start[1] + ped_dist, road.C[1] + 85.0)
                x_edge = road.L * W + 1.5
                start, dest = (ego_x - side * x_edge, py), (ego_x + side * x_edge, py)
                agents[vid] = {"type": "pedestrian", "x": start[0], "y": start[1], "heading": 0.0 if side > 0 else 180.0}
                walk = abs(ego_x - start[0])
            speed = 1.4
            t_ped_at_lane = walk / speed
            t_arrive = (ped_dist / max(v_e, 1.0)) if ego["behavior"] == "cruise" else T
            if is_ev and agg_dt is not None:
                t_arrive += agg_dt
            elif event["type"] == "near_miss" and is_ev:
                t_arrive += 1.0
            spec_p = {"mode": "walk", "speed_ms": speed, "path": [list(dest)],
                      "start": {"type": "time", "t": round(max(t_arrive - t_ped_at_lane, 0.0), 2)}}
        elif a["relation"] == "beside" or beh == "cutting_in":
            # a vehicle in the neighbouring (or outer) lane that changes into the ego lane (side contact or close pass)
            left = a["lane"] != "right"
            meas = a.get("measured") if isinstance(a.get("measured"), dict) else None
            lane_off = max(1, int(meas.get("lane_offset", 1))) if meas else 1
            k_src = lane_idx
            d_check = _ego_travel(plan_ego, v_e)(T)
            for off in range(lane_off, 0, -1):
                kc = min(lane_idx + off, road.L - 1) if left else max(lane_idx - off, 0)
                if kc == lane_idx:
                    continue
                if road.kind == "straight" and not (road.has_lane(s_ego, kc) and road.has_lane(s_ego + d_check, kc)):
                    continue
                k_src = kc
                break
            if k_src == lane_idx:
                notes.append("%s: the road has no neighbouring lane, placed ahead in the ego lane" % a["id"])
                if road.kind == "straight":
                    sn = s_ego + max(a["distance_m"], 15.0)
                    agents[vid] = {"type": a["type"], "x": road.lane_point(sn, lane_idx)[0], "y": road.lane_point(sn, lane_idx)[1],
                                   "heading": road.lane_heading(sn)}
                else:
                    agents[vid] = {"type": a["type"], "x": road.northbound_x(lane_idx), "y": ego_start[1] + max(a["distance_m"], 15.0), "heading": 90.0}
                spec_p = {"mode": "static"}
            else:
                v = v_e if v_e > 2.0 else max(v_a, 3.0)
                if road.kind == "straight":
                    lane_pt = lambda k, s_: road.lane_point(s_ego + s_, k)
                    end_s = road.end_s - s_ego
                    blend = lambda s_, f: road.frame.to_xy(s_ego + s_, lane_offset(road.L, k_src) + (lane_offset(road.L, lane_idx) - lane_offset(road.L, k_src)) * f)
                    head = road.lane_heading(s_ego)
                else:
                    lane_pt = lambda k, s_: (road.northbound_x(k), ego_start[1] + s_)
                    end_s = road.C[1] + 90.0 - ego_start[1]
                    blend = lambda s_, f: (road.northbound_x(k_src) + (road.northbound_x(lane_idx) - road.northbound_x(k_src)) * f, ego_start[1] + s_)
                    head = 90.0
                lead = {"collision": 1.4, "near_miss": 0.6, "miss": 1.4}.get(event["type"], 0.0) if is_ev else 0.0
                t_start = max(T - lead, 0.8) if is_ev else 2.0          # the lane change begins this long after the start
                dur = 2.4                                                # and takes this long
                s0 = 1.0                                                 # starts alongside the ego car, 1 m ahead of its centre
                if is_ev and road.kind == "straight":
                    # closed loop: the motion runner steers this car from the live ego position (agents/intercept.py)
                    lanes_crossed = abs(k_src - lane_idx)
                    has_long_shift = agg_long_m is not None
                    side_strike = bool(isinstance(meas, dict) and meas.get("side_strike") and event["type"] == "collision" and not has_long_shift)
                    long_off = float(agg_long_m) if has_long_shift else (-1.2 if side_strike else 1.0)
                    s0 = long_off
                    cruise_ms = None
                    head_i = head
                    if isinstance(meas, dict) and meas.get("overtake") and not (has_long_shift and long_off > 3.0):
                        v_c = max(float(meas.get("speed_kmh", 20.0)) / 3.6, 5.0)
                        if v_e > 6.0:
                            v_c = min(v_c, 0.85 * v_e)
                        lead = {"collision": 2.0, "near_miss": 1.0, "miss": 1.8}.get(event["type"], lead)
                        s_ev = _ego_travel(plan_ego, v_e)(T)
                        s0_cand = max(1.0, min(s_ev + long_off - v_c * T, road.end_s - s_ego - 20.0))
                        if road.has_lane(s_ego + s0_cand, k_src):
                            s0, v = s0_cand, v_c
                            cruise_ms = round(v_c, 2)
                            head_i = road.lane_heading(s_ego + s0)
                    elif has_long_shift and long_off > 3.0:
                        v = max(v_e, v_a, 6.0)
                        head_i = road.lane_heading(s_ego + s0)
                    elif has_long_shift and long_off < -3.0:
                        head_i = road.lane_heading(max(3.0, s_ego + s0))
                    if lanes_crossed >= 2:
                        lead = round(lead + 0.5 * (lanes_crossed - 1), 2)
                    x_i, y_i = lane_pt(k_src, s0)
                    agents[vid] = {"type": a["type"], "x": x_i, "y": y_i, "heading": head_i}
                    d_src, d_dst = lane_offset(road.L, k_src), lane_offset(road.L, lane_idx)
                    if has_long_shift and abs(long_off) >= 4.0:
                        aim = 0.0
                    elif event["type"] == "collision":
                        aim = 0.0
                    elif event["type"] == "miss":
                        aim = 3.2 if d_src > d_dst else -3.2
                    else:
                        aim = 2.6 if d_src > d_dst else -2.6            # a near miss keeps a 0.6 m gap
                    icp_d = {"kind": "cut_in", "target": "v1", "lead_s": lead, "aim_offset_m": aim, "t_event_s": round(T, 2),
                             "lane_src_d": d_src, "lane_dst_d": d_dst}
                    if cruise_ms is not None:
                        icp_d["cruise_speed_ms"] = cruise_ms
                    if lanes_crossed >= 2:
                        icp_d["max_lateral_speed_ms"] = 3.2
                    if side_strike:
                        icp_d["long_offset_m"] = long_off
                        icp_d["side_strike"] = True
                    elif has_long_shift:
                        icp_d["long_offset_m"] = round(long_off, 2)
                    spec_p = {"mode": "drive", "speed_kmh": round(v * 3.6, 1), "already_moving": True, "avoid": False,
                              "intercept": icp_d}
                else:
                    if is_ev and agg_long_m is not None:
                        s0 = max(float(agg_long_m), -(ego_start[1] - (road.C[1] - 95.0)) + 2.0) if road.kind == "crossroad" else float(agg_long_m)
                    s_ls = s0 + v * t_start
                    pts = [lane_pt(k_src, s_) for s_ in [s0 + 2.0 * j for j in range(int((s_ls - s0) / 2.0) + 1)]]
                    n_lc = 8
                    for j in range(1, n_lc + 1):
                        f = j / n_lc
                        f = f * f * (3 - 2 * f)                              # smooth lateral movement
                        pts.append(blend(s_ls + v * dur * j / n_lc, f))
                    s_c = s_ls + v * dur
                    while s_c < end_s:
                        s_c += 4.0
                        k_c = road.clamp_lane(s_ego + min(s_c, end_s), lane_idx) if road.kind == "straight" else lane_idx
                        pts.append(lane_pt(k_c, min(s_c, end_s)))
                    agents[vid] = {"type": a["type"], "x": pts[0][0], "y": pts[0][1], "heading": head}
                    spec_p = {"mode": "drive", "speed_kmh": round(v * 3.6, 1), "already_moving": True, "avoid": False,
                              "polyline": [[round(x, 2), round(y, 2)] for x, y in pts]}
        elif road.kind == "straight":
            rel = a["relation"]
            if straight_tp_cross and a is ev2:
                s_c2 = max(tp_cross_s - max(v_a, 1.0) * tp_t_c2, 5.0)
                agents[vid] = {"type": a["type"], "x": road.lane_point(s_c2, tp_k2)[0], "y": road.lane_point(s_c2, tp_k2)[1],
                               "heading": road.lane_heading(s_c2)}
                spec_p = {"mode": "drive", "speed_kmh": a["speed_kmh"], "already_moving": True, "avoid": False,
                          "path": [road.end_point(tp_k2)]}
            elif rel in ("cross_left", "cross_right"):
                if straight_tp_ltap and a is ev_actor and tp_ltap_sd:
                    pts = [road.frame.to_xy(sb, db) for sb, db in tp_ltap_sd]
                    head_a = road.lane_heading(tp_ltap_sd[0][0]) + 180.0
                    agents[vid] = {"type": a["type"], "x": pts[0][0], "y": pts[0][1], "heading": head_a}
                    v0_ltap = tp_ltap_prof[0][1] if tp_ltap_prof else a["speed_kmh"]
                    spec_p = {"mode": "drive", "speed_kmh": v0_ltap, "already_moving": True, "avoid": False,
                              "polyline": [[round(x, 2), round(y, 2)] for x, y in pts]}
                    if tp_ltap_prof:
                        prof_use = [[round(pt[0] + tp_c1_delay, 2), pt[1]] for pt in tp_ltap_prof]
                        spec_p["speed_profile"] = prof_use
                    if tp_c1_delay > 0.05:
                        spec_p["start"] = {"type": "time", "t": round(tp_c1_delay, 2)}
                else:
                    left = rel == "cross_left"
                    d_left = (0.0 if road.one_way else road.Lw * W) + shoulder_m - 1.5
                    ps = None
                    cross_delay = 0.0
                    for _ in range(2 if road.varying else 1):      # the right edge (where the car starts or ends) depends on ps
                        d_right = (road.right_edge_d(ps) if ps is not None else -road.L * W) - (shoulder_m - 1.5)
                        d_start, d_end = (d_left, d_right) if left else (d_right, d_left)
                        if straight_tp_cross and a is ev_actor:
                            ps = tp_cross_s
                            cross_delay = tp_c1_delay
                        elif is_ev and event["type"] != "none" and not stop_behaviours:
                            d_ego = lane_offset(road.L, lane_idx)
                            t_cross = abs(d_start - d_ego) / max(v_a, 1.0)
                            if agg_dt is None and abs(t_shift) < 1e-6:
                                t_ego_conflict = t_cross + (1.0 if event["type"] == "near_miss" else 0.0)
                                cross_delay = 0.0
                            else:
                                dt_c = float(agg_dt or 0.0)
                                t_ego_conflict = max(T, t_cross - dt_c, 1.8)
                                cross_delay = max(0.0, t_ego_conflict + dt_c - t_cross)
                            ego_d_c = _ego_travel(plan_ego, v_e)(t_ego_conflict) if plan_ego.get("speed_profile") else (v_e * t_ego_conflict)
                            ps = min(s_ego + ego_d_c, road.end_s - 20.0)
                        else:
                            ps = s_ego + max(a["distance_m"], 15.0) + 12.0 * n_cross
                    n_cross += 1
                    n_pts = max(int(abs(d_end - d_start) / 2.0), 4)
                    pts = [road.frame.to_xy(ps, d_start + (d_end - d_start) * j / n_pts) for j in range(n_pts + 1)]
                    head_a = road.lane_heading(ps) + (-90.0 if left else 90.0)
                    agents[vid] = {"type": a["type"], "x": pts[0][0], "y": pts[0][1], "heading": head_a}
                    if beh == "stopped" or v_a < 1.0:
                        spec_p = {"mode": "static"}
                    else:
                        spec_p = {"mode": "drive", "speed_kmh": a["speed_kmh"], "already_moving": True, "avoid": False,
                                  "polyline": [[round(x, 2), round(y, 2)] for x, y in pts]}
                        if cross_delay > 0.05:
                            spec_p["start"] = {"type": "time", "t": round(cross_delay, 2)}
            elif rel == "ahead":
                gapd = a["distance_m"]
                if is_ev and event["type"] != "none":
                    close = (v_e - (v_a if beh not in ("stopped",) else 0.0))
                    if beh == "braking":
                        close = v_e
                    if event["type"] == "miss":
                        extra_gap = 26.0 + 4.0 * abs(float(agg_dt or 0.0))
                        gapd = max(close * T + extra_gap, 28.0)
                    elif event["type"] == "near_miss":
                        extra_gap = 12.0 + (4.0 * abs(float(agg_dt)) if agg_dt is not None else 0.0)
                        gapd = max(close * T + extra_gap, 14.0)
                    else:
                        gapd = max(close * T + CAR_LEN, 8.0)
                    if close <= 0.5:
                        notes.append("%s: event cannot happen, the actor is not slower than the ego car" % a["id"])
                sa = s_ego + gapd
                if not road.has_lane(sa, lane_k):
                    lane_k = road.clamp_lane(sa, lane_k)
                if straight_tp_cross and not is_ev:
                    if lane_k == lane_idx:
                        sa = max(sa, tp_cross_s + (11.5 if straight_tp_ltap else 8.5))
                    elif lane_k == tp_k2:
                        sa = max(sa, tp_cross_s + (25.0 if beh == "stopped" else 15.0))
                elif not straight_tp_cross and not is_ev:
                    if ev_actor is not None and ((a["lane"] == "same" and beh == "driving") or (
                            a["lane"] != "same" and ev_actor["relation"] == "beside" and a["lane"] == ev_actor["lane"])):
                        sa = max(sa, s_ego + max(v_e - v_a, 0.0) * (T + 2.0) + 15.0)
                    while any(abs(sa - ps0) < 9.0 for ps0 in placed_bg_s.get(lane_k, [])):
                        sa += 9.0
                    placed_bg_s.setdefault(lane_k, []).append(sa)
                sa = min(sa, road.end_s)
                lane_k = road.clamp_lane(sa, lane_k)
                agents[vid] = {"type": a["type"], "x": road.lane_point(sa, lane_k)[0], "y": road.lane_point(sa, lane_k)[1],
                               "heading": road.lane_heading(sa)}
                if beh in ("stopped",) or v_a < 1.0:
                    spec_p = {"mode": "static"}
                else:
                    spec_p = {"mode": "drive", "speed_kmh": a["speed_kmh"], "already_moving": True, "avoid": False,
                              "path": [road.end_point(lane_k)]}
                    if beh == "braking":
                        stop_t = max(T - 1.5, 1.0)
                        if is_ev and event["type"] == "miss":
                            spec_p["stop_at_s"] = round(stop_t + max(abs(float(agg_dt or 2.0)), 1.5), 2)
                        else:
                            spec_p["stop_at_s"] = round(stop_t, 2)
                            if is_ev:       # closed loop: brake when the ego car is about 2 s away, whichever comes first
                                spec_p["brake_trigger"] = {"who": "v1", "ttc_s": 2.0}
            elif rel == "behind":
                sb = s_ego - max(a["distance_m"], 10.0)
                if sb < 3.0:
                    notes.append("%s: no room behind the ego car, actor dropped" % a["id"])
                    continue
                lane_k = road.clamp_lane(sb, lane_k)
                agents[vid] = {"type": a["type"], "x": road.lane_point(sb, lane_k)[0], "y": road.lane_point(sb, lane_k)[1],
                               "heading": road.lane_heading(sb)}
                spec_p = {"mode": "drive", "speed_kmh": a["speed_kmh"], "already_moving": True, "avoid": True,
                          "path": [road.end_point(lane_k)]}
            else:       # oncoming
                so = s_ego + a["distance_m"] + v_a * 2
                if straight_tp_cross:
                    so = max(so, tp_cross_s + 55.0)
                so = min(so, road.end_s)
                agents[vid] = {"type": a["type"], "x": road.opposite_lane_point(so, lane_k)[0], "y": road.opposite_lane_point(so, lane_k)[1],
                               "heading": road.lane_heading(so) + 180.0}
                spec_p = {"mode": "drive", "speed_kmh": a["speed_kmh"], "already_moving": True, "avoid": False,
                          "path": [list(road.opposite_lane_point(10.0, lane_k))]}
        else:   # crossroad
            rel = a["relation"]
            if crossroad_tp_straight and a is ev2:
                y_c2 = max(road.C[1] - 95.0, cr_tp_ay - max(v_a, 1.0) * cr_tp_t_c2)
                agents[vid] = {"type": a["type"], "x": cr_tp_px, "y": y_c2, "heading": 90.0}
                spec_p = {"mode": "drive", "speed_kmh": a["speed_kmh"], "already_moving": True, "avoid": False,
                          "path": [[cr_tp_px, road.C[1] + 90.0]]}
            elif rel == "ahead":
                gapd = a["distance_m"]
                if is_ev and event["type"] != "none":
                    close = v_e - (0.0 if beh == "stopped" else (0.0 if beh == "braking" else v_a))
                    if event["type"] == "miss":
                        gapd = max(close * T + 26.0 + 4.0 * abs(float(agg_dt or 0.0)), 28.0)
                    elif event["type"] == "near_miss":
                        gapd = max(close * T + 12.0 + (4.0 * abs(float(agg_dt)) if agg_dt is not None else 0.0), 14.0)
                    else:
                        gapd = max(close * T + CAR_LEN, 8.0)
                y = ego_start[1] + gapd
                y = min(y, road.C[1] + 90.0)
                if not is_ev and beh == "stopped" and a["lane"] != "same":
                    cur_hl_q = VEHICLE_HALF_LEN.get(a["type"], 2.4)
                    prev_q = placed_adj_y.get(lane_k) or []
                    if a["id"].startswith("t"):
                        # Preserve synthetic crossroad_traffic_actors slots (7.5 m apart), avoiding overlap with any occluder
                        y = min(y, road.C[1] - road.half_j - 3.0)
                        while any(abs(y - py) < 7.0 for py, _ in prev_q):
                            y -= 7.5
                    else:
                        # Pack measured/occluder adjacent-lane crossroad queue cars tightly behind the stop line
                        # (~1.5 m bumper gap) instead of leaving giant 13+ m holes in the waiting queue.
                        y_stop_q = road.C[1] - road.half_j - 2.5
                        if not prev_q:
                            y = y_stop_q if (a.get("occluder") and abs(y_stop_q - y) <= 12.0) else min(y, y_stop_q)
                        else:
                            last_y_q, last_hl_q = min(prev_q, key=lambda item: item[0])
                            gap_cc = last_hl_q + cur_hl_q + 1.5
                            y = last_y_q - gap_cc
                    placed_adj_y.setdefault(lane_k, []).append((y, cur_hl_q))
                elif not is_ev and not third_party and not stop_behaviours and conflict is not None and beh == "driving":
                    y = max(y, road.C[1] + road.half_j + 8.0)
                    while any(abs(y - y0) < 8.5 for y0 in placed_adj_y.get(("far", lane_k), [])):
                        y += 9.0
                    placed_adj_y.setdefault(("far", lane_k), []).append(y)
                    y = min(y, road.C[1] + 90.0)
                agents[vid] = {"type": a["type"], "x": road.northbound_x(lane_k), "y": y, "heading": 90.0}
                if beh == "stopped" or v_a < 1.0:
                    spec_p = {"mode": "static"}
                else:
                    spec_p = {"mode": "drive", "speed_kmh": a["speed_kmh"], "already_moving": True, "avoid": False,
                              "path": [[road.northbound_x(lane_k), road.C[1] + 90.0]]}
                    if beh == "braking":
                        stop_t = max(T - 1.5, 1.0)
                        if is_ev and event["type"] == "miss":
                            spec_p["stop_at_s"] = round(stop_t + max(abs(float(agg_dt or 2.0)), 1.5), 2)
                        else:
                            spec_p["stop_at_s"] = round(stop_t, 2)
                            if is_ev:       # closed loop: brake when the ego car is about 2 s away, whichever comes first
                                spec_p["brake_trigger"] = {"who": "v1", "ttc_s": 2.0}
            elif rel == "behind":
                y = ego_start[1] - max(a["distance_m"], 10.0)
                if y < road.C[1] - 97.0:
                    notes.append("%s: no room behind the ego car, actor dropped" % a["id"])
                    continue
                agents[vid] = {"type": a["type"], "x": road.northbound_x(lane_k), "y": y, "heading": 90.0}
                spec_p = {"mode": "drive", "speed_kmh": a["speed_kmh"], "already_moving": True, "avoid": True,
                          "path": [[road.northbound_x(lane_k), road.C[1] + 90.0]]}
            elif rel == "oncoming":
                y = min(ego_start[1] + a["distance_m"] + v_a * 2, road.C[1] + 95.0)
                if not is_ev and (beh == "stopped" or v_a < 1.0):
                    y = min(max(ego_start[1] + a["distance_m"], road.C[1] + road.half_j + 8.0), road.C[1] + 95.0)
                agents[vid] = {"type": a["type"], "x": road.southbound_x(lane_k), "y": y, "heading": -90.0}
                if beh == "stopped" or v_a < 1.0:
                    spec_p = {"mode": "static"}
                else:
                    dest = [road.southbound_x(lane_k), road.C[1] - 90.0]
                    if beh == "turning_left":        # oncoming car turns left across the ego path, toward the east
                        dest = [road.C[0] + 60.0, road.eastbound_y(0) * 0 + road.C[1] - road.off(0)]
                    elif beh == "turning_right":
                        dest = [road.C[0] - 60.0, road.C[1] + road.off(0)]
                    spec_p = {"mode": "drive", "speed_kmh": a["speed_kmh"], "already_moving": True, "avoid": False, "path": [dest]}
            else:       # cross_left (from the west, heading east) / cross_right (from the east, heading west)
                left = rel == "cross_left"
                tp = third_party and not crossroad_tp_straight and (a is ev_actor or a is ev2)
                kc = (road.L - 1) if tp else 0
                ay = road.eastbound_y(kc) if left else road.westbound_y(kc)
                heading_a = 0.0 if left else 180.0
                if not is_ev and beh == "stopped":
                    step = -9.0 if left else 9.0
                    x = (road.C[0] - road.half_j - 6.0) if left else (road.C[0] + road.half_j + 6.0)
                    while any(abs(x - x0) < 8.5 for x0 in placed_adj_y.get(("cross", rel), [])):
                        x += step
                    if abs(x - road.C[0]) > 97.0:
                        continue
                    placed_adj_y.setdefault(("cross", rel), []).append(x)
                    agents[vid] = {"type": a["type"], "x": x, "y": ay, "heading": heading_a}
                    spec_p = {"mode": "static"}
                else:
                    px = cr_tp_px if (crossroad_tp_straight and is_ev) else ((road.C[0] - 1.0) if tp else ego_x)
                    t_arr = T if (is_ev and event["type"] != "none") else max(T, 2.0) + 1.6 * n_cross
                    n_cross += 1
                    v_a_use = v_a
                    start_delay = 0.0
                    if crossroad_tp_straight and is_ev:
                        t_arr = cr_tp_t_c1
                    elif is_ev and conflict is not None:
                        if agg_dt is not None:
                            t_arr = max(0.9, t_ego_conflict + agg_dt)
                        elif event["type"] == "near_miss":
                            t_arr = t_ego_conflict + 1.0
                        elif event["type"] == "collision":
                            t_arr = t_ego_conflict
                    elif is_ev and agg_dt is not None:
                        t_arr = max(0.9, T + agg_dt)
                    s = max(v_a_use * t_arr, 8.0)
                    # Keep timing-variant crossing actors safely outside the junction box (at least 4 m behind stop line)
                    min_outside = ((px - (road.C[0] - road.half_j)) if left else ((road.C[0] + road.half_j) - px)) + 4.0
                    if is_ev and (agg_dt is not None or abs(t_shift) > 1e-6) and s < min_outside:
                        v_a_use = min(min_outside / max(t_arr, 0.8), 15.0)
                        s = v_a_use * t_arr
                    if third_party and not crossroad_tp_straight and a is ev2:
                        s = max(v_a_use * t_arr - 6.0, 8.0)            # the left turn arc is about 6 m long
                    if is_ev and (agg_dt is not None or abs(t_shift) > 1e-6) and s > 92.0:
                        start_delay = (s - 90.0) / max(v_a_use, 1.0)
                        s = 90.0
                    s = min(s, 95.0)
                    x = (px - s) if left else (px + s)
                    x = max(min(x, road.C[0] + 97.0), road.C[0] - 97.0)
                    agents[vid] = {"type": a["type"], "x": x, "y": ay, "heading": heading_a}
                    dest = [road.C[0] + (90.0 if left else -90.0), ay]
                    if beh == "turning_right":
                        dest = [road.southbound_x(0) if left else road.northbound_x(0), road.C[1] + (-90.0 if left else 90.0)]
                    elif beh == "turning_left":
                        dest = [road.northbound_x(0) if left else road.southbound_x(0), road.C[1] + (90.0 if left else -90.0)]
                    if beh == "stopped":
                        spec_p = {"mode": "static"}
                    else:
                        spec_p = {"mode": "drive", "speed_kmh": round(v_a_use * 3.6, 1) if abs(v_a_use - v_a) > 1e-3 else a["speed_kmh"],
                                  "already_moving": True, "avoid": False, "path": [dest]}
                        if start_delay > 0.05:
                            spec_p["start"] = {"type": "time", "t": round(start_delay, 2)}
        if spec_p is not None and a.get("color"):
            spec_p["color"] = a["color"]
        plan_agents[vid] = spec_p
        if is_ev and third_party:
            pass
        elif is_ev:
            pair = ["v1", vid]
            straight_cross = road.kind == "straight" and a["relation"] in ("cross_left", "cross_right")
            use_conflict = not stop_behaviours and not third_party and ((road.kind == "crossroad" and conflict is not None) or straight_cross)
            t_exp = t_ego_conflict if use_conflict else T
            if event["type"] == "collision":
                expect = {"type": "collision", "actors": pair, "time_s": round(t_exp, 2), "window_s": 1.5,
                          "contact": "side" if (spec_p or {}).get("intercept") else "any"}
                cp_raw = event.get("contact_parts")
                if isinstance(cp_raw, dict):
                    mapped = {}
                    for k_cp, v_cp in cp_raw.items():
                        mk = "v1" if k_cp in ("ego", "v1") else idmap.get(k_cp)
                        if mk in pair:
                            mapped[mk] = v_cp
                    if mapped:
                        expect["contact_parts"] = mapped
            elif event["type"] == "near_miss":
                expect = {"type": "near_miss", "actors": pair, "time_s": round(t_exp, 2), "window_s": 1.5, "contact": "any",
                          "max_dist_m": 8.0 if (road.kind == "straight" or a["relation"] in ("ahead", "behind")) else 6.0}
            elif event["type"] == "miss":
                expect = {"type": "miss", "actors": pair, "time_s": round(t_exp, 2), "window_s": 1.5, "contact": "any"}
    if third_party:
        t_third = tp_t_c2 if straight_tp_cross else (cr_tp_t_c2 if crossroad_tp_straight else T)
        tp_pair = [idmap[ev_actor["id"]], idmap[ev2["id"]]]
        ev_t_tp = event["type"] if event["type"] in ("collision", "near_miss", "miss") else "near_miss"
        expect = {"type": ev_t_tp, "actors": tp_pair, "time_s": round(t_third, 2),
                  "window_s": 1.5, "contact": "any"}
        if ev_t_tp != "miss":
            expect["max_dist_m"] = 6.0
        cp_raw = event.get("contact_parts")
        if event["type"] == "collision" and isinstance(cp_raw, dict):
            mapped = {idmap[k_cp]: v_cp for k_cp, v_cp in cp_raw.items() if k_cp in idmap and idmap[k_cp] in tp_pair}
            if mapped:
                expect["contact_parts"] = mapped
    dashcam_resolved = None
    if isinstance(spec.get("dashcam_actors"), (list, tuple)) and spec["dashcam_actors"]:
        dashcam_resolved = []
        for raw_id in spec["dashcam_actors"]:
            mid = "v1" if raw_id in ("ego", "v1") else idmap.get(raw_id)
            if mid and mid in agents and mid not in dashcam_resolved:
                dashcam_resolved.append(mid)
    if expect is None:
        expect = {"type": "none", "actors": list(dashcam_resolved) if dashcam_resolved else ["v1"], "time_s": round(T, 2)}

    if road.kind == "straight" and spec.get("replay"):
        s_ego_t = _ego_travel(plan_agents["v1"], v_e)
        s_ego_rp0 = s_ego
        d_ego_off = lane_offset(road.L, lane_idx)
        corridors = []                       # (d left of the ego lane centre, s(t) from the ego start, t_end[, t_start[, half_d]])
        if plan_agents["v1"].get("mode") == "drive":
            corridors.append((0.0, s_ego_t, T + 0.5))
        protected_vids = {idmap.get(ev_actor["id"]) if ev_actor else None,
                          idmap.get(ev2["id"]) if ev2 else None} | set(dashcam_resolved or ())
        for vid_c, p in plan_agents.items():
            if vid_c == "v1" or not p:
                continue
            ic = p.get("intercept")
            if ic:                           # the cut-in car drives beside/ahead in its source lane, then crosses to ego lane
                if ic.get("cruise_speed_ms") is not None:
                    s_c0 = road.frame.to_sd(agents[vid_c]["x"], agents[vid_c]["y"])[0] - s_ego_rp0
                    vc = float(ic["cruise_speed_ms"])
                    s_ic_fn = lambda t, s0_=s_c0, vc_=vc: s0_ + vc_ * t
                else:
                    s_ic_fn = lambda t, lo_=float(ic.get("long_offset_m", 1.0)): s_ego_t(t) + lo_
                if abs(ic["lane_dst_d"] - ic["lane_src_d"]) > 4.0:
                    lead_ic = float(ic.get("lead_s", 1.4))
                    t_lc0 = max(0.0, T - lead_ic)
                    n_lanes = max(2, int(round(abs(ic["lane_dst_d"] - ic["lane_src_d"]) / W)))
                    lat_spd = max(float(ic.get("max_lateral_speed_ms", 1.5)), 2.2 if ic.get("cruise_speed_ms") is not None else 1.5)
                    dt_lane = W / max(lat_spd, 1.0)
                    corridors.append((ic["lane_src_d"] - d_ego_off, s_ic_fn, min(T + 0.5, t_lc0 + 0.8 * dt_lane), 0.0))
                    for m_i in range(1, n_lanes):
                        d_mid = ic["lane_src_d"] + (ic["lane_dst_d"] - ic["lane_src_d"]) * m_i / n_lanes
                        corridors.append((d_mid - d_ego_off, s_ic_fn, min(T + 0.5, t_lc0 + (m_i + 0.8) * dt_lane),
                                          max(0.0, t_lc0 + (m_i - 0.6) * dt_lane)))
                    corridors.append((ic["lane_dst_d"] - d_ego_off, s_ic_fn, T + 0.5,
                                      max(0.0, t_lc0 + (n_lanes - 0.8) * dt_lane)))
                else:
                    t_sweep0 = max(0.0, T - float(ic.get("lead_s", 1.4)) - 0.5)
                    corridors.append((ic["lane_src_d"] - d_ego_off, s_ic_fn, T + 0.5))
                    corridors.append((ic["lane_dst_d"] - d_ego_off, s_ic_fn, T + 0.5, t_sweep0))
            elif vid_c in agents and vid_c in protected_vids:
                s_ev0, d_ev0 = road.frame.to_sd(agents[vid_c]["x"], agents[vid_c]["y"])
                if straight_tp_ltap and vid_c == idmap.get(ev_actor["id"]) and tp_ltap_sd:
                    t_c_end = max(tp_t_c2, tp_t_cross + tp_c1_delay) + 0.8
                    t_cross_start = max(0.0, tp_t_cross + tp_c1_delay - 2.2)
                    # Protect the crossing zone only during the active turn window (not t=0..4s before c1 turns!)
                    corridors.append((0.0, lambda t, sc=tp_cross_s - s_ego_rp0: sc, t_c_end, t_cross_start, road.L * W + 4.0))
                    corridors.append((0.5 * W - d_ego_off, lambda t, sc=s_ev0 - s_ego_rp0: sc - 6.0 * t, min(t_c_end, t_cross_start + 1.0), 0.0, 2.0))
                elif p.get("polyline") and abs(agents[vid_c]["heading"] - road.lane_heading(s_ev0)) > 45.0:
                    t_c_end = (max(tp_t_c2, tp_t_cross + tp_c1_delay) + 0.8) if (straight_tp_cross and tp_t_cross is not None) else (T + 0.8)
                    corridors.append((0.0, lambda t, sc=s_ev0 - s_ego_rp0: sc, t_c_end, 0.0, road.L * W + 4.0))
                elif p.get("mode") == "drive":
                    ve = float(p.get("speed_kmh", 0.0)) / 3.6
                    t_d_end = (tp_t_c2 + 0.8) if (straight_tp_cross and tp_t_c2 is not None) else (T + 0.8)
                    corridors.append((d_ev0 - d_ego_off, lambda t, s0_=s_ev0 - s_ego_rp0, ve_=ve: s0_ + ve_ * t, t_d_end))
        notes += _replay_agents(spec["replay"], road, lane_idx, s_ego_rp0, agents, plan_agents, idmap,
                                corridors, duration_s=round(max(T, float(expect.get("time_s") or T)) + 5.0, 1),
                                shoulder_m=shoulder_m,
                                t_event_s=(float(expect.get("time_s")) if event["type"] != "none" else None))
    elif road.kind == "crossroad" and spec.get("replay"):
        corridors_2d = []
        t_c_hi = round(max(T, float(expect.get("time_s") or T)) + 1.5, 2)
        if plan_agents["v1"].get("mode") == "drive":
            s_ego_t = _ego_travel(plan_agents["v1"], v_e)
            # Oriented corridor along ego's northbound lane: half_long=6.5m, half_lat=2.1m (< 3.5m lane spacing!)
            corridors_2d.append((0.0, t_c_hi, lambda t, ex_=ego_start[0], ey_=ego_start[1], sf_=s_ego_t: (ex_, ey_ + sf_(t)), 90.0, 6.5, 2.1))
        protected_cr = {idmap.get(ev_actor["id"]) if ev_actor else None,
                        idmap.get(ev2["id"]) if ev2 else None} | set(dashcam_resolved or ())
        for vid_c in protected_cr:
            if not vid_c or vid_c == "v1" or vid_c not in agents or vid_c not in plan_agents:
                continue
            p_c = plan_agents[vid_c]
            if p_c.get("mode") != "drive":
                continue
            ax0, ay0 = float(agents[vid_c]["x"]), float(agents[vid_c]["y"])
            h_deg_c = float(agents[vid_c]["heading"])
            h_rad = math.radians(h_deg_c)
            vc_ms = float(p_c.get("speed_kmh", 0.0)) / 3.6
            t0_c = float((p_c.get("start") or {}).get("t", 0.0))
            corridors_2d.append((
                0.0, t_c_hi,
                lambda t, x0_=ax0, y0_=ay0, vx_=vc_ms * math.cos(h_rad), vy_=vc_ms * math.sin(h_rad), td_=t0_c:
                    (x0_ + vx_ * max(0.0, t - td_), y0_ + vy_ * max(0.0, t - td_)),
                h_deg_c, 6.5, 2.2,
            ))
        notes += _replay_crossroad_agents(
            spec["replay"], road, lane_idx, ego_start, agents, plan_agents, idmap,
            corridors_2d=corridors_2d, duration_s=round(max(T, float(expect.get("time_s") or T)) + 5.0, 1),
            t_event_s=(float(expect.get("time_s")) if event["type"] != "none" else None),
        )

    # Rule 2 & 3: Never fabricate synthetic branch cruisers (`br1`/`br2`), and enforce global 2D OBB non-intersection
    # across all actors over the entire scenario before writing outputs.
    t_dur_ref = max(T, float(expect.get("time_s") or T))
    if agg_dt is not None and agg_dt > 0.0:
        t_dur_ref = max(t_dur_ref, float(expect.get("time_s") or T) + agg_dt)
    dur_total_s = round(t_dur_ref + 5.0, 1)
    if spec.get("replay"):
        deconflict_all_trajectories(agents, plan_agents, idmap, expect, road, dur_total_s, notes)

    # ---- write files ----------------------------------------------------------------------------------
    ag_dict = {}
    for vid, a in agents.items():
        ag_dict[vid] = {"location": (round(a["x"], 2), round(-a["y"], 2), 2),
                        "rotation": (0, round(-a["heading"], 1), 0), "type": a["type"]}
    _write_text(os.path.join(out_dir, scene_id + "_scene_obj.txt"), str(ag_dict) + "\n{}\n")
    road_plan = {"centerline": [[round(x, 3), round(y, 3)] for x, y in road.frame.pts] if road.frame is not None else None,
                 "lanes": road.L, "one_way": road.one_way,
                 "edge_right": "shoulder" if has_straight_cross else spec["road"].get("edge_right", "shoulder"),
                 "edge_left": "shoulder" if has_straight_cross else spec["road"].get("edge_left", "shoulder"),
                 "shoulder_m": shoulder_m}
    if not has_straight_cross:
        for bkey in ("barrier_right", "barrier_left"):
            if spec["road"].get(bkey) in ("jersey", "guardrail", "none"):
                road_plan[bkey] = spec["road"][bkey]
    for rk in ("road_grade", "traffic_light_ego"):
        if spec["road"].get(rk):
            road_plan[rk] = spec["road"][rk]
    if spec["road"].get("occlusion_structures"):
        road_plan["occlusion_structures"] = list(spec["road"]["occlusion_structures"])
    if abs(getattr(road, "W", W) - W) > 0.05:
        road_plan["lane_width_m"] = round(float(road.W), 2)
    if spec["road"].get("elevation_profile"):
        road_plan["elevation_profile"] = spec["road"]["elevation_profile"]
    if road.kind == "straight" and road.varying:
        road_plan["sections"] = [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in sc.items()} for sc in road.sections]
        road_plan["lanes_opposite"] = road.Lw
        road_plan["xodr_pieces"] = xodr_pieces(road)
        b_i = split_index(road)
        if b_i is not None:
            a_sec, b_sec = road.sections[b_i - 1], road.sections[b_i]
            br = b_sec["branch"]
            b_side = br["side"]
            leave_j = list(range(a_sec["m"], b_sec["m"])) if b_side == "left" else list(range(b_sec["m"] + b_sec["n"], a_sec["m"] + a_sec["n"]))
            # the roads on the inner side of a fork face each other: skip ONLY their inner facing shoulders so outer shoulders
            # remain intact and inner asphalt never overlaps across the gore
            road_plan["no_shoulder"] = ["branch"] if b_side == "left" else ["eastbound_after"]
            road_plan["no_shoulder_sides"] = ({"branch": ["right"], "eastbound_after": ["left"]} if b_side == "left"
                                              else {"branch": ["left"], "eastbound_after": ["right"]})
            road_plan["fork"] = {
                "s_b": round(b_sec["s0"], 2), "side": b_side, "rise_m": round(float(br.get("rise_m", 0.0)), 2),
                "leave_j": leave_j, "diverge_len_m": DIVERGE_LEN_M, "diverge_d_m": DIVERGE_D_M,
                "rise_start_m": RISE_START_M, "rise_len_m": RISE_LEN_M,
            }
    plan = {"ego": "v1", "duration_s": dur_total_s, "expect": expect, "agents": plan_agents, "idmap": idmap,
            "notes": notes, "source": "scene_builder", "road": road_plan}
    if isinstance(spec.get("environment"), dict):
        plan["environment"] = dict(spec["environment"])
    if dashcam_resolved:
        plan["dashcam_actors"] = dashcam_resolved
    if isinstance(spec.get("variant"), dict):
        plan["variant"] = dict(spec["variant"])
    _write_json(os.path.join(out_dir, scene_id + "_motion.json"), plan)
    _write_json(os.path.join(out_dir, scene_id + "_spec.json"), spec)
    return plan
