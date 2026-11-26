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

    def __init__(self, kind, lanes, centerline=None, one_way=False, sections=None, min_length=None):
        """sections (straight roads only): [{"s0", "s1", "n", "m"}] along the road, see agents/lane_profile.py. Without them the
        road has `lanes` lanes everywhere. self.L is the widest extent (max m + n); lanes are numbered k = 0 (right-most of that
        extent) .. L - 1, so a lane keeps its index and lateral position in every section. self.Lw: lanes of the opposite direction."""
        self.kind, self.L, self.Lw = kind, lanes, lanes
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
            self.half_j = lanes * W + 4.0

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
            return -self.L * W
        sc = self.section(s)
        return -(sc["m"] + sc["n"]) * W

    def end_point(self, k):
        """Route end for a vehicle in lane k: the same lane at the end of the road, or the nearest lane that is left there."""
        return list(self.lane_point(self.end_s, self.clamp_lane(self.end_s, k)))

    def off(self, k):
        """Offset of lane index k (0 = right-most lane of a direction) from the road centre line."""
        return (self.L - 0.5 - k) * W

    # lane centre lines: returns (fixed coordinate, direction) -----------------------------------------
    def eastbound_y(self, k):
        return (-self.off(k)) if self.kind == "straight" else self.C[1] - self.off(k)

    def westbound_y(self, k):
        return (self.off(k)) if self.kind == "straight" else self.C[1] + self.off(k)

    def lane_point(self, s, k):
        """Centre of lane k (0 = right-most) of the main carriageway, at distance s along the road (straight roads)."""
        return self.frame.to_xy(s, lane_offset(self.L, k))

    def lane_heading(self, s):
        return self.frame.heading(s)

    def set_offset(self, ox, oy):
        """Apply the shift netconvert reports (netOffset) to the road frame."""
        self.frame = RoadFrame([(x + ox, y + oy) for x, y in self.frame.pts])

    def opposite_lane_point(self, s, k):
        """Centre of lane k of the opposite carriageway at distance s along the road."""
        k = max(0, min(int(k), self.Lw - 1))
        return self.frame.to_xy(s, -lane_offset(self.Lw, k))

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
        max_s = max((p[1] for p in r.get("path") or []), default=0.0)
        if max_s > 0.0:
            need = max(need, min(s_ego0 + max_s + 150.0, 900.0))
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


def _split_net(road):
    """Nodes, edges and connections of a straight road where some lanes leave as a branch of their own (a fork or a flyover).
    Before the split one edge holds every lane; after it the ego road goes on along the road frame and the branch pulls away
    to its side by DIVERGE_D_M and climbs to rise_m. Every lane connects to exactly one lane after the split (no merging),
    so the junction is clean. With a left branch on a two-way road the opposite carriageway follows the branch (the two are
    the main road), so the strip between them stays."""
    fr, secs = road.frame, road.sections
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
    x, y = fr.to_xy(s_b, -(a_sec["m"] + 0.5 * a_sec["n"]) * W)
    nodes.append('<node id="split" x="%.3f" y="%.3f" type="priority"/>' % (x, y))
    edges, cons, ext = [], [], {}
    for eid, s0, s1, ps in _pieces(road):
        mP = min(sc["m"] for sc in ps)
        eP = max(sc["m"] + sc["n"] for sc in ps)
        ext[eid] = (mP, eP)
        frm, to = ("west", "split") if eid == "eastbound" else ("split", "east")
        edges.append('<edge id="%s" from="%s" to="%s" numLanes="%d" speed="30.0" width="%.1f" spreadType="right" shape="%s"/>'
                     % (eid, frm, to, eP - mP, W, _shape(fr, s0, s1, lambda s, mP=mP: -mP * W)))
    x, y = fr.to_xy(fr.length, -(ext["eastbound_after"][0]) * W)
    nodes.append('<node id="east" x="%.3f" y="%.3f" type="priority"/>' % (x, y))
    j0 = min(leave)
    bshape = _shape(fr, s_b + SPLIT_GAP_M, fr.length, lambda s: -j0 * W + f(s), z)
    bx, by, bz = map(float, bshape.split()[-1].split(","))
    nodes.append('<node id="branch_end" x="%.3f" y="%.3f" z="%.3f" type="priority"/>' % (bx, by, bz))
    edges.append('<edge id="branch" from="split" to="branch_end" numLanes="%d" speed="30.0" width="%.1f" spreadType="right" shape="%s"/>'
                 % (len(leave), W, bshape))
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
            edges.append('<edge id="westbound" from="wb_from" to="wb_to" numLanes="%d" speed="30.0" width="%.1f" spreadType="right" shape="%s"/>'
                         % (road.Lw, W, wshape))
        else:
            rshape = " ".join("%.3f,%.3f" % p for p in reversed(fr.pts))
            nodes.append('<node id="wb_from" x="%.3f" y="%.3f" type="priority"/>' % fr.pts[-1])
            edges.append('<edge id="westbound" from="wb_from" to="west" numLanes="%d" speed="30.0" width="%.1f" spreadType="right" shape="%s"/>'
                         % (road.Lw, W, rshape))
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
        edges = ['<edge id="eastbound" from="west" to="east" numLanes="%d" speed="30.0" width="%.1f" spreadType="right" shape="%s"/>' % (L, W, shape)]
        if not road.one_way:
            edges.append('<edge id="westbound" from="east" to="west" numLanes="%d" speed="30.0" width="%.1f" spreadType="right" shape="%s"/>' % (road.Lw, W, rshape))
    else:
        ctype = "traffic_light" if signals and L > 1 else "priority"
        nodes = ['<node id="center" x="0.0" y="0.0" type="%s"/>' % ctype]
        for nid, (x, y) in {"north": (0, 100), "south": (0, -100), "east": (100, 0), "west": (-100, 0)}.items():
            nodes.append('<node id="%s" x="%.1f" y="%.1f" type="priority"/>' % (nid, x, y))
        edges = []
        for nid in ("north", "south", "east", "west"):
            edges.append('<edge id="%s_in" from="%s" to="center" numLanes="%d" speed="15.0" width="%.1f"/>' % (nid, nid, L, W))
            edges.append('<edge id="%s_out" from="center" to="%s" numLanes="%d" speed="15.0" width="%.1f"/>' % (nid, nid, L, W))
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
    """Integrate replayed longitudinal trajectories forward under physical speed and accel limits so no vehicle
    teleports, exceeds plausible speed, or penetrates a same-lane lead or parked obstacle."""
    ACC_MAX, DEC_COMF, DEC_EMERG, V_MAX_ABS = 3.0, 4.5, 7.0, 30.0
    for is_back in (False, True):
        group = [tr for tr in tracks if bool(tr.get("back")) == is_back]
        if not group:
            continue
        dir_sign = -1.0 if is_back else 1.0

        def _first_s(tr):
            for sv in tr["ss"]:
                if sv is not None:
                    return sv if is_back else -sv
            return 0.0

        group.sort(key=_first_s)
        leads = []
        for cur in group:
            ss, ds, ts = cur["ss"], cur["ds"], cur["ts"]
            n_t = len(ts)
            cur_v = [0.0] * n_t
            active = [k for k in range(n_t) if ss[k] is not None and ds[k] is not None]
            if not active:
                leads.append((cur, cur_v))
                continue
            s_meas = [ss[k] for k in range(n_t)]
            step_spds = []
            for idx_p, idx_c in zip(active, active[1:]):
                dt_raw = max(ts[idx_c] - ts[idx_p], 1e-3)
                sp_raw = dir_sign * (s_meas[idx_c] - s_meas[idx_p]) / dt_raw
                if 0.0 <= sp_raw <= 40.0:
                    step_spds.append(sp_raw)
            v_cap = min(max((max(step_spds) * 1.15 if step_spds else 15.0), 6.0), V_MAX_ABS)
            k0 = active[0]
            s_cur = s_meas[k0]

            def _limits_at(k_idx, s_pos, d_pos):
                s_lim = 1e9 if not is_back else -1e9
                v_safe_min = v_cap
                v_obs_at_lim = v_cap
                min_gap = 1e9
                for ld_tr, ld_v in leads:
                    ls, ld_lat = ld_tr["ss"][k_idx], ld_tr["ds"][k_idx]
                    if ls is None or ld_lat is None or abs(ld_lat - d_pos) >= 2.4:
                        continue
                    need = VEHICLE_HALF_LEN.get(cur["type"], 2.4) + VEHICLE_HALF_LEN.get(ld_tr["type"], 2.4) + gap_margin
                    if dir_sign * (ls - s_pos) > -0.5 * need:
                        cand_lim = ls - dir_sign * need
                        if (not is_back and cand_lim < s_lim) or (is_back and cand_lim > s_lim):
                            s_lim = cand_lim
                            v_obs_at_lim = ld_v[k_idx]
                        gap = dir_sign * (ls - s_pos) - need
                        min_gap = min(min_gap, gap)
                        v_s = (ld_v[k_idx] + math.sqrt(2.0 * 3.0 * gap)) if gap > 0.0 else 0.0
                        v_safe_min = min(v_safe_min, max(0.0, v_s))
                for st_s, st_d, st_type in static_obstacles:
                    if abs(st_d - d_pos) >= 2.4:
                        continue
                    need = VEHICLE_HALF_LEN.get(cur["type"], 2.4) + VEHICLE_HALF_LEN.get(st_type, 2.4) + gap_margin
                    if dir_sign * (st_s - s_pos) > -0.5 * need:
                        cand_lim = st_s - dir_sign * need
                        if (not is_back and cand_lim < s_lim) or (is_back and cand_lim > s_lim):
                            s_lim = cand_lim
                            v_obs_at_lim = 0.0
                        gap = dir_sign * (st_s - s_pos) - need
                        min_gap = min(min_gap, gap)
                        v_s = math.sqrt(2.0 * 3.0 * gap) if gap > 0.0 else 0.0
                        v_safe_min = min(v_safe_min, v_s)
                return s_lim, v_safe_min, v_obs_at_lim, min_gap

            s_lim0, v_safe0, v_obs0, _ = _limits_at(k0, s_cur, ds[k0])
            if (not is_back and s_cur >= s_lim0) or (is_back and s_cur <= s_lim0):
                s_cur = s_lim0
                v_cur = min(step_spds[0] if step_spds else 0.0, v_obs0)
            else:
                v_cur = max(0.0, min(v_cap, v_safe0, step_spds[0] if step_spds else 0.0))
            ss[k0] = s_cur
            cur_v[k0] = v_cur
            prev_k = k0
            for k in active[1:]:
                dt = max(ts[k] - ts[prev_k], 1e-3)
                dk = ds[k]
                v_ref = max(0.0, min(v_cap, dir_sign * (s_meas[k] - s_meas[prev_k]) / dt))
                err = dir_sign * (s_meas[k] - s_cur)
                v_des = max(0.0, min(v_cap, v_ref + max(-3.0, min(3.0, 0.5 * err))))
                s_lim, v_safe_min, v_obs_at_lim, min_gap = _limits_at(k, s_cur, dk)
                v_target = min(v_des, v_safe_min)
                dec_lim = DEC_EMERG if min_gap < 4.0 else DEC_COMF
                v_cur = max(0.0, min(v_cap, max(v_cur - dec_lim * dt, min(v_cur + ACC_MAX * dt, v_target))))
                s_new = s_cur + dir_sign * v_cur * dt
                if not is_back:
                    if s_new > s_lim:
                        s_new = s_lim
                        v_cur = min(v_cur, max(0.0, v_obs_at_lim))
                    s_new = max(s_new, s_cur)
                else:
                    if s_new < s_lim:
                        s_new = s_lim
                        v_cur = min(v_cur, max(0.0, v_obs_at_lim))
                    s_new = min(s_new, s_cur)
                ss[k] = s_new
                cur_v[k] = v_cur
                s_cur = s_new
                prev_k = k
            leads.append((cur, cur_v))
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
    if oncoming:
        return [-lane_offset(road.Lw, k) for k in range(road.Lw)] if not road.one_way else []
    out = [lane_offset(road.L, k) for k in road.lanes_at(s)]
    b = split_index(road)
    if b is not None and s > road.sections[b]["s0"]:
        a_sec, b_sec = road.sections[b - 1], road.sections[b]
        br = b_sec["branch"]
        left = br["side"] == "left"
        leave = range(a_sec["m"], b_sec["m"]) if left else range(b_sec["m"] + b_sec["n"], a_sec["m"] + a_sec["n"])
        f = DIVERGE_D_M * _smooth((s - b_sec["s0"]) / DIVERGE_LEN_M) * (1.0 if left else -1.0)
        out += [-(j + 0.5) * W + f for j in leave]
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
    if kind == "same":
        cents = lane_centres(road, s, oncoming=False)
        return bool(cents) and min(abs(lat - c) for c in cents) <= 0.5 * W + max(margin, 1.75)
    if kind == "oncoming":
        cents = lane_centres(road, s, oncoming=True)
        return bool(cents) and min(abs(lat - c) for c in cents) <= 0.5 * W + max(margin, 2.0)
    right = road.right_edge_d(s)
    left = -road.section(s)["m"] * W if road.sections else 0.0
    opp = 0.0 if road.one_way else road.Lw * W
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
    simulation time, metres along the road from the ego start and metres left of the ego lane centre. A vehicle first seen after
    the start is put where its first speed says it was at t = 0 (or spawned when it enters the road via spawn_at_s); it drives its
    measured path and speed and then keeps its lane to the end of the road (oncoming: to its start), with guaranteed headway
    clearance against lead and parked vehicles via kinematic_track. Returns notes."""
    from agents.scene_spec import color_rgb
    notes = []
    d_ego = lane_offset(road.L, lane_idx)
    placed_sd = [(*road.frame.to_sd(a["x"], a["y"]), 0.0, a.get("type", "car")) for a in agents.values()]
    static_obs = [(*road.frame.to_sd(a["x"], a["y"]), a.get("type", "car"))
                  for vid_, a in agents.items() if (plan_agents.get(vid_) or {}).get("mode") == "static"]
    n = len(agents) + 1
    kin_candidates = []
    for r in replay:
        path = [p for p in r["path"] if p[0] >= -0.5]
        if len(path) < 2:
            continue
        ts, ss, ds = [p[0] for p in path], [p[1] for p in path], [p[2] for p in path]
        is_free_path = r["kind"] in ("crossing", "turning")
        back = (not is_free_path) and (r["kind"] == "oncoming" or (r["kind"] != "parked" and ss[-1] < ss[0]))
        sp = [p for p in r.get("speed") or [] if p[0] >= 0.0]
        v_first = (ss[1] - ss[0]) / max(ts[1] - ts[0], 1e-3)
        v_ext = ((-1.0 if back else 1.0) * (sp[0][1] / 3.6)) if sp else v_first
        v_ext = max(-28.0, min(28.0, v_ext))
        spawn_t = 0.0
        spawn_at_s = None
        if r["kind"] == "parked":
            s0, d0 = ss[0], ds[0]
        elif is_free_path:
            s0, d0 = ss[0], ds[0]
            if ts[0] > 0.25:
                spawn_at_s = round(ts[0], 2)
                spawn_t = spawn_at_s
        elif ts[0] > 0.0:
            s0, d0 = ss[0] - v_ext * ts[0], ds[0]
        else:
            s0, d0 = _interp(0.0, ts, ss), _interp(0.0, ts, ds)
        s_road = s_ego0 + s0
        s_obs0 = s_ego0 + ss[0]
        vtype_r = r["type"] if r["type"] in VEHICLE_TYPES else "car"
        if corridors and (r["kind"] == "parked" or is_free_path):
            v_last = (ss[-1] - ss[-2]) / max(ts[-1] - ts[-2], 1e-3)
            vd_last = (ds[-1] - ds[-2]) / max(ts[-1] - ts[-2], 1e-3) if is_free_path else 0.0
            t_obs0 = max(ts[0], 0.0)
            if r["kind"] == "parked":
                obs_t, obs_s, obs_d = [k * 0.5 for k in range(40)], [s0] * 40, [d0] * 40
            elif ts[-1] >= t_obs0:
                n_obs = max(int((ts[-1] - t_obs0) / 0.25) + 1, 2)
                in_t = [t_obs0 + (ts[-1] - t_obs0) * k / (n_obs - 1) for k in range(n_obs)]
                post = [ts[-1] + 0.25 * k for k in range(1, 13)]
                obs_t = in_t + post
                obs_s = [_interp(t_, ts, ss) for t_ in in_t] + [ss[-1] + v_last * (t_ - ts[-1]) for t_ in post]
                obs_d = [_interp(t_, ts, ds) for t_ in in_t] + [ds[-1] + vd_last * (t_ - ts[-1]) for t_ in post]
            else:
                post = [ts[-1] + 0.25 * k for k in range(1, 13)]
                obs_t = post
                obs_s = [ss[-1] + v_last * (t_ - ts[-1]) for t_ in post]
                obs_d = [ds[-1] + vd_last * (t_ - ts[-1]) for t_ in post]
            if _in_corridor(obs_t, obs_s, obs_d, corridors):
                notes.append("%s: in the way of a crash vehicle before the crash, not replayed" % r["id"])
                continue
        if r["kind"] != "parked" and not is_free_path and ts[0] > 0.0 and 3.0 <= s_road <= road.length - 5.0:
            def _t0_slot_ok(s0_try, v_try):
                sr = s_ego0 + s0_try
                if not 3.0 <= sr <= road.length - 5.0:
                    return False
                lat_t = d_ego + d0
                if not _on_carriageway(road, sr, lat_t, r["kind"]):
                    return False
                lat_snap = snap_lane(road, sr, lat_t, back)
                for ps, pd, pt, ptype in placed_sd:
                    need_gap = VEHICLE_HALF_LEN.get(vtype_r, 2.4) + VEHICLE_HALF_LEN.get(ptype, 2.4) + 3.5
                    if abs(pt) < 1.5 and abs(sr - ps) < need_gap and abs(lat_snap - pd) < 2.4:
                        return False
                if corridors:
                    pre_t = [k * 0.25 for k in range(int(ts[0] / 0.25) + 1)]
                    pre_s = [s0_try + v_try * t_ for t_ in pre_t]
                    pre_d = [d0] * len(pre_t)
                    if _in_corridor(pre_t, pre_s, pre_d, corridors):
                        return False
                return True

            if not _t0_slot_ok(s0, v_ext):
                for mag in range(2, 50, 2):
                    found = False
                    for delta in (-mag, mag):
                        s0_try = s0 + delta
                        v_try = (ss[0] - s0_try) / ts[0]
                        v_fwd = -v_try if back else v_try
                        if v_fwd >= 1.5 and abs(v_try) <= 35.0 and _t0_slot_ok(s0_try, v_try):
                            s0, v_ext, s_road = s0_try, v_try, s_ego0 + s0_try
                            found = True
                            break
                    if found:
                        break
        if not 3.0 <= s_road <= road.length - 5.0:
            if r["kind"] != "parked" and not is_free_path and ts[0] > 0.0 and 3.0 <= s_obs0 <= road.length - 5.0:
                if s_road < 3.0 and not back and v_ext > 0.5:
                    s_enter = 5.0
                    t_enter = (s_enter - s_road) / v_ext
                    if 0.0 < t_enter < ts[0]:
                        spawn_at_s = round(t_enter, 2)
                        spawn_t = spawn_at_s
                        s_road = s_enter
                        s0 = s_enter - s_ego0
                elif s_road > road.length - 5.0 and back and v_ext < -0.5:
                    s_enter = road.length - 8.0
                    t_enter = (s_road - s_enter) / abs(v_ext)
                    if 0.0 < t_enter < ts[0]:
                        spawn_at_s = round(t_enter, 2)
                        spawn_t = spawn_at_s
                        s_road = s_enter
                        s0 = s_enter - s_ego0
                # Dynamic entry fallback: spawn at first observed time/position rather than dropping the vehicle
                if spawn_at_s is None and ts[0] > 0.25:
                    spawn_at_s = round(ts[0], 2)
                    spawn_t = spawn_at_s
                    s_road = s_obs0
                    s0 = ss[0]
                    d0 = ds[0]
            if spawn_at_s is None and not 3.0 <= s_road <= road.length - 5.0:
                notes.append("%s: measured start outside the road, not replayed" % r["id"])
                continue
        if corridors and r["kind"] != "parked" and not is_free_path and ts[0] > spawn_t:
            pre = [spawn_t + k * 0.25 for k in range(int(max(ts[0] - spawn_t, 0.0) / 0.25) + 1)]
            if _in_corridor(pre, [s0 + v_ext * (t_ - spawn_t) for t_ in pre], [d0] * len(pre), corridors):
                # Instead of dropping mid-clip vehicles whose back-extrapolation crossed the crash corridor,
                # spawn them dynamically when they actually appear at ts[0].
                if ts[0] > 0.25 and 3.0 <= s_obs0 <= road.length - 5.0:
                    spawn_at_s = round(ts[0], 2)
                    spawn_t = spawn_at_s
                    s_road = s_obs0
                    s0, d0 = ss[0], ds[0]
                else:
                    notes.append("%s: in the way of a crash vehicle before the crash, not replayed" % r["id"])
                    continue
        lat = d_ego + d0
        if not is_free_path and not _on_carriageway(road, s_road, lat, r["kind"]):
            d_med = sorted(ds)[len(ds) // 2]
            lat_med = d_ego + d_med
            # Approaching oncoming cars from far away (>35 m) can have far-field curve/perspective drift;
            # their near-field tail (last 25% of observations) gives the true oncoming lane offset.
            tail_ds = ds[max(0, (3 * len(ds)) // 4):]
            d_near = sorted(tail_ds)[len(tail_ds) // 2] if tail_ds else d_med
            lat_near = d_ego + d_near
            if r["kind"] != "parked" and _on_carriageway(road, s_road, lat_med, r["kind"]):
                d0, lat = d_med, lat_med
            elif r["kind"] == "oncoming" and ss[0] > ss[-1] + 10.0 and _on_carriageway(road, s_road, lat_near, r["kind"]):
                d0, lat = d_near, lat_near
                ds = [d_near] * len(ds)
            elif r["kind"] != "parked" and ts[0] > 0.25 and 3.0 <= s_obs0 <= road.length - 5.0 and _on_carriageway(road, s_obs0, d_ego + ds[0], r["kind"]):
                spawn_at_s = round(ts[0], 2)
                spawn_t = spawn_at_s
                s_road, s0, d0, lat = s_obs0, ss[0], ds[0], d_ego + ds[0]
            else:
                notes.append("%s: off the roads of the scene (%.1f m across), not replayed" % (r["id"], lat))
                continue
        if is_free_path:
            # Never randomly pop a free-path vehicle into existence mid-road at/after the crash event
            if spawn_at_s is not None and t_event_s is not None and spawn_at_s >= max(float(t_event_s) - 0.5, 3.5):
                notes.append("%s: post-event mid-road spawn (t=%.1f s), not replayed" % (r["id"], spawn_at_s))
                continue
            # On a straight road (no side-street asphalt), only replay crossing/turning vehicles that actually traverse
            # the paved roadway (>= 60% of observed points and >= 2 points within 0.5 m of the driving lanes), preventing
            # off-road parking-lot / roadside sideways jitter tracks from spawning off-road.
            opp_edge_fp = 0.0 if road.one_way else road.Lw * W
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
        elif r["kind"] == "parked":
            opp_edge = 0.0 if road.one_way else road.Lw * W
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

        if _is_too_close(s_road, lat0, spawn_t):
            rescued_slot = False
            # Dynamic spawn fallback for mid-clip entrants blocked at t = 0
            if (not is_free_path and r["kind"] != "parked" and spawn_t <= 0.0 and ts[0] > 0.25
                    and 3.0 <= s_obs0 <= road.length - 5.0 and _on_carriageway(road, s_obs0, d_ego + ds[0], r["kind"])):
                lat_fb = snap_lane(road, s_obs0, d_ego + ds[0], back)
                if not _is_too_close(s_obs0, lat_fb, round(ts[0], 2)):
                    spawn_at_s = round(ts[0], 2)
                    spawn_t = spawn_at_s
                    s_road, s0, d0, lat0 = s_obs0, ss[0], ds[0], lat_fb
                    heading = road.lane_heading(s_road) + (180.0 if back else 0.0)
                    rescued_slot = True
            # Slight longitudinal nudge along the same lane (e.g. queued car just ahead of a shifted stopped lead car),
            # but NEVER nudge a duplicate/self-overlap sitting directly on top of ego (v1).
            overlaps_ego = (abs(spawn_t) < 1.5 and abs(s_road - s_ego0) < 7.5 and abs(lat0 - d_ego) < 2.4)
            if not rescued_slot and not overlaps_ego and not is_free_path and r["kind"] != "parked":
                for ds_try in (9.0, 15.0, -9.0, -15.0, 22.0):
                    sr_try = s_road + ds_try
                    if not (3.0 <= sr_try <= road.length - 5.0):
                        continue
                    lat_try = snap_lane(road, sr_try, lat0, back)
                    if _is_too_close(sr_try, lat_try, spawn_t):
                        continue
                    if corridors and _in_corridor([spawn_t, spawn_t + 1.0, spawn_t + 2.0],
                                                  [s0 + ds_try, s0 + ds_try + v_ext, s0 + ds_try + 2.0 * v_ext],
                                                  [lat_try - d_ego] * 3, corridors):
                        continue
                    s_road = sr_try
                    s0 = s0 + ds_try
                    ss = [s_i + ds_try for s_i in ss]
                    lat0 = lat_try
                    heading = road.lane_heading(s_road) + (180.0 if back else 0.0)
                    rescued_slot = True
                    break
            if not rescued_slot:
                notes.append("%s: too close to a vehicle already placed, not replayed" % r["id"])
                continue
        x0, y0 = road.frame.to_xy(s_road, lat0)
        vid = "v%d" % n
        n += 1
        agents[vid] = {"type": vtype_r, "x": x0, "y": y0, "heading": heading}
        placed_sd.append((s_road, lat0, spawn_t, vtype_r))
        idmap[r["id"]] = vid
        if r["kind"] == "parked":
            plan = {"mode": "static"}
            static_obs.append((s_road, lat0, vtype_r))
        else:
            pts = [(s0, d0)] + [(s_, d_) for t_, s_, d_ in zip(ts, ss, ds) if t_ > spawn_t]
            s_end, d_end = pts[-1]
            if not is_free_path:
                step = -4.0 if back else 4.0
                s_c = s_end
                while (s_c + step >= 3.0 - s_ego0) if back else (s_c + step <= road.end_s - s_ego0):
                    s_c += step
                    pts.append((s_c, d_end))
                dense = [pts[0]]                       # a point every 4 m along the road: a long chord would cut a bend
                for (sa, da), (sb, db) in zip(pts, pts[1:]):
                    n_in = max(int(math.ceil(abs(sb - sa) / 4.0)), 1)
                    dense += [(sa + (sb - sa) * i / n_in, da + (db - da) * i / n_in) for i in range(1, n_in + 1)]
                sm_lats = _smooth_lane_offsets(road, [s_ego0 + s_ for s_, _ in dense], [d_ego + d_ for _, d_ in dense], back)
                poly = [list(road.frame.to_xy(s_ego0 + s_, lat_i)) for (s_, _), lat_i in zip(dense, sm_lats)]
            else:
                poly = [list(road.frame.to_xy(s_ego0 + s_, d_ego + d_)) for s_, d_ in pts]
            v0 = abs(v_ext) * 3.6 if ts[0] > spawn_t or not sp else sp[0][1]
            prof = [[spawn_t, round(v0, 1)]] + [p for p in sp if p[0] > spawn_t]
            v0 = float(v0)
            plan = {"mode": "drive", "speed_kmh": round(v0, 1), "already_moving": bool(v0 > 3.0), "avoid": True,
                    "polyline": [[round(x, 2), round(y, 2)] for x, y in poly], "speed_profile": prof}
            if spawn_at_s is not None and spawn_at_s > 0.0:
                plan["spawn_at_s"] = spawn_at_s
            v_last_obs = (ss[-1] - ss[-2]) / max(ts[-1] - ts[-2], 1e-3)
            vd_last_obs = (ds[-1] - ds[-2]) / max(ts[-1] - ts[-2], 1e-3)
            v_post = v_last_obs if is_free_path else (((-1.0 if back else 1.0) * max(sp[-1][1] / 3.6, 2.0)) if sp else v_last_obs)
            v_post = max(-28.0, min(28.0, v_post))
            vd_post = max(-15.0, min(15.0, vd_last_obs)) if is_free_path else 0.0
            kin_candidates.append({
                "vid": vid, "rid": r["id"], "type": vtype_r, "back": back, "free_path": is_free_path,
                "spawn_t": spawn_t, "ts_raw": ts, "ss_raw": ss, "ds_raw": ds, "s0": s0, "d0": d0,
                "v_ext": v_ext, "v_post": v_post, "vd_post": vd_post,
            })
        if r.get("color"):
            plan["color"] = color_rgb(r["color"])
        plan["replay"] = r["id"]
        plan_agents[vid] = plan

    if kin_candidates:
        ts_grid = [round(0.2 * i, 2) for i in range(int(round((duration_s + 3.0) / 0.2)) + 1)]
        b_idx = split_index(road)
        br_sec = road.sections[b_idx] if b_idx is not None else None
        br_prev = road.sections[b_idx - 1] if b_idx is not None else None
        br_left = bool(br_sec and br_sec["branch"]["side"] == "left")
        br_edge_d = (-br_sec["m"] * W) if (br_sec and br_left) else (-(br_sec["m"] + br_sec["n"]) * W if br_sec else None)
        kin_tracks = []
        free_tracks = []
        for kc in kin_candidates:
            ts_r, ss_r, ds_r = kc["ts_raw"], kc["ss_raw"], kc["ds_raw"]
            if kc.get("free_path"):
                # Keep crossing/turning vehicles on their smoothed (s(t), d(t)) path, clipped to paved road + shoulder
                # so no straight-road vehicle drives onto off-road grass.
                s_arr, d_arr = [None] * len(ts_grid), [None] * len(ts_grid)
                t_stop = min(ts_r[-1] + 2.0, duration_s + 2.0)
                opp_edge_g = 0.0 if road.one_way else road.Lw * W
                pad_g = min(float(shoulder_m), 1.5)
                for idx_g, tg in enumerate(ts_grid):
                    if tg < kc["spawn_t"] - 1e-6 or tg > t_stop + 1e-6:
                        continue
                    if tg <= ts_r[0]:
                        sg, dg = s_ego0 + ss_r[0], d_ego + ds_r[0]
                    elif tg <= ts_r[-1]:
                        sg = s_ego0 + _interp(tg, ts_r, ss_r)
                        dg = d_ego + _interp(tg, ts_r, ds_r)
                    else:
                        sg = s_ego0 + ss_r[-1] + kc["v_post"] * (tg - ts_r[-1])
                        dg = d_ego + ds_r[-1] + kc["vd_post"] * (tg - ts_r[-1])
                    if 3.0 <= sg <= road.end_s and (road.right_edge_d(sg) - pad_g) <= dg <= (opp_edge_g + pad_g):
                        s_arr[idx_g] = sg
                        d_arr[idx_g] = dg
                free_tracks.append({"id": kc["rid"], "vid": kc["vid"], "type": kc["type"], "back": False,
                                    "free_path": True, "ts": ts_grid, "ss": s_arr, "ds": d_arr})
                continue
            d_span = (max(ds_r) - min(ds_r)) if ds_r else 0.0
            on_branch = False
            if br_sec is not None and ds_r and ss_r:
                lats_r = [d_ego + dd for dd in ds_r]
                if br_left and any(lt >= br_edge_d - 0.5 * W for lt in lats_r):
                    on_branch = True
                elif (not br_left) and any(lt <= br_edge_d + 0.5 * W for lt in lats_r):
                    on_branch = True
            d_flat = sorted(ds_r)[len(ds_r) // 2] if (ds_r and d_span < 2.8 and not on_branch) else None
            s_arr, d_arr = [None] * len(ts_grid), [None] * len(ts_grid)
            act_idx, act_s, act_d = [], [], []
            for idx_g, tg in enumerate(ts_grid):
                if tg < kc["spawn_t"] - 1e-6:
                    continue
                if tg <= ts_r[0]:
                    sg = s_ego0 + kc["s0"] + kc["v_ext"] * (tg - kc["spawn_t"])
                    dg = d_ego + (d_flat if d_flat is not None else kc["d0"])
                elif tg <= ts_r[-1]:
                    sg = s_ego0 + _interp(tg, ts_r, ss_r)
                    dg = d_ego + (d_flat if d_flat is not None else _interp(tg, ts_r, ds_r))
                else:
                    sg = s_ego0 + ss_r[-1] + kc["v_post"] * (tg - ts_r[-1])
                    dg = d_ego + (d_flat if d_flat is not None else ds_r[-1])
                if 3.0 <= sg <= road.end_s:
                    act_idx.append(idx_g)
                    act_s.append(sg)
                    act_d.append(dg)
            if act_idx:
                sm_d = _smooth_lane_offsets(road, act_s, act_d, kc["back"])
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
            if not kt_d.get("free_path") and len(act_k) >= 2:
                prev_t, prev_s, d_cur = ts_k[act_k[0]], ss_k[act_k[0]], ds_k[act_k[0]]
                leave_j_k = (
                    (list(range(br_prev["m"], br_sec["m"])) if br_left else list(range(br_sec["m"] + br_sec["n"], br_prev["m"] + br_prev["n"])))
                    if (br_sec is not None and br_prev is not None) else []
                )
                for idx_k in act_k[1:]:
                    dt_k = max(ts_k[idx_k] - prev_t, 1e-3)
                    s_cur_k = ss_k[idx_k]
                    step_s = abs(s_cur_k - prev_s)
                    # Include the diverging branch road's own lateral sweep so high-speed branch vehicles
                    # stay centered on the diverging asphalt instead of lagging behind onto the grass gore.
                    br_dd = 0.0
                    if br_sec is not None and s_cur_k > br_sec["s0"]:
                        s_b_k = br_sec["s0"]
                        f0_k = DIVERGE_D_M * _smooth((max(prev_s, s_b_k) - s_b_k) / DIVERGE_LEN_M)
                        f1_k = DIVERGE_D_M * _smooth((s_cur_k - s_b_k) / DIVERGE_LEN_M)
                        br_dd = abs(f1_k - f0_k)
                    max_dd = 0.0 if step_s < 0.4 else (min(1.8 * dt_k, 0.22 * step_s) + 1.2 * br_dd)
                    d_cur = d_cur + max(-max_dd, min(max_dd, ds_k[idx_k] - d_cur))
                    # Hard no-grass-gore guard: never let rate-limiting leave a vehicle in the unpaved wedge
                    # between the continuing carriageway and a diverging branch.
                    if br_sec is not None and leave_j_k and s_cur_k > br_sec["s0"]:
                        f_cur = DIVERGE_D_M * _smooth((s_cur_k - br_sec["s0"]) / DIVERGE_LEN_M)
                        if br_left:
                            main_edge = -br_sec["m"] * W
                            br_inner = -(max(leave_j_k) + 1) * W + f_cur
                            if main_edge < d_cur < br_inner:
                                d_cur = ds_k[idx_k]
                        else:
                            main_edge = -(br_sec["m"] + br_sec["n"]) * W
                            br_inner = -min(leave_j_k) * W - f_cur
                            if br_inner < d_cur < main_edge:
                                d_cur = ds_k[idx_k]
                    ds_k[idx_k] = d_cur
                    prev_t, prev_s = ts_k[idx_k], s_cur_k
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
                # Before dropping a real multi-lane vehicle that grazed a crash corridor, try shifting it one lane
                # outward (preserving its exact longitudinal timing/speed and NEVER shifting into ego's own lane).
                rescued_pts = None
                if not kt_d.get("free_path") and road.L >= 4:
                    nudge_cands = [(0.0, W), (0.0, -W)]
                    other_tracks = [o for o in kin_tracks if o["vid"] != vid and o["vid"] in agents]
                    for ds_sh, dd_sh in nudge_cands:
                        cand_pts = []
                        ok_c = True
                        for t_g, s_g, d_g in pts_ok:
                            sc_n = s_g + ds_sh
                            if not (3.0 <= sc_n <= road.end_s):
                                ok_c = False
                                break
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
                        # Verify spawn and trajectory clearance against static obstacles & other placed vehicles
                        sc0_n, dc0_n, tc0_n = cand_pts[0][1], cand_pts[0][2], cand_pts[0][0]
                        clash = False
                        for st_s, st_d, st_t in static_obs:
                            if abs(st_d - dc0_n) < 2.2 and any(abs(p[1] - st_s) < 7.5 for p in cand_pts):
                                clash = True
                                break
                        if not clash:
                            for ot in other_tracks:
                                for p_c, os_k, od_k in zip(cand_pts, ot["ss"], ot["ds"]):
                                    if os_k is not None and od_k is not None and abs(od_k - p_c[2]) < 2.2 and abs(os_k - p_c[1]) < 7.5:
                                        clash = True
                                        break
                                if clash:
                                    break
                        if not clash:
                            rescued_pts = cand_pts
                            # Update kt_d arrays in place so subsequent vehicles see its nudged lane/slot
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
    arm_w = road.L * W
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
        # Back-extrapolate mid-clip entrants to t = 0 along their snapped lane when inside map bounds
        spawn_t = 0.0
        coord_t0 = coord_obs0 - dir_s * v_lane * max(0.0, ts[0])
        if not ((cx - 90.0 <= coord_t0 <= cx + 90.0) if axis_kind == "ew" else (cy - 90.0 <= coord_t0 <= cy + 90.0)):
            spawn_t = round(max(0.0, ts[0]), 2) if ts[0] > 0.25 else 0.0
            coord_t0 = coord_obs0
        ts_grid = [round(spawn_t + 0.2 * k, 2) for k in range(int(round((duration_s + 2.0 - spawn_t) / 0.2)) + 1)]
        pts_txy = []
        for tg in ts_grid:
            if tg <= ts[0]:
                c_g = coord_t0 + dir_s * v_lane * (tg - spawn_t)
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
            wx, wy = (c_g, lane_coord) if axis_kind == "ew" else (lane_coord, c_g)
            if not (cx - 95.0 <= wx <= cx + 95.0 and cy - 95.0 <= wy <= cy + 95.0):
                break
            pts_txy.append((tg, wx, wy))
        if len(pts_txy) < 2:
            notes.append("%s: off crossroad arms, not replayed" % r["id"])
            continue
        st0 = pts_txy[0][0]
        if t_event_s is not None and st0 >= max(float(t_event_s) - 0.3, 3.0):
            notes.append("%s: post-event mid-road spawn (t=%.1f s), not replayed" % (r["id"], st0))
            continue
        if _in_corridor_2d(pts_txy):
            notes.append("%s: in the way of a crash vehicle on crossroad, not replayed" % r["id"])
            continue
        x0, y0 = pts_txy[0][1], pts_txy[0][2]
        if _overlaps_placed_cr(x0, y0, st0, vtype_r, h_lane):
            notes.append("%s: too close to existing crossroad actor, not replayed" % r["id"])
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
        placed_xy.append((kt_rows[0][1], kt_rows[0][2], st0, vtype_r, kt_rows[0][3]))
        idmap[r["id"]] = vid
        plan = {
            "mode": "drive",
            "speed_kmh": round(kt_rows[0][4] * 3.6, 1),
            "already_moving": bool(kt_rows[0][4] > 0.8),
            "avoid": False,
            "replay": r["id"],
            "kinematic_track": kt_rows,
        }
        if st0 > 0.0:
            plan["spawn_at_s"] = round(st0, 2)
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
    new = Road("straight", spec["road"]["lanes_per_direction"], spec["road"].get("centerline"), spec["road"].get("one_way", False), min_length=min_length)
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
    new = Road("straight", spec["road"]["lanes_per_direction"], spec["road"].get("centerline"), spec["road"].get("one_way", False), secs, min_length=min_length)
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
                                spec["road"].get("one_way", False), repaired, min_length=min_length)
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
            if last is not None and a["distance_m"] < last + 9.0:
                a["distance_m"] = last + 9.0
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
    road = Road(spec["road"]["type"], spec["road"]["lanes_per_direction"], spec["road"].get("centerline"), spec["road"].get("one_way", False), min_length=min_len)
    lane_idx = 0 if ego["lane"] == "right" or road.L == 1 else road.L - 1
    if (straight_tp_cross or crossroad_tp_straight) and road.L < 2:
        road = Road(spec["road"]["type"], 2, spec["road"].get("centerline"), spec["road"].get("one_way", False), min_length=min_len)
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
            road = Road("crossroad", spec["road"]["lanes_per_direction"])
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
    if any(tr.get(k, 0) for k in TRAFFIC_LANES):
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
                    long_off = float(agg_long_m) if has_long_shift else (-0.3 if side_strike else 1.0)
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
                        sa = max(sa, tp_cross_s + 8.5)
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
                    y = min(y, road.C[1] - road.half_j - 3.0)
                    while any(abs(y - y0) < 7.0 for y0 in placed_adj_y.get(lane_k, [])):
                        y -= 7.5
                    placed_adj_y.setdefault(lane_k, []).append(y)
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

    # ---- optional non-conflicting cruisers on an empty diverging branch (only for rich scenes with traffic/replay)
    if road.kind == "straight" and split_index(road) is not None and (spec.get("replay") or any(a["id"].startswith("b") for a in spec.get("actors") or [])):
        b_i = split_index(road)
        a_sec, b_sec = road.sections[b_i - 1], road.sections[b_i]
        s_b = b_sec["s0"]
        left_b = b_sec["branch"]["side"] == "left"
        leave_j = list(range(a_sec["m"], b_sec["m"])) if left_b else list(range(b_sec["m"] + b_sec["n"], a_sec["m"] + a_sec["n"]))
        br_edge = -b_sec["m"] * W if left_b else -(b_sec["m"] + b_sec["n"]) * W
        has_br_car = False
        for vid_k, p_k in plan_agents.items():
            kt = (p_k or {}).get("kinematic_track") or []
            for row in kt:
                sr, dr = road.frame.to_sd(row[1], row[2])
                if sr > s_b + 10.0 and ((left_b and dr > br_edge + 0.5) or (not left_b and dr < br_edge - 0.5)):
                    has_br_car = True
                    break
            if has_br_car:
                break
        if not has_br_car and leave_j:
            dur_br = round(T + 5.0, 1)
            v_br = max(v_e * 1.05, 16.0)
            for idx_bc, (s_off_b, j_b, col_b, vt_b) in enumerate(((25.0, leave_j[0], "175,175,180", "car"),
                                                                  (60.0, leave_j[-1], "235,235,235", "suv"))):
                s_init = s_b + s_off_b
                if s_init >= road.end_s - 40.0:
                    continue
                kt_rows = []
                tg = 0.0
                while tg <= dur_br + 2.5:
                    s_cur = s_init + v_br * tg
                    if s_cur > road.end_s:
                        break
                    f_d = DIVERGE_D_M * _smooth((s_cur - s_b) / DIVERGE_LEN_M) * (1.0 if left_b else -1.0)
                    d_cur = -(j_b + 0.5) * W + f_d
                    x_c, y_c = road.frame.to_xy(s_cur, d_cur)
                    kt_rows.append([round(tg, 2), round(x_c, 2), round(y_c, 2), round(road.lane_heading(s_cur), 1), round(v_br, 2)])
                    tg = round(tg + 0.2, 2)
                if len(kt_rows) >= 2:
                    for k_r in range(len(kt_rows) - 1):
                        dx_r = kt_rows[k_r + 1][1] - kt_rows[k_r][1]
                        dy_r = kt_rows[k_r + 1][2] - kt_rows[k_r][2]
                        if math.hypot(dx_r, dy_r) > 0.1:
                            kt_rows[k_r][3] = round(math.degrees(math.atan2(dy_r, dx_r)), 1)
                    kt_rows[-1][3] = kt_rows[-2][3]
                    vid_b = "v%d" % (len(agents) + 1)
                    bid = "br%d" % (idx_bc + 1)
                    agents[vid_b] = {"type": vt_b, "x": kt_rows[0][1], "y": kt_rows[0][2], "heading": kt_rows[0][3]}
                    idmap[bid] = vid_b
                    plan_agents[vid_b] = {"mode": "drive", "speed_kmh": round(v_br * 3.6, 1), "already_moving": True,
                                          "avoid": False, "color": col_b, "replay": bid, "kinematic_track": kt_rows}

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
    t_dur_ref = max(T, float(expect.get("time_s") or T))
    if agg_dt is not None and agg_dt > 0.0:
        t_dur_ref = max(t_dur_ref, float(expect.get("time_s") or T) + agg_dt)
    plan = {"ego": "v1", "duration_s": round(t_dur_ref + 5.0, 1), "expect": expect, "agents": plan_agents, "idmap": idmap,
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
