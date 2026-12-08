"""
Stage 6 (map) geometry: the generated road (straight with lane profile / fork, or a 4-way crossroad).

Frames: SUMO net frame (x east, y north). Headings: east 0, north 90, west 180, south -90.
"""
import math

from agents.stages.stage06_map.stage06_road_frame import RoadFrame
from agents.stages.stage06_map.stage06_road_frame import lane_offset
from agents.stages.common.constants import DIVERGE_D_M, DIVERGE_LEN_M, RISE_LEN_M, RISE_START_M, SPLIT_GAP_M, W
from agents.stages.common.kinematics import _ego_travel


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
