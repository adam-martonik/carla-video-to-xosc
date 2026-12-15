"""
The road a corner case is imprinted on, read from <scene>_map.json (agents/stages/README.md describes the format).

Frames: SUMO net frame (x east, y north). Headings: east 0, north 90, west 180, south -90.
Straight road: road coordinates s along the centreline, lane index k = 0 (right-most) .. L - 1.
"""
from agents.stages.stage4_imprint.constants import W
from agents.stages.stage4_imprint.road_frame import RoadFrame, lane_offset

MAP_VERSION = 1


class MapRoad:
    def __init__(self, road_map):
        if road_map.get("version") != MAP_VERSION:
            raise ValueError("map description version %r, expected %d" % (road_map.get("version"), MAP_VERSION))
        self.kind = road_map["kind"]                    # "straight" or "crossroad"
        self.L = road_map["lanes"]                      # lanes in the ego direction (widest extent)
        self.Lw = road_map["lanes_opposite"]
        self.W = road_map["lane_width_m"]
        self.one_way = road_map["one_way"]
        self.sections = self.frame = self.C = self.end_s = self.split = None
        if self.kind == "straight":
            self.frame = RoadFrame(road_map["centerline"])
            self.length = road_map["length_m"]
            self.end_s = road_map["end_s"]              # last usable s
            self.sections = road_map["sections"]        # lane sections along s (lane profile / fork)
            self.split = road_map["split"]              # index of the section where a branch leaves
            shape = road_map["branch_shape"]
            self.diverge_d_m, self.diverge_len_m = shape["diverge_d_m"], shape["diverge_len_m"]
            self.rise_start_m, self.rise_len_m = shape["rise_start_m"], shape["rise_len_m"]
        else:
            self.C = tuple(road_map["center"])
            self.half_j = road_map["half_junction_m"]   # half size of the junction box

    @property
    def varying(self):
        """The lane count changes along the road."""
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

    def opposite_lane_point(self, s, k):
        """Centre of lane k of the opposite carriageway at distance s along the road."""
        k = max(0, min(int(k), self.Lw - 1))
        return self.frame.to_xy(s, -lane_offset(self.Lw, k, self.W))

    def northbound_x(self, k):
        return self.C[0] + self.off(k)

    def southbound_x(self, k):
        return self.C[0] - self.off(k)


def _smooth(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def lane_centres(road, s, oncoming=False):
    """Lateral offsets (road frame, + left) of the centres of the lanes that exist at distance s: the ego direction's lanes
    there and, after a fork, the branch's lanes pulled away to their side; the opposite carriageway's lanes for oncoming cars."""
    lw = getattr(road, "W", W)
    if oncoming:
        return [-lane_offset(road.Lw, k, lw) for k in range(road.Lw)] if not road.one_way else []
    out = [lane_offset(road.L, k, lw) for k in road.lanes_at(s)]
    b = road.split
    if b is not None and s > road.sections[b]["s0"]:
        a_sec, b_sec = road.sections[b - 1], road.sections[b]
        br = b_sec["branch"]
        left = br["side"] == "left"
        leave = range(a_sec["m"], b_sec["m"]) if left else range(b_sec["m"] + b_sec["n"], a_sec["m"] + a_sec["n"])
        f = road.diverge_d_m * _smooth((s - b_sec["s0"]) / road.diverge_len_m) * (1.0 if left else -1.0)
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
