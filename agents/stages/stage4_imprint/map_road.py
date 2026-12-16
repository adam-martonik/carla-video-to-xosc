"""
The map a corner case is imprinted on, read from <scene>_map.json (agents/stages/README.md describes the format).

The ego car's way through the map is the axis: distance s along it, offset d across it (+ = left), lane index k = 0 (right-most)
.. L - 1. That holds for every kind of road. Everything beside that way is found through the lanes (lane_net.py).
Frames: SUMO net frame (x east, y north). Headings: east 0, north 90, west 180, south -90.
"""
import math

from agents.stages.stage4_imprint.constants import W
from agents.stages.stage4_imprint.lane_net import LaneNet, Way
from agents.stages.stage4_imprint.road_frame import RoadFrame, lane_offset

MAP_VERSION = 2


class MapRoad:
    def __init__(self, road_map):
        if road_map.get("version") != MAP_VERSION:
            raise ValueError("map description version %r, expected %d" % (road_map.get("version"), MAP_VERSION))
        ax = road_map["axis"]
        self.L = ax["lanes"]                            # lanes in the ego direction (widest extent)
        self.Lw = ax["lanes_opposite"]
        self.W = ax["lane_width_m"]
        self.one_way = ax["one_way"]
        self.frame = RoadFrame(ax["centerline"])
        self.length = ax["length_m"]
        self.end_s = ax["end_s"]                        # last usable s
        self.sections = ax["sections"]                  # lane sections along s
        self.split = ax["split"]                        # index of the section where a measured branch leaves, or None
        self.start_s = ax["start_s"]                    # where the ego car starts; None: to be chosen from the timing
        self.bent = bool(ax.get("bent"))                # the ego car turns off or drives round: its lane is not parallel to the axis
        self.roads = ax["roads"]
        shape = ax["branch_shape"]
        self.diverge_d_m, self.diverge_len_m = shape["diverge_d_m"], shape["diverge_len_m"]
        self.rise_start_m, self.rise_len_m = shape["rise_start_m"], shape["rise_len_m"]
        self.walls = {side for side in ("left", "right") if (road_map.get("road_plan") or {}).get("edge_" + side) == "barrier"}
        self.shoulder_m = float(road_map.get("shoulder_m") or 3.0)
        self.fork = (road_map.get("road_plan") or {}).get("fork")
        self.net = LaneNet(road_map["lanes"])
        self.junctions = road_map["junctions"]
        self.has_height = any(abs(p[2]) > 0.01 for ln in road_map["lanes"] for p in ln["line"])

    def measured_frame(self):
        """The line along which the positions of other vehicles were measured: the ego car's road, and where the ego car drives into a
        roundabout, the road in front of it and straight on from there."""
        before = []
        for r in self.roads:
            lanes = self.net.roads.get(r) or []
            if any(ln.get("ring") for ln in lanes):
                break
            before = lanes
        else:
            return self.frame
        if not self.bent or not before:
            return self.frame
        f = self.frame
        s = max(f.to_sd(*ln["line"][-1][:2])[0] for ln in before)
        h = math.radians(f.heading(s - 1.0))
        x, y = f.to_xy(s)
        return RoadFrame([p for p, q in zip(f.pts, f.cum) if q < s - 0.5] + [(x, y), (x + 300.0 * math.cos(h), y + 300.0 * math.sin(h))])

    # junctions on the ego car's way ------------------------------------------------------------------
    def crossings(self):
        """Junctions where other roads cross or join at an angle (a ramp does not count)."""
        return [j for j in self.junctions if j["crossing"]]

    def side_road(self, relation):
        """(junction, arm) from which a vehicle can come from that side, the arm closest to a right angle first; (None, None)
        when no such road was seen."""
        want = 90.0 if relation == "cross_left" else -90.0
        best = None
        for j in self.crossings():
            for arm in j["arms"]:
                if arm["in"] and 20.0 < arm["angle_deg"] * (1.0 if want > 0 else -1.0) < 160.0:
                    key = abs(arm["angle_deg"] - want)
                    if best is None or key < best[0] - 15.0:         # of similar ones the first on the way
                        best = (key, j, arm)
        return (best[1], best[2]) if best else (None, None)

    def lane_way(self, k):
        """The way of a vehicle that stays in lane k of the ego road."""
        if not self.bent:
            f = self.frame
            d = lane_offset(self.L, k, self.W)
            own = [ln["id"] for r in self.roads for ln in self.net.roads.get(r, [])] if self.has_height else []
            pts = []
            for s in f.cum:
                x, y = f.to_xy(s, d)
                hit = self.net.nearest(x, y, f.heading(s), 20.0, own) if own else None
                pts.append((x, y, self.net.z_at(hit[0], hit[1]) if hit else 0.0))
            return Way(pts)
        lanes = self.net
        here = sorted(lanes.roads[self.roads[0]], key=lambda ln: ln["index"])
        cur = here[min(max(k - (self.L - len(here)), 0), len(here) - 1)]["id"]
        ids = [cur]
        for r in self.roads[1:]:
            nxt = [b for b in lanes.G.successors(ids[-1]) if lanes.lanes[b]["road"] == r]
            if not nxt:                             # this lane does not lead there: take the neighbour that does
                idx = lanes.lanes[ids[-1]]["index"]
                ok = [(abs(ln["index"] - idx), ln["id"], b) for ln in lanes.roads[lanes.lanes[ids[-1]]["road"]]
                      for b in lanes.G.successors(ln["id"]) if lanes.lanes[b]["road"] == r]
                if not ok:
                    break
                _, ids[-1], b = min(ok)
                if len(ids) > 1 and not lanes.G.has_edge(ids[-2], ids[-1]):
                    lanes.G.add_edge(ids[-2], ids[-1], via=[], w=0.0)
                nxt = [b]
            ids.append(min(nxt, key=lambda b: lanes.lanes[b]["index"]))
        return lanes.way_through(ids)

    @property
    def varying(self):
        """The lane count changes along the road."""
        return bool(self.sections) and (len(self.sections) > 1 or self.sections[0]["m"] != 0)

    def section(self, s):
        for sc in self.sections:
            if s < sc["s1"]:
                return sc
        return self.sections[-1]

    def lane_gap(self, x, y):
        """Distance (m) from the edge of the nearest lane; 0 on it."""
        hit = self.net.nearest(x, y, None, 200.0)
        if hit is None:
            return 200.0
        px, py = self.net.frames[hit[0]].to_xy(hit[1])
        return max(math.hypot(x - px, y - py) - 0.5 * self.W, 0.0)

    def barriers_at(self, s):
        """{"right" | "left" | "gore": d} of the barriers at distance s: where the simulation puts them (agents/stages/README.md)."""
        sc, fork, out = self.section(s), self.fork, {}
        pulled = 0.0
        if fork and s > float(fork["s_b"]):
            u = max(0.0, min(1.0, (s - float(fork["s_b"])) / max(float(fork.get("diverge_len_m", 100.0)), 1.0)))
            pulled = float(fork.get("diverge_d_m", 10.0)) * u * u * (3.0 - 2.0 * u)
        for side in self.walls:
            if side == "left" and not self.one_way:
                continue
            away = bool(fork and s >= float(fork["s_b"]) and fork.get("side") == side and fork.get("leave_j"))
            if side == "right":
                edge = (max(fork["leave_j"]) + 1) * self.W + pulled if away else (sc["m"] + sc["n"]) * self.W
                out["right"] = -(edge + self.shoulder_m + 0.3)
            else:
                edge = -min(fork["leave_j"]) * self.W + pulled if away else -sc["m"] * self.W
                out["left"] = edge + self.shoulder_m + 0.3
        split = next((q for q in self.sections if q.get("branch")), None) if not fork else None
        if split and s >= split["s0"]:                          # the other road is on that side, with a barrier between the two
            left = split["branch"].get("side") == "left"
            edge, out_ = (-sc["m"] * self.W, 1.0) if left else (-(sc["m"] + sc["n"]) * self.W, -1.0)
            out.pop("left" if left else "right", None)
            if self.walls and self.lane_gap(*self.frame.to_xy(s, edge + out_ * 1.6)) >= 1.5:
                out["gore"] = edge + out_ * 0.7
        if self.walls and pulled >= 3.2:
            out["gore"] = -sc["m"] * self.W + 0.7 if fork.get("side") == "left" else -(sc["m"] + sc["n"]) * self.W - 0.7
        return out

    def lanes_at(self, s):
        """Indices k of the lanes that exist at distance s."""
        sc = self.section(s)
        return list(range(self.L - sc["m"] - sc["n"], self.L - sc["m"]))

    def has_lane(self, s, k):
        return k in self.lanes_at(s)

    def clamp_lane(self, s, k):
        """The existing lane at s nearest to lane k."""
        return min(self.lanes_at(s), key=lambda q: (abs(q - k), q))

    def right_edge_d(self, s):
        """Lateral offset of the right edge of the ego carriageway at s."""
        sc = self.section(s)
        return -(sc["m"] + sc["n"]) * self.W

    def end_point(self, k):
        """Route end for a vehicle in lane k: the same lane at the end of the road, or the nearest lane that is left there."""
        return list(self.lane_point(self.end_s, self.clamp_lane(self.end_s, k)))

    def off(self, k):
        """Offset of lane index k (0 = right-most lane of a direction) from the road centre line."""
        return (self.L - 0.5 - k) * self.W

    def lane_point(self, s, k):
        """Centre of lane k (0 = right-most) of the main carriageway, at distance s along the road (straight roads)."""
        return self.frame.to_xy(s, lane_offset(self.L, k, self.W))

    def lane_heading(self, s):
        return self.frame.heading(s)

    def opposite_lane_point(self, s, k):
        """Centre of lane k of the opposite carriageway at distance s along the road."""
        k = max(0, min(int(k), self.Lw - 1))
        return self.frame.to_xy(s, -lane_offset(self.Lw, k, self.W))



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
