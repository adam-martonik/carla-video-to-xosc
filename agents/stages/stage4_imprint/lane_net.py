"""
The lanes of the map and where they lead (from <scene>_map.json): find a lane, find a way along lanes, find where two ways meet.
"""
import math

import networkx as nx
from shapely.geometry import LineString, Point

from agents.stages.stage4_imprint.road_frame import RoadFrame

SAME_LEVEL_M = 2.5          # ways further apart in height do not meet (a bridge)


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def line_length(pts):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


class Way:
    """A path along lanes: points with height, distance along it, and the lanes it uses."""

    def __init__(self, pts, lanes=()):
        self.pts = [pts[0]]
        for p in pts[1:]:
            if math.hypot(p[0] - self.pts[-1][0], p[1] - self.pts[-1][1]) > 1e-3:
                self.pts.append(p)
        self.frame = RoadFrame([p[:2] for p in self.pts])
        self.length = self.frame.length
        self.lanes = list(lanes)
        self.ring = False                   # leads through a roundabout
        self.stops = []                     # distances at which a lane ends at a junction

    def xy(self, s):
        return self.frame.to_xy(s)

    def heading(self, s):
        return self.frame.heading(s)

    def z(self, s):
        c = self.frame.cum
        for i in range(len(c) - 1):
            if s <= c[i + 1]:
                f = max(0.0, min(1.0, (s - c[i]) / max(c[i + 1] - c[i], 1e-9)))
                return self.pts[i][2] + f * (self.pts[i + 1][2] - self.pts[i][2])
        return self.pts[-1][2]

    def along(self, x, y):
        return self.frame.to_sd(x, y)[0]

    def is_straight(self):
        (x0, y0), (x1, y1) = self.pts[0][:2], self.pts[-1][:2]
        n = math.hypot(x1 - x0, y1 - y0) or 1.0
        return all(abs((p[0] - x0) * (y1 - y0) - (p[1] - y0) * (x1 - x0)) / n < 0.3 for p in self.pts)

    def part(self, s0, s1=None, step=2.0):
        """Points of the way from s0 to s1, at most `step` apart."""
        s1 = self.length if s1 is None else s1
        n = max(int(math.ceil((s1 - s0) / step)), 1)
        return [self.xy(s0 + (s1 - s0) * i / n) for i in range(n + 1)]


def rounded(pts, reach=5):
    """Points about 1 m apart without the small kinks where one lane leads into the next: every point moves to the mean of its
    neighbours; the first and the last one stay."""
    out = []
    for i in range(len(pts)):
        k = min(reach, i, len(pts) - 1 - i)
        near = pts[i - k:i + k + 1]
        out.append((sum(p[0] for p in near) / len(near), sum(p[1] for p in near) / len(near)))
    return out


class LaneNet:
    def __init__(self, lanes):
        self.lanes = {ln["id"]: ln for ln in lanes}
        self.frames = {i: RoadFrame([p[:2] for p in ln["line"]]) for i, ln in self.lanes.items() if len(ln["line"]) > 1}
        self.roads = {}
        for ln in lanes:
            self.roads.setdefault(ln["road"], []).append(ln)
        self.G = nx.DiGraph()
        for ln in lanes:
            self.G.add_node(ln["id"])
            for c in ln["next"]:
                if c["to"] in self.lanes:
                    self.G.add_edge(ln["id"], c["to"], via=c["via"], w=line_length(c["via"]) + line_length(self.lanes[c["to"]]["line"]))

    def lane_heading(self, lane_id, end=False):
        f = self.frames[lane_id]
        return f.heading(f.length if end else 0.0)

    def lane_heading_at(self, lane_id, s):
        return self.frames[lane_id].heading(s)

    def z_at(self, lane_id, s):
        """Height of a lane at distance s along it."""
        line, cum = self.lanes[lane_id]["line"], self.frames[lane_id].cum
        for i in range(len(cum) - 1):
            if s <= cum[i + 1]:
                f = max(0.0, min(1.0, (s - cum[i]) / max(cum[i + 1] - cum[i], 1e-9)))
                return line[i][2] + f * (line[i + 1][2] - line[i][2])
        return line[-1][2]

    def way_through(self, ids):
        """The way along the given connected lanes."""
        pts = [tuple(p) for p in self.lanes[ids[0]]["line"]]
        stops = []
        for a, b in zip(ids, ids[1:]):
            stops.append(line_length(pts))
            pts += [tuple(p) for p in self.G.edges[a, b]["via"]] + [tuple(p) for p in self.lanes[b]["line"]]
        w = Way(pts, ids)
        w.stops = stops
        w.ring = any(self.lanes[i].get("ring") for i in ids)
        return w

    def way(self, lane_id, behavior="driving", min_length=0.0):
        """Where a vehicle in this lane goes: through the next junction as it behaves (turning_left, turning_right, otherwise as
        straight as possible; through a roundabout to the matching exit), then straight on."""
        want = {"turning_left": 90.0, "turning_right": -90.0}.get(behavior, 0.0)
        h0 = self.lane_heading(lane_id, end=True)
        ids = [lane_id]
        # the first lanes behind the junction: reached without passing another road on the way, the ring excepted
        exits, front, seen, dist = [], [lane_id], {lane_id}, {lane_id: 0.0}
        while front:
            nxt = []
            for a in front:
                for b in self.G.successors(a):
                    if b in seen:
                        continue
                    seen.add(b)
                    dist[b] = dist[a] + (line_length(self.lanes[b]["line"]) if self.lanes[b].get("ring") else 0.0)
                    (nxt if self.lanes[b].get("ring") else exits).append(b)
            front = nxt
        if exits:
            goal = min(exits, key=lambda b: (round(abs(wrap(self.lane_heading(b) - h0 - want)), 1), dist[b], self.lanes[b]["index"]))
            ids = nx.dijkstra_path(self.G, lane_id, goal, weight="w")
        w = self.way_through(ids)
        while w.length < min_length:
            h = self.lane_heading(ids[-1], end=True)
            opts = [b for b in self.G.successors(ids[-1]) if b not in ids]
            if not opts:
                break
            ids.append(min(opts, key=lambda b: abs(wrap(self.lane_heading(b) - h))))
            w = self.way_through(ids)
        return w

    def nearest(self, x, y, heading=None, max_d=6.0, lanes=None, z=None):
        """(lane id, distance along it, offset) of the best lane at x, y; lanes that run against `heading` do not count."""
        best = None
        for i in (lanes if lanes is not None else self.frames):
            f = self.frames.get(i)
            if f is None:
                continue
            s, d = f.to_sd(x, y)
            px, py = f.to_xy(s)
            gap = math.hypot(x - px, y - py)
            if gap > max_d or (heading is not None and abs(wrap(f.heading(s) - heading)) > 60.0):
                continue
            if z is not None and abs(self.z_at(i, s) - z) > SAME_LEVEL_M:
                continue
            if best is None or gap < best[0] - 1e-6:
                best = (gap, i, s, d)
        return best[1:] if best else None


def meet(a, b, near=1.5):
    """Where way `a` first comes upon way `b`: (distance along a, distance along b), or None when they never meet."""
    la, lb = LineString([p[:2] for p in a.pts]), LineString([p[:2] for p in b.pts])
    x = la.intersection(lb)
    cand = []
    for g in getattr(x, "geoms", [x]):
        if not g.is_empty and g.geom_type == "Point":
            cand.append((la.project(g), lb.project(g)))
        elif not g.is_empty and g.geom_type == "LineString":        # they share a stretch of lane
            cand += [(la.project(Point(c)), lb.project(Point(c))) for c in (g.coords[0], g.coords[-1])]
    if not cand:                                            # they run into each other without crossing
        n = int(a.length / 0.5)
        for i in range(n + 1):
            p = Point(a.xy(0.5 * i))
            if lb.distance(p) < near:
                cand.append((0.5 * i, lb.project(p)))
                if abs(a.z(cand[-1][0]) - b.z(cand[-1][1])) < SAME_LEVEL_M:
                    break
    cand = [c for c in cand if abs(a.z(c[0]) - b.z(c[1])) < SAME_LEVEL_M]
    return min(cand) if cand else None
