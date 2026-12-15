"""
The ego car's way through the network as one line ("axis"): stage 4 measures distance along it and offset across it, whatever
the road looks like. Also lists the junctions on that way, with the roads that meet there.
"""
import math

import networkx as nx

from agents.stages.stage3_map.road_frame import RoadFrame

CROSSING_DEG = (30.0, 150.0)        # a road that meets the ego road at such an angle crosses or joins it; less is a ramp


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def heading(a, b):
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def length(line):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(line, line[1:]))


def by_road(lanes):
    roads = {}
    for ln in lanes:
        roads.setdefault(ln["road"], []).append(ln)
    for v in roads.values():
        v.sort(key=lambda ln: ln["index"])
    return roads


def road_graph(lanes):
    G = nx.DiGraph()
    for ln in lanes:
        G.add_node(ln["road"])
    by_id = {ln["id"]: ln for ln in lanes}
    for ln in lanes:
        for c in ln["next"]:
            G.add_edge(ln["road"], by_id[c["to"]]["road"], weight=length(by_id[c["to"]]["line"]), turn=c["turn"])
    return G


def find_route(lanes, first, last):
    """Road ids from `first` to `last`, or None when no lanes connect them."""
    try:
        return nx.shortest_path(road_graph(lanes), first, last, weight="weight")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


def opposite_roads(lanes):
    """{road id: id of the road between the same two nodes in the other direction}."""
    ends = {}
    for ln in lanes:
        ends.setdefault((ln["from"], ln["to"]), []).append(ln)
    out = {}
    for ln in lanes:
        best = None
        for o in ends.get((ln["to"], ln["from"]), []):
            a, b = ln["line"][len(ln["line"]) // 2], o["line"][len(o["line"]) // 2]
            mid = min(math.hypot(p[0] - q[0], p[1] - q[1]) for p in ln["line"] for q in o["line"])
            if best is None or mid < best[0]:
                best = (mid, o["road"])
        if best and best[0] < 12.0:
            out[ln["road"]] = best[1]
    return out


def lane_route(lanes, route, index):
    """The lane centre line along the roads of `route`, starting in lane `index`. Where the lane does not lead on, it changes to
    the nearest one that does. Returns [(x, y, z, left)], left = metres from there to the left edge of the road's lanes."""
    roads = by_road(lanes)
    by_id = {ln["id"]: ln for ln in lanes}
    pts = []

    def left_of(ln):
        return sum(q["width_m"] for q in roads[ln["road"]] if q["index"] > ln["index"]) + 0.5 * ln["width_m"]

    cur = min(roads[route[0]], key=lambda ln: abs(ln["index"] - index))
    for i, rid in enumerate(route):
        use, con = cur, None
        if i + 1 < len(route):
            ok = [(abs(ln["index"] - cur["index"]), q, ln, c) for ln in roads[rid] for q, c in enumerate(ln["next"])
                  if by_id[c["to"]]["road"] == route[i + 1]]
            if not ok:
                raise ValueError("no lane leads from %s to %s" % (rid, route[i + 1]))
            _, _, use, con = min(ok, key=lambda o: (o[0], abs(by_id[o[3]["to"]]["index"] - cur["index"]), o[1]))
        if use is cur:
            pts += [(p[0], p[1], p[2], left_of(cur)) for p in cur["line"]]
        else:                                                   # change lanes in the middle of the road
            a, b = RoadFrame([p[:2] for p in cur["line"]]), RoadFrame([p[:2] for p in use["line"]])
            n = max(int(a.length / 2.0), 4)
            for q in range(n + 1):
                u = q / n
                f = max(0.0, min(1.0, (u - 0.25) / 0.5))
                f = f * f * (3.0 - 2.0 * f)
                (xa, ya), (xb, yb) = a.to_xy(a.length * u), b.to_xy(b.length * u)
                za = cur["line"][0][2] + (cur["line"][-1][2] - cur["line"][0][2]) * u
                pts.append((xa + (xb - xa) * f, ya + (yb - ya) * f, za, left_of(cur) + (left_of(use) - left_of(cur)) * f))
        if con:
            nxt = by_id[con["to"]]
            l0, l1, n = left_of(use), left_of(nxt), len(con["via"])
            pts += [(p[0], p[1], p[2], l0 + (l1 - l0) * (q + 1) / (n + 1)) for q, p in enumerate(con["via"])]
            cur = nxt
    out = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > 0.05:
            out.append(p)
    return out


def axis_from_lanes(lanes, route, index):
    """The axis of a route that turns: the left edge of the ego road's lanes, taken from the lane the ego car follows.
    Returns (points, sections)."""
    path = lane_route(lanes, route, index)
    line = []
    for i, p in enumerate(path):
        a, b = path[max(i - 1, 0)], path[min(i + 1, len(path) - 1)]
        n = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0
        q = (p[0] - (b[1] - a[1]) / n * p[3], p[1] + (b[0] - a[0]) / n * p[3])
        if not line or math.hypot(q[0] - line[-1][0], q[1] - line[-1][1]) > 0.2:
            line.append(q)
    frame = RoadFrame(line)
    roads = by_road(lanes)
    secs = []
    for rid in route:
        ln = roads[rid][0]
        s1 = frame.to_sd(*ln["line"][-1][:2])[0]
        secs.append({"s0": secs[-1]["s1"] if secs else 0.0, "s1": max(s1, (secs[-1]["s1"] if secs else 0.0) + 0.1), "n": len(roads[rid]), "m": 0})
    secs[-1]["s1"] = frame.length
    merged = [secs[0]]
    for sc in secs[1:]:
        if sc["n"] == merged[-1]["n"]:
            merged[-1]["s1"] = sc["s1"]
        else:
            merged.append(sc)
    return line, merged


def junctions_on(lanes, nodes, route, frame, index):
    """The nodes the ego car drives through where other roads meet its own:
    {"id", "s0", "s1" (the junction box along the axis), "s", "signals", "crossing", "arms": [{"angle_deg", "in", "out"}]}.
    "in": lanes that lead towards the junction, "out": lanes that lead away from it, right-most first."""
    roads = by_road(lanes)
    opp = opposite_roads(lanes)
    signals = {n["id"]: n["signals"] for n in nodes}
    ring = {rid for rid, lns in roads.items() if lns[0].get("ring")}

    def around(node):
        """The nodes of the roundabout that `node` is part of; just the node itself at a plain junction."""
        nodes_, todo = {node}, [node]
        while todo:
            n = todo.pop()
            for rid in ring:
                ends = (roads[rid][0]["from"], roads[rid][0]["to"])
                if n in ends:
                    todo += [e for e in ends if e not in nodes_]
                    nodes_.update(ends)
        return nodes_

    out, i = [], 0
    while i + 1 < len(route):
        a, e = route[i], i + 1
        while route[e] in ring and e + 1 < len(route):      # a roundabout is one junction, from the entry to the exit
            e += 1
        b, i = route[e], e
        here = around(roads[a][0]["to"])
        la = min(roads[a], key=lambda ln: abs(ln["index"] - index))
        lb = min(roads[b], key=lambda ln: abs(ln["index"] - index))
        h = heading(la["line"][-2], la["line"][-1])
        own = {a, b, opp.get(a), opp.get(b)} | ring
        arms, used = [], set()
        for rid, lns in roads.items():
            into = lns[0]["to"] in here
            if rid in own or rid in used or not (into or lns[0]["from"] in here):
                continue
            ln = lns[0]["line"]
            ang = wrap((heading(ln[-1], ln[-2]) if into else heading(ln[0], ln[1])) - h)
            arm = {"angle_deg": round(ang, 1), "in": [x["id"] for x in lns] if into else [], "out": [] if into else [x["id"] for x in lns]}
            other = opp.get(rid)
            if other and other not in own:
                arm["out" if into else "in"] = [x["id"] for x in roads[other]]
                used.add(other)
            used.add(rid)
            arms.append(arm)
        ang = wrap(heading(lb["line"][0], lb["line"][1]) - h)
        if opp.get(b) and abs(ang) > CROSSING_DEG[0]:       # the road the ego car turns into: others come from there too
            arms.append({"angle_deg": round(ang, 1), "in": [x["id"] for x in roads[opp[b]]], "out": [x["id"] for x in roads[b]]})
        if not arms:
            continue
        s0 = frame.to_sd(*la["line"][-1][:2])[0]
        s1 = max(frame.to_sd(*lb["line"][0][:2])[0], s0 + 0.1)
        out.append({"id": roads[a][0]["to"], "s0": round(s0, 2), "s1": round(s1, 2), "s": round(0.5 * (s0 + s1), 2),
                    "signals": any(signals.get(n) for n in here), "crossing": any(CROSSING_DEG[0] <= abs(x["angle_deg"]) <= CROSSING_DEG[1] for x in arms),
                    "arms": sorted(arms, key=lambda x: x["angle_deg"])})
    return out


def choose_route(lanes, spec, need_m, start_road=None):
    """The ego car's route on somebody else's map: straight on from the road that fits best. Fits: long enough, as many lanes as
    were seen, and a junction with the sides from which vehicles were seen crossing. Returns (route, score notes)."""
    roads = by_road(lanes)
    G = road_graph(lanes)
    opp = opposite_roads(lanes)
    want_n = spec["road"]["lanes_per_direction"]
    sides = {a["relation"] for a in spec["actors"] if a["relation"] in ("cross_left", "cross_right") and a["type"] != "pedestrian"}
    turn = {"turn_left": "l", "turn_right": "r"}.get(spec["ego"].get("behavior"), "s")
    best = None
    for rid in ([start_road] if start_road else sorted(roads)):
        if rid not in roads:
            raise ValueError("the map has no road %r" % rid)
        route, total, seen_sides, turned = [rid], length(roads[rid][0]["line"]), set(), False
        while total < need_m:
            opts = [(0 if G.edges[route[-1], n]["turn"] == (turn if not turned else "s") else (1 if G.edges[route[-1], n]["turn"] == "s" else 2), n)
                    for n in G.successors(route[-1]) if n not in route]
            if not opts:
                break
            rank, n = min(opts)
            turned = turned or (rank == 0 and turn != "s")
            node = roads[route[-1]][0]["to"]
            h = heading(*roads[route[-1]][0]["line"][-2:])
            for o, lns in roads.items():
                if lns[0]["to"] == node and o != route[-1] and o != opp.get(n):
                    ang = wrap(heading(lns[0]["line"][-1], lns[0]["line"][-2]) - h)
                    if 30.0 < ang < 150.0:
                        seen_sides.add("cross_left")
                    elif -150.0 < ang < -30.0:
                        seen_sides.add("cross_right")
            route.append(n)
            total += length(roads[n][0]["line"])
        score = (min(total, need_m) < need_m - 1.0, len(sides - seen_sides), abs(len(roads[rid]) - want_n),
                 bool(opp.get(rid)) == bool(spec["road"].get("one_way")), -min(total, need_m))
        if best is None or score < best[0]:
            best = (score, route)
    notes = []
    if best[0][0]:
        notes.append("map: no route on it is %.0f m long, the scene may run out of road" % need_m)
    if best[0][1]:
        notes.append("map: no junction on the route has the side roads the crossing vehicles need")
    return best[1], notes
