"""
What was seen along the ego car's road -> a road network (graph.py).

`road.features` in the scene description lists it, each with `at_m`, the distance from where the ego car starts (None: not known,
the imprint stage then chooses the start):

  junction       arms [{"angle_deg", "lanes", "lanes_opposite"}], "through" (the ego road goes on ahead), "signals"
  roundabout     the same, plus "radius_m" and "lanes" (in the ring)
  on_ramp, exit  "side", "lanes", "length_m" (of the extra lane), "rise_m" (height of the far end)
  crossing_road  "angle_deg", "height_m" (above the ego road; negative: the ego car is on the bridge), "lanes", "lanes_opposite",
                 "crosses" ("left" or "right": it crosses only the roads on that side, "height_m" is above those),
                 "reach_m" (how far from the ego road it ends there; the ground under it is open as far as that)

Angles are seen from the ego car: 0 straight on, 90 left, -90 right. `lanes` of an arm lead towards the junction, `lanes_opposite`
away from it. Nothing is added that is not listed; what cannot be built is left out with a note.
"""
import math

from agents.stages.stage3_map.constants import DIVERGE_D_M, DIVERGE_LEN_M, RISE_LEN_M, RISE_START_M
from agents.stages.stage3_map.generated import _smooth
from agents.stages.stage3_map.graph import RoadGraph, opposite_id

ARM_M = 100.0               # length of a side road; only its first metres were seen
CROSSING_HALF_M = 120.0
BESIDE_GAP_M = 7.0          # a bridge that does not cross the ego road ends this far beside its lanes (shoulder and barrier fit in)
RAMP_M = 120.0              # a ramp comes in over this distance
RAMP_D_M = 25.0             # ... from this far beside the road
MIN_ARM_GAP_DEG = 25.0
SAME_LEVEL_M = 2.0           # roads whose heights differ by less meet
BEND_M = 95.0                # the road on a bridge can bend to meet the ego road up to this far behind the bridge
OPEN_FROM_M = 8.0            # the ego road stands on the ground: under a bridge that meets it the ground is open from here on
BRIEF_M = 15.0               # a ramp is level for this long before it meets that road
OFF_MIDDLE = 0.85            # share of the radius by which a road may pass the middle of a roundabout
EGO_DRIVES_FROM_M = 100.0   # road in front of a junction whose distance is not known


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def joined(features, s_ego, z_ego, z_beside):
    """A bridge that crosses only the roads on one side ends at the ego road. Where that has climbed to the height of the bridge, the two
    roads meet: the bridge becomes a side road of a junction. When the ego road gets there only behind the bridge, the road on the bridge
    bends towards that place. z_ego(s), z_beside(s, side): height of the ego road and of the road beside it."""
    out, notes = [], []
    for f in features:
        side = f.get("crosses") if f["kind"] == "crossing_road" else None
        s = s_ego + f["at_m"]
        meets = None
        if side and f["height_m"] > 0.0:
            z = z_beside(s, side) + f["height_m"]
            up = next((q for q in range(int(s - BEND_M), int(s + BEND_M)) if z_ego(q) >= z - 0.3 and z_ego(q) - z_beside(q, side) > SAME_LEVEL_M), None)
            if up is not None and max(up + BRIEF_M, s) <= s + BEND_M and abs(z_ego(max(up + BRIEF_M, s)) - z) <= SAME_LEVEL_M:
                meets = max(up + BRIEF_M, s)
        if meets is not None:
            angle = wrap(f["angle_deg"])
            if (angle > 0.0) != (side == "left"):
                angle = wrap(angle + 180.0)
            arm = {"angle_deg": angle, "lanes": f["lanes_opposite"] if side == "right" else f["lanes"],
                   "lanes_opposite": f["lanes"] if side == "right" else f["lanes_opposite"], "length_m": 2.0 * CROSSING_HALF_M, "evidence": f.get("evidence", "seen"),
                   "reach_m": f.get("reach_m"), "bridge_at": {"s": s, "angle_deg": angle}}
            if meets - s > 8.0:
                arm.update(bend={"s": s, "angle_deg": angle}, angle_deg=math.copysign(135.0, angle))
            notes.append("crossing_road at %.0f m: the ego road has climbed to its height at %.0f m, the two roads meet" % (f["at_m"], meets - s_ego))
            f = {"kind": "junction", "at_m": meets - s_ego, "through": True, "signals": False, "arms": [arm], "bridge": True}
        out.append(f)
    return out, notes


def open_span(line, at, heading, reach, clear):
    """The points (x, y, z) of the line of a bridge that lie between `clear` and `reach` metres from `at`, in the direction of the heading."""
    ux, uy = math.cos(math.radians(heading)), math.sin(math.radians(heading))
    out = []
    for a, b in zip(line, line[1:]):
        n = max(int(math.dist(a[:2], b[:2]) / 2.0), 1)
        out += [tuple(a[k] + (b[k] - a[k]) * i / n for k in (0, 1, 2)) for i in range(n)]
    return [p for p in out + [tuple(line[-1])] if clear <= (p[0] - at[0]) * ux + (p[1] - at[1]) * uy <= reach]


def span(f, s_ego):
    """[s0, s1] of the ego road that a feature takes up, plus what it needs on both sides."""
    s = s_ego + f["at_m"]
    if f["kind"] == "junction":
        return s - 20.0, s + 20.0
    if f["kind"] == "roundabout":
        return s - f["radius_m"] - 15.0, s + f["radius_m"] + 15.0
    if f["kind"] in ("on_ramp", "exit"):
        return s, s + f["length_m"]
    return s - 1.0, s + 1.0


def rise_at(branch, s, s_b, z_main):
    """How much higher than the ego road a branch is at s that left it at s_b. When it is the ego road that climbs, the branch simply
    stays at its height, until it is as far below as it was measured."""
    rise = branch.get("rise_m", 0.0)
    climbed = z_main(s) - z_main(s_b)
    if rise < 0.0 and z_main(s_b + RISE_START_M + RISE_LEN_M) - z_main(s_b) > 0.5:
        return min(0.0, max(rise, -climbed))
    return rise * _smooth((s - s_b - RISE_START_M) / RISE_LEN_M)


def branch_rise(sections, s, side, z_main):
    """The same for the lanes that have left the ego road on this side before s; 0 when there are none."""
    for sc in sections:
        br = sc.get("branch") or {}
        if br.get("side") == side and sc["s0"] <= s:
            return rise_at(br, s, sc["s0"], z_main)
    return 0.0


def g_split_left(sections, s):
    """Whether the lanes on the left have left the ego road before s (the opposite carriageway then follows them)."""
    return any((sc.get("branch") or {}).get("side") == "left" and sc["s0"] <= s for sc in sections)


class _Main:
    """The ego road cut into pieces with a constant number of lanes."""

    def __init__(self, sections, lanes_opposite, one_way, width):
        self.secs = [{"s0": a["s0"], "s1": a["s1"], "n": a["n"], "m": a["m"]} for a in sections]
        self.Lw, self.one_way, self.W = (0 if one_way else lanes_opposite), one_way, width

    def cut(self, s):
        for i, sc in enumerate(self.secs):
            if sc["s0"] + 1.0 < s < sc["s1"] - 1.0:
                self.secs[i:i + 1] = [dict(sc, s1=s), dict(sc, s0=s)]
                return

    def extra_lanes(self, s0, s1, side, n):
        self.cut(s0)
        self.cut(s1)
        if side == "left":                              # make room on the left without moving the lanes that are there
            for sc in self.secs:
                sc["m"] += n
        for sc in self.secs:
            if s0 - 1.0 < sc["s0"] and sc["s1"] < s1 + 1.0:
                sc["n"] += n
                if side == "left":
                    sc["m"] -= n

    def at(self, s):
        return next((sc for sc in self.secs if s < sc["s1"] - 1e-6), self.secs[-1])


def _beside(offset, r):
    """How far off the middle of a roundabout a road meets it: not so far that it would miss the ring."""
    return max(-OFF_MIDDLE * r, min(OFF_MIDDLE * r, float(offset or 0.0)))


def _meets_at(angle, offset, r):
    """Direction (deg) from the middle of the ring to where a road that leads away at `angle` meets it."""
    return angle - math.degrees(math.asin(_beside(offset, r) / r))


def compose(frame, sections, lanes_opposite, one_way, width, features, s_ego, behavior="cruise", speed_ms=15.0, z_main=None):
    """Returns (graph, info). info: "pieces" [(road id, s0, s1, n, m)] of the ego road, "last" (road on which the ego car leaves,
    with "-" in front when it drives against the road's line), "bent" (the ego car leaves the line of its road), "notes"."""
    g, notes = RoadGraph(), []
    z_main = z_main or (lambda s: 0.0)
    main = _Main(sections, lanes_opposite, one_way, width)
    W = width
    feats, taken = [], []
    for f in sorted(features, key=lambda f: f["at_m"]):
        a, b = span(f, s_ego)
        if b > frame.length - 5.0 or a < 5.0:
            notes.append("%s at %.0f m: outside the simulated road, left out" % (f["kind"], f["at_m"]))
            continue
        if f["kind"] in ("on_ramp", "exit") and f["side"] == "left" and not one_way:
            notes.append("%s at %.0f m: a ramp on the left would cross the oncoming lanes, left out" % (f["kind"], f["at_m"]))
            continue
        if f["kind"] != "crossing_road":
            if any(a < q and p < b for p, q in taken):
                notes.append("%s at %.0f m: overlaps what is built there already, left out" % (f["kind"], f["at_m"]))
                continue
            taken.append((a, b))
        feats.append(dict(f, s=s_ego + f["at_m"]))
        if f["kind"] in ("on_ramp", "exit"):
            main.extra_lanes(a, b, f["side"], f["lanes"])
    gap = min(sc["m"] for sc in main.secs)
    for sc in main.secs:
        sc["m"] -= gap
    info = {"pieces": [], "last": None, "bent": False, "notes": notes, "left_shift_lanes": gap, "ring_roads": [], "ramp_roads": [],
            "high": set(),                                  # junctions with a bridge: it passes above the roads beside the ego road
            "spans": []}                                    # [(road, its points with open ground below)]

    def pt(s, d=0.0):
        return frame.to_xy(s, d) + (z_main(s),)

    # the places where the ego road is interrupted by a junction or a roundabout, and where the ego car goes there
    stops, end_s = [], frame.length
    for f in feats:
        if f["kind"] not in ("junction", "roundabout"):
            continue
        r = f["radius_m"] if f["kind"] == "roundabout" else 0.0
        h_in, h_out = frame.heading(f["s"] - r - 1.0), frame.heading(min(f["s"] + r + 1.0, frame.length))
        arms = []
        off = _beside(f.get("offset_m"), r) if r else 0.0
        on_ring = [180.0 + math.degrees(math.asin(off / r))] + ([-math.degrees(math.asin(off / r))] if f["through"] else []) if r else []
        for arm in sorted(f["arms"], key=lambda a: a["angle_deg"] != f.get("ego_exit_deg")) if r else f["arms"]:
            at = _meets_at(arm["angle_deg"], arm.get("offset_m"), r) if r else None
            if r and any(abs(wrap(at - q)) < MIN_ARM_GAP_DEG for q in on_ring):
                notes.append("%s at %.0f m: the road at %.0f deg meets the ring where another one does, left out" % (f["kind"], f["at_m"], arm["angle_deg"]))
                continue
            used = [180.0] + ([wrap(h_out - h_in)] if f["through"] else []) + [x["angle_deg"] for x in arms]
            if any(abs(wrap(arm["angle_deg"] - u)) < MIN_ARM_GAP_DEG for u in used):
                notes.append("%s at %.0f m: the road at %.0f deg lies on another one, left out" % (f["kind"], f["at_m"], arm["angle_deg"]))
                continue
            arms.append(arm)
            if r:
                on_ring.append(at)
        want = f.get("ego_exit_deg")
        if want is None:
            want = {"turn_left": 90.0, "turn_right": -90.0}.get(behavior, 0.0)
        leaving = [a for a in arms if a["lanes_opposite"] > 0]
        exits = [(abs(wrap(a["angle_deg"] - want)), 1, a) for a in leaving] + ([(abs(wrap(h_out - h_in - want)), 0, None)] if f["through"] else [])
        if not exits:
            notes.append("%s at %.0f m: no road leads away from it, left out" % (f["kind"], f["at_m"]))
            continue
        exit_arm = min(exits, key=lambda e: e[:2])[2]
        if not f["through"] and f.get("ego_exit_deg") is None and behavior not in ("turn_left", "turn_right"):
            notes.append("%s at %.0f m: the ego road ends there and the ego car's turn is not known; it takes the road at %.0f deg"
                         % (f["kind"], f["at_m"], exit_arm["angle_deg"]))
        # the ego road ends where it meets the ring: `reach` before its middle, which lies `off` to the left
        stops.append({"f": f, "r": r, "off": off, "reach": math.sqrt(r * r - off * off), "h": h_in, "arms": arms, "exit": exit_arm, "h_out": h_out})
        if exit_arm is not None or not f["through"]:
            end_s = f["s"] if not f["through"] else frame.length
            break                                           # the ego car does not see what comes after its turn
    cut_at = [st["f"]["s"] for st in stops]
    for s in cut_at:
        main.cut(s)

    # nodes of the ego road
    def new_node(name, s, d=0.0, signals=False):
        x, y, z = pt(s, d)
        return g.node(name, x, y, z, signals)

    new_node("start", 0.0)
    by_s = {round(st["f"]["s"], 3): st for st in stops}
    ring_of = {}
    prev, k, j_no = "start", 0, 0
    secs = [sc for sc in main.secs if sc["s0"] < end_s - 1.0]
    inline = []
    for i, sc in enumerate(secs):
        last = i == len(secs) - 1
        s0, s1 = sc["s0"], min(sc["s1"], end_s) if not last else end_s
        st0, st1 = by_s.get(round(sc["s0"], 3)), by_s.get(round(sc["s1"], 3))
        a_s, b_s = s0 + (st0["reach"] if st0 else 0.0), s1 - (st1["reach"] if st1 else 0.0)
        if st1:
            j_no += 1
            name = "j%d" % j_no
            if st1["r"]:
                nxt = new_node(name + "_in", b_s)
                ring_of[name] = (st1, nxt)
            else:
                nxt = new_node(name, s1, 0.0, st1["f"]["signals"])
            st1["name"] = name
            if st1["f"].get("bridge"):
                info["high"].add(name)
        elif last:
            nxt = new_node("end", s1)
        else:
            k += 1
            nxt = new_node("c%d" % k, s1)
            inline.append((i, nxt))
        rid = "main%d" % (i + 1)
        ss = sorted({a_s, b_s} | {c for c in frame.cum if a_s < c < b_s} | {a_s + 4.0 * q for q in range(1, int((b_s - a_s) / 4.0))})
        g.road(rid, prev, nxt, [pt(s) for s in ss], sc["n"], main.Lw, sc["m"], W, speed_ms, "measured" if i == 0 else "seen")
        info["pieces"].append((rid, a_s, b_s, sc["n"], sc["m"]))
        if st1 and st1["r"]:
            through = st1["f"]["through"]
            prev = new_node(name + "_out", s1 + st1["reach"]) if through else None
        else:
            prev = nxt
    info["last"] = info["pieces"][-1][0]

    # lanes run on across a change of the lane count; a lane that ends leads into its neighbour
    for i, _ in inline:
        a, b = secs[i], secs[i + 1]
        ra, rb = info["pieces"][i][0], info["pieces"][i + 1][0]
        js_a, js_b = range(a["m"], a["m"] + a["n"]), range(b["m"], b["m"] + b["n"])
        for j in js_a:
            q = min(js_b, key=lambda q: (abs(q - j), q))
            if q != j and abs(q - j) > 1:
                continue
            g.connect(ra, rb, a["m"] + a["n"] - 1 - j, b["m"] + b["n"] - 1 - q)
        for q in range(main.Lw):
            g.connect(opposite_id(rb), opposite_id(ra), q, q)

    def side_road(rid, node, arm, xy, heading):
        """A road that ends at `node`, or starts there when no lane leads towards it."""
        z = g.nodes[node]["z"]
        ux, uy = math.cos(math.radians(heading)), math.sin(math.radians(heading))
        long = arm.get("length_m") or ARM_M
        far = None if arm.get("bend") else g.node(rid + "_far", xy[0] + long * ux, xy[1] + long * uy, z)
        line = [(xy[0] + q * ux, xy[1] + q * uy, z) for q in (long, 0.75 * long, 0.5 * long, 0.25 * long, 0.0)]
        if arm.get("bend"):                                 # straight along the bridge, then in a curve to the node
            x0, y0 = frame.to_xy(arm["bend"]["s"])
            h = math.radians(frame.heading(arm["bend"]["s"]) + arm["bend"]["angle_deg"])
            on = lambda q: (x0 + q * math.cos(h), y0 + q * math.sin(h))
            turn = math.dist((x0, y0), xy)                  # it meets the ego road at about 45 degrees
            a, b = on(2.0 * turn), on(turn)
            curve = [tuple((1 - t) ** 2 * a[k] + 2 * t * (1 - t) * b[k] + t * t * xy[k] for k in (0, 1)) + (z,) for t in (0.1 * i for i in range(11))]
            line = [on(2.0 * turn + q * long) + (z,) for q in (0.75, 0.5, 0.25)] + curve
            far = g.node(rid + "_far", *line[0])
        if arm.get("reach_m"):
            at = arm["bridge_at"]
            info["spans"].append((rid, open_span(line, frame.to_xy(at["s"]), frame.heading(at["s"]) + at["angle_deg"], arm["reach_m"], OPEN_FROM_M)))
        if arm["lanes"] > 0:
            g.road(rid, far, node, line, arm["lanes"], arm["lanes_opposite"], 0, W, speed_ms, arm.get("evidence", "seen"))
            return opposite_id(rid)
        g.road(rid, node, far, line[::-1], arm["lanes_opposite"], 0, 0, W, speed_ms, arm.get("evidence", "seen"))
        return rid

    for st in stops:
        f, name = st["f"], st.get("name")
        if name is None:
            continue
        cx, cy = frame.to_xy(f["s"])
        if not st["r"]:
            for q, arm in enumerate(st["arms"]):
                leave = side_road("%s_arm%d" % (name, q + 1), name, arm, (cx, cy), st["h"] + arm["angle_deg"])
                if arm is st["exit"]:
                    info["last"], info["bent"] = leave, True
            continue
        # roundabout: the ring runs anticlockwise, its inner edge has the given radius
        info["bent"] = True
        n_ring = f["lanes"]
        r_node = st["r"] + 0.5 * n_ring * W
        cx, cy = frame.to_xy(f["s"], st["off"])
        ends = [(st["h"] + 180.0 + math.degrees(math.asin(st["off"] / st["r"])), name + "_in")]
        ends += [(st["h_out"] - math.degrees(math.asin(st["off"] / st["r"])), name + "_out")] if f["through"] else []
        for q, arm in enumerate(st["arms"]):
            h = st["h"] + _meets_at(arm["angle_deg"], arm.get("offset_m"), st["r"])
            ux, uy = math.cos(math.radians(h)), math.sin(math.radians(h))
            nid = g.node("%s_r%d" % (name, q + 1), cx + r_node * ux, cy + r_node * uy, z_main(f["s"]))
            leave = side_road("%s_arm%d" % (name, q + 1), nid, arm, (cx + r_node * ux, cy + r_node * uy), st["h"] + arm["angle_deg"])
            ends.append((h, nid))
            if arm is st["exit"]:
                info["last"] = leave
        ends.sort(key=lambda e: e[0] % 360.0)
        ring_roads = []
        for q, (h0, n0) in enumerate(ends):
            h1, n1 = ends[(q + 1) % len(ends)]
            turn = (h1 - h0) % 360.0 or 360.0
            steps = max(int(turn / 7.5), 3)
            arc = [(cx + st["r"] * math.cos(math.radians(h0 + turn * e / steps)), cy + st["r"] * math.sin(math.radians(h0 + turn * e / steps)),
                    z_main(f["s"])) for e in range(steps + 1)]
            ring_roads.append(g.road("%s_ring%d" % (name, q + 1), n0, n1, arc, n_ring, 0, 0, W, min(speed_ms, 9.0), "seen"))
        g.rings.append(([n for _, n in ends], ring_roads))
        info["ring_roads"] += ring_roads

    pieces = info["pieces"]
    for q, f in enumerate(feats):
        if f["s"] > end_s and f["kind"] != "crossing_road":
            continue
        if f["kind"] == "crossing_road":
            x, y = frame.to_xy(min(f["s"], end_s))
            h = math.radians(frame.heading(f["s"]) + f["angle_deg"])
            z = z_main(f["s"]) + f["height_m"] + (branch_rise(sections, f["s"], f["crosses"], z_main) if f.get("crosses") else 0.0)
            reach = [e * CROSSING_HALF_M for e in (-1.0, -0.5, 0.0, 0.5, 1.0)]
            if f.get("crosses"):
                # from just beside the ego road to the far side of the roads next to it
                sc = main.at(f["s"])
                left = f["crosses"] == "left"
                lanes_there = (main.Lw - sc["m"] if not g_split_left(sections, f["s"]) else -sc["m"]) if left else sc["m"] + sc["n"]
                first = lanes_there * W + BESIDE_GAP_M + 0.5 * (f["lanes"] + f["lanes_opposite"]) * W * abs(math.cos(math.radians(f["angle_deg"])))
                sign = 1.0 if (math.sin(math.radians(f["angle_deg"])) > 0) == left else -1.0
                reach = [sign * (first + e * (2.0 * CROSSING_HALF_M - first) / 4.0) for e in range(5)]
                reach.sort()
            ends_ = [(x + e * math.cos(h), y + e * math.sin(h), z) for e in reach]
            rid = "over%d" % (q + 1)
            g.node(rid + "_a", *ends_[0])
            g.node(rid + "_b", *ends_[-1])
            g.road(rid, rid + "_a", rid + "_b", ends_, f["lanes"], f["lanes_opposite"], 0, W, speed_ms, "seen")
            if f.get("crosses") and f.get("reach_m"):
                info["spans"].append((rid, open_span(ends_, (x, y), math.degrees(h) + (0.0 if sign > 0.0 else 180.0), f["reach_m"], OPEN_FROM_M)))
        elif f["kind"] in ("on_ramp", "exit"):
            on = f["kind"] == "on_ramp"
            s_at = f["s"] if on else f["s"] + f["length_m"]
            wide = next((i for i, p in enumerate(pieces) if abs((p[1] if on else p[2]) - s_at) < 1.0), None)
            if wide is None:
                notes.append("%s at %.0f m: its extra lane does not fit between the changes of the lane count, left out" % (f["kind"], f["at_m"]))
                continue
            rid_m, _, _, n, m = pieces[wide]
            node = g.roads[rid_m]["from" if on else "to"]
            sign = 1.0 if f["side"] == "left" else -1.0
            d0 = -m * W if f["side"] == "left" else -(m + n - f["lanes"]) * W       # left edge of the extra lanes
            room = (s_at if on else frame.length - s_at) - 2.0
            length = min(RAMP_M, room)
            if length < 40.0:
                notes.append("%s at %.0f m: no room for the ramp, left out" % (f["kind"], f["at_m"]))
                continue
            line = []
            for e in range(int(length / 4.0) + 1):
                u = 4.0 * e
                s = s_at - u if on else s_at + u
                x, y = frame.to_xy(s, d0 + sign * RAMP_D_M * _smooth(u / RAMP_M))
                line.append((x, y, z_main(s) + f["rise_m"] * _smooth((u - 25.0) / (RAMP_M - 25.0))))
            rid = "ramp%d" % (q + 1)
            far = g.node(rid + "_far", *line[-1])
            if on:
                g.road(rid, far, node, line[::-1], f["lanes"], 0, 0, W, speed_ms, "seen")
            else:
                g.road(rid, node, far, line, f["lanes"], 0, 0, W, speed_ms, "seen")
            info["ramp_roads"].append((rid, f["side"]))
            for e in range(f["lanes"]):
                lane = e if f["side"] == "right" else n - f["lanes"] + e
                g.connect(*((rid, rid_m, e, lane) if on else (rid_m, rid, lane, e)))
                # the lane that becomes the ramp does not lead on along the main road
                if not on:
                    g.connections = [c for c in g.connections if not (c["from"] == rid_m and c["to"] != rid and c["from_lane"] == lane)]
    return g, info


def add_branch(g, info, frame, width, sections, z_main):
    """The fork of a measured lane profile in a network with other features: the lanes that leave go on as a road of their own."""
    for i in range(1, len(sections)):
        a, b = sections[i - 1], sections[i]
        br = b.get("branch")
        if not br:
            continue
        ia = next((q for q, p in enumerate(info["pieces"]) if abs(p[2] - b["s0"]) < 1.0), None)
        if ia is None:
            info["notes"].append("fork at %.0f m: another feature is built there, left out" % b["s0"])
            return
        rid_m, _, _, n, m = info["pieces"][ia]
        left = br["side"] == "left"
        k = a["n"] - b["n"] if left else (a["m"] + a["n"]) - (b["m"] + b["n"])
        j0 = m if left else m + n - k
        sign = 1.0 if left else -1.0
        # the opposite carriageway lies left of everything: it stays beside the road that goes on to the left
        back = g.roads[rid_m]["lanes_opposite"] if left else 0
        if back:
            j0 = 0
        line = []
        s = b["s0"]
        while s < frame.length:
            x, y = frame.to_xy(s, -j0 * width + sign * DIVERGE_D_M * _smooth((s - b["s0"]) / DIVERGE_LEN_M))
            line.append((x, y, z_main(s) + rise_at(br, s, b["s0"], z_main)))
            s += 4.0
        g.node("branch_far", *line[-1])
        g.road("branch", g.roads[rid_m]["to"], "branch_far", line, k, back, m if back else 0, width, 15.0, "measured")
        if back:
            later = [p[0] for p in info["pieces"][ia + 1:]]
            for rid in later:
                g.roads[rid]["lanes_opposite"] = 0
            gone = {opposite_id(rid) for rid in later}
            g.connections = [c for c in g.connections if c["from"] not in gone and c["to"] not in gone]
            for q in range(back):
                g.connect(opposite_id("branch"), opposite_id(rid_m), q, q)
        if left:
            info["left_line"] = lambda s, s_b=b["s0"], d=-j0 * width: (
                d + DIVERGE_D_M * _smooth((s - s_b) / DIVERGE_LEN_M), rise_at(br, s, s_b, z_main)) if s > s_b else None
        info["split_at"] = b["s0"]
        info["ramp_roads"].append(("branch", br["side"]))
        for e in range(k):
            lane = n - k + e if left else e
            g.connections = [c for c in g.connections if not (c["from"] == rid_m and c["from_lane"] == lane)]
            g.connect(rid_m, "branch", lane, e)
        return


def add_opposite(g, info, frame, width, behind, z_main):
    """The carriageway of the oncoming traffic behind the wall on the left (road.opposite): a road of its own that keeps its distance
    from the ego road or, after a fork, from the road that goes on to the left. It has no connection with the other roads."""
    built = {r["id"].split("_")[0] for r in g.roads.values()}
    if any(b.startswith("j") and b not in info["high"] for b in built) or any(side == "left" and rid.startswith("ramp") for rid, side in info["ramp_roads"]):
        info["notes"].append("road of the oncoming traffic: a junction or a ramp lies on that side, left out")
        return
    end, line, s = info["pieces"][-1][2], [], 0.0
    while s <= end + 1e-6:
        piece = next((p for p in info["pieces"] if s < p[2]), info["pieces"][-1])
        d, up = -piece[4] * width, 0.0
        moved = info["left_line"](s) if info.get("left_line") else None
        if moved:
            d, up = moved
        line.append((s, d, up))
        s += 4.0
    top, pts = [], []
    for i in range(len(line)):                                  # lanes that begin or end on the left do not bend the road behind the wall
        top.append(max(q[1] for q in line[max(i - 10, 0):i + 11]))
    for i, (s, _, up) in enumerate(line):
        near = top[max(i - 5, 0):i + 6]
        pts.append(frame.to_xy(s, sum(near) / len(near) + behind["gap_m"]) + (z_main(s) + up,))
    g.node("behind_a", *pts[-1])
    g.node("behind_b", *pts[0])
    g.road("behind", "behind_a", "behind_b", pts[::-1], behind["lanes"], 0, 0, width, 15.0, behind.get("evidence", "seen"))
