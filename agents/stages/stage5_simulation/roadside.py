"""
Where CARLA must not put lamps, signs and trees. It places them beside every road without looking at the others, and then drops them
onto whatever is below: the lamps of a bridge end up on the road underneath. CARLA skips the stretches in which the outermost driving
lane has no width, so such stretches get one more lane of zero width here. Works on the OpenDRIVE file only.
"""
import copy
import math
import xml.etree.ElementTree as ET

# how far CARLA puts them from the road (OpenDriveGenerator.h) and how much free ground they need beside any other road
LAMP_M, LAMP_CLEAR_M = 1.0, 1.5             # from the edge of the pavement; also signs and bus shelters
TREE_M, TREE_CLEAR_M = 6.0, 2.5             # from the edge of the outermost driving lane
STEP_M = 2.0
AROUND_M = 5.0                              # a bus shelter reaches this far along the road
MIN_KEPT_M = 20.0                           # shorter stretches between two cleared ones are cleared as well


def _cubic(els, s, key="s"):
    """Value at s of the last piece that has begun."""
    el = next((e for e in reversed(els) if float(e.get(key, 0.0)) <= s + 1e-6), None)
    if el is None:
        return 0.0
    u = s - float(el.get(key, 0.0))
    return sum(float(el.get(k, 0.0)) * u ** i for i, k in enumerate("abcd"))


def _profile(road):
    """Cross-sections [(s, x, y, heading, t of the left edge, of the right edge, of the right edge of the outermost driving lane)]."""
    length = float(road.get("length", 0.0))
    geo = [(float(g.get("s")), float(g.get("x")), float(g.get("y")), float(g.get("hdg"))) for g in road.findall("planView/geometry")]
    secs, offs = road.findall("lanes/laneSection"), road.findall("lanes/laneOffset")
    out = []
    for i in range(int(length / STEP_M) + 1):
        s = min(i * STEP_M, length)
        s0, x, y, h = next((g for g in reversed(geo) if g[0] <= s + 1e-6), geo[0])           # the pieces are short: straight is close enough
        sec = next((e for e in reversed(secs) if float(e.get("s")) <= s + 1e-6), secs[0])
        u, mid = s - float(sec.get("s")), _cubic(offs, s)
        left = mid + sum(_cubic(ln.findall("width"), u, "sOffset") for ln in sec.findall("left/lane"))
        right = drive = mid
        for ln in sorted(sec.findall("right/lane"), key=lambda ln: -int(ln.get("id"))):
            right -= _cubic(ln.findall("width"), u, "sOffset")
            if ln.get("type") == "driving":
                drive = right
        out.append((s, x + (s - s0) * math.cos(h), y + (s - s0) * math.sin(h), h, left, right, drive))
    return out


def _intervals(flags):
    """Stretches [s0, s1] of the flagged cross-sections [(s, bad)], widened and joined."""
    out = []
    for s, bad in flags:
        if not bad:
            continue
        a, b = s - AROUND_M, s + AROUND_M
        if out and a - out[-1][1] < MIN_KEPT_M:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def _cut(road, s):
    """Begin a new lane section at s, with the same lanes."""
    lanes = road.find("lanes")
    secs = lanes.findall("laneSection")
    i = max(k for k, e in enumerate(secs) if float(e.get("s")) <= s + 1e-6)
    end = float(secs[i + 1].get("s")) if i + 1 < len(secs) else float(road.get("length"))
    s0 = float(secs[i].get("s"))
    if s - s0 < 1.0 or end - s < 1.0:
        return
    new = copy.deepcopy(secs[i])
    new.set("s", "%.4f" % s)
    u = s - s0
    for old_lane, lane in zip(secs[i].iter("lane"), new.iter("lane")):
        for el in lane.findall("width"):
            lane.remove(el)
        ws = old_lane.findall("width")
        if ws:
            first = [k for k, e in enumerate(ws) if float(e.get("sOffset", 0.0)) <= u + 1e-6][-1]
            at = list(lane).index(lane.find("link")) + 1 if lane.find("link") is not None else 0
            for k, e in enumerate(ws[first:]):
                a, b, c, d = (float(e.get(q, 0.0)) for q in "abcd")
                v = max(u - float(e.get("sOffset", 0.0)), 0.0)                  # the same curve, seen from where it begins now
                vals = (a + b * v + c * v * v + d * v ** 3, b + 2.0 * c * v + 3.0 * d * v * v, c + 3.0 * d * v, d)
                lane.insert(at + k, ET.Element("width", {"sOffset": "%.4f" % max(float(e.get("sOffset", 0.0)) - u, 0.0),
                                                         **{q: "%.10f" % x for q, x in zip("abcd", vals)}}))
        for el, gone in ((old_lane, "successor"), (lane, "predecessor")):
            link = el.find("link")
            if link is None:
                continue
            if link.find(gone) is not None:
                link.remove(link.find(gone))
            if old_lane.get("id") != "0":
                ET.SubElement(link, gone, {"id": old_lane.get("id")})
    lanes.insert(list(lanes).index(secs[i]) + 1, new)


def _close(sec):
    """One more lane without width outside the last one on the right."""
    right = sec.find("right")
    lane = ET.SubElement(right, "lane", {"id": str(min(int(ln.get("id")) for ln in right.findall("lane")) - 1), "type": "driving", "level": "true"})
    ET.SubElement(lane, "link")
    ET.SubElement(lane, "width", {"sOffset": "0", "a": "0", "b": "0", "c": "0", "d": "0"})
    ET.SubElement(lane, "roadMark", {"sOffset": "0", "type": "solid", "weight": "standard", "color": "standard", "width": "0.01"})


def open_below(xodr_path, spans):
    """The OpenDRIVE text CARLA builds its world from. Its ground follows every road surface it draws, so under a bridge over open ground
    (road_plan.open_spans) the surface is left out: the lanes have no width there, the deck is made of blocks (bridges.py). The file keeps them."""
    tree = ET.parse(xodr_path)
    for sp in spans or []:
        for road in tree.getroot().iter("road"):
            ud = road.find("userData")
            if road.get("junction") != "-1" or ud is None or (ud.get("value") or "").lstrip("-") != sp["road"]:
                continue
            near = [p[0] for p in _profile(road) if any(math.hypot(p[1] - q[0], p[2] - q[1]) <= sp["half_m"] for q in sp["line"])]
            if not near:
                continue
            a, b = min(near), max(near)
            _cut(road, a)
            _cut(road, b)
            for sec in road.findall("lanes/laneSection"):
                if not a - 1.0 <= float(sec.get("s")) < b - 1.0:
                    continue
                for lane in sec.iter("lane"):
                    for el in lane.findall("width"):
                        for k in "abcd":
                            el.set(k, "0")
                    for el in lane.findall("roadMark"):         # a hairline: without any the colours of all the lines after it shift
                        el.set("width", "0.01")
    return ET.tostring(tree.getroot(), encoding="unicode")


def keep_roads_free(xodr_path, inner_right=()):
    """Clear the roadside wherever a lamp, sign or tree would stand on or right beside another road, and all along the roads in
    `inner_right` (ids of the SUMO roads that have another road close by on their right). Returns the metres of road cleared."""
    import numpy as np
    tree = ET.parse(xodr_path)
    roads = [r for r in tree.getroot().iter("road") if r.find("lanes/laneSection/right/lane") is not None]
    prof = [_profile(r) for r in roads]
    cleared = 0.0
    for i, road in enumerate(roads):
        if road.get("junction") != "-1":                                # CARLA puts nothing there
            continue
        ud = road.find("userData")
        if ud is not None and ud.get("value") in inner_right:
            found = [[0.0, float(road.get("length"))]]
        else:
            others = np.array([p for k, q in enumerate(prof) if k != i for p in q], float).reshape(-1, 7)
            flags = []
            for s, x, y, h, _, right, drive in prof[i]:
                bad = False
                for t, clear in ((right - LAMP_M, LAMP_CLEAR_M), (drive - TREE_M, TREE_CLEAR_M)):
                    dx, dy = x - t * math.sin(h) - others[:, 1], y + t * math.cos(h) - others[:, 2]
                    c, n = np.cos(others[:, 3]), np.sin(others[:, 3])
                    along, across = dx * c + dy * n, dy * c - dx * n
                    bad |= bool(np.any((np.abs(along) < STEP_M + clear) & (across < others[:, 4] + clear) & (across > others[:, 5] - clear)))
                flags.append((s, bad))
            found = _intervals(flags)
        length = float(road.get("length"))
        for a, b in found:
            a, b = max(a, 0.0), min(b, length)
            _cut(road, a)
            _cut(road, b)
            for sec in road.findall("lanes/laneSection"):
                if a - 1.0 <= float(sec.get("s")) < b - 1.0:
                    _close(sec)
            cleared += b - a
    if cleared:
        tree.write(xodr_path, encoding="utf-8", xml_declaration=True)
    return cleared
