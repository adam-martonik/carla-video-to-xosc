"""
Read the lanes of any SUMO net: where each lane runs, how wide it is and where it leads. This is what stage 4 drives on, so a net
from another source works exactly like one that was built here.
"""
import math
import os
import subprocess
import xml.etree.ElementTree as ET

from agents.stages.stage3_map.net_export import find_netconvert

DRIVABLE_NOT = ("pedestrian", "rail", "tram", "ship", "bicycle", "rail_urban", "rail_electric")


def _shape(txt):
    out = []
    for p in (txt or "").split():
        c = [float(v) for v in p.split(",")]
        out.append([c[0], c[1], c[2] if len(c) > 2 else 0.0])
    return out


def _for_cars(lane):
    allow, disallow = lane.get("allow"), lane.get("disallow") or ""
    if allow is not None:
        return any(v in allow.split() for v in ("passenger", "private", "all"))
    return "passenger" not in disallow.split() and disallow != "all"


def read_net(net_xml):
    """(lanes, nodes). lane: {"id", "road", "index" (0 = right-most), "width_m", "line": [[x, y, z]], "from", "to",
    "ring" (part of a roundabout), "next": [{"to": lane id, "turn": "s" | "l" | "r" | "t", "via": [[x, y, z]] through the junction}]}."""
    root = ET.parse(net_xml).getroot()
    inner, lanes = {}, {}
    ring = {e for r in root.iter("roundabout") for e in (r.get("edges") or "").split()}
    for e in root.iter("edge"):
        for ln in e.findall("lane"):
            if e.get("function") == "internal":
                inner[ln.get("id")] = _shape(ln.get("shape"))
            elif e.get("function") is None and _for_cars(ln):
                lanes[ln.get("id")] = {"id": ln.get("id"), "road": e.get("id"), "index": int(ln.get("index")),
                                       "width_m": float(ln.get("width") or 3.2), "line": _shape(ln.get("shape")),
                                       "from": e.get("from"), "to": e.get("to"), "ring": e.get("id") in ring, "next": []}
    hop = {}                                    # a path through a junction can consist of two internal lanes
    cons = list(root.iter("connection"))
    for c in cons:
        if c.get("from", "").startswith(":") and c.get("via"):
            hop["%s_%s" % (c.get("from"), c.get("fromLane"))] = c.get("via")
    for c in cons:
        a, b = "%s_%s" % (c.get("from"), c.get("fromLane")), "%s_%s" % (c.get("to"), c.get("toLane"))
        if a not in lanes or b not in lanes:
            continue
        via, pts, seen = c.get("via"), [], set()
        while via and via not in seen:
            seen.add(via)
            pts += [p for p in inner.get(via, []) if not pts or math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > 1e-3]
            via = hop.get(via)
        lanes[a]["next"].append({"to": b, "turn": (c.get("dir") or "s").lower(), "via": pts})
    nodes = [{"id": j.get("id"), "x": float(j.get("x")), "y": float(j.get("y")), "signals": "traffic_light" in (j.get("type") or "")}
             for j in root.iter("junction") if j.get("type") != "internal"]
    return list(lanes.values()), nodes


def import_net(src, net_xml):
    """Bring somebody's .net.xml or .xodr into the output folder as the scene's net."""
    if not os.path.exists(src):
        raise FileNotFoundError("no such map: " + src)
    opt = "--opendrive-files" if src.lower().endswith(".xodr") else "--sumo-net-file"
    res = subprocess.run([find_netconvert(), opt, src, "--no-turnarounds", "--output-file", net_xml], capture_output=True, text=True)
    if res.returncode != 0 or not os.path.exists(net_xml):
        raise RuntimeError("netconvert cannot read %s: %s" % (src, res.stderr[-400:]))
    return net_xml
