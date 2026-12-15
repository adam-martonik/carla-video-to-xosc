"""
Any road network as nodes and roads, and its export to SUMO.

A node is a place where roads meet. A road runs from one node to another along `line`, the line between its two directions (the
left edge of the lanes of a one-way road). Roads that cross without sharing a node do not meet: that is an overpass.

  node: {"id", "x", "y", "z", "signals"}
  road: {"id", "from", "to", "line": [(x, y, z)], "lanes", "lanes_opposite", "left_gap": lanes missing beside the line (their
         place stays free), "lane_width_m", "speed_ms", "evidence": "measured" | "seen" | "extended"}
  connection (optional): {"from", "to", "from_lane", "to_lane"}, lanes counted from the right. Where none is given for a road
         that reaches a node, netconvert connects it to every other road there.
"""
import math
import os
import re
import subprocess

from agents.stages.stage3_map.net_export import _write_text, find_netconvert


def opposite_id(road_id):
    return "-" + road_id


def offset_line(line, d):
    """The line moved sideways by d metres (+ = left); the height stays."""
    if abs(d) < 1e-9:
        return [tuple(p) for p in line]
    out = []
    for i, p in enumerate(line):
        a, b = line[max(i - 1, 0)], line[min(i + 1, len(line) - 1)]
        ux, uy = b[0] - a[0], b[1] - a[1]
        n = math.hypot(ux, uy) or 1.0
        out.append((p[0] - uy / n * d, p[1] + ux / n * d) + tuple(p[2:]))
    return out


class RoadGraph:
    def __init__(self):
        self.nodes, self.roads, self.connections = {}, {}, []
        self.rings = []                         # [([node ids], [road ids])]

    def node(self, node_id, x, y, z=0.0, signals=False):
        self.nodes[node_id] = {"id": node_id, "x": float(x), "y": float(y), "z": float(z), "signals": bool(signals)}
        return node_id

    def road(self, road_id, a, b, line, lanes, lanes_opposite=0, left_gap=0, lane_width_m=3.5, speed_ms=15.0, evidence="seen"):
        if road_id in self.roads:
            raise ValueError("two roads are called %r" % road_id)
        for n in (a, b):
            if n not in self.nodes:
                raise ValueError("road %r: there is no node %r" % (road_id, n))
        line = [tuple(float(c) for c in p) + ((0.0,) if len(p) == 2 else ()) for p in line]
        if len(line) < 2 or lanes < 1 or lanes_opposite < 0:
            raise ValueError("road %r needs a line and at least one lane" % road_id)
        self.roads[road_id] = {"id": road_id, "from": a, "to": b, "line": line, "lanes": int(lanes), "lanes_opposite": int(lanes_opposite),
                               "left_gap": int(left_gap), "lane_width_m": float(lane_width_m), "speed_ms": float(speed_ms),
                               "evidence": evidence}
        return road_id

    def connect(self, a, b, from_lane, to_lane):
        self.connections.append({"from": a, "to": b, "from_lane": int(from_lane), "to_lane": int(to_lane)})

    def to_dict(self):
        return {"nodes": list(self.nodes.values()), "roads": [dict(r, line=[[round(c, 3) for c in p] for p in r["line"]]) for r in self.roads.values()],
                "connections": list(self.connections)}


def graph_from_dict(d):
    """A network written out by hand in the scene description (road.graph)."""
    g = RoadGraph()
    for n in d["nodes"]:
        g.node(str(n["id"]), n["x"], n["y"], n.get("z", 0.0), n.get("signals", False))
    for r in d["roads"]:
        a, b = g.nodes[str(r["from"])], g.nodes[str(r["to"])]
        line = r.get("line") or [(a["x"], a["y"], a["z"]), (b["x"], b["y"], b["z"])]
        g.road(str(r["id"]), a["id"], b["id"], line, int(r.get("lanes", 1)), int(r.get("lanes_opposite", 0)), int(r.get("left_gap", 0)),
               r.get("lane_width_m", 3.5), r.get("speed_ms", 15.0), r.get("evidence", "seen"))
    for c in d.get("connections") or []:
        g.connect(c["from"], c["to"], c["from_lane"], c["to_lane"])
    for ring in d.get("rings") or []:
        g.rings.append((list(ring["nodes"]), list(ring["roads"])))
    return g


def _pts(line, flat):
    return " ".join(("%.3f,%.3f" % p[:2]) if flat else ("%.3f,%.3f,%.3f" % p[:3]) for p in line)


def write_graph_net(graph, out_dir, scene_id):
    """Export with netconvert. Returns (path of the .net.xml, (dx, dy) by which netconvert moved everything)."""
    base = os.path.join(out_dir, scene_id)
    flat = all(abs(p[2]) < 1e-6 for r in graph.roads.values() for p in r["line"])
    nodes, edges = [], []
    for n in graph.nodes.values():
        nodes.append('<node id="%s" x="%.3f" y="%.3f"%s type="%s"/>' % (
            n["id"], n["x"], n["y"], "" if flat else ' z="%.3f"' % n["z"], "traffic_light" if n["signals"] else "priority"))
    for r in graph.roads.values():
        w = r["lane_width_m"]
        fwd = offset_line(r["line"], -r["left_gap"] * w)
        for eid, a, b, n, line in ((r["id"], r["from"], r["to"], r["lanes"], fwd),
                                   (opposite_id(r["id"]), r["to"], r["from"], r["lanes_opposite"], r["line"][::-1])):
            if n:       # spreadType right: the lanes lie to the right of the line
                edges.append('<edge id="%s" from="%s" to="%s" numLanes="%d" speed="%.1f" width="%.2f" spreadType="right" shape="%s"/>'
                             % (eid, a, b, n, r["speed_ms"], w, _pts(line, flat)))
    for ring_nodes, ring_roads in graph.rings:
        edges.append('<roundabout nodes="%s" edges="%s"/>' % (" ".join(ring_nodes), " ".join(ring_roads)))
    head = '<?xml version="1.0" encoding="UTF-8"?>\n'
    _write_text(base + ".nod.xml", head + "<nodes>\n  " + "\n  ".join(nodes) + "\n</nodes>\n")
    _write_text(base + ".edg.xml", head + "<edges>\n  " + "\n  ".join(edges) + "\n</edges>\n")
    net = base + ".net.xml"
    cmd = [find_netconvert(), "--node-files=" + base + ".nod.xml", "--edge-files=" + base + ".edg.xml", "--no-turnarounds",
           "--junctions.corner-detail", "10", "--output-file=" + net]
    if graph.connections:
        cons = ['<connection from="%s" to="%s" fromLane="%d" toLane="%d"/>' % (c["from"], c["to"], c["from_lane"], c["to_lane"])
                for c in graph.connections]
        _write_text(base + ".con.xml", head + "<connections>\n  " + "\n  ".join(cons) + "\n</connections>\n")
        cmd.append("--connection-files=" + base + ".con.xml")
    elif os.path.exists(base + ".con.xml"):
        os.remove(base + ".con.xml")
    if os.path.exists(net):
        os.remove(net)                          # never mistake the net of an earlier run for this one
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not os.path.exists(net):
        raise RuntimeError("netconvert failed: " + res.stderr[-400:])
    with open(net, encoding="utf-8") as f:
        m = re.search(r'netOffset="([-\d.]+),([-\d.]+)"', f.read())
    return net, ((float(m.group(1)), float(m.group(2))) if m else (0.0, 0.0))
