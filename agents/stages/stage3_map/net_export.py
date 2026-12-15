"""
Export: the generated road -> SUMO .net.xml via netconvert, and xodr piece list.
"""
import os
import re
import shutil
import subprocess

from agents.stages.stage3_map.constants import DIVERGE_D_M, DIVERGE_LEN_M, RISE_LEN_M, RISE_START_M, SPLIT_GAP_M
from agents.stages.stage3_map.generated import _fmt_w, _pieces, _shape, _smooth, split_index


def find_netconvert():
    exe = shutil.which("netconvert")
    if exe:
        return exe
    sumo_home = os.environ.get("SUMO_HOME", r"C:\Program Files (x86)\SUMO")
    for cand in (os.path.join(sumo_home, "bin", "netconvert.exe"), os.path.join(sumo_home, "bin", "netconvert")):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError("netconvert not found: add the SUMO bin folder to PATH or set SUMO_HOME")


def _write_text(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _split_net(road):
    """Nodes, edges and connections of a straight road where some lanes leave as a branch of their own (a fork or a flyover).
    Before the split one edge holds every lane; after it the ego road goes on along the road frame and the branch pulls away
    to its side by DIVERGE_D_M and climbs to rise_m. Every lane connects to exactly one lane after the split (no merging),
    so the junction is clean. With a left branch on a two-way road the opposite carriageway follows the branch (the two are
    the main road), so the strip between them stays."""
    fr, secs = road.frame, road.sections
    lw = road.W
    w_str = _fmt_w(lw)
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
    x, y = fr.to_xy(s_b, -(a_sec["m"] + 0.5 * a_sec["n"]) * lw)
    nodes.append('<node id="split" x="%.3f" y="%.3f" type="priority"/>' % (x, y))
    edges, cons, ext = [], [], {}
    for eid, s0, s1, ps in _pieces(road):
        mP = min(sc["m"] for sc in ps)
        eP = max(sc["m"] + sc["n"] for sc in ps)
        ext[eid] = (mP, eP)
        frm, to = ("west", "split") if eid == "eastbound" else ("split", "east")
        edges.append('<edge id="%s" from="%s" to="%s" numLanes="%d" speed="30.0" width="%s" spreadType="right" shape="%s"/>'
                     % (eid, frm, to, eP - mP, w_str, _shape(fr, s0, s1, lambda s, mP=mP: -mP * lw)))
    x, y = fr.to_xy(fr.length, -(ext["eastbound_after"][0]) * lw)
    nodes.append('<node id="east" x="%.3f" y="%.3f" type="priority"/>' % (x, y))
    j0 = min(leave)
    bshape = _shape(fr, s_b + SPLIT_GAP_M, fr.length, lambda s: -j0 * lw + f(s), z)
    bx, by, bz = map(float, bshape.split()[-1].split(","))
    nodes.append('<node id="branch_end" x="%.3f" y="%.3f" z="%.3f" type="priority"/>' % (bx, by, bz))
    edges.append('<edge id="branch" from="split" to="branch_end" numLanes="%d" speed="30.0" width="%s" spreadType="right" shape="%s"/>'
                 % (len(leave), w_str, bshape))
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
            edges.append('<edge id="westbound" from="wb_from" to="wb_to" numLanes="%d" speed="30.0" width="%s" spreadType="right" shape="%s"/>'
                         % (road.Lw, w_str, wshape))
        else:
            rshape = " ".join("%.3f,%.3f" % p for p in reversed(fr.pts))
            nodes.append('<node id="wb_from" x="%.3f" y="%.3f" type="priority"/>' % fr.pts[-1])
            edges.append('<edge id="westbound" from="wb_from" to="west" numLanes="%d" speed="30.0" width="%s" spreadType="right" shape="%s"/>'
                         % (road.Lw, w_str, rshape))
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
    w_str = _fmt_w(road.W)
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
        edges = ['<edge id="eastbound" from="west" to="east" numLanes="%d" speed="30.0" width="%s" spreadType="right" shape="%s"/>' % (L, w_str, shape)]
        if not road.one_way:
            edges.append('<edge id="westbound" from="east" to="west" numLanes="%d" speed="30.0" width="%s" spreadType="right" shape="%s"/>' % (road.Lw, w_str, rshape))
    else:
        ctype = "traffic_light" if signals and L > 1 else "priority"
        nodes = ['<node id="center" x="0.0" y="0.0" type="%s"/>' % ctype]
        for nid, (x, y) in {"north": (0, 100), "south": (0, -100), "east": (100, 0), "west": (-100, 0)}.items():
            nodes.append('<node id="%s" x="%.1f" y="%.1f" type="priority"/>' % (nid, x, y))
        edges = []
        for nid in ("north", "south", "east", "west"):
            edges.append('<edge id="%s_in" from="%s" to="center" numLanes="%d" speed="15.0" width="%s"/>' % (nid, nid, L, w_str))
            edges.append('<edge id="%s_out" from="center" to="%s" numLanes="%d" speed="15.0" width="%s"/>' % (nid, nid, L, w_str))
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
