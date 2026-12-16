"""
Turn the pipeline's SUMO road network into a drivable CARLA map.

  net.xml --netconvert--> .xodr --(signals moved off the lanes)--> client.generate_opendrive_world

Coordinate rule (verified on CARLA 1.0): SUMO net coordinates (x, y) become CARLA (x, -y) with NO netOffset
subtraction, and SUMO headings become CARLA yaw = -heading.
"""
import copy
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET

from agents.stages.stage5_simulation.bridges import plan_bridges
from agents.stages.stage5_simulation.roadside import keep_roads_free, open_below


def find_netconvert():
    exe = shutil.which("netconvert")
    if exe:
        return exe
    sumo_home = os.environ.get("SUMO_HOME", r"C:\Program Files (x86)\SUMO")
    for cand in (os.path.join(sumo_home, "bin", "netconvert.exe"), os.path.join(sumo_home, "bin", "netconvert")):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError("netconvert not found: add the SUMO bin folder to PATH or set SUMO_HOME")


def net_to_xodr(net_xml, xodr_path):
    """Export the SUMO net to OpenDRIVE 1.4. Raises RuntimeError when netconvert fails."""
    cmd = [find_netconvert(), "-s", net_xml, "--opendrive-output", xodr_path,
           "--junctions.scurve-stretch", "1.0", "--output.original-names"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not os.path.exists(xodr_path):
        raise RuntimeError("netconvert failed: " + res.stderr[-400:])
    return xodr_path


def move_signals_off_lanes(xodr_path, margin=3.5):
    """SUMO writes each traffic-light signal at the lane centre, so CARLA puts the pole in the lane.
    Move every signal to just outside the outer lane edge of its road (same side)."""
    tree = ET.parse(xodr_path)
    moved = 0
    for road in tree.getroot().iter("road"):
        signals = road.find("signals")
        if signals is None or not len(signals):
            continue
        right = left = 0.0
        sec = road.find("lanes/laneSection")
        if sec is not None:
            for side, name in (("right", "r"), ("left", "l")):
                node = sec.find(side)
                if node is None:
                    continue
                total = sum(float(w.get("a", 0)) for lane in node.findall("lane") for w in lane.findall("width"))
                if name == "r":
                    right = total
                else:
                    left = total
        for idx, sig in enumerate(signals.findall("signal")):
            t = float(sig.get("t", 0))
            edge = right if t < 0 else left
            sig.set("t", "%.4f" % ((-1 if t < 0 else 1) * (edge + margin + idx * 1.0)))
            moved += 1
    tree.write(xodr_path, encoding="utf-8", xml_declaration=True)
    return moved


LANE_W = 3.5
TAPER_M = 30.0          # length over which a lane that ends narrows to nothing (and a lane that begins widens)


def _poly(kind, w, T):
    """(a, b, c, d) of a lane width over a piece of length T: 'const', 'shrink' (w -> 0) or 'grow' (0 -> w), smooth ends."""
    if kind == "const":
        return (w, 0.0, 0.0, 0.0)
    if kind == "shrink":
        return (w, 0.0, -3.0 * w / T ** 2, 2.0 * w / T ** 3)
    return (0.0, 0.0, 3.0 * w / T ** 2, -2.0 * w / T ** 3)


def lane_pieces(sections, road_len, frame_len, taper_m=TAPER_M, s0=0.0):
    """OpenDRIVE lane sections for a road whose lane count changes (sections from the scene builder: s0, s1, n, m in the
    builder's road frame). Lanes are numbered j = 0 (left-most of the widest extent) upward; a section holds j in m .. m+n-1.
    Every change gets a taper piece that ends at the change: lanes that end narrow to nothing, lanes that begin widen from
    nothing. Returns [{"s", "len", "lanes": {j: kind}}] in the road's own s (netconvert's length can differ slightly).
    frame_len is the length of the builder's frame that the road covers, from frame distance s0 on."""
    scale = road_len / max(frame_len, 1e-6)
    pieces = []
    start = 0.0
    for i, sc in enumerate(sections):
        js = set(range(sc["m"], sc["m"] + sc["n"]))
        end = road_len if i == len(sections) - 1 else (sc["s1"] - s0) * scale
        if i == len(sections) - 1:
            pieces.append({"s": start, "len": end - start, "lanes": {j: "const" for j in js}})
            break
        nxt = sections[i + 1]
        js2 = set(range(nxt["m"], nxt["m"] + nxt["n"]))
        T = min(taper_m, 0.5 * (end - start))
        if end - T - start > 0.5:
            pieces.append({"s": start, "len": end - T - start, "lanes": {j: "const" for j in js}})
        lanes = {j: ("const" if j in js2 else "shrink") for j in js}
        lanes.update({j: "grow" for j in js2 - js})
        pieces.append({"s": end - T, "len": T, "lanes": lanes})
        start = end
    return pieces


def _offset_poly(piece, w=LANE_W):
    """laneOffset over a piece: the first lane that keeps its width stays where it is (its left edge at -j*w), so lanes that
    end or begin on the left move nothing else."""
    lanes = piece["lanes"]
    fixed = [j for j, k in lanes.items() if k == "const"]
    anchor = min(fixed) if fixed else min(lanes)
    a, b, c, d = -anchor * w, 0.0, 0.0, 0.0
    for j, k in lanes.items():
        if j < anchor:
            pa, pb, pc, pd = _poly(k, w, piece["len"])
            a, b, c, d = a + pa, b + pb, c + pc, d + pd
    return a, b, c, d


def apply_lane_sections(xodr_path, sections, frame_len, road_user_id="eastbound", taper_m=TAPER_M, s0=0.0, lane_w=LANE_W):
    """Rewrite the lanes of the ego-direction road (netconvert exports it with the widest number of lanes) into lane sections
    that follow the scene builder's sections, with laneOffset keeping every lane that goes on at its lateral position and lane
    links that merge an ending lane into its neighbour (so a waypoint route follows the merge instead of stopping).
    Returns the number of lane sections written, 0 when the road is not found."""
    lw = max(2.8, min(4.2, float(lane_w or LANE_W)))
    tree = ET.parse(xodr_path)
    road = None
    for r in tree.getroot().iter("road"):
        ud = r.find("userData")
        if ud is not None and ud.get("value") == road_user_id:
            road = r
    if road is None:
        return 0
    lanes_el = road.find("lanes")
    old = lanes_el.find("laneSection")
    center = old.find("center")
    template = old.find("right/lane")
    pieces = lane_pieces(sections, float(road.get("length")), frame_len, taper_m, s0)
    for el in list(lanes_el):
        lanes_el.remove(el)
    for p in pieces:
        a, b, c, d = _offset_poly(p, w=lw)
        ET.SubElement(lanes_el, "laneOffset", {"s": "%.4f" % p["s"], "a": "%.4f" % a, "b": "%.6f" % b, "c": "%.8f" % c, "d": "%.10f" % d})

    def ids(p):
        return {j: -(i + 1) for i, j in enumerate(sorted(p["lanes"]))}

    def nearest(j, js):
        return min(js, key=lambda q: (abs(q - j), q))

    for k, p in enumerate(pieces):
        sec = ET.SubElement(lanes_el, "laneSection", {"s": "%.4f" % p["s"]})
        sec.append(copy.deepcopy(center))
        right = ET.SubElement(sec, "right")
        mine = ids(p)
        prev = ids(pieces[k - 1]) if k > 0 else None
        nxt = ids(pieces[k + 1]) if k + 1 < len(pieces) else None
        js = sorted(p["lanes"])
        for j in js:
            lane = ET.SubElement(right, "lane", {"id": str(mine[j]), "type": "driving", "level": "true"})
            link = ET.SubElement(lane, "link")
            if prev is not None:
                ET.SubElement(link, "predecessor", {"id": str(prev[j] if j in prev else prev[nearest(j, list(prev))])})
            if nxt is not None:
                ET.SubElement(link, "successor", {"id": str(nxt[j] if j in nxt else nxt[nearest(j, list(nxt))])})
            wa, wb, wc, wd = _poly(p["lanes"][j], lw, p["len"])
            ET.SubElement(lane, "width", {"sOffset": "0", "a": "%.4f" % wa, "b": "%.6f" % wb, "c": "%.8f" % wc, "d": "%.10f" % wd})
            mark = template.find("roadMark")
            rm = copy.deepcopy(mark) if mark is not None else ET.Element("roadMark", {"sOffset": "0", "weight": "standard",
                                                                                    "color": "standard", "width": "0.13"})
            rm.set("type", "solid" if j == js[-1] else "broken")
            lane.append(rm)
            sp = template.find("speed")
            if sp is not None:
                lane.append(copy.deepcopy(sp))
    if pieces:
        road_id = road.get("id")
        first_ids = ids(pieces[0])
        for other_r in tree.getroot().iter("road"):
            if other_r is road:
                continue
            lk = other_r.find("link/successor")
            if lk is None or lk.get("elementType") != "road" or lk.get("elementId") != road_id:
                continue
            for o_lane in other_r.findall("lanes/laneSection/right/lane"):
                slk = o_lane.find("link/successor")
                if slk is None:
                    continue
                try:
                    old_id = int(slk.get("id"))
                except (TypeError, ValueError):
                    continue
                if old_id < 0:
                    j_old = -old_id - 1
                    new_id = first_ids[j_old] if j_old in first_ids else first_ids[nearest(j_old, list(first_ids))]
                    slk.set("id", str(new_id))
    tree.write(xodr_path, encoding="utf-8", xml_declaration=True)
    return len(pieces)


def shoulder_sides(plan_road):
    """Sides (of the driving direction) that get a paved shoulder: every edge that is not 'open'."""
    if not plan_road:
        return ()
    return tuple(side for side, key in (("right", "edge_right"), ("left", "edge_left")) if plan_road.get(key, "shoulder") != "open")


def _shoulder_lane(lane_id, width_m, kind="shoulder"):
    lane = ET.Element("lane", {"id": str(lane_id), "type": kind, "level": "true"})
    ET.SubElement(lane, "link")
    ET.SubElement(lane, "width", {"sOffset": "0", "a": "%.2f" % width_m, "b": "0", "c": "0", "d": "0"})
    # a driving lane without a line would shift the colours of all the lines after it in CARLA: it gets a hairline
    mark = {"type": "solid", "width": "0.01"} if kind == "driving" else {"type": "none", "width": "0.13"}
    ET.SubElement(lane, "roadMark", {"sOffset": "0", "type": mark["type"], "weight": "standard", "color": "standard", "width": mark["width"]})
    return lane


def add_shoulders(xodr_path, width_m=3.0, sides=("right", "left"), one_way=None, skip_roads=(), skip_road_sides=None, two_way_roads=None,
                  kind="shoulder"):
    """Add a paved shoulder as the outermost lane on the given sides, so that a pushed car stays on pavement.
    SUMO exports every carriageway as its own road with right lanes only: 'right' is the outer edge of each carriageway; 'left'
    is the outer edge only when the road is one-way (with two carriageways the left side is the median, which stays as it is).
    `skip_road_sides` ({sumo_road_id: ["left"|"right"]}) skips only the inner facing side(s) of a fork so outer shoulders stay
    intact without overlapping at the gore. `two_way_roads` (a network of roads): ids of those that have a median. `kind`: lane type of the shoulder.
    Returns the number of roads changed."""
    if not sides:
        return 0
    tree = ET.parse(xodr_path)
    def sumo_id(r):
        ud = r.find("userData")
        return ud.get("value") if ud is not None else None
    srs = skip_road_sides or {}
    skip_whole = set(skip_roads) - set(srs)
    roads = [r for r in tree.getroot().iter("road") if r.find("lanes/laneSection/right") is not None and r.get("junction") == "-1"
             and sumo_id(r) not in skip_whole]
    changed = 0
    for road in roads:
        sid = sumo_id(road)
        skip_s = set(srs.get(sid) or ())
        road_sides = tuple(sd for sd in sides if sd not in skip_s)
        if not road_sides:
            continue
        for sec in road.findall("lanes/laneSection"):
            done = False
            if "right" in road_sides:
                right = sec.find("right")
                n = len(right.findall("lane"))
                right.append(_shoulder_lane(-(n + 1), width_m, kind))
                done = True
            # one-way: a road whose lane count changes is several roads in a row, so the flag is passed in when known
            single_direction = (len(roads) == 1) if one_way is None else bool(one_way)
            if two_way_roads is not None:
                single_direction = sid not in two_way_roads
            if "left" in road_sides and single_direction and sec.find("left") is None:
                left = ET.Element("left")
                left.append(_shoulder_lane(1, width_m, kind))
                sec.insert(list(sec).index(sec.find("center")), left)
                done = True
            changed += 1 if done else 0
    tree.write(xodr_path, encoding="utf-8", xml_declaration=True)
    return changed


def load_xodr(client, xodr_path, open_spans=()):
    import carla
    xodr = open_below(xodr_path, open_spans) if open_spans else open(xodr_path, encoding="utf-8").read()
    client.generate_opendrive_world(xodr, carla.OpendriveGenerationParameters(
        vertex_distance=2.0, max_road_length=500.0, wall_height=0.0, additional_width=0.6,
        smooth_junctions=True, enable_mesh_visibility=True, enable_pedestrian_navigation=True))
    return client.get_world()


def _eval_existing_elevation(road_el, s_local):
    """Evaluate a road's existing OpenDRIVE `<elevationProfile>` at `s_local` (0.0 if absent)."""
    ep = road_el.find("elevationProfile")
    if ep is None:
        return 0.0
    elems = []
    for el in ep.findall("elevation"):
        try:
            elems.append((float(el.get("s", 0.0)), float(el.get("a", 0.0)), float(el.get("b", 0.0)),
                          float(el.get("c", 0.0)), float(el.get("d", 0.0))))
        except (TypeError, ValueError):
            continue
    if not elems:
        return 0.0
    elems.sort(key=lambda row: row[0])
    chosen = elems[0]
    for row in elems:
        if row[0] <= s_local + 1e-6:
            chosen = row
        else:
            break
    ds = max(0.0, float(s_local) - chosen[0])
    return chosen[1] + chosen[2] * ds + chosen[3] * ds * ds + chosen[4] * ds * ds * ds


def _write_hermite_elevation(road_el, local_pts):
    """Replace `road_el`'s `<elevationProfile>` with smooth cubic Hermite splines over `local_pts = [(s, z), ...]`."""
    if len(local_pts) < 2:
        return False
    ep = road_el.find("elevationProfile")
    if ep is None:
        pv = road_el.find("planView")
        idx_ins = (list(road_el).index(pv) + 1) if pv is not None else 0
        ep = ET.Element("elevationProfile")
        road_el.insert(idx_ins, ep)
    else:
        for ch in list(ep):
            ep.remove(ch)
    slopes = []
    for k in range(len(local_pts)):
        if k == 0:
            slopes.append((local_pts[1][1] - local_pts[0][1]) / max(local_pts[1][0] - local_pts[0][0], 1e-3))
        elif k == len(local_pts) - 1:
            slopes.append((local_pts[-1][1] - local_pts[-2][1]) / max(local_pts[-1][0] - local_pts[-2][0], 1e-3))
        else:
            slopes.append((local_pts[k + 1][1] - local_pts[k - 1][1]) / max(local_pts[k + 1][0] - local_pts[k - 1][0], 1e-3))
    wrote = False
    for k in range(len(local_pts) - 1):
        s0, z0 = local_pts[k]
        s1, z1 = local_pts[k + 1]
        L = max(s1 - s0, 1e-3)
        m0, m1 = slopes[k], slopes[k + 1]
        a = z0
        b = m0
        c = (3.0 * (z1 - z0) / (L * L)) - (2.0 * m0 + m1) / L
        d = (2.0 * (z0 - z1) / (L * L * L)) + (m0 + m1) / (L * L)
        ET.SubElement(ep, "elevation", {
            "s": "%.4f" % max(0.0, s0),
            "a": "%.4f" % a,
            "b": "%.6f" % b,
            "c": "%.8f" % c,
            "d": "%.10f" % d,
        })
        wrote = True
    return wrote


def apply_elevation_profile(xodr_path, elev_samples, plan_road=None):
    """Write smooth cubic `<elevationProfile>` elements into OpenDRIVE roads from `[[s_m, z_m], ...]`.
    Properly handles two-way opposing carriageways (`westbound` reversed so median elevations match),
    split pieces (`eastbound_after` shifted by its global `s0`), diverging climbing ramps (`branch`
    composes its existing ramp rise on top of the main elevation), and junction connectors.
    Returns the number of roads updated."""
    if not elev_samples or len(elev_samples) < 2:
        return 0
    pts = sorted([(float(p[0]), float(p[1])) for p in elev_samples], key=lambda x: x[0])
    # Deduplicate monotonic s and enforce safe drivable grade <= 8%
    clean = [pts[0]]
    for s_i, z_i in pts[1:]:
        ds = s_i - clean[-1][0]
        if ds < 1.0:
            continue
        dz = max(-0.08 * ds, min(0.08 * ds, z_i - clean[-1][1]))
        clean.append((s_i, clean[-1][1] + dz))
    if len(clean) < 2:
        return 0
    z_vals = [p[1] for p in clean]
    if max(z_vals) - min(z_vals) < 0.35:
        return 0

    def _interp_main(s_g):
        if s_g <= clean[0][0]:
            return clean[0][1]
        if s_g >= clean[-1][0]:
            return clean[-1][1]
        for (sa, za), (sb, zb) in zip(clean, clean[1:]):
            if s_g <= sb:
                f = (s_g - sa) / max(sb - sa, 1e-6)
                return za + f * (zb - za)
        return clean[-1][1]

    tree = ET.parse(xodr_path)
    root = tree.getroot()
    roads_all = list(root.iter("road"))
    non_junc = [r for r in roads_all if r.get("junction") == "-1"]
    fork = (plan_road or {}).get("fork")
    s_split = float(fork["s_b"]) if (isinstance(fork, dict) and fork.get("s_b") is not None) else None
    split_gap = 4.0

    def _sumo_id(r):
        ud = r.find("userData")
        return ud.get("value") if ud is not None else r.get("name")

    # Determine full main road length for reversing `westbound`
    total_len = 0.0
    if plan_road and plan_road.get("centerline") and len(plan_road["centerline"]) >= 2:
        from agents.stages.stage5_simulation.road_frame import RoadFrame
        total_len = RoadFrame(plan_road["centerline"]).length
    if total_len < 10.0:
        for r in non_junc:
            sid = _sumo_id(r)
            rl = float(r.get("length", 0.0) or 0.0)
            if sid == "eastbound_after" and s_split is not None:
                total_len = max(total_len, s_split + split_gap + rl)
            else:
                total_len = max(total_len, rl)

    updated = 0
    road_end_z = {}  # road_id -> (z_start, z_end)
    for road in non_junc:
        rlen = float(road.get("length", 0.0) or 0.0)
        if rlen < 10.0:
            continue
        sid = _sumo_id(road)
        if sid == "westbound":
            # Westbound runs from global s = total_len down to 0: reverse elevation so median heights match!
            grid_s = sorted({0.0, rlen} | {
                round(total_len - sg, 3) for sg, _ in clean if 0.5 < (total_len - sg) < rlen - 0.5
            })
            if len(grid_s) < 2:
                grid_s = [0.0, rlen]
            # Preserve any existing elevation on westbound (e.g. when westbound follows an elevated left branch)
            local_pts = [(sl, _interp_main(total_len - sl) + _eval_existing_elevation(road, sl)) for sl in grid_s]
        elif sid in ("eastbound_after", "branch") and s_split is not None:
            s_off = s_split + split_gap
            grid_s = sorted({0.0, rlen} | {
                round(sg - s_off, 3) for sg, _ in clean if 0.5 < (sg - s_off) < rlen - 0.5
            })
            if sid == "branch":
                # Keep dense sampling over the branch rise so existing ramp height is preserved smoothly
                grid_s = sorted(set(grid_s) | {round(20.0 * k, 3) for k in range(1, int(rlen / 20.0))})
                local_pts = [(sl, _interp_main(s_off + sl) + _eval_existing_elevation(road, sl)) for sl in grid_s]
            else:
                local_pts = [(sl, _interp_main(s_off + sl)) for sl in grid_s]
        else:
            # Standard eastbound / single road
            grid_s = sorted({0.0, rlen} | {round(sg, 3) for sg, _ in clean if 0.5 < sg < rlen - 0.5})
            local_pts = [(sl, _interp_main(sl)) for sl in grid_s]
        if _write_hermite_elevation(road, local_pts):
            updated += 1
            road_end_z[road.get("id")] = (local_pts[0][1], local_pts[-1][1])

    # Smoothly bridge junction connecting roads between their predecessor and successor endpoint elevations
    for road in roads_all:
        if road.get("junction") == "-1":
            continue
        rlen = float(road.get("length", 0.0) or 0.0)
        if rlen < 0.5:
            continue
        pred = road.find("link/predecessor")
        succ = road.find("link/successor")
        if pred is None or succ is None:
            continue
        p_id = pred.get("elementId") if pred.get("elementType") == "road" else None
        s_id = succ.get("elementId") if succ.get("elementType") == "road" else None
        if p_id in road_end_z and s_id in road_end_z:
            z0 = road_end_z[p_id][1] if pred.get("contactPoint") == "end" else road_end_z[p_id][0]
            z1 = road_end_z[s_id][0] if succ.get("contactPoint") == "start" else road_end_z[s_id][1]
            if abs(z0) > 1e-3 or abs(z1) > 1e-3:
                _write_hermite_elevation(road, [(0.0, z0), (rlen, z1)])

    if updated:
        tree.write(xodr_path, encoding="utf-8", xml_declaration=True)
    return updated


def build_and_load_map(client, net_xml, out_dir=None, plan_road=None):
    out_dir = out_dir or os.path.dirname(net_xml)
    xodr_path = os.path.join(out_dir, os.path.basename(net_xml).replace(".net.xml", ".xodr"))
    net_to_xodr(net_xml, xodr_path)
    lane_w = float((plan_road or {}).get("lane_width_m") or LANE_W)
    for pc in (plan_road or {}).get("xodr_pieces") or []:          # road pieces whose lane count changes inside them
        apply_lane_sections(xodr_path, pc["sections"], pc["s1"] - pc["s0"], road_user_id=pc["road"], s0=pc["s0"], lane_w=lane_w)
    n = move_signals_off_lanes(xodr_path)
    sides = shoulder_sides(plan_road)
    one_way = bool(plan_road.get("one_way")) if (plan_road or {}).get("sections") else None
    w = add_shoulders(xodr_path, float((plan_road or {}).get("shoulder_m", 3.0)), sides, one_way=one_way,
                      skip_roads=tuple((plan_road or {}).get("no_shoulder") or ()),
                      skip_road_sides=(plan_road or {}).get("no_shoulder_sides"),
                      two_way_roads=(plan_road or {}).get("two_way_roads"),
                      # CARLA keeps its ground off driving lanes only: beside a bridge it would heap earth onto a plain shoulder
                      kind="driving" if plan_bridges(plan_road) else "shoulder") if sides else 0
    elev_n = apply_elevation_profile(xodr_path, (plan_road or {}).get("elevation_profile"), plan_road=plan_road)
    inner = [rid for rid, sd in ((plan_road or {}).get("no_shoulder_sides") or {}).items() if "right" in sd]
    free = keep_roads_free(xodr_path, inner)
    world = load_xodr(client, xodr_path, (plan_road or {}).get("open_spans"))
    print(f"[map] loaded {world.get_map().name} from {os.path.basename(xodr_path)} ({n} signals moved off the lanes, {w} shoulder(s) added, {elev_n} elevation road(s), {free:.0f} m of roadside kept free)")
    return world
