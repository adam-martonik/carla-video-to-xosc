"""
Stage 3's work: the road that was seen, built as it was seen, or a map from another source. The corner case never changes the road.
"""
import math
import os

from agents.stages.stage3_map.axis import axis_from_lanes, choose_route, find_route, junctions_on, opposite_roads
from agents.stages.stage3_map.constants import DIVERGE_D_M, DIVERGE_LEN_M, RISE_LEN_M, RISE_START_M, SHOULDER_M, W
from agents.stages.stage3_map.generated import Road, _required_road_length, _road_with_profile, split_index
from agents.stages.stage3_map.graph import graph_from_dict, opposite_id, write_graph_net
from agents.stages.stage3_map.kinematics import _ego_travel
from agents.stages.stage3_map.layout import BRIEF_M, EGO_DRIVES_FROM_M, add_branch, add_opposite, branch_rise, compose, joined, span
from agents.stages.stage3_map.net_export import write_net, xodr_pieces
from agents.stages.stage3_map.net_lanes import import_net, read_net
from agents.stages.stage3_map.road_frame import RoadFrame

MAP_VERSION = 2


LEVEL_M = 12.0          # the road is level this far before and behind a place where roads meet
ROUND_M = 20.0          # slopes begin and end in a curve of twice this length
EASE_M = 40.0           # and reach their measured height again over this distance


def _height(profile, meets, brief=()):
    """Height of the road over s. It follows the measured profile, but is level where roads meet (`meets`: list of s), as junctions
    mostly are: CARLA closes the gaps of a junction with a patch at the height of the junction that reaches several metres onto the
    roads, and on a slope that patch is a step across the road which throws fast cars into the air. `brief`: places at the top of a ramp, where
    there is room for a short level stretch only."""
    if not profile:
        return lambda s: 0.0
    flat, groups = LEVEL_M + ROUND_M, []
    for s in sorted(meets):
        if groups and s - groups[-1][1] < 2.0 * flat + ROUND_M:
            groups[-1][1] = s
        else:
            groups.append([s, s])
    far = [(a - flat - EASE_M, b + flat + EASE_M) for a, b in groups]
    free = lambda s: not any(a < s < b for a, b in far)
    pts = [(s, z) for s, z in profile if free(s)] + [(s, _interp(profile, s)) for ab in far for s in ab if free(s)]
    for a, b in groups:
        z = 0.5 * (_interp(profile, a) + _interp(profile, b))
        pts += [(a - flat, z), (b + flat, z)]
    for s in brief:
        z = _interp(profile, s)
        pts = [p for p in pts if abs(p[0] - s) >= BRIEF_M] + [(s - BRIEF_M, z), (s + BRIEF_M, z)]
    pts.sort()
    steps = range(-int(ROUND_M), int(ROUND_M) + 1, 5)
    return lambda s: sum(_interp(pts, s + d) for d in steps) / len(steps)


def _from_the_split(profile, sections):
    """A ramp taken by the ego car starts to climb only behind the level stretch at the split. All of it moves back by that much, which
    keeps it as steep as it was given."""
    at = next((sc["s0"] for sc in sections if (sc.get("branch") or {}).get("rise_m", 0.0) < 0.0), None)
    if at is None or not profile:
        return profile
    flat, z = LEVEL_M + ROUND_M, _interp(profile, at)
    return [p for p in profile if p[0] < at] + [[at, z], [at + flat, z]] + [[s + flat, h] for s, h in profile if s > at]


def _interp(profile, s):
    if not profile:
        return 0.0
    if s <= profile[0][0]:
        return float(profile[0][1])
    for (a, za), (b, zb) in zip(profile, profile[1:]):
        if s <= b:
            return float(za + (zb - za) * (s - a) / max(b - a, 1e-6))
    return float(profile[-1][1])


def _ego_lane(spec, road_lanes, left_shift=0):
    """Index (0 = right-most of the widest extent) of the measured ego lane; by the side it is on when the lane was not measured."""
    L, here = road_lanes
    idx = spec["ego"].get("lane_index")
    if idx is not None and L - 1 - (idx + left_shift) in here:
        return L - 1 - (idx + left_shift)
    return min(here) if spec["ego"]["lane"] == "right" or len(here) == 1 else max(here)


def _widest(sections):
    return max(sc["m"] + sc["n"] for sc in sections)


def _lanes_at(sections, s):
    L = _widest(sections)
    sc = next((x for x in sections if s < x["s1"]), sections[-1])
    return list(range(L - sc["m"] - sc["n"], L - sc["m"]))


def generate_map(case, out_dir, scene_id, source=None, ego_road=None):
    """Build the road network, write the .net.xml and describe it (agents/stages/README.md: _map.json).
    source: a .net.xml or .xodr to use instead; ego_road: the road on it where the ego car starts."""
    spec = case["spec"]
    v_e, T, s_ego = case["ego_speed_ms"], case["event_time_s"], case["ego_start_s"]
    features = [dict(f) for f in spec["road"].get("features") or []]
    if source or spec["road"].get("graph"):
        return _on_given_net(case, out_dir, scene_id, source, ego_road)
    if features or spec["road"].get("opposite"):
        return _composed(case, out_dir, scene_id, features)
    return _single_road(spec, v_e, T, s_ego, out_dir, scene_id)


def _single_road(spec, v_e, T, s_ego, out_dir, scene_id):
    """One road, curved or straight, whose lanes may begin, end or leave."""
    notes = []
    r = spec["road"]
    min_len = _required_road_length(spec, s_ego, v_e, T)
    road = Road("straight", r["lanes_per_direction"], r.get("centerline"), r.get("one_way", False), min_length=min_len, lane_width=r.get("lane_width_m"))
    lane_idx = _ego_lane(spec, (road.L, list(range(road.L))))
    if r.get("lane_profile"):
        road, lane_idx, note = _road_with_profile(spec, road, s_ego, min_length=min_len)
        notes.append(note)
    net = write_net(road, out_dir, scene_id)
    lanes, nodes = read_net(net)
    plan = road_plan(spec, road)
    return _describe(lanes, nodes, notes, plan, lane_idx,
                     axis={"centerline": [list(p) for p in road.frame.pts], "length_m": road.length, "end_s": road.end_s,
                           "lanes": road.L, "lanes_opposite": road.Lw, "lane_width_m": road.W, "one_way": road.one_way,
                           "sections": road.sections, "split": road.split, "roads": _main_roads(lanes), "start_s": s_ego},
                     junctions=[])


def _main_roads(lanes):
    return sorted({ln["road"] for ln in lanes})


def _describe(lanes, nodes, notes, plan, lane_idx, axis, junctions):
    axis["branch_shape"] = {"diverge_d_m": DIVERGE_D_M, "diverge_len_m": DIVERGE_LEN_M, "rise_start_m": RISE_START_M, "rise_len_m": RISE_LEN_M}
    if plan.get("network"):
        # every lane, also those inside junctions: what barriers and scenery have to keep clear of
        paths = [(ln["width_m"], ln["line"]) for ln in lanes] + [(ln["width_m"], c["via"]) for ln in lanes for c in ln["next"] if len(c["via"]) > 1]
        plan["lane_lines"] = [{"width_m": round(w, 2), "line": [[round(v, 2) for v in p] for p in pts]} for w, pts in paths]
    plan["junctions"] = [{k: j[k] for k in ("id", "s0", "s1", "s", "signals", "crossing")} for j in junctions]
    return {"version": MAP_VERSION, "axis": axis, "ego_lane": lane_idx, "shoulder_m": plan["shoulder_m"], "junctions": junctions,
            "lanes": lanes, "road_plan": plan, "notes": notes}


def _from_further_back(line, d):
    """The line with d metres of straight road in front of its first point."""
    if not line or d < 0.5:
        return line
    (x0, y0), (x1, y1) = line[0][:2], line[1][:2]
    n = math.hypot(x1 - x0, y1 - y0) or 1.0
    return [(x0 - (x1 - x0) / n * d, y0 - (y1 - y0) / n * d)] + [tuple(p[:2]) for p in line]


def _composed(case, out_dir, scene_id, features):
    """The ego road together with the junctions, roundabouts, ramps and crossing roads that were seen along it."""
    spec = case["spec"]
    r = spec["road"]
    v_e, T, s_ego = case["ego_speed_ms"], case["event_time_s"], case["ego_start_s"]
    notes = []
    width = max(2.8, min(4.2, float(r.get("lane_width_m") or W)))
    for f in features:
        if f.get("at_m") is None:                           # how far away it was is not known, see below
            f["at_m"], f["unknown"] = EGO_DRIVES_FROM_M - s_ego, True
    # every junction gets at least 100 m of road in front of it: what was behind the ego car was not seen, the road is extended
    meet = [f["at_m"] for f in features]
    behind = max(0.0, EGO_DRIVES_FROM_M - (s_ego + min(meet))) if meet else 0.0
    s_ego += behind
    start_s = None if any(f.get("unknown") for f in features) else s_ego        # None: the imprint stage starts the ego car to suit
    last = max([span(f, s_ego)[1] for f in features] + [s_ego])
    travel = _ego_travel({"mode": "static" if spec["ego"]["behavior"] == "stopped" else "drive", "speed_profile": spec["ego"].get("speed_profile")}, v_e)
    need = max(last + (130.0 if any(f["kind"] == "exit" for f in features) else 80.0), _required_road_length(spec, s_ego, v_e, T) or 0.0)
    if start_s is not None:
        need = max(need, s_ego + travel(T + 8.0) + 40.0)
    base = Road("straight", r["lanes_per_direction"], _from_further_back(r.get("centerline"), behind) or [(0.0, 0.0), (0.0, round(need, 1))], r.get("one_way", False),
                min_length=need, lane_width=width)
    sections = base.sections
    if r.get("lane_profile"):
        base, _, note = _road_with_profile(spec, base, s_ego, min_length=need)
        sections = base.sections
        notes.append(note)
    frame = base.frame
    elev = _from_the_split([[s + s_ego, z] for s, z in r.get("elevation_profile") or []], sections)          # counted from the ego car
    features, found = joined(features, s_ego, lambda s: _interp(elev, s),
                             lambda s, side: _interp(elev, s) + branch_rise(sections, s, side, lambda q: _interp(elev, q)))
    notes += found
    meets = [sc["s0"] for sc in sections[1:]]
    for f in features:
        if not f.get("bridge") and (f["kind"] != "crossing_road" or not f.get("height_m")):
            meets += list(span(f, s_ego))
    z_main = _height(elev, meets, [s_ego + f["at_m"] for f in features if f.get("bridge")])
    g, info = compose(frame, sections, base.Lw, base.one_way, width, features, s_ego, spec["ego"]["behavior"], z_main=z_main)
    add_branch(g, info, frame, width, sections, z_main)
    if r.get("opposite") and base.one_way:
        add_opposite(g, info, frame, width, r["opposite"], z_main)
    notes += info["notes"]
    net, (ox, oy) = write_graph_net(g, out_dir, scene_id)
    lanes, nodes = read_net(net)
    route = find_route(lanes, info["pieces"][0][0], info["last"])
    if route is None:
        raise RuntimeError("the ego road %s and %s are not connected" % (info["pieces"][0][0], info["last"]))
    if not info["bent"]:
        line = [(x + ox, y + oy) for x, y in frame.pts]
        secs = [{"s0": a, "s1": b, "n": n, "m": m} for _, a, b, n, m in info["pieces"]]
        if info.get("split_at") is not None:                # the imprint stage follows the lanes that leave there
            sc = min(secs, key=lambda sc: abs(sc["s0"] - info["split_at"]))
            sc["branch"] = next(x["branch"] for x in sections if x.get("branch"))
        merged = [secs[0]]
        for sc in secs[1:]:
            if not sc.get("branch") and (sc["n"], sc["m"]) == (merged[-1]["n"], merged[-1]["m"]):
                merged[-1]["s1"] = sc["s1"]
            else:
                merged.append(sc)
        secs, shift = merged, info["left_shift_lanes"]
    else:
        index = _ego_lane(spec, (info["pieces"][0][3], list(range(info["pieces"][0][3]))))
        line, secs = axis_from_lanes(lanes, route, index)
        shift = 0
    axis_frame = RoadFrame(line)
    lane_idx = _ego_lane(spec, (_widest(secs), _lanes_at(secs, start_s if start_s is not None else 5.0)), -shift)
    length = axis_frame.length
    axis = {"centerline": [list(p) for p in line], "length_m": length, "end_s": length - 10.0, "lanes": _widest(secs),
            "lanes_opposite": base.Lw, "lane_width_m": width, "one_way": base.one_way, "sections": secs, "split": next((i for i, sc in enumerate(secs) if sc.get("branch")), None), "roads": route,
            "start_s": start_s, "bent": info["bent"]}
    inner = {rid: (["left"] if side == "right" else ["right"]) for rid, side in info["ramp_roads"]}
    plan = _plain_plan(spec, axis, no_shoulder=info["ring_roads"], no_shoulder_sides=inner)
    two_way = [x for rid, x in g.roads.items() if x["lanes_opposite"]]
    plan["two_way_roads"] = [x["id"] for x in two_way] + [opposite_id(x["id"]) for x in two_way]
    spans = [{"road": rid, "half_m": round(max(g.roads[rid]["lanes"], g.roads[rid]["lanes_opposite"]) * g.roads[rid]["lane_width_m"], 2),
              "line": [[round(x + ox, 2), round(y + oy, 2), round(z, 2)] for x, y, z in pts]} for rid, pts in info["spans"] if len(pts) > 1]
    if spans:
        plan["open_spans"] = spans
    junctions = junctions_on(lanes, nodes, route, axis_frame, lane_idx)
    for f in features:
        if f.get("bridge") and travel(T) < f["at_m"] - 2.0 * LEVEL_M:
            for j in junctions:                             # the ego car is not there yet when the event happens: it has no part in it
                if abs(j["s"] - s_ego - f["at_m"]) < LEVEL_M:
                    j["crossing"] = False
    return _describe(lanes, nodes, notes, plan, lane_idx, axis, junctions)


def _on_given_net(case, out_dir, scene_id, source, ego_road):
    """A map from another source, or a network written out in the scene description (road.graph)."""
    spec = case["spec"]
    notes = []
    if source:
        net = import_net(source, os.path.join(out_dir, scene_id + ".net.xml"))
    else:
        g = graph_from_dict(spec["road"]["graph"])
        ego_road = ego_road or spec["road"]["graph"].get("ego_road")
        net, _ = write_graph_net(g, out_dir, scene_id)
    lanes, nodes = read_net(net)
    if not lanes:
        raise RuntimeError("the map has no lanes for cars")
    v_e, T, s_ego = case["ego_speed_ms"], case["event_time_s"], case["ego_start_s"]
    need = s_ego + v_e * (T + 8.0) + 40.0
    route, rnotes = choose_route(lanes, spec, need, ego_road)
    notes += rnotes
    own = [ln for ln in lanes if ln["road"] == route[0]]
    index = _ego_lane(spec, (len(own), list(range(len(own)))))
    line, secs = axis_from_lanes(lanes, route, index)
    frame = RoadFrame(line)
    lane_idx = _ego_lane(spec, (_widest(secs), _lanes_at(secs, s_ego)))
    back = opposite_roads(lanes).get(route[0])
    n_back = sum(1 for ln in lanes if ln["road"] == back) if back else 0
    crossing = any(a["relation"] in ("cross_left", "cross_right") and a["type"] != "pedestrian" for a in spec["actors"])
    axis = {"centerline": [list(p) for p in line], "length_m": frame.length, "end_s": frame.length - 10.0, "lanes": _widest(secs),
            "lanes_opposite": n_back or _widest(secs), "lane_width_m": round(own[0]["width_m"], 2), "one_way": not n_back, "sections": secs,
            "split": None, "roads": route, "start_s": None if crossing else s_ego, "bent": True}
    plan = _plain_plan(spec, axis)
    plan["edge_left"] = plan["edge_right"] = "open"             # the map brings its own edges
    plan["keep_map"] = True
    notes.append("map: the ego car drives %s" % " -> ".join(route))
    return _describe(lanes, nodes, notes, plan, lane_idx, axis, junctions_on(lanes, nodes, route, frame, lane_idx))


def _plain_plan(spec, axis, no_shoulder=(), no_shoulder_sides=None):
    """What the simulation needs to turn the .net.xml into the CARLA map (the imprint stage passes it on unread)."""
    r = spec["road"]
    plan = {"centerline": [[round(x, 3), round(y, 3)] for x, y in axis["centerline"]], "lanes": axis["lanes"], "one_way": axis["one_way"],
            "edge_right": r.get("edge_right", "shoulder"), "edge_left": r.get("edge_left", "shoulder"), "shoulder_m": SHOULDER_M,
            "lanes_opposite": axis["lanes_opposite"], "network": True}
    for k in ("barrier_right", "barrier_left"):
        if r.get(k) in ("jersey", "guardrail", "none"):
            plan[k] = r[k]
    for k in ("road_grade", "traffic_light_ego"):
        if r.get(k):
            plan[k] = r[k]
    if r.get("occlusion_structures"):
        plan["occlusion_structures"] = list(r["occlusion_structures"])
    if abs(axis["lane_width_m"] - W) > 0.05:
        plan["lane_width_m"] = round(float(axis["lane_width_m"]), 2)
    if len(axis["sections"]) > 1:
        plan["sections"] = [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in sc.items()} for sc in axis["sections"]]
    if no_shoulder:
        plan["no_shoulder"] = list(no_shoulder)
    if no_shoulder_sides:
        plan["no_shoulder_sides"] = no_shoulder_sides
        plan["no_shoulder"] = list(plan.get("no_shoulder") or []) + list(no_shoulder_sides)
    return plan


def road_plan(spec, road):
    """The same for a single road."""
    plan = {"centerline": [[round(x, 3), round(y, 3)] for x, y in road.frame.pts],
            "lanes": road.L, "one_way": road.one_way,
            "edge_right": spec["road"].get("edge_right", "shoulder"),
            "edge_left": spec["road"].get("edge_left", "shoulder"),
            "shoulder_m": SHOULDER_M}
    for bkey in ("barrier_right", "barrier_left"):
        if spec["road"].get(bkey) in ("jersey", "guardrail", "none"):
            plan[bkey] = spec["road"][bkey]
    for rk in ("road_grade", "traffic_light_ego"):
        if spec["road"].get(rk):
            plan[rk] = spec["road"][rk]
    if spec["road"].get("occlusion_structures"):
        plan["occlusion_structures"] = list(spec["road"]["occlusion_structures"])
    if abs(road.W - W) > 0.05:
        plan["lane_width_m"] = round(float(road.W), 2)
    if spec["road"].get("elevation_profile"):
        plan["elevation_profile"] = spec["road"]["elevation_profile"]
    if road.varying:
        plan["sections"] = [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in sc.items()} for sc in road.sections]
        plan["lanes_opposite"] = road.Lw
        plan["xodr_pieces"] = xodr_pieces(road)
        b_i = split_index(road)
        if b_i is not None:
            a_sec, b_sec = road.sections[b_i - 1], road.sections[b_i]
            br = b_sec["branch"]
            b_side = br["side"]
            leave_j = list(range(a_sec["m"], b_sec["m"])) if b_side == "left" else list(range(b_sec["m"] + b_sec["n"], a_sec["m"] + a_sec["n"]))
            # the roads on the inner side of a fork face each other: skip ONLY their inner facing shoulders so outer shoulders
            # remain intact and inner asphalt never overlaps across the gore
            plan["no_shoulder"] = ["branch"] if b_side == "left" else ["eastbound_after"]
            plan["no_shoulder_sides"] = ({"branch": ["right"], "eastbound_after": ["left"]} if b_side == "left"
                                         else {"branch": ["left"], "eastbound_after": ["right"]})
            plan["fork"] = {
                "s_b": round(b_sec["s0"], 2), "side": b_side, "rise_m": round(float(br.get("rise_m", 0.0)), 2),
                "leave_j": leave_j, "diverge_len_m": DIVERGE_LEN_M, "diverge_d_m": DIVERGE_D_M,
                "rise_start_m": RISE_START_M, "rise_len_m": RISE_LEN_M,
            }
    return plan
