"""
The generated road (today the only map source): a straight road (optionally curved / with lane profile and fork) or a
4-way crossroad, sized for the corner case.
"""
from agents.stages.stage3_map.constants import DIVERGE_D_M, DIVERGE_LEN_M, RISE_LEN_M, RISE_START_M, SHOULDER_M, W
from agents.stages.stage3_map.generated import Road, _required_road_length, _road_with_profile, split_index
from agents.stages.stage3_map.kinematics import _ego_travel
from agents.stages.stage3_map.net_export import write_net, xodr_pieces

MAP_VERSION = 1


def generate_map(case, out_dir, scene_id):
    """Create the road for the corner case, write the .net.xml (netconvert may shift the road frame) and describe it."""
    spec = case["spec"]
    actors, ego = spec["actors"], spec["ego"]
    ev_actor = next((a for a in actors if a["id"] == case["event_actor_id"]), None)
    third_party = case["third_party"]
    straight_tp_cross = case["straight_tp_cross"]
    crossroad_tp_straight = case["crossroad_tp_straight"]
    v_e, T, s_ego0_est = case["ego_speed_ms"], case["event_time_s"], case["ego_start_s"]
    notes = []

    min_len = _required_road_length(spec, s_ego0_est, v_e, T)
    lw_spec = spec["road"].get("lane_width_m")
    road = Road(spec["road"]["type"], spec["road"]["lanes_per_direction"], spec["road"].get("centerline"), spec["road"].get("one_way", False), min_length=min_len, lane_width=lw_spec)
    lane_idx = 0 if ego["lane"] == "right" or road.L == 1 else road.L - 1
    if (straight_tp_cross or crossroad_tp_straight) and road.L < 2:
        road = Road(spec["road"]["type"], 2, spec["road"].get("centerline"), spec["road"].get("one_way", False), min_length=min_len, lane_width=lw_spec)
        lane_idx = 0 if ego["lane"] == "right" else road.L - 1
    if road.kind == "straight" and spec["road"].get("lane_profile") and not (third_party and not straight_tp_cross):
        s_ego0 = s_ego0_est
        ego_trav_est = _ego_travel({"mode": "static" if ego["behavior"] == "stopped" else "drive",
                                    "speed_profile": ego.get("speed_profile")}, v_e)(T)
        road, lane_idx, pnote = _road_with_profile(spec, road, s_ego0, ego_trav_est, ev_actor, min_length=min_len)
        notes.append(pnote)
    if case["needs_junction"]:
        # the crash is between two other road users: they meet in the junction while the ego car passes by
        if spec["road"]["type"] == "straight":
            notes.append("third-party crash needs a junction: road changed to crossroad")
            road = Road("crossroad", spec["road"]["lanes_per_direction"], lane_width=lw_spec)
    has_straight_cross = (road.kind == "straight" and (straight_tp_cross or (not third_party and any(
        a["relation"] in ("cross_left", "cross_right") and a["type"] != "pedestrian" for a in actors))))
    shoulder_m = 6.0 if has_straight_cross else SHOULDER_M
    write_net(road, out_dir, scene_id, spec["road"]["traffic_signals"])      # first: netconvert may shift the road frame
    return {
        "version": MAP_VERSION,
        "kind": road.kind,
        "lanes": road.L,
        "lanes_opposite": road.Lw,
        "lane_width_m": road.W,
        "one_way": road.one_way,
        "ego_lane": lane_idx,
        "shoulder_m": shoulder_m,
        "centerline": [list(p) for p in road.frame.pts] if road.frame is not None else None,
        "length_m": road.length if road.frame is not None else None,
        "end_s": road.end_s,
        "sections": road.sections,
        "split": road.split,
        "branch_shape": {"diverge_d_m": DIVERGE_D_M, "diverge_len_m": DIVERGE_LEN_M,
                         "rise_start_m": RISE_START_M, "rise_len_m": RISE_LEN_M},
        "center": list(road.C) if road.C else None,
        "half_junction_m": road.half_j if road.C else None,
        "road_plan": road_plan(spec, road, has_straight_cross, shoulder_m),
        "notes": notes,
    }


def road_plan(spec, road, has_straight_cross, shoulder_m):
    """What the simulation needs to turn the .net.xml into the CARLA map (the imprint stage passes it on unread)."""
    plan = {"centerline": [[round(x, 3), round(y, 3)] for x, y in road.frame.pts] if road.frame is not None else None,
            "lanes": road.L, "one_way": road.one_way,
            "edge_right": "shoulder" if has_straight_cross else spec["road"].get("edge_right", "shoulder"),
            "edge_left": "shoulder" if has_straight_cross else spec["road"].get("edge_left", "shoulder"),
            "shoulder_m": shoulder_m}
    if not has_straight_cross:
        for bkey in ("barrier_right", "barrier_left"):
            if spec["road"].get(bkey) in ("jersey", "guardrail", "none"):
                plan[bkey] = spec["road"][bkey]
    for rk in ("road_grade", "traffic_light_ego"):
        if spec["road"].get(rk):
            plan[rk] = spec["road"][rk]
    if spec["road"].get("occlusion_structures"):
        plan["occlusion_structures"] = list(spec["road"]["occlusion_structures"])
    if abs(getattr(road, "W", W) - W) > 0.05:
        plan["lane_width_m"] = round(float(road.W), 2)
    if spec["road"].get("elevation_profile"):
        plan["elevation_profile"] = spec["road"]["elevation_profile"]
    if road.kind == "straight" and road.varying:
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
