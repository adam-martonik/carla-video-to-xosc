"""
Stage 9 - output: the files the motion runner reads.
"""
import os

from agents.scene_builder.constants import DIVERGE_D_M, DIVERGE_LEN_M, RISE_LEN_M, RISE_START_M, W
from agents.scene_builder.io import _write_json, _write_text
from agents.scene_builder.maps.generated import split_index
from agents.scene_builder.maps.net_export import xodr_pieces


def write_outputs(ctx):
    """Write _scene_obj.txt, _motion.json (with the road plan) and _spec.json."""
    agents = ctx.agents
    dashcam_resolved = ctx.dashcam_resolved
    dur_total_s = ctx.dur_total_s
    expect = ctx.expect
    has_straight_cross = ctx.has_straight_cross
    idmap = ctx.idmap
    notes = ctx.notes
    out_dir = ctx.out_dir
    plan_agents = ctx.plan_agents
    road = ctx.road
    scene_id = ctx.scene_id
    shoulder_m = ctx.shoulder_m
    spec = ctx.spec

    # ---- write files ----------------------------------------------------------------------------------
    ag_dict = {}
    for vid, a in agents.items():
        ag_dict[vid] = {"location": (round(a["x"], 2), round(-a["y"], 2), 2),
                        "rotation": (0, round(-a["heading"], 1), 0), "type": a["type"]}
    _write_text(os.path.join(out_dir, scene_id + "_scene_obj.txt"), str(ag_dict) + "\n{}\n")
    road_plan = {"centerline": [[round(x, 3), round(y, 3)] for x, y in road.frame.pts] if road.frame is not None else None,
                 "lanes": road.L, "one_way": road.one_way,
                 "edge_right": "shoulder" if has_straight_cross else spec["road"].get("edge_right", "shoulder"),
                 "edge_left": "shoulder" if has_straight_cross else spec["road"].get("edge_left", "shoulder"),
                 "shoulder_m": shoulder_m}
    if not has_straight_cross:
        for bkey in ("barrier_right", "barrier_left"):
            if spec["road"].get(bkey) in ("jersey", "guardrail", "none"):
                road_plan[bkey] = spec["road"][bkey]
    for rk in ("road_grade", "traffic_light_ego"):
        if spec["road"].get(rk):
            road_plan[rk] = spec["road"][rk]
    if spec["road"].get("occlusion_structures"):
        road_plan["occlusion_structures"] = list(spec["road"]["occlusion_structures"])
    if abs(getattr(road, "W", W) - W) > 0.05:
        road_plan["lane_width_m"] = round(float(road.W), 2)
    if spec["road"].get("elevation_profile"):
        road_plan["elevation_profile"] = spec["road"]["elevation_profile"]
    if road.kind == "straight" and road.varying:
        road_plan["sections"] = [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in sc.items()} for sc in road.sections]
        road_plan["lanes_opposite"] = road.Lw
        road_plan["xodr_pieces"] = xodr_pieces(road)
        b_i = split_index(road)
        if b_i is not None:
            a_sec, b_sec = road.sections[b_i - 1], road.sections[b_i]
            br = b_sec["branch"]
            b_side = br["side"]
            leave_j = list(range(a_sec["m"], b_sec["m"])) if b_side == "left" else list(range(b_sec["m"] + b_sec["n"], a_sec["m"] + a_sec["n"]))
            # the roads on the inner side of a fork face each other: skip ONLY their inner facing shoulders so outer shoulders
            # remain intact and inner asphalt never overlaps across the gore
            road_plan["no_shoulder"] = ["branch"] if b_side == "left" else ["eastbound_after"]
            road_plan["no_shoulder_sides"] = ({"branch": ["right"], "eastbound_after": ["left"]} if b_side == "left"
                                              else {"branch": ["left"], "eastbound_after": ["right"]})
            road_plan["fork"] = {
                "s_b": round(b_sec["s0"], 2), "side": b_side, "rise_m": round(float(br.get("rise_m", 0.0)), 2),
                "leave_j": leave_j, "diverge_len_m": DIVERGE_LEN_M, "diverge_d_m": DIVERGE_D_M,
                "rise_start_m": RISE_START_M, "rise_len_m": RISE_LEN_M,
            }
    plan = {"ego": "v1", "duration_s": dur_total_s, "expect": expect, "agents": plan_agents, "idmap": idmap,
            "notes": notes, "source": "scene_builder", "road": road_plan}
    if isinstance(spec.get("environment"), dict):
        plan["environment"] = dict(spec["environment"])
    if dashcam_resolved:
        plan["dashcam_actors"] = dashcam_resolved
    if isinstance(spec.get("variant"), dict):
        plan["variant"] = dict(spec["variant"])
    _write_json(os.path.join(out_dir, scene_id + "_motion.json"), plan)
    _write_json(os.path.join(out_dir, scene_id + "_spec.json"), spec)
    return plan
    ctx.plan = plan
    return plan
