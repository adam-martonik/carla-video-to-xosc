"""
Output: the files the simulation reads.
"""
import os

from agents.stages.stage4_imprint.deconflict import _height_at
from agents.stages.stage4_imprint.io import _write_json, _write_text


def _spawn_z(road, a):
    """2 m above the road the vehicle is on."""
    if not road.has_height:
        return 2
    return round(2.0 + _height_at(road, a["x"], a["y"], a["heading"]), 2)


def write_outputs(ctx):
    """Write _scene_obj.txt, _motion.json (with the road plan) and _spec.json."""
    agents = ctx.agents
    dashcam_resolved = ctx.dashcam_resolved
    dur_total_s = ctx.dur_total_s
    expect = ctx.expect
    idmap = ctx.idmap
    notes = ctx.notes
    out_dir = ctx.out_dir
    plan_agents = ctx.plan_agents
    scene_id = ctx.scene_id
    spec = ctx.spec

    # ---- write files ----------------------------------------------------------------------------------
    ag_dict = {}
    for vid, a in agents.items():
        ag_dict[vid] = {"location": (round(a["x"], 2), round(-a["y"], 2), _spawn_z(ctx.road, a)),
                        "rotation": (0, round(-a["heading"], 1), 0), "type": a["type"]}
    _write_text(os.path.join(out_dir, scene_id + "_scene_obj.txt"), str(ag_dict) + "\n{}\n")
    plan = {"ego": "v1", "duration_s": dur_total_s, "expect": expect, "agents": plan_agents, "idmap": idmap,
            "notes": notes, "source": "scene_builder", "road": ctx.road_plan}
    if isinstance(spec.get("environment"), dict):
        plan["environment"] = dict(spec["environment"])
    if ctx.incomplete:
        plan["incomplete"] = list(ctx.incomplete)           # seen in the video, but not possible on the road that was seen
    if dashcam_resolved:
        plan["dashcam_actors"] = dashcam_resolved
    if isinstance(spec.get("variant"), dict):
        plan["variant"] = dict(spec["variant"])
    _write_json(os.path.join(out_dir, scene_id + "_motion.json"), plan)
    _write_json(os.path.join(out_dir, scene_id + "_spec.json"), spec)
    return plan
