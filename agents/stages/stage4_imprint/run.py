"""Stage 4 entry point: <scene>_case.json + <scene>_map.json -> <scene>_scene_obj.txt, <scene>_motion.json, <scene>_spec.json."""
import json
import os

from agents.stages.stage4_imprint.background import background_traffic
from agents.stages.stage4_imprint.context import BuildContext, CornerCase
from agents.stages.stage4_imprint.drivable import make_drivable
from agents.stages.stage4_imprint.implant import implant
from agents.stages.stage4_imprint.map_road import MapRoad
from agents.stages.stage4_imprint.measured_scene import restore_measured
from agents.stages.stage4_imprint.output import write_outputs

SCENE_ID = "video_interpreter_0000_split"
CASE_VERSION = 2


def _corner_case(case):
    if case.get("version") != CASE_VERSION:
        raise ValueError("corner case version %r, expected %d" % (case.get("version"), CASE_VERSION))
    spec = case["spec"]
    by_id = {}
    for a in spec["actors"]:
        by_id.setdefault(a["id"], a)                 # the very objects of spec["actors"]: the placement compares by identity
    roadside = spec["event"].get("with") == "roadside" and spec["event"]["type"] != "none"
    return CornerCase(
        ego=spec["ego"],
        event=spec["event"],
        v_e=case["ego_speed_ms"],
        ev_actor=None if roadside else by_id.get(case["event_actor_id"]),
        ev2=by_id.get(case["event_actor2_id"]),
        third_party=case["third_party"],
        hits_roadside=by_id.get(case["event_actor_id"]) if roadside else None,
        agg_dt=case["aggressor_time_offset_s"],
        agg_long_m=case["aggressor_long_offset_m"],
        t_shift=case["time_shift_s"],
        T=case["event_time_s"],
        s_ego0_est=case["ego_start_s"],
    )


def imprint(out_dir, scene_id=SCENE_ID):
    """Put the corner case onto the map, add the background traffic and write the scene. Returns the motion plan."""
    with open(os.path.join(out_dir, scene_id + "_case.json"), encoding="utf-8") as f:
        case = json.load(f)
    with open(os.path.join(out_dir, scene_id + "_map.json"), encoding="utf-8") as f:
        road_map = json.load(f)
    ctx = BuildContext(spec=case["spec"], out_dir=out_dir, scene_id=scene_id)
    ctx.case = _corner_case(case)
    ctx.actors = ctx.spec["actors"]
    ctx.road = MapRoad(road_map)
    if ctx.road.start_s is not None:
        ctx.case.s_ego0_est = ctx.road.start_s              # the map may have more road behind the ego car than the case asked for
    ctx.lane_idx = ctx.lane_start = road_map["ego_lane"]
    ctx.shoulder_m = road_map["shoulder_m"]
    ctx.road_plan = road_map["road_plan"]
    ctx.notes = list(road_map.get("notes") or [])
    implant(ctx)
    background_traffic(ctx)
    restore_measured(ctx)
    make_drivable(ctx)
    return write_outputs(ctx)
