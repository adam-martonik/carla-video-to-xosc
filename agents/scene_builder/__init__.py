"""
Deterministic scene builder: scene spec (agents/scene_spec.py) -> road network, object layout and motion plan
in the file formats the motion runner already uses. No LLM involved, so it cannot fail on a bad reply.

Stages (each in its own module, run in this order by build()):
  5  corner_case.py      what happens, independent of any map              -> ctx.case, ctx.actors
  6  maps/               the road (GeneratedMap today, custom maps later)   -> ctx.road, ctx.lane_idx, .net.xml
  7  implant.py          place the corner case onto the map                 -> ctx.agents, ctx.plan_agents, ctx.expect
  8  background.py       replay measured vehicles + global deconfliction
  9  output.py           write _scene_obj.txt, _motion.json, _spec.json     -> the plan

Frames: SUMO net frame (x east, y north). Headings: east 0, north 90, west 180, south -90.
CARLA frame = (x, -y), yaw = -heading.
"""
import os

from agents.scene_builder.background import background_traffic
from agents.scene_builder.constants import (
    CAR_LEN, CORRIDOR_HALF_D, CORRIDOR_HALF_S, DIVERGE_D_M, DIVERGE_LEN_M, HALF_J, MAX_TRAFFIC, REPLAY_GAP_M,
    RISE_LEN_M, RISE_START_M, S_START, SHOULDER_M, SPLIT_GAP_M, TRAFFIC_LANES, TRAFFIC_TYPES, VEHICLE_HALF_WID, W,
)
from agents.scene_builder.context import DROP, BuildContext, CornerCase
from agents.scene_builder.corner_case import analyse_corner_case
from agents.scene_builder.deconflict import (
    _branch_z_at, _sample_actor_poses, check_plan_conflicts, deconflict_all_trajectories, obb_overlap_2d,
)
from agents.scene_builder.implant import implant
from agents.scene_builder.io import _write_json, _write_text
from agents.scene_builder.kinematics import _ego_travel, _estimate_polyline_arrival_s, _interp
from agents.scene_builder.maps import GeneratedMap, RoadModel
from agents.scene_builder.maps.generated import (
    Road, _extend_centerline, _fmt_w, _on_carriageway, _pieces, _required_road_length, _road_with_profile, _shape,
    _smooth, lane_centres, snap_lane, split_index,
)
from agents.scene_builder.maps.net_export import _split_net, write_net, xodr_pieces
from agents.scene_builder.output import write_outputs
from agents.scene_builder.replay import (
    _in_corridor, _replay_agents, _replay_crossroad_agents, _smooth_lane_offsets, enforce_replay_headway,
)
from agents.scene_builder.synthetic_traffic import crossroad_traffic_actors, traffic_actors
from agents.stages.stage07_implant.stage07_vehicle_types import VEHICLE_HALF_LEN, VEHICLE_TYPES


def build(spec, out_dir, scene_id="video_interpreter_0000_split", map_source=None):
    """Run stages 5-9. map_source: any object with build(ctx) (default: GeneratedMap)."""
    os.makedirs(out_dir, exist_ok=True)
    ctx = BuildContext(spec=spec, out_dir=out_dir, scene_id=scene_id)
    analyse_corner_case(ctx)                     # 5
    (map_source or GeneratedMap()).build(ctx)    # 6
    implant(ctx)                                 # 7
    background_traffic(ctx)                      # 8
    return write_outputs(ctx)                    # 9
