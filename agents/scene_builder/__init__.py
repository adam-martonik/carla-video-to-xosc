"""
Scene spec -> road network, object layout and motion plan: runs stages 2 (corner case), 3 (map) and 4 (imprint) one after the
other. They hand over through files in the output folder only (agents/stages/README.md). No LLM involved, so it cannot
fail on a bad reply.

Frames: SUMO net frame (x east, y north). Headings: east 0, north 90, west 180, south -90.
CARLA frame = (x, -y), yaw = -heading.
"""
import json
import os

from agents.scene_builder.background import background_traffic
from agents.scene_builder.constants import (
    CAR_LEN, CORRIDOR_HALF_D, CORRIDOR_HALF_S, HALF_J, MAX_TRAFFIC, REPLAY_GAP_M, S_START, SHOULDER_M, TRAFFIC_LANES,
    TRAFFIC_TYPES, VEHICLE_HALF_WID, W,
)
from agents.scene_builder.context import DROP, BuildContext, CornerCase
from agents.scene_builder.corner_case import analyse_corner_case
from agents.scene_builder.deconflict import (
    _branch_z_at, _sample_actor_poses, check_plan_conflicts, deconflict_all_trajectories, obb_overlap_2d,
)
from agents.scene_builder.implant import implant
from agents.scene_builder.io import _write_json, _write_text
from agents.scene_builder.kinematics import _ego_travel, _estimate_polyline_arrival_s, _interp
from agents.scene_builder.maps import MapRoad, generate_map
from agents.scene_builder.maps.generated import (
    Road, _extend_centerline, _fmt_w, _pieces, _required_road_length, _road_with_profile, _shape, _smooth, split_index,
)
from agents.scene_builder.maps.net_export import _split_net, write_net, xodr_pieces
from agents.scene_builder.maps.road_model import _on_carriageway, lane_centres, snap_lane
from agents.scene_builder.output import write_outputs
from agents.scene_builder.replay import (
    _in_corridor, _replay_agents, _replay_crossroad_agents, _smooth_lane_offsets, enforce_replay_headway,
)
from agents.scene_builder.synthetic_traffic import crossroad_traffic_actors, traffic_actors
from agents.stages.stage2_corner_case.run import analyse_case
from agents.stages.stage3_map.constants import DIVERGE_D_M, DIVERGE_LEN_M, RISE_LEN_M, RISE_START_M, SPLIT_GAP_M
from agents.stages.stage3_map.run import build_map
from agents.stages.stage4_imprint.run import imprint
from agents.stages.stage4_imprint.vehicle_types import VEHICLE_HALF_LEN, VEHICLE_TYPES


def build(spec, out_dir, scene_id="video_interpreter_0000_split", map_stage=build_map):
    """Run stages 2-4 on a scene spec; `spec` is updated in place to what was built. Returns the motion plan.
    map_stage: called as map_stage(out_dir, scene_id); it has to leave <scene>.net.xml and <scene>_map.json in out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    spec_fn = os.path.join(out_dir, scene_id + "_spec.json")
    _write_json(spec_fn, spec)
    analyse_case(out_dir, scene_id)              # 2
    map_stage(out_dir, scene_id)                 # 3
    plan = imprint(out_dir, scene_id)            # 4
    with open(spec_fn, encoding="utf-8") as f:
        built = json.load(f)
    spec.clear()
    spec.update(built)
    return plan
