"""
Entry points of the CARLA runner (agents/stages/stage5_simulation): executes a motion plan (agents/motion_planner.py) in CARLA:

  net.xml -> OpenDRIVE map -> spawn actors from *_scene_obj.txt -> drive / walk them -> collision result

  python -m agents.motion_runner <scene_id> [--out auto_result] [--no-map] [--hold 5]

Files used/written in --out:  <scene_id>.net.xml, <scene_id>_scene_obj.txt, <scene_id>_motion.json (plan),
<scene_id>_motion_result.json (outcome), <scene_id>_motion_ids.json (actors to clean up on the next run).

Package layout (formerly the single module agents/motion_runner.py; every name below is re-exported here):
  constants    DT, MAX_CONTACTS, LANE_WIDTH, CAR_LENGTH, BARRIER_MESH_CANDIDATES
  kinematics   time to collision, frame transforms, speed profiles, launch velocities
  camera       chase / dashcam camera geometry, which vehicles carry a dashcam
  environment  weather and vehicle lights
  barriers     roadside barrier placement and spawning
  routes       scene object loading and route construction
  followers    RouteFollower, IDMBackgroundFollower, InterceptFollower
  contacts     contact detection, kinematic -> physics handover, cleanup
  session      SimSession: setup() / simulate() / finish() of one run
  run          run_motion(): the historical entry point, SimSession(...).run()
  cli          the command line (python -m agents.motion_runner)
"""
# names the old module imported at top level (other modules and tests reach them as motion_runner.X)
from agents.stages.stage5_simulation.intercept import CutInConfig, CutInController
from agents.stages.stage5_simulation.road_frame import RoadFrame
from agents.stages.stage5_simulation.vehicle_types import DASHCAM_MOUNTS, VEHICLE_BLUEPRINTS, resolve_carla_blueprint
from agents.stages.stage5_simulation.xosc_export import TRAJ_SUFFIX, TrajectoryRecorder

from agents.motion_runner.constants import (  # noqa: F401
    DT,
    MAX_CONTACTS,
    LANE_WIDTH,
    CAR_LENGTH,
    BARRIER_MESH_CANDIDATES,
)
from agents.motion_runner.kinematics import (  # noqa: F401
    ttc,
    rel_in_frame,
    _wrap_deg,
    angular_rate_pyr,
    _predict_point_and_yaw,
    _predict_point_at,
    profile_speed,
    _smooth_step,
    _fork_disp,
    _launch_velocity_vec,
    _has_delayed_start,
    _dist2d,
)
from agents.motion_runner.camera import (  # noqa: F401
    crash_focus_transform,
    smooth_camera_pose,
    bgra_bytes_to_bgr,
    dashcam_mount_transform,
    world_dashcam_pose,
    predict_dashcam_pose,
    should_use_first_person_spectator,
    resolve_dashcam_actors,
    _is_vehicle_actor,
)
from agents.motion_runner.environment import (  # noqa: F401
    weather_for,
    vehicle_lights_for,
    _apply_vehicle_lights,
    compute_dynamic_light_state,
)
from agents.motion_runner.barriers import (  # noqa: F401
    barrier_offsets,
    gore_barrier_specs,
    resolve_barrier_style,
    _prepare_barrier_blueprint,
    spawn_barriers,
)
from agents.motion_runner.routes import (  # noqa: F401
    read_objects,
    _RoutePoint,
    polyline_shift,
    _to_carla,
    extend_route_along_frame,
    sanitize_straight_route,
    build_route,
)
from agents.motion_runner.followers import (  # noqa: F401
    RouteFollower,
    IDMBackgroundFollower,
    InterceptFollower,
)
from agents.motion_runner.contacts import (  # noqa: F401
    release_kinematic_to_physics,
    detect_obb_contact,
    imminent_kinematic_contact,
    sample_kinematic_track,
    freeze_actors_for_exit,
    _cleanup,
)
from agents.motion_runner.session import SimSession
from agents.motion_runner.run import run_motion

__all__ = [
    "CutInConfig", "CutInController", "RoadFrame", "DASHCAM_MOUNTS", "VEHICLE_BLUEPRINTS", "resolve_carla_blueprint",
    "TRAJ_SUFFIX", "TrajectoryRecorder",
    "DT", "MAX_CONTACTS", "LANE_WIDTH", "CAR_LENGTH", "BARRIER_MESH_CANDIDATES",
    "ttc", "rel_in_frame", "_wrap_deg", "angular_rate_pyr", "_predict_point_and_yaw", "_predict_point_at", "profile_speed", "_smooth_step", "_fork_disp", "_launch_velocity_vec", "_has_delayed_start", "_dist2d",
    "crash_focus_transform", "smooth_camera_pose", "bgra_bytes_to_bgr", "dashcam_mount_transform", "world_dashcam_pose", "predict_dashcam_pose", "should_use_first_person_spectator", "resolve_dashcam_actors", "_is_vehicle_actor",
    "weather_for", "vehicle_lights_for", "_apply_vehicle_lights", "compute_dynamic_light_state",
    "barrier_offsets", "gore_barrier_specs", "resolve_barrier_style", "_prepare_barrier_blueprint", "spawn_barriers",
    "read_objects", "_RoutePoint", "polyline_shift", "_to_carla", "extend_route_along_frame", "sanitize_straight_route", "build_route",
    "RouteFollower", "IDMBackgroundFollower", "InterceptFollower",
    "release_kinematic_to_physics", "detect_obb_contact", "imminent_kinematic_contact", "sample_kinematic_track", "freeze_actors_for_exit", "_cleanup",
    "SimSession", "run_motion",
]
