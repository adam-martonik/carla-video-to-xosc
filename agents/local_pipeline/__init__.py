"""
Unattended pipeline: dashcam video -> CARLA scenario that is checked and adjusted until it is ready.
No API key and no cost: video analysis uses OpenCV, the language steps use a local vision model (llama.cpp).

  python -m agents.local_pipeline <video> --out <folder>             # phase 1 (no CARLA) and phase 2 (CARLA)
  python -m agents.local_pipeline <video> --out <folder> --no-sim    # phase 1 only (CARLA can stay closed)
  python -m agents.local_pipeline --sim-only --out <folder>          # phase 2 only for an existing scenario
  python -m agents.local_pipeline <video> --out <folder> --spec spec.json   # skip the model, use a given spec

Phase 1 steps
  1. ego motion (stopped phases, video cuts) from optical flow. No jolt/shake detection.
  2. the model describes the WHOLE video at --fps frames per second (default 4, or 3 on >=10 s videos): the road, the vehicles with type, colour,
     lane and distance, and a speed read from the video overlay when one is printed.
  3. the crash moment is the strongest model probability for 'a vehicle cuts in / vehicles touch' over sliding 4-frame
     windows (log-probabilities of YES/NO, not the model's hard answers); about 16 frames around it are analysed together: who is involved, their type and colour, and how they approach
     (merging from the left/right lane, crossing, oncoming, ahead, from behind)
  4. one text step turns the timeline into the scene description (validated, retried, safe fallback)
  5. deterministic builder: road network, object layout, motion plan, expectation
Folder result: video_events.json, frame_descriptions.json, crash_window.json, <scene>_spec.json, .net.xml,
_scene_obj.txt, _motion.json, _motion_result.json, _ready.json, report.txt
"""
from .common import (  # noqa: F401
    SCENE_ID, log, _save, _load, _cached,
)
from .captions import (  # noqa: F401
    CAPTION_PROMPT, LABEL_RE, SPEED_RE, UNITLESS_SPEED_RE, parse_caption, backfill_caption_speeds,
    default_fps, caption_timeline, condensed, build_prompt2, NEGATIONS, _positive_mentions, ego_speed_near,
    speed_series, overlay_speeds,
)
from .video_analysis import (  # noqa: F401
    SCORE_PREFIX, SCORE_QUESTIONS, CRASH_DECISION_QUESTIONS, window_scores_rich, window_scores,
    fuse_crash_scores, crash_scores, pick_crash_time, LANES_Q, CROSS_Q, road_scores, analyse_ego_motion,
    track_all_vehicles, start_model, find_crash_moment, read_hud_speeds, probe_road, probe_road_details,
    slice_active_tracks,
)
from .crash_analysis import (  # noqa: F401
    CTX_NOTE, APPROACH_Q, APPROACH_KEYS, TYPE_Q, TYPE_KEYS, COLOR_Q, COLOR_KEYS, FRAME_PREFIX, POS_Q,
    POS_KEYS, TYPE_Q1, COLOR_Q1, MANEUVER_Q, MANEUVER_KEYS, PART_KEYS, EGO_PART_Q, OTHER_PART_Q,
    infer_contact_parts, _weighted_avg, _avg, analyse_crash_window, track_vehicles_3d, analyse_crash,
    classify_scene_vehicles,
)
from .road_interpretation import (  # noqa: F401
    add_curve, sim_window, vehicle_lane_evidence, _move_leaving_lanes, _clamp_post_branch, tag_branches,
    _travel_fns, MIN_MAP_TRAVEL_M, FORK_SLOPE, FORK_GENTLE_SLOPE, FORK_MIN_SPAN_M, FORK_MIN_TRACKS,
    CLIMB_RATIO, CLIMB_REL, diverging_tracks, fork_from_tracks, branch_climbs, apply_fork,
    _ego_lane_in_section, lane_profile_from_map, add_lane_profile, estimate_environment, fit_curve,
    fallback_lane_profile,
)
from .actor_interpretation import (  # noqa: F401
    APPROACH, _approach, apply_crash, measure_scene, measure_crossroad_scene, apply_ego_speed, apply_replay,
    refine, reconcile_traffic, _is_genuine_oncoming, reconcile_one_way, measure_crossroad_approach_traffic,
    _sync_actor_types_from_tracks, refine_from_probes, apply_crash_answer, measure_straight_scene,
    reconcile_straight, measure_crossroad, write_tracks_manifest,
)
from .phase1 import (  # noqa: F401
    Phase1State, analyse_video, phase1,
)
from .phase2 import (  # noqa: F401
    _load_map_with_fallback, _road_map_signature, _connect_carla, phase2, phase2_variants, report,
)
from .cli import (  # noqa: F401
    main,
)
