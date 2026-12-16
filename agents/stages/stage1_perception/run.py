"""Stage 1 entry point: dashcam video -> <scene>_spec.json."""
import os
import time

from agents.stages.stage1_perception import actor_interpretation, crash_analysis, llm_backend, road_interpretation, road_layout, video_analysis
from agents.stages.stage1_perception.common import SCENE_ID, _save
from agents.stages.stage1_perception.scene_spec import at_junction


class Phase1State:
    """What the perception steps hand to each other. Every step reads and sets its fields."""

    def __init__(self, video, out, spec_path=None, fps=None, assume_crash=True, reuse=False,
                 yolo_model=None, track_fps=10.0, classify_all=True, save_track_video=False):
        self.video = video
        self.out = out
        self.spec_path = spec_path
        self.fps = fps
        self.assume_crash = assume_crash
        self.reuse = reuse
        self.yolo_model = yolo_model
        self.track_fps = track_fps
        self.classify_all = classify_all
        self.save_track_video = save_track_video
        self.t_stages = {}
        self.degraded = None
        self.spec = None
        # video analysis
        self.ev = self.dur = None
        self.phys_proposals = []
        self.frame_hw_yolo = None
        self.raw_all = None
        self.crops_map = {}
        self.t_crash = self.how = None
        self.crash_score = None
        self.other_moments = []
        self.contact_score = 0.0
        self.event = None
        self.size_types = {}              # raw track id -> type, where a look at the vehicle said more than the detector
        self.vfr_times = self.t_active = self.caps = None
        self.summary = self.roads = self.ego_motion = self.edges = None
        self.yellow_left = self.yellow_px = self.curve_dir_cached = None
        self.active_raw = None
        self.layout = None
        # crash analysis
        self.tracked = None
        self.crash = self.cerr = None
        # road and actor interpretation
        self.scene = None
        self.crash_skip_ids = []
        self.from_map = False
        self.frame_traffic = None
        self.path = None
        self.in_bend = []


def analyse_video(st):
    """Video analysis, crash analysis, road interpretation and actor interpretation into st.spec."""
    video_analysis.analyse_ego_motion(st)
    video_analysis.track_all_vehicles(st)
    if not video_analysis.start_model(st):
        return
    video_analysis.find_crash_moment(st)
    crash_analysis.recognise_event(st)
    video_analysis.read_hud_speeds(st)

    # Step 4: Single batched road/traffic/edges/curve/highway probe on VFR pre-crash keyframes (~3 s)
    ts = time.time()
    video_analysis.probe_road(st)
    actor_interpretation.refine_from_probes(st)
    if st.t_crash is None:
        st.spec["duration_s"] = round(min(max(st.dur, 6.0), 60.0), 1)       # nothing to end on: the whole drive
    road_layout.recognise(st)
    video_analysis.probe_road_details(st)
    st.t_stages["road_probes"] = time.time() - ts

    video_analysis.slice_active_tracks(st)
    crash_analysis.track_vehicles_3d(st)
    if st.assume_crash:
        crash_analysis.analyse_crash(st)
        actor_interpretation.apply_crash_answer(st)
    actor_interpretation.reconcile_traffic(st.spec)
    road_interpretation.estimate_environment(st)
    st.scene = None
    st.crash_skip_ids = []
    if not at_junction(st.spec["road"]):
        road_interpretation.fit_curve(st)
        actor_interpretation.measure_straight_scene(st)
        if not st.from_map:
            road_interpretation.fallback_lane_profile(st)
        actor_interpretation.reconcile_straight(st)
    else:
        actor_interpretation.measure_crossroad(st)
    road_layout.place(st)
    actor_interpretation.write_tracks_manifest(st)


def perceive(video, out, fps=None, assume_crash=True, reuse=False, yolo_model=None, track_fps=10.0, classify_all=True,
             save_track_video=False, scene_id=SCENE_ID):
    """Describe the scene of a dashcam video. Returns (spec, stage timings)."""
    os.makedirs(out, exist_ok=True)
    st = Phase1State(video, out, None, fps, assume_crash, reuse,
                     yolo_model=yolo_model, track_fps=track_fps, classify_all=classify_all, save_track_video=save_track_video)
    analyse_video(st)
    st.spec["degraded"] = st.degraded
    if os.environ.get("LLM_KEEP") != "1":
        llm_backend.stop_server()            # free the memory for CARLA
    _save(st.spec, os.path.join(out, scene_id + "_spec.json"))
    return st.spec, st.t_stages
