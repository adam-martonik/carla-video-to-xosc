"""Phase 1 (no CARLA): video -> scene description (stages 1-4 here) -> scene_builder.build (stages 5-9)."""
import os
import time

from . import actor_interpretation, crash_analysis, road_interpretation, video_analysis
from .common import SCENE_ID, _load, _save, log


class Phase1State:
    """What the phase-1 stages hand to each other (the former locals of phase1()). Stage steps read and set its fields."""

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
        # stage 1, video analysis
        self.ev = self.dur = None
        self.phys_proposals = []
        self.frame_hw_yolo = None
        self.raw_all = None
        self.crops_map = {}
        self.t_crash = self.how = None
        self.vfr_times = self.t_active = self.caps = None
        self.summary = self.roads = self.ego_motion = self.edges = None
        self.yellow_left = self.yellow_px = self.curve_dir_cached = None
        self.active_raw = None
        # stage 2, crash analysis
        self.tracked = None
        self.crash = self.cerr = None
        # stages 3-4, road and actor interpretation
        self.scene = None
        self.crash_skip_ids = []
        self.from_map = False


def analyse_video(st):
    """Stages 1-4 on a video: video analysis, crash analysis, road interpretation and actor interpretation into st.spec."""
    video_analysis.analyse_ego_motion(st)
    video_analysis.track_all_vehicles(st)
    if not video_analysis.start_model(st):
        return
    video_analysis.find_crash_moment(st)
    video_analysis.read_hud_speeds(st)

    # Step 4: Single batched road/traffic/edges/curve/highway probe on VFR pre-crash keyframes (~3 s)
    ts = time.time()
    video_analysis.probe_road(st)
    actor_interpretation.refine_from_probes(st)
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
    if st.spec["road"]["type"] == "straight":
        road_interpretation.fit_curve(st)
        actor_interpretation.measure_straight_scene(st)
        if not st.from_map:
            road_interpretation.fallback_lane_profile(st)
        actor_interpretation.reconcile_straight(st)
    elif st.spec["road"]["type"] == "crossroad":
        actor_interpretation.measure_crossroad(st)
    actor_interpretation.write_tracks_manifest(st)


def phase1(video, out, spec_path=None, fps=None, assume_crash=True, reuse=False,
           yolo_model=None, track_fps=10.0, classify_all=True, save_track_video=False):
    from agents import scene_builder
    from agents.stages.stage01_video_analysis import stage01_llm_backend as llm_backend
    from agents.stages.stage01_video_analysis import stage01_scene_spec as scene_spec
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    st = Phase1State(video, out, spec_path, fps, assume_crash, reuse,
                     yolo_model=yolo_model, track_fps=track_fps, classify_all=classify_all, save_track_video=save_track_video)
    if spec_path:
        st.spec, err = scene_spec.normalize(_load(spec_path))
        log("using the given spec")
    else:
        analyse_video(st)
    spec, t_stages = st.spec, st.t_stages
    spec["degraded"] = st.degraded
    if not spec_path and os.environ.get("LLM_KEEP") != "1":
        llm_backend.stop_server()            # free the memory for CARLA
    log("building the scene from the description")
    ts = time.time()
    plan = scene_builder.build(spec, out, SCENE_ID)
    t_stages["build"] = time.time() - ts
    _save(spec, os.path.join(out, SCENE_ID + "_spec.json"))
    if t_stages:
        log("stage timings (s): " + ", ".join("%s=%.1f" % (k, v) for k, v in t_stages.items()))
    log("phase 1 done in %.1f s: road=%s lanes=%d, ego %s %.0f km/h, %d actors, event=%s" % (
        time.time() - t0, spec["road"]["type"], spec["road"]["lanes_per_direction"], spec["ego"]["type"],
        spec["ego"]["speed_kmh"], len(spec["actors"]), spec["event"]["type"]))
    return spec, plan
