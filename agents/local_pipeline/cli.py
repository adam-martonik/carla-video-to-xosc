"""Command line of the local pipeline (python -m agents.local_pipeline)."""
import argparse
import os
import sys

from .common import SCENE_ID, _load, log
from .phase1 import phase1
from .phase2 import phase2, phase2_variants, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-sim", action="store_true")
    ap.add_argument("--sim-only", action="store_true")
    ap.add_argument("--spec")
    ap.add_argument("--fps", type=float, default=None, help="frames per second described over the whole video (default 4.0, or 3.0 on >=10 s videos)")
    ap.add_argument("--no-assume-crash", action="store_true", help="do not look for a crash moment")
    ap.add_argument("--max-iter", type=int, default=8)
    ap.add_argument("--reuse", action="store_true", help="reuse frame descriptions and scores already in the output folder")
    ap.add_argument("--save-track-video", action="store_true", help="render annotated dashcam_tracked.mp4 with vehicle types, IDs, and BEV radar")
    ap.add_argument("--yolo-model", default=None, help="override YOLO detector weights path (default yolo26s-seg.pt if cached, else yolo26n.pt)")
    ap.add_argument("--track-fps", type=float, default=15.0, help="multi-vehicle dashcam tracking frame rate (default 15.0)")
    ap.add_argument("--no-depth", action="store_true", help="disable Depth Anything V2 metric depth fusion")
    ap.add_argument("--bg-physics", choices=("hybrid", "kinematic", "idm"), default="hybrid",
                    help="background traffic physics mode in CARLA: hybrid (kinematic + IDM handover on hazard), kinematic, or idm")
    ap.add_argument("--no-classify-all", action="store_true", help="skip per-track VLM vehicle-type classification (fast YOLO+3D geometry only)")
    ap.add_argument("--barrier-style", choices=("auto", "jersey", "guardrail", "none"), default="auto",
                    help="override roadside barrier style in CARLA: auto (from video), jersey, guardrail, or none")
    ap.add_argument("--record", action="store_true", help="record CARLA camera video for the simulation")
    ap.add_argument("--camera", choices=("chase", "dashcam", "both", "dashcam_all"), default="chase", help="camera view when --record is set")
    ap.add_argument("--dashcam", action="store_true", help="record dashcam footage mounted on the colliding vehicle(s) (never a bystander)")
    ap.add_argument("--dashcam-mode", default="colliders", help="dashcam target: colliders (default, all colliding vehicles), primary, or actor id")
    ap.add_argument("--ego-on-collider", action="store_true", help="export the primary colliding vehicle as OpenSCENARIO 'hero'")
    ap.add_argument("--sensors", default=None,
                    help="attach smart-car sensors to the subject vehicle: tesla, tesla_lidar, surround_lidar, front_lidar, lidar, semantic_lidar, tesla_full, or comma-separated sensor names")
    ap.add_argument("--sensor-res", default="320x180", help="camera WxH resolution for --sensors (default 320x180)")
    ap.add_argument("--save-sensors", action="store_true", help="save synchronized camera frames, LiDAR .npy point clouds, and telemetry/actions to <out>/sensor_data/")
    ap.add_argument("--control", choices=("auto", "keyboard", "external"), default="auto",
                    help="make the subject vehicle controllable: auto (default scripted playback), keyboard (interactive WASD), or external (user controller)")
    ap.add_argument("--control-actor", default=None, help="explicit actor id to control & equip with --sensors (default: primary colliding vehicle)")
    ap.add_argument("--action-space", choices=("continuous", "discrete", "target_speed"), default="continuous",
                    help="action space for --control external: continuous ([steer, accel]), discrete (9 primitives), or target_speed ([steer, v_ms])")
    ap.add_argument("--controller", default=None,
                    help="external user controller for --control external (e.g. module:ClassOrFunc or path/to/file.py:act)")
    ap.add_argument("--adversarial-cutter", action="store_true",
                    help="keep cutting-in aggressor actively homing onto an evading controllable vehicle")
    ap.add_argument("--timing-variants", default=None,
                    help="generate timing variants: count (e.g. 4), 'all', or comma-separated presets (original,earlier_collision,later_collision,fast_collision,slow_collision,near_miss_early,near_miss_late,miss_early,miss_late,no_aggressor)")
    ap.add_argument("--crashing-only", "--crash-only", dest="crashing_only", action="store_true",
                    help="when changing timings, produce ONLY crashing scenarios (no misses, near-misses, or aggressor removal)")
    ap.add_argument("--road-variants", default=None,
                    help="generate road-design variants: count (e.g. 4), 'all', or comma-separated presets (original,straight_2lane_twoway,straight_3lane_highway,wide_4lane_highway,curve_left,curve_right,s_curve,lane_drop,highway_fork,crossroad_1lane,crossroad_2lane,crossroad_3lane)")
    ap.add_argument("--vary-weather", action="store_true",
                    help="when changing maps/roads, automatically vary weather and time-of-day (with vehicle headlights at night/rain/fog)")
    ap.add_argument("--weather-variants", default=None,
                    help="explicit weather/time presets: count (e.g. 4), 'all', or comma-separated presets (original,day_rain,dusk_cloudy,night_clear,day_fog,night_rain,dawn_fog,day_storm,... or <time>:<weather>)")
    ap.add_argument("--variant-combine", choices=("product", "zip"), default="product",
                    help="combine road, timing, and explicit weather variants as Cartesian 'product' (default) or 1-to-1 'zip'")
    a = ap.parse_args()
    if a.barrier_style and a.barrier_style != "auto":
        os.environ["AS_BARRIER_STYLE"] = a.barrier_style
    if a.no_depth:
        os.environ["AS_NO_DEPTH"] = "1"
    if a.bg_physics:
        os.environ["AS_BG_PHYSICS"] = a.bg_physics
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    want_variants = bool(a.timing_variants or a.road_variants or a.vary_weather or a.weather_variants)
    man_fn = os.path.join(a.out, "variants_manifest.json")
    spec = ready = manifest = None
    if not a.sim_only:
        if not a.video and not a.spec:
            ap.error("a video (or --spec) is required")
        spec, _ = phase1(
            a.video, a.out, a.spec, a.fps, not a.no_assume_crash, a.reuse,
            yolo_model=a.yolo_model, track_fps=a.track_fps,
            classify_all=not a.no_classify_all, save_track_video=a.save_track_video,
        )
        if want_variants:
            from agents.stages.stage11_check_export import scenario_variants
            manifest = scenario_variants.build_variants(
                spec, a.out, road_presets=a.road_variants, timing_presets=a.timing_variants,
                combine=a.variant_combine, crashing_only=a.crashing_only,
                weather_presets=a.weather_variants, vary_weather=a.vary_weather,
                scene_id=SCENE_ID, log_fn=log,
            )
    else:
        spec_fn = os.path.join(a.out, SCENE_ID + "_spec.json")
        if os.path.exists(spec_fn):
            spec = _load(spec_fn)
        if want_variants and spec is not None:
            from agents.stages.stage11_check_export import scenario_variants
            manifest = scenario_variants.build_variants(
                spec, a.out, road_presets=a.road_variants, timing_presets=a.timing_variants,
                combine=a.variant_combine, crashing_only=a.crashing_only,
                weather_presets=a.weather_variants, vary_weather=a.vary_weather,
                scene_id=SCENE_ID, log_fn=log,
            )
        elif os.path.exists(man_fn):
            manifest = _load(man_fn)
    if manifest is not None:
        from agents.stages.stage11_check_export import scenario_variants
        if not a.no_sim:
            manifest = phase2_variants(
                a.out, manifest=manifest, max_iter=a.max_iter,
                record_video=a.record, camera=a.camera,
                dashcam=a.dashcam, dashcam_mode=a.dashcam_mode,
                ego_on_collider=a.ego_on_collider,
                sensors=a.sensors, sensor_res=a.sensor_res, save_sensors=a.save_sensors,
                control_mode=a.control, control_actor=a.control_actor,
                action_space=a.action_space, controller=a.controller,
                adversarial_cutter=a.adversarial_cutter,
            )
        print(scenario_variants.format_variants_report(manifest))
        return
    if not a.no_sim:
        ready = phase2(
            a.out, a.max_iter, record_video=a.record, camera=a.camera,
            dashcam=a.dashcam, dashcam_mode=a.dashcam_mode, ego_on_collider=a.ego_on_collider,
            sensors=a.sensors, sensor_res=a.sensor_res, save_sensors=a.save_sensors,
            control_mode=a.control, control_actor=a.control_actor,
            action_space=a.action_space, controller=a.controller,
            adversarial_cutter=a.adversarial_cutter,
        )
    print(report(a.out, spec, ready))
