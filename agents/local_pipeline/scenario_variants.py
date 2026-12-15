"""
Build (and optionally simulate) scenario variants: stage 2 turns one scene spec into many
(agents/stages/stage2_corner_case/variants.py), every one of them then runs through stages 2-4 (and 5 with --sim).

Standalone usage (reuses any existing *_spec.json without re-running VLM analysis):
  python -m agents.local_pipeline.scenario_variants --spec results/1/video_interpreter_0000_split_spec.json --out out_var ^
      --road-variants 3 --timing-variants 4 --dashcam [--sim]
"""
import argparse
import json
import os

from agents import scene_builder
from agents.stages.stage2_corner_case.variants import *  # noqa: F401, F403
from agents.stages.stage2_corner_case.variants import ROAD_PRESETS, TIMING_PRESETS, WEATHER_PRESETS, generate_variants

SCENE_ID = "video_interpreter_0000_split"


def format_variants_report(manifest):
    """Readable summary table of all built (and optionally simulated) scenario variants."""
    w_list = manifest.get("weathers") or ["original"]
    extra_hdr = (", weathers=%s" % ",".join(w_list)) if any(w != "original" for w in w_list) else ""
    crash_hdr = ", crashing_only=True" if manifest.get("crashing_only") else ""
    lines = [
        "Scenario variants: %d total (roads=%s, timings=%s%s, combine=%s%s)" % (
            len(manifest.get("variants") or []),
            ",".join(manifest.get("roads") or []),
            ",".join(manifest.get("timings") or []),
            extra_hdr,
            manifest.get("combine", "product"),
            crash_hdr,
        )
    ]
    for item in manifest.get("variants") or []:
        env = item.get("environment") or {}
        env_txt = (", env=%s/%s" % (env.get("time_of_day", "day"), env.get("weather", "clear"))) if (
            item.get("weather") and item.get("weather") != "original"
        ) else ""
        parts = [
            "  - %s: road=%s (%dL%s), timing=%s%s, expect=%s" % (
                item["id"], "+".join(item["features"]) or "one road", item["lanes_per_direction"],
                ", curved" if item.get("curved") else (", fork/drop" if item.get("varying") else ""),
                item["timing"], env_txt, item["expected_outcome"],
            )
        ]
        if item.get("dashcam_actors"):
            parts.append("dashcam=%s" % ",".join(item["dashcam_actors"]))
        if item.get("sim_status"):
            parts.append("sim=%s" % item["sim_status"])
        if item.get("xosc"):
            parts.append("xosc=%s" % item["xosc"])
        if item.get("dashcam_videos"):
            parts.append("videos=%s" % ",".join(os.path.basename(p) for p in item["dashcam_videos"].values()))
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def build_variants(base_spec, out_dir, road_presets=None, timing_presets=None, combine="product",
                   crashing_only=False, weather_presets=None, vary_weather=False,
                   scene_id=SCENE_ID, log_fn=print):
    """Build every requested road/timing/weather variant into `<out_dir>/variants/<variant_id>/` and write
    `variants_manifest.json` and `variants_report.txt`. Returns the manifest dict."""
    os.makedirs(out_dir, exist_ok=True)
    variants = generate_variants(
        base_spec, road_presets=road_presets, timing_presets=timing_presets, combine=combine,
        crashing_only=crashing_only, weather_presets=weather_presets, vary_weather=vary_weather,
    )
    var_root = os.path.join(out_dir, "variants")
    os.makedirs(var_root, exist_ok=True)
    entries = []
    for item in variants:
        vdir = os.path.join(var_root, item["id"])
        os.makedirs(vdir, exist_ok=True)
        plan = scene_builder.build(item["spec"], vdir, scene_id)
        road_sp = item["spec"]["road"]
        entry = {
            "id": item["id"],
            "dir": vdir,
            "rel_dir": os.path.join("variants", item["id"]),
            "road": item["road"],
            "timing": item["timing"],
            "weather": item["weather"],
            "environment": item["environment"],
            "features": [f["kind"] for f in road_sp.get("features") or []],
            "lanes_per_direction": road_sp["lanes_per_direction"],
            "one_way": bool(road_sp.get("one_way")),
            "curved": bool(road_sp.get("centerline") and len(road_sp["centerline"]) > 2),
            "varying": bool(road_sp.get("lane_profile")),
            "expected_outcome": item["expected_outcome"],
            "expect": plan.get("expect"),
            "dashcam_actors": list(plan.get("dashcam_actors") or (plan.get("expect") or {}).get("actors") or ["v1"]),
            "scene_id": scene_id,
        }
        entries.append(entry)
        if log_fn:
            log_fn("[variants] built %s (road=%s, timing=%s, env=%s/%s, expect=%s, dashcam=%s)" % (
                item["id"], item["road"], item["timing"],
                item["environment"]["time_of_day"], item["environment"]["weather"],
                item["expected_outcome"], entry["dashcam_actors"]))

    manifest = {
        "scene_id": scene_id,
        "combine": combine,
        "crashing_only": bool(crashing_only),
        "roads": list(dict.fromkeys(e["road"] for e in entries)),
        "timings": list(dict.fromkeys(e["timing"] for e in entries)),
        "weathers": list(dict.fromkeys(e["weather"] for e in entries)),
        "variants": entries,
    }
    with open(os.path.join(out_dir, "variants_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    rep = format_variants_report(manifest)
    with open(os.path.join(out_dir, "variants_report.txt"), "w", encoding="utf-8") as f:
        f.write(rep)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate timing, road-design, and weather/time scenario variants from a scene spec")
    ap.add_argument("--spec", required=True, help="path to base *_spec.json")
    ap.add_argument("--out", required=True, help="output directory for generated variants")
    ap.add_argument("--timing-variants", default=None,
                    help="timing variants: count (e.g. 4), 'all', or comma-separated presets (%s)" % ",".join(TIMING_PRESETS))
    ap.add_argument("--crashing-only", "--crash-only", dest="crashing_only", action="store_true",
                    help="when changing timings, generate ONLY crashing scenarios (no misses, near-misses, or aggressor removal)")
    ap.add_argument("--road-variants", default=None,
                    help="road variants: count (e.g. 4), 'all', or comma-separated presets (%s)" % ",".join(ROAD_PRESETS))
    ap.add_argument("--vary-weather", action="store_true",
                    help="automatically vary weather and time-of-day across changed maps/roads (and turn on headlights at night/rain/fog)")
    ap.add_argument("--weather-variants", default=None,
                    help="explicit weather/time presets: count, 'all', or comma-separated presets (%s, or <time>:<weather>)" % ",".join(WEATHER_PRESETS))
    ap.add_argument("--combine", choices=("product", "zip"), default="product",
                    help="how to combine road, timing, and explicit weather variants: full Cartesian 'product' (default) or 1-to-1 'zip'")
    ap.add_argument("--sim", action="store_true", help="also simulate every variant in CARLA and export .xosc")
    ap.add_argument("--max-iter", type=int, default=8)
    ap.add_argument("--record", action="store_true", help="record CARLA video for each simulated variant")
    ap.add_argument("--camera", choices=("chase", "dashcam", "both", "dashcam_all"), default="chase")
    ap.add_argument("--dashcam", action="store_true", help="record dashcam footage mounted on the colliding vehicle(s) and show first-person view")
    ap.add_argument("--dashcam-mode", default="colliders", help="colliders (default), primary, or actor id")
    ap.add_argument("--sensors", default=None, help="smart-car sensor suite preset (tesla, tesla_lidar, surround_lidar, front_lidar, lidar, tesla_full) or comma-separated sensor names")
    ap.add_argument("--sensor-res", default="320x180", help="camera WxH resolution for --sensors (default 320x180)")
    ap.add_argument("--save-sensors", action="store_true", help="save synchronized camera frames, LiDAR .npy point clouds, and telemetry to sensor_data/")
    ap.add_argument("--control", choices=("auto", "keyboard", "external"), default="auto", help="vehicle control mode: auto (scripted), keyboard (interactive WASD), or external (user controller)")
    ap.add_argument("--control-actor", default=None, help="explicit actor id to control & equip with sensors (default: primary colliding vehicle)")
    ap.add_argument("--action-space", choices=("continuous", "discrete", "target_speed"), default="continuous", help="action space for --control external")
    ap.add_argument("--controller", default=None, help="external controller for --control external (e.g. module:ClassOrFunc or path/to/file.py:act)")
    ap.add_argument("--adversarial-cutter", action="store_true", help="keep cut-in aggressor actively homing onto an evading controlled vehicle")
    args = ap.parse_args(argv)

    with open(args.spec, encoding="utf-8") as f:
        base_spec = json.load(f)
    manifest = build_variants(
        base_spec, args.out,
        road_presets=args.road_variants,
        timing_presets=args.timing_variants,
        combine=args.combine,
        crashing_only=args.crashing_only,
        weather_presets=args.weather_variants,
        vary_weather=args.vary_weather,
    )
    if args.sim:
        from agents.local_pipeline.phase2 import phase2_variants
        manifest = phase2_variants(
            args.out, manifest=manifest, max_iter=args.max_iter,
            record_video=args.record, camera=args.camera,
            dashcam=args.dashcam, dashcam_mode=args.dashcam_mode,
            sensors=args.sensors, sensor_res=args.sensor_res, save_sensors=args.save_sensors,
            control_mode=args.control, control_actor=args.control_actor,
            action_space=args.action_space, controller=args.controller,
            adversarial_cutter=args.adversarial_cutter,
        )
    print(format_variants_report(manifest))


if __name__ == "__main__":
    main()
