"""Phase 2 (CARLA): stage 5 on a scene or on all its variants, the straight-road fallback and the text report."""
import json
import os

from agents.local_pipeline.common import SCENE_ID, _load, _save, log
from agents.stages.stage5_simulation.scene import _connect_carla, _road_map_signature, load_scene_map, simulate_scene


def _load_map_with_fallback(client, out):
    """Build and load the OpenDRIVE map of the scene. A curved road that CARLA rejects is rebuilt straight (same scene, straight
    centre line) and the reason is returned; a straight road that fails raises."""
    from agents import scene_builder
    plan_fn = os.path.join(out, SCENE_ID + "_motion.json")
    with open(plan_fn, encoding="utf-8") as f:
        road = (json.load(f).get("road") or {})
    try:
        load_scene_map(client, out, SCENE_ID)
        return None
    except Exception as e:
        curved = len(road.get("centerline") or []) > 2
        if not curved:
            raise
        reason = "CARLA rejected the curved map (%s): rebuilt with a straight road" % str(e)[:120]
        log(reason)
    spec_fn = os.path.join(out, SCENE_ID + "_spec.json")
    with open(spec_fn, encoding="utf-8") as f:
        spec = json.load(f)
    spec["road"]["centerline"] = None
    spec["road"]["curve_note"] = reason
    spec.setdefault("notes", []).append(reason)
    scene_builder.build(spec, out, SCENE_ID)
    load_scene_map(client, out, SCENE_ID)
    return reason


def phase2(out, max_iter=8, record_video=False, camera="chase", dashcam=False, dashcam_mode="colliders",
           ego_on_collider=False, client=None, skip_map_load=False,
           sensors=None, sensor_res=(320, 180), save_sensors=False,
           control_mode="auto", control_actor=None, action_space="continuous", controller=None,
           adversarial_cutter=False):
    c = client or _connect_carla()
    if c is None:
        log("CARLA is not reachable: start the editor, press Play, then run again with --sim-only")
        return None

    fallback = None if skip_map_load else _load_map_with_fallback(c, out)
    return simulate_scene(
        out, SCENE_ID, max_iter=max_iter, record_video=record_video, camera=camera,
        dashcam=dashcam, dashcam_mode=dashcam_mode, ego_on_collider=ego_on_collider,
        sensors=sensors, sensor_res=sensor_res, save_sensors=save_sensors,
        control_mode=control_mode, control_actor=control_actor, action_space=action_space,
        controller=controller, adversarial_cutter=adversarial_cutter, map_fallback=fallback,
    )


def phase2_variants(out, manifest=None, max_iter=8, record_video=False, camera="chase",
                    dashcam=False, dashcam_mode="colliders", ego_on_collider=False,
                    sensors=None, sensor_res=(320, 180), save_sensors=False,
                    control_mode="auto", control_actor=None, action_space="continuous", controller=None,
                    adversarial_cutter=False):
    """Simulate every generated variant in `out/variants/` in CARLA, reusing the loaded OpenDRIVE map across
    timing variants that share the exact same road geometry."""
    import shutil
    from agents.local_pipeline import scenario_variants

    man_fn = os.path.join(out, "variants_manifest.json")
    if manifest is None:
        manifest = _load(man_fn)
    c = _connect_carla()
    if c is None:
        log("CARLA is not reachable: start the editor, press Play, then run again with --sim-only")
        return manifest

    last_sig = None
    last_xodr = None
    variants = manifest.get("variants") or []
    for idx, entry in enumerate(variants, start=1):
        vdir = entry["dir"] if os.path.isabs(entry.get("dir", "")) else os.path.join(out, entry["rel_dir"])
        sig = _road_map_signature(vdir, entry.get("scene_id", SCENE_ID))
        reuse_map = bool(last_sig is not None and sig == last_sig and last_xodr and os.path.exists(last_xodr))
        if reuse_map:
            dst_xodr = os.path.join(vdir, entry.get("scene_id", SCENE_ID) + ".xodr")
            if os.path.abspath(last_xodr) != os.path.abspath(dst_xodr):
                shutil.copyfile(last_xodr, dst_xodr)
        log("simulating variant %d/%d: %s%s" % (idx, len(variants), entry["id"], " (reusing loaded map)" if reuse_map else ""))
        ready = phase2(
            vdir, max_iter=max_iter, record_video=record_video, camera=camera,
            dashcam=dashcam, dashcam_mode=dashcam_mode, ego_on_collider=ego_on_collider,
            client=c, skip_map_load=reuse_map,
            sensors=sensors, sensor_res=sensor_res, save_sensors=save_sensors,
            control_mode=control_mode, control_actor=control_actor, action_space=action_space,
            controller=controller, adversarial_cutter=adversarial_cutter,
        )
        if not reuse_map:
            last_sig = _road_map_signature(vdir, entry.get("scene_id", SCENE_ID))
            cand_xodr = os.path.join(vdir, entry.get("scene_id", SCENE_ID) + ".xodr")
            last_xodr = cand_xodr if os.path.exists(cand_xodr) else None
        spec_v = _load(os.path.join(vdir, entry.get("scene_id", SCENE_ID) + "_spec.json"))
        report(vdir, spec_v, ready)
        if ready:
            entry["sim_status"] = ready.get("status")
            entry["sim_iterations"] = ready.get("iterations")
            for k in ("xosc", "dashcam_actors", "dashcam_videos", "video_path",
                      "sensor_preset", "sensor_video_path", "sensor_data_dir", "avoided_crash"):
                if k in ready and ready[k] is not None:
                    entry[k] = ready[k]
    _save(manifest, man_fn)
    rep = scenario_variants.format_variants_report(manifest)
    with open(os.path.join(out, "variants_report.txt"), "w", encoding="utf-8") as f:
        f.write(rep)
    return manifest


def report(out, spec, ready):
    lines = []
    if spec:
        if isinstance(spec.get("variant"), dict):
            v = spec["variant"]
            env_v = v.get("environment") or spec.get("environment") or {}
            lines.append("Variant: %s (road=%s, timing=%s, env=%s/%s, expected=%s)" % (
                v.get("id", "-"), v.get("road", "-"), v.get("timing", "-"),
                env_v.get("time_of_day", "day"), env_v.get("weather", "clear"), v.get("expected_outcome", "-")))
        lines.append("Scene: %s road, %d lanes per direction; ego %s at %.0f km/h (%s, %s lane)" % (
            spec["road"]["type"], spec["road"]["lanes_per_direction"], spec["ego"]["type"], spec["ego"]["speed_kmh"],
            spec["ego"]["behavior"], spec["ego"]["lane"]))
        for a in spec["actors"]:
            lines.append("  actor %s: %s %s, %s %s lane %s, %s, %.0f m, %.0f km/h" % (
                a["id"], a.get("color") or "", a["type"], a["relation"], a["lane"], "", a["behavior"], a["distance_m"], a["speed_kmh"]))
        ev = spec["event"]
        lines.append("Event: %s at %.1fs (%s) %s" % (ev["type"], ev["time_s"], ", ".join(x for x in (ev.get("actor_id"), ev.get("actor2_id")) if x) or "no actor", ev["description"]))
        if ev.get("contact_parts"):
            lines.append("  expected contact parts: " + ", ".join("%s=%s" % (k, v) for k, v in ev["contact_parts"].items()))
        for n in spec.get("notes", []):
            lines.append("  note: " + n)
        if spec.get("degraded"):
            lines.append("WARNING: " + spec["degraded"])
    tracks_fn = os.path.join(out, "dashcam_tracks.json")
    if os.path.exists(tracks_fn):
        try:
            man_t = _load(tracks_fn)
            sm_t = man_t.get("summary") or {}
            by_t = sm_t.get("by_type") or {}
            lines.append("Tracked dashcam vehicles: %d total (%s)" % (
                int(sm_t.get("total_tracks", 0)),
                ", ".join("%d %s" % (v, k) for k, v in by_t.items()) or "none",
            ))
        except Exception:
            pass
    if os.path.exists(os.path.join(out, "dashcam_tracked.mp4")):
        lines.append("  tracking verification video: dashcam_tracked.mp4")
    if ready:
        lines.append("Simulation: %s after %d run(s); expectation %s" % (ready["status"], ready["iterations"], ready["expect"]))
        hist = ready.get("history") or []
        last = hist[-1]["detail"] if hist else {}
        if last.get("direction"):
            lines.append("  contact: %s at %.1f s" % (last["direction"], last.get("contact_t_sim") or 0.0))
        if last.get("contact_parts"):
            lines.append("  simulated contact parts: " + ", ".join("%s=%s" % (k, v) for k, v in last["contact_parts"].items()) + " at %.1f s" % (last.get("contact_t_sim") or 0.0))
        for r in last.get("reasons", []):
            lines.append("  failed rule: " + r)
        if ready.get("dashcam_actors"):
            lines.append("  dashcam on colliding vehicle(s): " + ", ".join(ready["dashcam_actors"]))
        if ready.get("dashcam_videos"):
            lines.append("  dashcam videos: " + ", ".join("%s=%s" % (k, os.path.basename(v)) for k, v in ready["dashcam_videos"].items()))
        if ready.get("control_mode") and ready.get("control_mode") != "auto":
            lines.append("  controllable ego (%s, mode=%s, space=%s): avoided_crash=%s" % (
                ready.get("control_actor") or "v1", ready.get("control_mode"),
                ready.get("action_space", "continuous"), ready.get("avoided_crash"),
            ))
        if ready.get("sensors_active"):
            lines.append("  smart-car sensors on %s (%s): %s" % (
                ready.get("sensor_actor") or "v1", ready.get("sensor_preset") or "custom",
                ", ".join(ready["sensors_active"]),
            ))
        if ready.get("sensor_video_path"):
            lines.append("  sensor mosaic video: " + os.path.basename(ready["sensor_video_path"]))
        if ready.get("sensor_data_dir"):
            lines.append("  sensor dataset dir: " + ready["sensor_data_dir"])
        if ready.get("map_fallback"):
            lines.append("  note: " + ready["map_fallback"])
        if ready.get("xosc"):
            lines.append("  exported: " + ready["xosc"])
    txt = "\n".join(lines)
    with open(os.path.join(out, "report.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    return txt
