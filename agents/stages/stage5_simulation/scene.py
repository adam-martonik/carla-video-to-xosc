"""Stage 5 entry points: load the map of a scene, simulate it until the check accepts it, export it."""
import json
import os
import time

from agents.stages.stage5_simulation import map_builder, scenario_check, xosc_export
from agents.stages.stage5_simulation.run import run_motion

SCENE_ID = "video_interpreter_0000_split"


def log(msg):
    print("[pipeline] " + msg, flush=True)


def _save(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


def load_scene_map(client, out, scene_id=SCENE_ID):
    """Build the OpenDRIVE map from <scene>.net.xml and the road plan in <scene>_motion.json and load it in CARLA."""
    with open(os.path.join(out, scene_id + "_motion.json"), encoding="utf-8") as f:
        road = json.load(f).get("road") or {}
    return map_builder.build_and_load_map(client, os.path.join(out, scene_id + ".net.xml"), out, road)


def _road_map_signature(out_dir, scene_id=SCENE_ID):
    """Stable hash of the deterministic SUMO road geometry inputs (.nod/.edg/.con) + OpenDRIVE road plan so
    timing variants on the exact same road reuse the already-loaded CARLA OpenDRIVE world (ignoring netconvert's
    non-deterministic timestamps and input file paths inside .net.xml)."""
    import hashlib
    h = hashlib.sha256()
    for suffix in (".nod.xml", ".edg.xml", ".con.xml"):
        fn = os.path.join(out_dir, scene_id + suffix)
        if os.path.exists(fn):
            h.update(suffix.encode("utf-8"))
            with open(fn, "rb") as f:
                h.update(f.read())
    plan_fn = os.path.join(out_dir, scene_id + "_motion.json")
    if os.path.exists(plan_fn):
        with open(plan_fn, encoding="utf-8") as f:
            road = json.load(f).get("road") or {}
        h.update(json.dumps(road, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def _connect_carla():
    import carla
    for _ in range(6):                       # the server can be busy right after a map change: wait up to ~2 minutes
        try:
            c = carla.Client("localhost", 2000)
            c.set_timeout(20)
            c.get_world()
            return c
        except Exception:
            time.sleep(5)
    return None


def simulate_scene(out, scene_id=SCENE_ID, max_iter=8, record_video=False, camera="chase", dashcam=False, dashcam_mode="colliders",
                   ego_on_collider=False, sensors=None, sensor_res=(320, 180), save_sensors=False,
                   control_mode="auto", control_actor=None, action_space="continuous", controller=None,
                   adversarial_cutter=False):
    """Run the scene in CARLA (its map is already loaded) until the check accepts it, export it and write <scene>_ready.json."""
    def run_fn(load_map):                          # the map is already loaded (once, above); every run starts with a clean cleanup
        return run_motion(
            out, scene_id, load_map=False, hold_sec=2.0,
            record_video=record_video, camera=camera, dashcam=dashcam, dashcam_mode=dashcam_mode,
            sensors=sensors, sensor_res=sensor_res, save_sensors=save_sensors,
            control_mode=control_mode, control_actor=control_actor, action_space=action_space,
            controller=controller, adversarial_cutter=adversarial_cutter,
        )

    ctrl_mode_norm = str(control_mode or "auto").strip().lower()
    if ctrl_mode_norm != "auto":
        # Controllable / evaluation mode: run directly without retrying to force a crash!
        res = run_fn(load_map=False)
        avoided = bool(res.get("avoided_crash", False))
        ready = {
            "status": "avoided" if avoided else "collided",
            "control_mode": res.get("control_mode", ctrl_mode_norm),
            "control_actor": res.get("control_actor"),
            "action_space": res.get("action_space", action_space),
            "avoided_crash": avoided,
            "outcome": res.get("outcome"),
            "iterations": 1,
            "expect": {"type": "avoid_crash", "actors": [res.get("control_actor") or "v1"]},
            "history": [{"iteration": 1, "ok": avoided, "detail": {"outcome": res.get("outcome"), "reasons": []}}],
        }
        for k in ("dashcam_actors", "dashcam_videos", "video_path", "sensor_preset", "sensors_active",
                  "sensor_actor", "sensor_video_path", "sensor_data_dir"):
            if res.get(k):
                ready[k] = res[k]
    else:
        with open(os.path.join(out, scene_id + "_motion.json"), encoding="utf-8") as f:
            incomplete = json.load(f).get("incomplete") or []
        for why in incomplete:
            log("incomplete: " + why)                   # other timings cannot bring the vehicles together either
        ready = scenario_check.search(out, scene_id, run_fn, max_iter=1 if incomplete else max_iter, log=log)
        if incomplete:
            ready["incomplete"] = incomplete
    try:
        xsd = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))), "tests", "fixtures", "OpenSCENARIO.xsd")
        try:
            import xmlschema   # noqa: F401
            xsd_use = xsd if os.path.exists(xsd) else None
        except ImportError:
            xsd_use = None
        ego_override = None
        if ego_on_collider:
            da = ready.get("dashcam_actors") or (ready.get("expect") or {}).get("actors") or []
            if da:
                ego_override = da[0]
        xosc_path, _ = xosc_export.export_scene(out, scene_id, xsd_path=xsd_use, ego_actor=ego_override)
        ready["xosc"] = os.path.basename(str(xosc_path))
        log("exported OpenSCENARIO -> %s%s" % (xosc_path, " (XSD validated)" if xsd_use else ""))
    except Exception as e:
        ready["xosc_error"] = str(e)
        log("OpenSCENARIO export failed: %s" % e)
    _save(ready, os.path.join(out, scene_id + "_ready.json"))
    return ready
