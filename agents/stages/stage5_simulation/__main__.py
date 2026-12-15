"""python -m agents.stages.stage5_simulation --out <folder> [...]"""
import argparse

from agents.stages.stage5_simulation.scene import SCENE_ID, _connect_carla, load_scene_map, simulate_scene

ap = argparse.ArgumentParser(description="Stage 5: simulate the scene in CARLA, check it and export it (<scene>_ready.json, <scene>.xosc)")
ap.add_argument("--out", required=True, help="folder with <scene>.net.xml, <scene>_scene_obj.txt and <scene>_motion.json")
ap.add_argument("--scene-id", default=SCENE_ID)
ap.add_argument("--max-iter", type=int, default=8)
ap.add_argument("--record", action="store_true")
ap.add_argument("--camera", choices=("chase", "dashcam", "both", "dashcam_all"), default="chase")
ap.add_argument("--dashcam", action="store_true")
ap.add_argument("--dashcam-mode", default="colliders")
ap.add_argument("--ego-on-collider", action="store_true")
ap.add_argument("--sensors", default=None)
ap.add_argument("--sensor-res", default="320x180")
ap.add_argument("--save-sensors", action="store_true")
ap.add_argument("--control", choices=("auto", "keyboard", "external"), default="auto")
ap.add_argument("--control-actor", default=None)
ap.add_argument("--action-space", choices=("continuous", "discrete", "target_speed"), default="continuous")
ap.add_argument("--controller", default=None)
ap.add_argument("--adversarial-cutter", action="store_true")
a = ap.parse_args()
client = _connect_carla()
if client is None:
    raise SystemExit("CARLA is not reachable: start the editor, press Play, then run again")
load_scene_map(client, a.out, a.scene_id)
ready = simulate_scene(
    a.out, a.scene_id, max_iter=a.max_iter, record_video=a.record, camera=a.camera,
    dashcam=a.dashcam, dashcam_mode=a.dashcam_mode, ego_on_collider=a.ego_on_collider,
    sensors=a.sensors, sensor_res=a.sensor_res, save_sensors=a.save_sensors,
    control_mode=a.control, control_actor=a.control_actor, action_space=a.action_space,
    controller=a.controller, adversarial_cutter=a.adversarial_cutter,
)
print("%s after %d run(s)" % (ready["status"], ready["iterations"]))
