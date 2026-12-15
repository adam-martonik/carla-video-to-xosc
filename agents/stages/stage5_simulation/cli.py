"""Command line for a single CARLA run: python -m agents.motion_runner <scene_id> [--out auto_result] [--no-map] [--hold 5] ..."""
import argparse

from agents.stages.stage5_simulation.run import run_motion


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_id")
    ap.add_argument("--out", default="auto_result")
    ap.add_argument("--no-map", action="store_true", help="keep the currently loaded CARLA map")
    ap.add_argument("--hold", type=float, default=5.0)
    ap.add_argument("--record", action="store_true", help="save CARLA camera video")
    ap.add_argument("--camera", choices=("chase", "dashcam", "both", "dashcam_all"), default="chase", help="camera view for --record")
    ap.add_argument("--dashcam", action="store_true", help="record dashcam footage mounted on the colliding vehicle(s)")
    ap.add_argument("--dashcam-mode", default="colliders", help="which vehicle(s) carry the dashcam: colliders (default), primary, or actor id")
    ap.add_argument("--sensors", default=None, help="smart-car sensor suite preset (tesla, tesla_lidar, surround_lidar, front_lidar, lidar, tesla_full) or comma-separated sensor names")
    ap.add_argument("--sensor-res", default="320x180", help="camera WxH resolution for --sensors (default 320x180)")
    ap.add_argument("--save-sensors", action="store_true", help="save synchronized camera frames, LiDAR .npy clouds, and telemetry to sensor_data/")
    ap.add_argument("--sensor-video", action="store_true", help="record a multi-camera + LiDAR BEV mosaic MP4")
    ap.add_argument("--control", choices=("auto", "keyboard", "external"), default="auto", help="vehicle control mode: auto (scripted), keyboard (WASD), or external (user controller)")
    ap.add_argument("--control-actor", default=None, help="explicit actor id to control & equip with sensors (default: primary colliding vehicle)")
    ap.add_argument("--action-space", choices=("continuous", "discrete", "target_speed"), default="continuous", help="action space for --control external")
    ap.add_argument("--controller", default=None, help="external controller for --control external (e.g. module:ClassOrFunc or path/to/file.py:act)")
    ap.add_argument("--adversarial-cutter", action="store_true", help="keep cut-in aggressor actively homing onto an evading controllable vehicle")
    args = ap.parse_args(argv)
    run_motion(
        args.out, args.scene_id, load_map=not args.no_map, hold_sec=args.hold, record_video=args.record,
        camera=args.camera, dashcam=args.dashcam, dashcam_mode=args.dashcam_mode,
        sensors=args.sensors, sensor_res=args.sensor_res, save_sensors=args.save_sensors,
        sensor_video=True if args.sensor_video else None,
        control_mode=args.control, control_actor=args.control_actor, action_space=args.action_space,
        controller=args.controller, adversarial_cutter=args.adversarial_cutter,
    )


if __name__ == "__main__":
    main()
