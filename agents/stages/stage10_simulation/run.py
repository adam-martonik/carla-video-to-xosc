"""Stage 10 entry point: run_motion() keeps its historical signature and delegates to SimSession."""
from agents.stages.stage10_simulation.session import SimSession


def run_motion(out_dir, scene_id, load_map=True, hold_sec=5.0, host="localhost", port=2000, seed=0, record_video=None,
               real_time=True, camera="chase", dashcam=False, dashcam_mode="colliders",
               sensors=None, sensor_res=(320, 180), save_sensors=False, sensor_video=None,
               control_mode="auto", control_actor=None, action_space="continuous", controller=None,
               adversarial_cutter=False):
    """real_time: every simulation step takes at least DT of wall time, so the scene plays at the speed of the video in the CARLA
    window (synchronous mode would otherwise run it as fast as the server can step).
    camera: 'chase' (smooth chase/crash-focus), 'dashcam' (colliding vehicle windshield mount), 'dashcam_all' (side-by-side of
    colliding vehicles), or 'both' (primary colliding vehicle dashcam + chase).
    dashcam: when True, ensures dashcam footage is recorded from the colliding vehicle(s) (never a third-party bystander).
    sensors: optional smart-car sensor preset or comma-separated sensor names (e.g. 'tesla', 'tesla_lidar', 'surround_lidar',
             'front_lidar', 'lidar', 'tesla_full').
    control_mode: 'auto' (default scripted playback), 'keyboard' (interactive WASD driving), or 'external' (external user controller)."""
    return SimSession(
        out_dir, scene_id, load_map=load_map, hold_sec=hold_sec, host=host, port=port, seed=seed,
        record_video=record_video, real_time=real_time, camera=camera, dashcam=dashcam, dashcam_mode=dashcam_mode,
        sensors=sensors, sensor_res=sensor_res, save_sensors=save_sensors, sensor_video=sensor_video,
        control_mode=control_mode, control_actor=control_actor, action_space=action_space, controller=controller,
        adversarial_cutter=adversarial_cutter
    ).run()
