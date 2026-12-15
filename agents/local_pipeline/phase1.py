"""Phase 1 (no CARLA): stage 1 on the video (or a given spec), then stages 2-4 through scene_builder.build()."""
import os
import time

from agents.local_pipeline.common import road_words, SCENE_ID, log
from agents.stages.stage1_perception.run import Phase1State, analyse_video, perceive  # noqa: F401


def phase1(video, out, spec_path=None, fps=None, assume_crash=True, reuse=False,
           yolo_model=None, track_fps=10.0, classify_all=True, save_track_video=False):
    from agents import scene_builder
    from agents.stages.stage2_corner_case.run import load_spec
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    if spec_path:
        spec, t_stages = load_spec(spec_path), {}
        spec["degraded"] = None
        log("using the given spec")
    else:
        spec, t_stages = perceive(video, out, fps, assume_crash, reuse, yolo_model=yolo_model, track_fps=track_fps,
                                  classify_all=classify_all, save_track_video=save_track_video)
    log("building the scene from the description")
    ts = time.time()
    plan = scene_builder.build(spec, out, SCENE_ID)
    t_stages["build"] = time.time() - ts
    if t_stages:
        log("stage timings (s): " + ", ".join("%s=%.1f" % (k, v) for k, v in t_stages.items()))
    log("phase 1 done in %.1f s: road=%s lanes=%d, ego %s %.0f km/h, %d actors, event=%s" % (
        time.time() - t0, road_words(spec["road"]), spec["road"]["lanes_per_direction"], spec["ego"]["type"],
        spec["ego"]["speed_kmh"], len(spec["actors"]), spec["event"]["type"]))
    return spec, plan
