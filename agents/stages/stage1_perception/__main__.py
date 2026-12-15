"""python -m agents.stages.stage1_perception <video> --out <folder>"""
import argparse
import os

from agents.stages.stage1_perception.common import SCENE_ID

ap = argparse.ArgumentParser(description="Stage 1: dashcam video -> scene description (<scene>_spec.json)")
ap.add_argument("video")
ap.add_argument("--out", required=True)
ap.add_argument("--scene-id", default=SCENE_ID)
ap.add_argument("--fps", type=float, default=None)
ap.add_argument("--no-assume-crash", action="store_true")
ap.add_argument("--reuse", action="store_true", help="reuse frame descriptions and scores already in the output folder")
ap.add_argument("--save-track-video", action="store_true")
ap.add_argument("--yolo-model", default=None)
ap.add_argument("--track-fps", type=float, default=15.0)
ap.add_argument("--no-depth", action="store_true")
ap.add_argument("--no-classify-all", action="store_true")
a = ap.parse_args()
if a.no_depth:
    os.environ["AS_NO_DEPTH"] = "1"
from agents.stages.stage1_perception.run import perceive  # noqa: E402  (after the environment is set)

perceive(a.video, a.out, a.fps, not a.no_assume_crash, a.reuse, yolo_model=a.yolo_model, track_fps=a.track_fps,
         classify_all=not a.no_classify_all, save_track_video=a.save_track_video, scene_id=a.scene_id)
print("wrote " + os.path.join(a.out, a.scene_id + "_spec.json"))
