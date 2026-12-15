"""python -m agents.stages.stage4_imprint --out <folder>"""
import argparse
import os

from agents.stages.stage4_imprint.run import SCENE_ID, imprint

ap = argparse.ArgumentParser(description="Stage 4: put the corner case onto the map (<scene>_scene_obj.txt, <scene>_motion.json)")
ap.add_argument("--out", required=True, help="folder with <scene>_case.json and <scene>_map.json (from stage 3 or your own)")
ap.add_argument("--scene-id", default=SCENE_ID)
a = ap.parse_args()
imprint(a.out, a.scene_id)
print("wrote " + os.path.join(a.out, a.scene_id + "_motion.json"))
