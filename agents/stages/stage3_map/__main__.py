"""python -m agents.stages.stage3_map --out <folder>"""
import argparse
import os

from agents.stages.stage3_map.run import SCENE_ID, build_map

ap = argparse.ArgumentParser(description="Stage 3: corner case -> generated road (<scene>.net.xml, <scene>_map.json)")
ap.add_argument("--out", required=True)
ap.add_argument("--scene-id", default=SCENE_ID)
a = ap.parse_args()
build_map(a.out, a.scene_id)
print("wrote " + os.path.join(a.out, a.scene_id + "_map.json"))
