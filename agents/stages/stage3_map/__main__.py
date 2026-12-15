"""python -m agents.stages.stage3_map --out <folder>"""
import argparse
import os

from agents.stages.stage3_map.run import SCENE_ID, build_map

ap = argparse.ArgumentParser(description="Stage 3: corner case -> generated road (<scene>.net.xml, <scene>_map.json)")
ap.add_argument("--out", required=True)
ap.add_argument("--scene-id", default=SCENE_ID)
ap.add_argument("--net", help="use this SUMO .net.xml instead of building the road")
ap.add_argument("--xodr", help="use this OpenDRIVE map instead of building the road")
ap.add_argument("--ego-road", help="id of the road on it where the ego car starts (default: chosen to suit the case)")
a = ap.parse_args()
if a.net and a.xodr:
    ap.error("give either --net or --xodr")
build_map(a.out, a.scene_id, source=a.net or a.xodr, ego_road=a.ego_road)
print("wrote " + os.path.join(a.out, a.scene_id + "_map.json"))
