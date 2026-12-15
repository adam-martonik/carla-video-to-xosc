"""python -m agents.stages.stage2_corner_case --out <folder> [--spec spec.json]"""
import argparse
import os

from agents.stages.stage2_corner_case.run import SCENE_ID, _write, analyse_case, load_spec

ap = argparse.ArgumentParser(description="Stage 2: scene description -> corner case (<scene>_case.json)")
ap.add_argument("--out", required=True)
ap.add_argument("--scene-id", default=SCENE_ID)
ap.add_argument("--spec", help="use this scene description instead of the one stage 1 left in --out")
a = ap.parse_args()
if a.spec:
    os.makedirs(a.out, exist_ok=True)
    _write(os.path.join(a.out, a.scene_id + "_spec.json"), load_spec(a.spec))
analyse_case(a.out, a.scene_id)
print("wrote " + os.path.join(a.out, a.scene_id + "_case.json"))
