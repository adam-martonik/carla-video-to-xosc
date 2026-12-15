"""Stage 3 entry point: <scene>_case.json -> <scene>.net.xml + <scene>_map.json."""
import json
import os

from agents.stages.stage3_map.generated_map import generate_map

SCENE_ID = "video_interpreter_0000_split"


def build_map(out_dir, scene_id=SCENE_ID, source=None, ego_road=None):
    """source: a .net.xml or .xodr to use instead of building the road; ego_road: the road on it where the ego car starts."""
    with open(os.path.join(out_dir, scene_id + "_case.json"), encoding="utf-8") as f:
        case = json.load(f)
    road_map = generate_map(case, out_dir, scene_id, source=source, ego_road=ego_road)
    with open(os.path.join(out_dir, scene_id + "_map.json"), "w", encoding="utf-8") as f:
        json.dump(road_map, f, indent=1)
    return road_map
