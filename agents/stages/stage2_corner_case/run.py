"""Stage 2 entry point: <scene>_spec.json -> <scene>_case.json."""
import json
import os

from agents.stages.stage2_corner_case import scene_spec
from agents.stages.stage2_corner_case.corner_case import analyse_corner_case

SCENE_ID = "video_interpreter_0000_split"


def _read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


def load_spec(path):
    """A hand-written or edited scene description, normalized."""
    spec, err = scene_spec.normalize(_read(path))
    if spec is None:
        raise ValueError("invalid scene spec %s: %s" % (path, err))
    return spec


def analyse_case(out_dir, scene_id=SCENE_ID):
    case = analyse_corner_case(_read(os.path.join(out_dir, scene_id + "_spec.json")))
    _write(os.path.join(out_dir, scene_id + "_case.json"), case)
    return case
