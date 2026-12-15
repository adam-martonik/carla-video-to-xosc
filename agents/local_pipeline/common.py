"""Helpers of the local pipeline: scene id, log and JSON save/load/cache."""
import json
import os


SCENE_ID = "video_interpreter_0000_split"


def log(msg):
    print("[pipeline] " + msg, flush=True)


def _save(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def road_words(road):
    """The road in a few words, for logs and reports."""
    kinds = [f["kind"].replace("_", " ") for f in road.get("features") or []]
    return "road with " + ", ".join(kinds) if kinds else "one road"


# ----------------------------------------------------------------------------------------- phases
def _cached(out, name, reuse):
    fn = os.path.join(out, name)
    if reuse and os.path.exists(fn):
        return _load(fn)
    return None
