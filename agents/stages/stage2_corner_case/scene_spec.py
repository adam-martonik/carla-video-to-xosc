"""
Scene specification: the small, fixed JSON that a (local, small) vision model fills in from a video.
Everything after this step is deterministic code (agents/scene_builder/), so a weak model cannot break the
pipeline: values are validated, clamped and defaulted here.

{
 "road":  {"features": [what joins, leaves or crosses the road], "lanes_per_direction": 1-12, "traffic_signals": bool,
           "lane_profile": null or [{"d0": m|null, "d1": m|null, "n": 1-12, "m": lanes missing on the left}]},
                                          # lane_profile: lanes along the road (agents/lane_profile.py); d from the ego start
 "ego":   {"type": "car|motorcycle|truck", "lane": "right|left", "lane_index": null or 0-11 (from the left, see lane_profile),
           "speed_kmh": 0-130,
           "behavior": "cruise|slow_to_stop|stopped|turn_left|turn_right"},
 "actors": [{"id": "a1", "type": "car|suv|truck|van|motorcycle|bike|pedestrian",
             "relation": "ahead|behind|oncoming|cross_left|cross_right",
             "lane": "same|left|right",          # lane relative to the ego lane (ahead/behind), ignored for cross/oncoming
             "distance_m": 3-120, "speed_kmh": 0-130,
             "behavior": "stopped|driving|braking|cutting_in|turning_left|turning_right|crossing"}],
 "event": {"type": "collision|near_miss|none", "actor_id": "a1", "time_s": 0-30, "description": "..."}
}
"""
import copy
import math

from agents.stages.stage2_corner_case.vehicle_types import ACTOR_TYPES, EGO_TYPES, VEHICLE_SYNONYMS

RELATIONS = ("ahead", "behind", "beside", "oncoming", "cross_left", "cross_right")
BEHAVIORS = ("stopped", "driving", "braking", "cutting_in", "turning_left", "turning_right", "crossing")
EGO_BEHAVIORS = ("cruise", "slow_to_stop", "stopped", "turn_left", "turn_right")
EVENTS = ("collision", "near_miss", "miss", "none")
EVENT_WITH = ("ego", "vehicle", "roadside")     # what actor_id meets: the camera car, actor2_id, or a barrier / the side of the road

EDGES = ("barrier", "shoulder", "open")
BARRIER_STYLES = ("jersey", "guardrail", "none")
TRAFFIC_LANES = ("ego_lane_ahead", "left_lane", "right_lane", "oncoming")
TIME_OF_DAY = ("day", "dawn", "dusk", "night")
WEATHERS = ("clear", "cloudy", "rain", "storm", "fog")
MAX_TRAFFIC = 12
MAX_LANES = 12

DEFAULT = {
    "road": {"features": [], "unknown": [], "lanes_per_direction": 2, "traffic_signals": False, "one_way": False,
             "edge_right": "shoulder", "edge_left": "shoulder", "centerline": None, "curve_note": None,
             "lane_profile": None},
    "traffic": {"ego_lane_ahead": 0, "left_lane": 0, "right_lane": 0, "oncoming": 0, "rel_speed_kmh": 0.0},
    "ego": {"type": "car", "lane": "right", "lane_index": None, "speed_kmh": 50.0, "behavior": "cruise"},
    "actors": [],
    "event": {"type": "none", "actor_id": None, "actor2_id": None, "time_s": 5.0, "description": "fallback scene"},
}

PROMPT_SCHEMA = """{
 "road": {"junction": true or false, "lanes_per_direction": 1 to 12, "traffic_signals": true or false},
 "ego": {"type": "car" or "motorcycle" or "truck", "lane": "right" or "left", "speed_kmh": number,
         "behavior": "cruise" or "slow_to_stop" or "stopped" or "turn_left" or "turn_right"},
 "actors": [ {"id": "a1", "type": "car" or "suv" or "truck" or "van" or "motorcycle" or "bike" or "pedestrian",
              "relation": "ahead" or "behind" or "beside" or "oncoming" or "cross_left" or "cross_right",
              "lane": "same" or "left" or "right", "color": "white" or "black" or "silver" or "gray" or "red" or "blue" or ...,
              "distance_m": number, "speed_kmh": number,
              "behavior": "stopped" or "driving" or "braking" or "cutting_in" or "turning_left" or "turning_right" or "crossing"} ],
 "event": {"type": "collision" or "near_miss" or "none", "actor_id": "id of the actor involved or null",
           "time_s": seconds from the start of the video, "description": "one sentence"}
}"""


COLORS = {"white": (235, 235, 235), "black": (25, 25, 25), "silver": (175, 175, 180), "gray": (125, 125, 130), "grey": (125, 125, 130),
          "red": (180, 30, 30), "blue": (40, 60, 160), "green": (40, 120, 60), "yellow": (225, 190, 40), "orange": (220, 110, 30),
          "brown": (110, 70, 40), "beige": (200, 180, 140), "tan": (200, 180, 140), "gold": (200, 170, 70),
          "maroon": (100, 30, 30), "dark": (40, 40, 45)}


def color_rgb(v):
    """'silver' or 'dark gray' or '120,120,125' -> 'r,g,b' string for the CARLA colour attribute, or None."""
    if v is None:
        return None
    t = str(v).lower()
    for name, rgb in COLORS.items():
        if name in t:
            return "%d,%d,%d" % rgb
    import re as _re
    m = _re.findall(r"\d+", t)
    if len(m) == 3 and all(0 <= int(x) <= 255 for x in m):
        return ",".join(m)
    return None


def _num(v, lo, hi, default):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, x))


SYNONYMS = {
    **VEHICLE_SYNONYMS,
    "left": "cross_left", "right": "cross_right", "front": "ahead", "opposite": "oncoming", "oncoming_traffic": "oncoming",
}


def _pick(v, allowed, default):
    v = str(v).strip().lower().replace("-", "_").replace(" ", "_") if v is not None else ""
    v = SYNONYMS.get(v, v) if SYNONYMS.get(v, v) in allowed else v
    if v in allowed:
        return v
    for a in sorted(allowed, key=len, reverse=True):    # prefer specific matches ('pickup' before 'truck', 'police' before 'car')
        if a in v or (v and v in a):
            return a
    return default


def _bool(v):
    if isinstance(v, str):
        return v.strip().lower() in ("true", "yes", "1", "y")
    return bool(v)


def _centerline(v):
    """List of >= 2 finite [x, y] points, else None."""
    if not isinstance(v, (list, tuple)) or len(v) < 2:
        return None
    out = []
    for p in v:
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError):
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        out.append([x, y])
    return out


def _lane_profile(v):
    """Ordered, contiguous sections [{"d0", "d1", "n", "m"}] (first d0 and last d1 open), else None. A section may carry
    "branch": {"side": "left"|"right", "rise_m": metres}: the lanes that leave the ego road where it starts go on as a road of
    their own (a fork or flyover) instead of ending."""
    if not isinstance(v, (list, tuple)) or len(v) < 2:
        return None
    out = []
    for i, sc in enumerate(v):
        if not isinstance(sc, dict):
            return None
        try:
            n = int(round(float(sc.get("n"))))
            m = int(round(float(sc.get("m", 0) or 0)))
            d0 = None if i == 0 else float(sc.get("d0"))
            d1 = None if i == len(v) - 1 else float(sc.get("d1"))
        except (TypeError, ValueError):
            return None
        if not 1 <= n <= MAX_LANES or not 0 <= m < MAX_LANES or n + m > MAX_LANES:
            return None
        if out and (d0 is None or abs(d0 - out[-1]["d1"]) > 1e-6):
            return None
        if d0 is not None and d1 is not None and d1 <= d0:
            return None
        out.append({"d0": d0, "d1": d1, "n": n, "m": m})
        br = sc.get("branch")
        if i > 0 and isinstance(br, dict) and br.get("side") in ("left", "right") and not any("branch" in x for x in out):
            a = out[-2]
            leaves = (m > a["m"]) if br["side"] == "left" else (m + n < a["m"] + a["n"])
            if leaves:                       # only the first split is kept; it must be on the side where lanes leave
                out[-1]["branch"] = {"side": br["side"], "rise_m": _num(br.get("rise_m"), -20.0, 20.0, 0.0)}
    if min(s["m"] for s in out) != 0:
        return None
    return out


def _series(v, lo, hi, width=2):
    """[[t, value, ...], ...] with finite numbers, t increasing and the values clamped to lo..hi; None when unusable."""
    if not isinstance(v, (list, tuple)) or len(v) < 2:
        return None
    out = []
    for p in v:
        try:
            row = [float(x) for x in p[:width]]
        except (TypeError, ValueError, IndexError):
            return None
        if len(row) < width or not all(math.isfinite(x) for x in row) or (out and row[0] <= out[-1][0]):
            return None
        out.append([row[0]] + [max(lo, min(hi, x)) for x in row[1:]] if width == 2 else row)
    return out


def _measured_extras(v):
    """What comes with a measured path: its typical error (m), the spans of time [[t0, t1]] in which the vehicle reverses, and, when it
    could as well have stood still, from where and where it was seen [[t, s of the camera, s, d]]."""
    out = {}
    if v.get("path_error_m") is not None:
        out["path_error_m"] = round(_num(v.get("path_error_m"), 0.0, 100.0, 1.0), 2)
    spans = []
    for r in v.get("reversing") or []:
        if isinstance(r, (list, tuple)) and len(r) == 2 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in r) and r[0] < r[1]:
            spans.append([round(float(r[0]), 2), round(float(r[1]), 2)])
    if spans:
        out["reversing"] = spans
    sights = _series(v.get("may_stand"), -1e6, 1e6, width=4)
    if sights:
        out["may_stand"] = sights
    return out


REPLAY_KINDS = ("same", "oncoming", "parked", "crossing", "turning")
MAX_REPLAY = 80


def _replay(v):
    """Measured vehicles to replay: [{"id", "type", "color", "kind", "path": [[t, s, d], ...], "speed": [[t, km/h], ...]}]."""
    if not isinstance(v, (list, tuple)):
        return []
    out = []
    for r in v:
        if not isinstance(r, dict) or len(out) >= MAX_REPLAY:
            continue
        path = _series(r.get("path"), -1e6, 1e6, width=3)
        if not path:
            continue
        item = {
            "id": str(r.get("id") or "r%d" % len(out)),
            "type": _pick(r.get("type"), ACTOR_TYPES, "car"),
            "color": color_rgb(r.get("color")),
            "kind": r.get("kind") if r.get("kind") in REPLAY_KINDS else "same",
            "path": path,
            "speed": _series(r.get("speed"), 0.0, 200.0) or [],
        }
        item.update(_measured_extras(r))
        if r.get("wrong_way"):
            item["wrong_way"] = True
        if r.get("type_confidence") is not None:
            item["type_confidence"] = round(_num(r.get("type_confidence"), 0.0, 1.0, 0.5), 3)
        if r.get("orientation"):
            item["orientation"] = str(r.get("orientation"))[:24]
        if r.get("orientation_yaw_deg") is not None:
            item["orientation_yaw_deg"] = round(_num(r.get("orientation_yaw_deg"), -180.0, 180.0, 0.0), 1)
        if isinstance(r.get("signals"), dict):
            item["signals"] = {
                "brake_at_s": round(float(r["signals"]["brake_at_s"]), 2) if r["signals"].get("brake_at_s") is not None else None,
                "turn_signal": r["signals"].get("turn_signal") if r["signals"].get("turn_signal") in ("left", "right") else None,
            }
        out.append(item)
    return out


def _traffic(obj):
    t = dict(DEFAULT["traffic"])
    obj = obj if isinstance(obj, dict) else {}
    for k in TRAFFIC_LANES:
        t[k] = int(round(_num(obj.get(k), 0, MAX_TRAFFIC, 0)))
    while sum(t[k] for k in TRAFFIC_LANES) > MAX_TRAFFIC:       # trim the largest lane until the total fits
        big = max(TRAFFIC_LANES, key=lambda k: t[k])
        t[big] -= 1
    t["rel_speed_kmh"] = float(_num(obj.get("rel_speed_kmh"), -60.0, 60.0, 0.0))
    return t


FEATURE_KINDS = ("junction", "roundabout", "on_ramp", "exit", "crossing_road")
EVIDENCE = ("measured", "seen", "unknown")


def _assumed(v, names):
    """{"assumed": [...]} with the sizes that no one measured or saw, or {}."""
    got = [k for k in names if isinstance(v.get("assumed"), (list, tuple)) and k in v["assumed"]]
    return {"assumed": got} if got else {}


def opposite_road(v):
    """The carriageway of the oncoming traffic behind a wall or a strip of grass (road.opposite), cleaned, or None."""
    if not isinstance(v, dict):
        return None
    return {"lanes": int(round(_num(v.get("lanes"), 1, MAX_LANES, 2))), "gap_m": round(_num(v.get("gap_m"), 1.0, 60.0, 7.0), 1),
            "evidence": v.get("evidence") if v.get("evidence") in EVIDENCE else "seen", **_assumed(v, ("lanes", "gap_m"))}


def at_junction(road):
    """Whether the event happens at a junction or roundabout: one whose distance is left open, because the event fixes it."""
    return any(f["kind"] in ("junction", "roundabout") and f.get("at_m") is None for f in (road or {}).get("features") or [])


def four_way(lanes, signals=False, at_m=None, evidence="seen"):
    return {"kind": "junction", "at_m": at_m, "through": True, "signals": bool(signals), "evidence": evidence,
            "arms": [{"angle_deg": a, "lanes": lanes, "lanes_opposite": lanes, "evidence": evidence} for a in (90.0, -90.0)]}


def _arms(v, lanes):
    out = []
    for a in v if isinstance(v, (list, tuple)) else []:
        if not isinstance(a, dict) or a.get("angle_deg") is None:
            continue
        arm = {"angle_deg": round(_num(a["angle_deg"], -180.0, 180.0, 90.0), 1),
               "lanes": int(round(_num(a.get("lanes"), 0, MAX_LANES, lanes))),
               "lanes_opposite": int(round(_num(a.get("lanes_opposite"), 0, MAX_LANES, lanes))),
               "evidence": a.get("evidence") if a.get("evidence") in EVIDENCE else "seen", **_assumed(a, ("angle_deg", "lanes"))}
        if a.get("offset_m"):
            arm["offset_m"] = round(_num(a["offset_m"], -80.0, 80.0, 0.0), 1)
        if arm["lanes"] + arm["lanes_opposite"] > 0:
            out.append(arm)
    return out


def lane_changes(v):
    """[{"at_m", "lanes"}]: where the ego car changes lanes, by how many (+ = to the left), in driving order."""
    out = []
    for c in v if isinstance(v, (list, tuple)) else []:
        if isinstance(c, dict) and c.get("at_m") is not None:
            n = int(round(_num(c.get("lanes"), -MAX_LANES, MAX_LANES, 0)))
            if n:
                out.append({"at_m": round(_num(c["at_m"], -500.0, 5000.0, 0.0), 1), "lanes": n})
    return sorted(out, key=lambda c: c["at_m"])


def road_features(road, lanes):
    """What joins, leaves or crosses the ego road (agents/stages/README.md: road.features), cleaned; unusable entries are dropped."""
    v = road.get("features")
    if not isinstance(v, (list, tuple)):
        word = str(road.get("type", "")).lower()                # descriptions written before road.features existed
        cross = _bool(road.get("junction", False)) or any(w in word for w in ("cross", "junction", "intersection"))
        return [four_way(lanes, _bool(road.get("traffic_signals", False)))] if cross else []
    out = []
    for f in v:
        if not isinstance(f, dict) or f.get("kind") not in FEATURE_KINDS:
            continue
        k = f["kind"]
        c = {"kind": k, "at_m": None if f.get("at_m") is None else round(_num(f["at_m"], -500.0, 5000.0, 0.0), 1),
             "evidence": f.get("evidence") if f.get("evidence") in EVIDENCE else "seen"}
        if k in ("junction", "roundabout"):
            c["through"], c["signals"] = _bool(f.get("through", True)), _bool(f.get("signals", False))
            c["arms"] = _arms(f.get("arms"), lanes)
            if not c["arms"]:
                continue
            if f.get("ego_exit_deg") is not None:
                c["ego_exit_deg"] = round(_num(f["ego_exit_deg"], -180.0, 180.0, 0.0), 1)
            if k == "roundabout":
                c["radius_m"] = round(_num(f.get("radius_m"), 6.0, 80.0, 14.0), 1)
                c["lanes"] = int(round(_num(f.get("lanes"), 1, 4, 1)))
                if f.get("offset_m"):
                    c["offset_m"] = round(_num(f["offset_m"], -80.0, 80.0, 0.0), 1)
        elif k in ("on_ramp", "exit"):
            c["side"] = "left" if f.get("side") == "left" else "right"
            c["lanes"] = int(round(_num(f.get("lanes"), 1, 4, 1)))
            c["length_m"] = round(_num(f.get("length_m"), 30.0, 500.0, 100.0), 1)
            c["rise_m"] = round(_num(f.get("rise_m"), -20.0, 20.0, 0.0), 1)
        else:
            c["angle_deg"] = round(_num(f.get("angle_deg"), -180.0, 180.0, 90.0), 1)
            c["height_m"] = round(_num(f.get("height_m"), -30.0, 30.0, 6.0), 1)
            c["lanes"] = int(round(_num(f.get("lanes"), 0, MAX_LANES, 2)))
            c["lanes_opposite"] = int(round(_num(f.get("lanes_opposite"), 0, MAX_LANES, 2)))
            if c["lanes"] + c["lanes_opposite"] == 0 or abs(c["height_m"]) < 4.5:
                continue
            if f.get("crosses") in ("left", "right"):           # it crosses only the roads on that side of the ego road
                c["crosses"] = f["crosses"]
                if f.get("reach_m") is not None:                # and ends this far from it
                    c["reach_m"] = round(_num(f["reach_m"], 10.0, 200.0, 60.0), 1)
            c.update(_assumed(f, ("at_m", "angle_deg", "height_m", "lanes")))
        out.append(c)
    return out


def normalize(obj):
    """Return (clean_spec, error). Never raises; only returns an error when the object is unusable."""
    if not isinstance(obj, dict):
        return None, "reply is not a JSON object"
    spec = copy.deepcopy(DEFAULT)
    road = obj.get("road") or {}
    spec["road"]["lanes_per_direction"] = int(round(_num(road.get("lanes_per_direction"), 1, MAX_LANES, 2)))
    spec["road"]["features"] = road_features(road, spec["road"]["lanes_per_direction"])
    spec["road"]["one_way"] = _bool(road.get("one_way", False))
    if spec["road"]["one_way"] and opposite_road(road.get("opposite")):
        spec["road"]["opposite"] = opposite_road(road["opposite"])
    spec["road"]["unknown"] = [str(u)[:200] for u in road.get("unknown") or []][:20]
    if isinstance(road.get("graph"), dict) and road["graph"].get("roads"):
        spec["road"]["graph"] = copy.deepcopy(road["graph"])        # a whole network, written by hand
    spec["road"]["traffic_signals"] = _bool(road.get("traffic_signals", False)) or any(f.get("signals") for f in spec["road"]["features"])
    for side, bkey in (("edge_right", "barrier_right"), ("edge_left", "barrier_left")):
        e = str(road.get(side, "")).strip().lower()
        spec["road"][side] = e if e in EDGES else "shoulder"
        bs = str(road.get(bkey, road.get("barrier_style", "")) or "").strip().lower()
        if bs in BARRIER_STYLES:
            spec["road"][bkey] = bs
    spec["road"]["centerline"] = _centerline(road.get("centerline"))
    note = road.get("curve_note")
    spec["road"]["curve_note"] = str(note)[:200] if note else None
    spec["road"]["lane_profile"] = _lane_profile(road.get("lane_profile"))
    for rk in ("road_grade", "traffic_light_ego"):
        if road.get(rk):
            spec["road"][rk] = str(road[rk])[:64]
    if road.get("lane_width_m") is not None:
        spec["road"]["lane_width_m"] = round(_num(road.get("lane_width_m"), 2.8, 4.2, 3.5), 2)
    if isinstance(road.get("occlusion_structures"), list) and road["occlusion_structures"]:
        occ_clean = []
        for rec in road["occlusion_structures"][:24]:
            if isinstance(rec, dict) and rec.get("x") is not None and rec.get("y") is not None:
                occ_clean.append(dict(rec))
        if occ_clean:
            spec["road"]["occlusion_structures"] = occ_clean
    if isinstance(road.get("elevation_profile"), list) and len(road["elevation_profile"]) >= 2:
        ep_clean = []
        for p in road["elevation_profile"][:100]:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                ep_clean.append([round(_num(p[0], 0.0, 2000.0, 0.0), 2), round(_num(p[1], -50.0, 50.0, 0.0), 3)])
        if len(ep_clean) >= 2:
            spec["road"]["elevation_profile"] = ep_clean
    spec["traffic"] = _traffic(obj.get("traffic"))
    ego = obj.get("ego") or {}
    spec["ego"]["type"] = _pick(ego.get("type"), EGO_TYPES, "car")
    spec["ego"]["lane"] = "left" if str(ego.get("lane", "")).lower().startswith("l") else "right"
    li = ego.get("lane_index")
    spec["ego"]["lane_index"] = int(_num(li, 0, MAX_LANES - 1, 0)) if li is not None and str(li).strip() != "" else None
    spec["ego"]["speed_kmh"] = _num(ego.get("speed_kmh"), 0.0, 130.0, 50.0)
    spec["ego"]["behavior"] = _pick(ego.get("behavior"), EGO_BEHAVIORS, "cruise")
    spec["ego"]["color"] = color_rgb(ego.get("color"))
    spec["ego"]["speed_profile"] = _series(ego.get("speed_profile"), 0.0, 130.0)
    if lane_changes(ego.get("lane_changes")):
        spec["ego"]["lane_changes"] = lane_changes(ego["lane_changes"])
    actors = []
    for i, a in enumerate(obj.get("actors") or []):
        if not isinstance(a, dict) or len(actors) >= 12:
            continue
        rel = _pick(a.get("relation"), RELATIONS, "ahead")
        act = {
            "id": str(a.get("id") or "a%d" % (i + 1)),
            "type": _pick(a.get("type"), ACTOR_TYPES, "car"),
            "relation": rel,
            "lane": _pick(a.get("lane"), ("same", "left", "right"), "same"),
            "distance_m": _num(a.get("distance_m"), 3.0, 120.0, 25.0),
            "speed_kmh": _num(a.get("speed_kmh"), 0.0, 130.0, 30.0),
            "behavior": _pick(a.get("behavior"), BEHAVIORS, "driving"),
            "color": color_rgb(a.get("color")),
        }
        if a.get("type_confidence") is not None:
            act["type_confidence"] = round(_num(a.get("type_confidence"), 0.0, 1.0, 0.5), 3)
        if a.get("occluder"):
            act["occluder"] = True
        if a.get("track_id") is not None:
            try:
                act["track_id"] = int(a["track_id"])
            except (TypeError, ValueError):
                pass
        m = a.get("measured")
        if isinstance(m, dict):
            meas = {"speed_kmh": _num(m.get("speed_kmh"), 0.0, 130.0, 20.0),
                    "overtake": _bool(m.get("overtake", False))}
            if m.get("lane_offset") is not None:
                meas["lane_offset"] = int(round(_num(m.get("lane_offset"), 1, MAX_LANES - 1, 1)))
            if m.get("t_event_s") is not None:
                meas["t_event_s"] = round(_num(m.get("t_event_s"), 1.0, 30.0, 5.0), 2)
            if m.get("side_strike"):
                meas["side_strike"] = True
            path = _series(m.get("path"), -1e6, 1e6, width=3)
            if path and len(path) >= 2:
                meas["path"] = path
                meas.update(_measured_extras(m))
            act["measured"] = meas
        actors.append(act)
    spec["actors"] = actors
    spec["replay"] = _replay(obj.get("replay"))
    ev = obj.get("event") or {}
    spec["event"]["type"] = _pick(ev.get("type"), EVENTS, "none")
    ids = {a["id"] for a in actors}
    aid = ev.get("actor_id")
    if isinstance(aid, list):
        aid = aid[0] if aid else None
    spec["event"]["actor_id"] = str(aid) if aid is not None and str(aid) in ids else (actors[0]["id"] if actors and spec["event"]["type"] != "none" else None)
    a2 = ev.get("actor2_id")
    if isinstance(a2, list):
        a2 = a2[0] if a2 else None
    spec["event"]["actor2_id"] = str(a2) if a2 is not None and str(a2) in ids and str(a2) != str(spec["event"]["actor_id"]) else None
    if spec["event"]["type"] != "none":
        met = ev.get("with") if ev.get("with") in EVENT_WITH else "ego"
        spec["event"]["with"] = "vehicle" if spec["event"]["actor2_id"] else ("ego" if met == "vehicle" else met)
    spec["event"]["time_s"] = _num(ev.get("time_s"), 1.0, 600.0, 5.0)
    spec["event"]["description"] = str(ev.get("description", ""))[:200]
    cp = ev.get("contact_parts")
    if isinstance(cp, dict):
        from agents.stages.stage2_corner_case.contact_analysis import ALL_ZONES
        clean_cp = {str(k): str(v).strip().lower() for k, v in cp.items()
                    if str(v).strip().lower() in ALL_ZONES}
        if clean_cp:
            spec["event"]["contact_parts"] = clean_cp
    if ev.get("aggressor_time_offset_s") is not None:
        spec["event"]["aggressor_time_offset_s"] = round(_num(ev.get("aggressor_time_offset_s"), -15.0, 15.0, 0.0), 3)
    if ev.get("aggressor_long_offset_m") is not None:
        spec["event"]["aggressor_long_offset_m"] = round(_num(ev.get("aggressor_long_offset_m"), -40.0, 40.0, 0.0), 2)
    if ev.get("time_shift_s") is not None:
        spec["event"]["time_shift_s"] = round(_num(ev.get("time_shift_s"), -10.0, 15.0, 0.0), 3)
    if spec["event"]["type"] != "none" and spec["event"]["actor_id"] is None:
        spec["event"]["type"] = "none"      # an event needs an actor
        spec["event"].pop("with", None)
    env = obj.get("environment")
    if isinstance(env, dict):
        spec["environment"] = {
            "time_of_day": _pick(env.get("time_of_day"), TIME_OF_DAY, "day"),
            "weather": _pick(env.get("weather"), WEATHERS, "clear"),
        }
        if env.get("sun_direction"):
            spec["environment"]["sun_direction"] = str(env["sun_direction"])[:24]
    if obj.get("duration_s") is not None:                        # how long to simulate a drive without an event
        spec["duration_s"] = round(_num(obj.get("duration_s"), 6.0, 60.0, 11.0), 1)
    if obj.get("ego_s_start") is not None:
        spec["ego_s_start"] = round(_num(obj.get("ego_s_start"), 5.0, 200.0, 15.0), 2)
    da = obj.get("dashcam_actors")
    if isinstance(da, (list, tuple)):
        clean_da = [str(x).strip() for x in da if str(x).strip()]
        if clean_da:
            spec["dashcam_actors"] = clean_da
    var = obj.get("variant")
    if isinstance(var, dict):
        spec["variant"] = copy.deepcopy(var)
    return spec, None


def check(obj):
    spec, err = normalize(obj)
    return spec, err
