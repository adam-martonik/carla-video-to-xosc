"""Crash analysis: 3D vehicle tracker and occluders, crash window analysis, contact parts and vehicle classification."""
import os
import time

from agents.stages.stage1_perception.scene_spec import at_junction
from agents.stages.stage1_perception.common import _save, log
from agents.stages.stage1_perception.captions import ego_speed_near


CTX_NOTE = ("The images are consecutive frames from a dashcam video. The camera is mounted in the ego vehicle (the car that carries "
            "the camera). Something dangerous happens in this moment: a vehicle comes very close to the ego vehicle or hits it. ")

APPROACH_Q = (CTX_NOTE + "Look at the vehicle that comes closest to the ego vehicle or hits it. Where does it come from?\n"
              "A) it drives in the same direction in the lane to the LEFT of the ego vehicle and moves into the ego vehicle's lane\n"
              "B) it drives in the same direction in the lane to the RIGHT of the ego vehicle and moves into the ego vehicle's lane\n"
              "C) it is in front of the ego vehicle in the same lane\n"
              "D) it crosses the road in front of the ego vehicle from the left (at an intersection)\n"
              "E) it crosses the road in front of the ego vehicle from the right (at an intersection)\n"
              "F) it comes toward the ego vehicle on the opposite side of the road\n"
              "G) it comes from behind")
APPROACH_KEYS = {"A": "merging_from_left", "B": "merging_from_right", "C": "ahead", "D": "crossing_from_left", "E": "crossing_from_right",
                 "F": "oncoming", "G": "from_behind"}
TYPE_Q = (CTX_NOTE + "What type of vehicle is the one that comes closest to the ego vehicle or hits it?\n"
          "A) car (sedan or coupe)\nB) SUV or crossover\nC) pickup truck\nD) van or minivan\n"
          "E) large truck or semi\nF) motorcycle\nG) bicycle\nH) pedestrian\nI) bus\nJ) hatchback or compact car")
TYPE_KEYS = {
    "A": "car", "B": "suv", "C": "pickup", "D": "van", "E": "truck",
    "F": "motorcycle", "G": "bike", "H": "pedestrian", "I": "bus", "J": "hatchback",
}
COLOR_Q = (CTX_NOTE + "What colour is the vehicle that comes closest to the ego vehicle or hits it?\n"
           "A) white\nB) black\nC) silver\nD) gray\nE) red\nF) blue\nG) green\nH) another colour")
COLOR_KEYS = {"A": "white", "B": "black", "C": "silver", "D": "gray", "E": "red", "F": "blue", "G": "green"}


FRAME_PREFIX = "A frame from a dashcam video. The camera is in the ego vehicle (the car that carries the camera). "
POS_Q = (FRAME_PREFIX + "Which vehicle is closest to the ego vehicle, and where is it?\n"
         "A) directly ahead in the ego vehicle's own lane, driving the same way\n"
         "B) on the LEFT side (in the left lane or entering/crossing from the left)\n"
         "C) on the RIGHT side (in the right lane or entering/crossing from the right)\n"
         "D) on the opposite side of the road, driving head-on toward the ego vehicle\n"
         "E) behind the ego vehicle")
POS_KEYS = {"A": "ahead", "B": "left", "C": "right", "D": "oncoming", "E": "from_behind"}
TYPE_Q1 = (FRAME_PREFIX + "What type of vehicle is the closest vehicle to the ego vehicle?\n"
           "A) car (sedan or coupe)\nB) SUV or crossover\nC) pickup truck\nD) van or minivan\n"
           "E) large truck or semi\nF) motorcycle\nG) bicycle\nH) pedestrian\nI) bus\nJ) hatchback or compact car")
COLOR_Q1 = (FRAME_PREFIX + "What colour is the closest vehicle to the ego vehicle?\n"
            "A) white\nB) black\nC) silver\nD) gray\nE) red\nF) blue\nG) green\nH) another colour")
MANEUVER_Q = (FRAME_PREFIX + "Look at the closest vehicle ahead of the ego vehicle. Which view of that vehicle is visible, and how is it moving?\n"
              "A) Its full SIDE profile (side doors and both front and rear wheels visible), turned sideways and crossing ACROSS the road from one side to the other\n"
              "B) Its REAR end (taillights and rear bumper visible), facing forward in the same direction as the road and driving along or changing lanes\n"
              "C) Its FRONT end (headlights and grille visible), facing head-on toward the ego vehicle")
MANEUVER_KEYS = {"A": "crossing", "B": "merging", "C": "oncoming"}
PART_KEYS = {"A": "front", "B": "front_left", "C": "front_right", "D": "left_side", "E": "right_side", "F": "rear"}
EGO_PART_Q = (FRAME_PREFIX + "Which part of the EGO vehicle (the camera car) is closest to impact or gets hit?\n"
              "A) front bumper / hood center\nB) front-left corner / fender\nC) front-right corner / fender\n"
              "D) left side\nE) right side\nF) rear")
OTHER_PART_Q = (FRAME_PREFIX + "Which part of the OTHER vehicle involved in the crash gets hit or makes contact?\n"
                "A) front bumper / grille\nB) front-left corner\nC) front-right corner\n"
                "D) left side\nE) right side\nF) rear bumper / back")


def infer_contact_parts(first_approach, ego_involved=True, second_approach=None):
    """Expected impacted zones of each vehicle inferred from their approach geometry in the dashcam video."""
    a1 = str(first_approach or "").lower().replace(" ", "_").replace("-", "_")
    if not ego_involved:
        if "left" in a1:
            return {"c1": "right_side", "c2": "front"}
        if "right" in a1:
            return {"c1": "left_side", "c2": "front"}
        return {"c1": "side", "c2": "front"}
    mapping = {
        "merging_from_left": {"ego": "front_left", "c1": "right_side"},
        "merging_from_right": {"ego": "front_right", "c1": "left_side"},
        "crossing_from_left": {"ego": "front", "c1": "right_side"},
        "crossing_from_right": {"ego": "front", "c1": "left_side"},
        "ahead": {"ego": "front", "c1": "rear"},
        "from_behind": {"ego": "rear", "c1": "front"},
        "oncoming": {"ego": "front", "c1": "front"},
    }
    return dict(mapping.get(a1, {"ego": "front", "c1": "side"}))


def _weighted_avg(dicts, weights):
    tot = sum(weights) or 1.0
    keys = dicts[0].keys()
    return {k: sum(w * d[k] for w, d in zip(weights, dicts)) / tot for k in keys}


def _avg(dicts):
    return _weighted_avg(dicts, [1.0] * len(dicts))


def analyse_crash_window(video, t_crash, duration, roads=None, fps=5.0, span=1.4, width=768, log_fn=log):
    """Single-frame multiple-choice questions over the VFR pre-impact approach window, weighted toward contact onset.
    Batches all questions per frame via `/v1/systemone` when in decision mode, falling back to fast `think=False` logprobs."""
    from agents.stages.stage1_perception import llm_backend
    from agents.stages.stage1_perception import video_events
    t0 = max(t_crash - span, 0.0)
    t1 = min(max(t_crash - 0.10, t0 + 0.4), max(duration - 0.05, 0.0))
    t_peak = max(t_crash - 0.30, t0)
    n = max(int((t1 - t0) * fps) + 1, 3)
    times = [round(t0 + (t1 - t0) * i / (n - 1), 2) for i in range(n)]
    use_batched = llm_backend.can_batch_decisions()
    base_qs = {
        "pos": {
            "type": "choice",
            "instructions": "Which vehicle is closest to colliding with the ego vehicle, and where is it?",
            "criteria": {
                "A": "directly ahead in the ego vehicle's own lane, driving the same way",
                "B": "on the LEFT side (in the left lane or entering/crossing from the left)",
                "C": "on the RIGHT side (in the right lane or entering/crossing from the right)",
                "D": "on the opposite side of the road, driving head-on toward the ego vehicle",
                "E": "behind the ego vehicle",
            },
        },
        "vtype": {
            "type": "choice",
            "instructions": "What type of vehicle is the vehicle closest to colliding with the ego vehicle?",
            "criteria": {
                "A": "car (sedan or coupe)", "B": "SUV or crossover", "C": "pickup truck (open rear bed)",
                "D": "van or minivan", "E": "large truck or semi", "F": "motorcycle", "G": "bicycle",
                "H": "pedestrian", "I": "bus (transit or school bus)", "J": "hatchback or compact car",
            },
        },
        "color": {
            "type": "choice",
            "instructions": "What colour is the vehicle closest to colliding with the ego vehicle?",
            "criteria": {
                "A": "white", "B": "black", "C": "silver", "D": "gray",
                "E": "red", "F": "blue", "G": "green", "H": "another colour",
            },
        },
        "maneuver": {
            "type": "choice",
            "instructions": "Look at the closest approaching vehicle ahead of the ego vehicle. Which view of that vehicle is visible and how is it moving?",
            "criteria": {
                "A": "its full SIDE profile (side doors and both wheels visible), turned sideways and crossing ACROSS the road",
                "B": "its REAR end (taillights and rear bumper visible), facing forward in the same direction and changing lanes",
                "C": "its FRONT end (headlights and grille visible), facing head-on toward the ego vehicle",
            },
        },
    }
    part_qs = {
        "ego_part": {
            "type": "choice",
            "instructions": "Which part of the EGO vehicle (the camera car) is closest to impact or gets hit?",
            "criteria": {
                "A": "front bumper / hood center", "B": "front-left corner / fender", "C": "front-right corner / fender",
                "D": "left side", "E": "right side", "F": "rear",
            },
        },
        "other_part": {
            "type": "choice",
            "instructions": "Which part of the OTHER vehicle involved in the crash gets hit or makes contact?",
            "criteria": {
                "A": "front bumper / grille", "B": "front-left corner", "C": "front-right corner",
                "D": "left side", "E": "right side", "F": "rear bumper / back",
            },
        },
    }
    pp, pt, pc, pm, ws = [], [], [], [], []
    pe_list, po_list = [], []
    last_two = set(times[-2:])
    for t in times:
        fr = video_events.grab_frames(video, [t], width=width)
        if not fr:
            continue
        try:
            if use_batched:
                qs = dict(base_qs)
                if t in last_two:
                    qs.update(part_qs)
                ans = llm_backend.decide(
                    qs, images=fr,
                    state="A front dashcam frame from the ego vehicle right before a collision.",
                )
                pp.append(ans["pos"])
                pt.append(ans["vtype"])
                pc.append(ans["color"])
                pm.append(ans["maneuver"])
                if t in last_two and ans.get("ego_part") and ans.get("other_part"):
                    pe_list.append(ans["ego_part"])
                    po_list.append(ans["other_part"])
            else:
                pp.append(llm_backend.choice_probabilities(POS_Q, fr, "ABCDE"))
                pt.append(llm_backend.choice_probabilities(TYPE_Q1, fr, "ABCDEFGHIJ"))
                pc.append(llm_backend.choice_probabilities(COLOR_Q1, fr, "ABCDEFGH"))
                pm.append(llm_backend.choice_probabilities(MANEUVER_Q, fr, "ABC"))
            ws.append(1.0 / (1.0 + ((t - t_peak) / 0.45) ** 2))
        except Exception as e:
            return None, "constrained questions failed: %s" % e, times
    if not pp:
        return None, "no frames could be read", times
    pm_list = list(pm)
    pm = _weighted_avg(pm_list, ws)
    max_side = max((m.get("A", 0.0) for m in pm_list), default=0.0)
    inter_p = float((roads or {}).get("intersection", 0.0) or 0.0)
    # Require crossing ("A") to clearly beat merging ("B") so a flat ~0.33/0.32/0.35 split on a highway
    # does not override merging_from_left into an intersection crossing_from_left.
    sideways_cross = bool(
        (pm.get("A", 0.0) >= 0.40 and pm.get("A", 0.0) >= pm.get("B", 0.0) + 0.08)
        or (max_side >= 0.55 and (roads is None or inter_p >= 0.25))
    )
    ws_attr = [w * (1.0 + 4.0 * m.get("A", 0.0)) for w, m in zip(ws, pm_list)] if sideways_cross else ws
    pp, pt, pc = _weighted_avg(pp, ws), _weighted_avg(pt, ws_attr), _weighted_avg(pc, ws_attr)
    l2r, r2l = video_events.lateral_entry_flow(video, t_crash)
    pp_eff = dict(pp)
    pp_eff["E"] = 0.5 * pp.get("E", 0.0)
    p_lat = pp_eff["B"] + pp_eff["C"]
    if p_lat >= max(pp_eff["A"], pp_eff["D"], pp_eff["E"]):
        if l2r > 1.8 * r2l and l2r > 25.0:
            pos = "left"
        elif r2l > 1.8 * l2r and r2l > 25.0:
            pos = "right"
        else:
            pos = "left" if pp_eff["B"] >= pp_eff["C"] else "right"
    else:
        pos = POS_KEYS[max(("A", "D", "E"), key=lambda k: pp_eff[k])]
    crossing = bool((roads and roads.get("intersection", 0) >= 0.55) or sideways_cross)
    approach = {"ahead": "ahead", "oncoming": "oncoming", "from_behind": "from_behind",
                "left": "crossing_from_left" if crossing else "merging_from_left",
                "right": "crossing_from_right" if crossing else "merging_from_right"}[pos]
    typ = TYPE_KEYS[max(pt, key=pt.get)]
    col = COLOR_KEYS.get(max(pc, key=pc.get))
    parts = infer_contact_parts(approach, ego_involved=True)
    probs = {"position": {POS_KEYS[k]: round(v, 2) for k, v in pp.items()},
             "type": {TYPE_KEYS[k]: round(v, 2) for k, v in pt.items()},
             "color": {COLOR_KEYS.get(k, "other"): round(v, 2) for k, v in pc.items()},
             "maneuver": {MANEUVER_KEYS[k]: round(v, 2) for k, v in pm.items()},
             "entry_flow": {"left_to_right": round(l2r, 1), "right_to_left": round(r2l, 1)}}
    try:
        from agents.stages.stage1_perception.contact_analysis import zones_compatible
        if not pe_list or not po_list:
            for t in times[-2:]:
                fr = video_events.grab_frames(video, [t], width=width)
                if not fr:
                    continue
                pe_list.append(llm_backend.choice_probabilities(EGO_PART_Q, fr, "ABCDEF"))
                po_list.append(llm_backend.choice_probabilities(OTHER_PART_Q, fr, "ABCDEF"))
        if pe_list and po_list:
            pe, po = _avg(pe_list), _avg(po_list)
            probs["ego_part"] = {PART_KEYS[k]: round(v, 2) for k, v in pe.items()}
            probs["other_part"] = {PART_KEYS[k]: round(v, 2) for k, v in po.items()}
            for who, pdict in (("ego", pe), ("c1", po)):
                top_k = max(pdict, key=pdict.get)
                if pdict[top_k] >= 0.55 and zones_compatible(PART_KEYS[top_k], parts[who]):
                    parts[who] = PART_KEYS[top_k]
    except Exception:
        pass
    word = {"merging_from_left": "changes from the left lane into the lane of", "merging_from_right": "changes from the right lane into the lane of"}
    crash = {"collision": True, "ego_involved": True,
             "first_vehicle": {"type": typ, "color": col, "approach": approach, "speed": "slow"}, "second_vehicle": None,
             "contact_parts": parts,
             "probabilities": probs,
             "description": "a %s %s %s the ego vehicle (%s)" % (col or "", typ, word.get(approach, "meets"), approach)}
    return crash, None, times


# ----------------------------------------------------------------------------------------- phase 1 stage steps

def recognise_event(st):
    """What happened at the moment that stands out, if anything (event_evidence): sets st.event and the time of the event, or takes it back."""
    from agents.stages.stage1_perception import event_evidence, vehicle_classifier, vehicle_tracks, visual_odometry
    if st.t_crash is None:
        st.assume_crash = False
        return
    ts = time.time()
    hw = st.frame_hw_yolo or (540, 960)

    def types_of(ids):
        tracks = []
        for i in ids:
            obs = st.raw_all[i]
            names = [vehicle_tracks.COCO_TO_VTYPE.get(int(o.get("cls", 2)), "car") for o in obs]
            if max(set(names), key=names.count) in ("truck", "bus"):        # a pickup is a truck for the detector, but half as high
                tracks.append({"id": i, "type": "truck", "frames": obs, "n_obs": len(obs), "coco_counts": {n: names.count(n) for n in set(names)}})
        vehicle_classifier.classify_all_tracks(tracks, video=st.video, crops_map=st.crops_map, frame_hw=hw)
        st.size_types.update({t["id"]: t["type"] for t in tracks})
        return dict(st.size_types)

    def pan_of(t0, t1):
        boxes = [(o["t"], o["box"]) for obs in (st.raw_all or {}).values() for o in obs if t0 - 0.2 <= o["t"] <= t1 + 0.2]
        return visual_odometry.camera_turn(st.video, t0, t1, hw[1], (0.30 * hw[0], 0.55 * hw[0]),
                                           lambda t: [b for q, b in boxes if abs(q - t) < 0.08])
    st.event = event_evidence.recognise(st.video, st.dur, st.t_crash, st.crash_score, st.raw_all, hw, contact=st.contact_score,
                                        types_of=types_of, pan_of=pan_of, others=st.other_moments)
    _save(st.event, os.path.join(st.out, "event_evidence.json"))
    log("event: %s%s at %.1f s: %s" % (st.event["type"], " with " + st.event["with"] if st.event["with"] else "", st.event["time_s"], st.event["why"]))
    if st.event["type"] == "none":
        st.t_crash, st.assume_crash = None, False
    else:
        st.t_crash = st.event["time_s"]
    st.t_stages["event"] = time.time() - ts


def _seen_vehicle(st, ids, t):
    """{"type", "color", "approach", "distance_m", "track_id", "track_ids"} of a vehicle of the event that was followed as raw tracks `ids`."""
    from agents.stages.stage1_perception import event_evidence, vehicle_classifier
    raw = {i: st.raw_all[i] for i in ids}
    bs = event_evidence.bodies(raw, st.frame_hw_yolo)
    names = []
    best = max(ids, key=lambda i: len(raw[i]))
    track = {"id": best, "type": bs[best]["type"], "frames": raw[best], "n_obs": len(raw[best])}
    vehicle_classifier.classify_all_tracks([track], video=st.video, crops_map=st.crops_map, frame_hw=st.frame_hw_yolo)
    for o in sorted((o for i in ids for o in raw[i]), key=lambda o: -(o["box"][3] - o["box"][1]))[:15]:
        if o.get("color"):
            names.append(o["color"])
    bs = event_evidence.bodies(raw, st.frame_hw_yolo, types={i: track["type"] for i in ids})
    rows = sorted((q, x, z) for i in ids for q, x, z in zip(bs[i]["t"], bs[i]["x"], bs[i]["z"]) if t - 8.0 <= q <= t + 0.3) or [(t, 0.0, 15.0)]
    x0, x1 = rows[0][1], rows[-1][1]
    side = "left" if x0 < -1.8 else ("right" if x0 > 1.8 else None)
    moved_in = side and (x1 - x0) * (1.0 if side == "left" else -1.0) > 2.0
    approach = "merging_from_%s" % side if moved_in else ("ahead_%s" % side if side else "ahead_driving")
    return {"type": track["type"], "type_confidence": track.get("type_confidence"), "approach": approach, "speed": "fast",
            "color": track.get("color") or (max(set(names), key=names.count) if names else None),
            "distance_m": round(max(float(rows[0][2]), 5.0), 1), "track_id": int(best), "track_ids": [int(i) for i in ids]}

def track_vehicles_3d(st):
    """Crash-anchored backward 3D vehicle tracking and sightline occluders."""
    from agents.stages.stage1_perception import vehicle_tracker
    # Step 6: Crash-anchored backward vehicle tracking & occlusion detection
    st.tracked = None
    if st.assume_crash and st.t_crash is not None:
        log("tracking 3D vehicle positions and sightline occluders around the crash moment")
        ts_tr = time.time()
        ego_spd_est = 0.0 if st.spec["ego"]["behavior"] == "stopped" else (ego_speed_near(st.caps, st.t_crash) or st.spec["ego"]["speed_kmh"])
        st.tracked = vehicle_tracker.analyze_video(
            st.video, st.t_crash, st.dur, roads=st.roads, ego_motion=st.ego_motion, edges=st.edges,
            yellow_left=st.yellow_left, yellow_px=st.yellow_px, ego_speed_kmh=ego_spd_est,
            raw_tracks=st.active_raw, frame_hw=st.frame_hw_yolo, crops_map=st.crops_map,
            pair=(st.event or {}).get("with") == "vehicle",
        )
        ids = (st.event or {}).get("ids") or []
        own_pair = st.tracked and st.tracked.get("second_vehicle") and st.tracked.get("ego_involved") is False
        if st.tracked and st.event and st.event["with"] != "ego" and ids and not own_pair:
            seen = [_seen_vehicle(st, i, st.t_crash) for i in ids]
            used = {j for i in ids for j in i}
            st.tracked.update({"ego_involved": False, "first_vehicle": seen[0], "second_vehicle": seen[1] if len(seen) > 1 else None,
                               "from_evidence": True,
                               "background_actors": [a for a in st.tracked["background_actors"] if a.get("track_id") not in used]})
        st.t_stages["vehicle_tracker"] = time.time() - ts_tr
        _save(st.tracked, os.path.join(st.out, "tracked_vehicles.json"))


def analyse_crash(st):
    """Analyse the VFR frames around the crash moment, merged with the 3D tracker; saves crash_window.json."""
    from agents.stages.stage1_perception.vehicle_types import merge_vehicle_type
    log("analysing VFR frames around the crash moment")
    ts = time.time()
    met = (st.event or {}).get("with") or "ego"
    if st.tracked and st.tracked.get("from_evidence"):
        one, two = st.tracked["first_vehicle"], st.tracked["second_vehicle"]
        st.crash = {"collision": st.event["type"] == "collision", "ego_involved": False, "with": met, "first_vehicle": one, "second_vehicle": two,
                    "description": "a %s %s %s" % (one.get("color") or "", one["type"], "hits the side of the road" if two is None
                                                   else "and a %s %s" % (two.get("color") or "", two["type"]))}
        st.cerr = None
        _save({"t_crash": st.t_crash, "found_by": st.how, "frame_times": [], "vfr_count": len(st.vfr_times), "answer": st.crash, "error": None},
              os.path.join(st.out, "crash_window.json"))
        return
    st.crash, st.cerr, ctimes = analyse_crash_window(st.video, st.t_crash, st.dur, roads=st.roads)
    st.t_stages["crash_window"] = time.time() - ts
    if st.crash and st.event:
        st.crash["collision"] = st.event["type"] == "collision"
    if st.crash and st.tracked:
        if st.tracked.get("ego_involved") is False and st.tracked.get("second_vehicle"):
            st.crash = dict(st.crash)
            st.crash["ego_involved"] = False
            fv = dict(st.crash.get("first_vehicle") or {})
            fv.update({k: v for k, v in (st.tracked.get("first_vehicle") or {}).items() if v is not None})
            st.crash["first_vehicle"] = fv
            st.crash["second_vehicle"] = dict(st.tracked["second_vehicle"])
            st.crash["description"] = "third-party collision between %s and %s" % (
                fv.get("approach", "crossing"), st.crash["second_vehicle"].get("approach", "driving"))
        elif st.tracked.get("first_vehicle"):
            tfv = st.tracked["first_vehicle"]
            fv_merged = dict(st.crash["first_vehicle"])
            if tfv.get("track_id") is not None:
                fv_merged["track_id"] = tfv["track_id"]
            if tfv.get("distance_m"):
                fv_merged["distance_m"] = tfv["distance_m"]
            if (not (not at_junction(st.spec["road"]) and st.spec["road"].get("one_way"))
                    and tfv.get("approach") in ("crossing_from_left", "crossing_from_right")
                    and fv_merged.get("approach") in ("merging_from_left", "merging_from_right")):
                fv_merged["approach"] = tfv["approach"]
            # Merge zoomed crop classification for ALL approaches (not just crossing) without downgrading
            if tfv.get("type"):
                fv_merged["type"] = merge_vehicle_type(
                    fv_merged.get("type"), tfv["type"],
                    fv_merged.get("type_confidence") or 0.55, tfv.get("type_confidence") or 0.72,
                )
            if tfv.get("type_confidence") is not None:
                fv_merged["type_confidence"] = tfv["type_confidence"]
            if tfv.get("color") and (tfv.get("approach") in ("crossing_from_left", "crossing_from_right") or not fv_merged.get("color")):
                fv_merged["color"] = tfv["color"]
            st.crash["first_vehicle"] = fv_merged
    _save({"t_crash": st.t_crash, "found_by": st.how, "frame_times": ctimes, "vfr_count": len(st.vfr_times), "answer": st.crash, "error": st.cerr},
          os.path.join(st.out, "crash_window.json"))


def classify_scene_vehicles(st):
    """Vehicle classification of every measured track."""
    from agents.stages.stage1_perception import vehicle_classifier
    ts_cl = time.time()
    cam_d = st.scene.get("camera") or {}
    cam_hw = (int(cam_d.get("h") or (st.frame_hw_yolo[0] if st.frame_hw_yolo else 540)),
              int(cam_d.get("w") or (st.frame_hw_yolo[1] if st.frame_hw_yolo else 960)))
    vehicle_classifier.classify_all_tracks(
        st.scene["tracks"], video=st.video, crops_map=st.crops_map,
        frame_hw=cam_hw, use_vlm=bool(st.classify_all),
    )
    st.t_stages["vehicle_classify"] = time.time() - ts_cl
