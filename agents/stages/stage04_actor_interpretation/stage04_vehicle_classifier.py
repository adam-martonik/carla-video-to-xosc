"""
Multi-modal fine-grained vehicle type, emergency subtype, color, and view-angle classifier
for every tracked road user in a dashcam video.

Combines three complementary signals in a single Bayesian log-linear fusion:
  1. Visual crop classification via the local `/v1/systemone` decision model (vllm-d3-mini,
     one forward pass per crop, with automatic Qwen chat logprobs fallback).
  2. YOLO COCO class distribution accumulated across the track (keeping bus distinct from truck).
  3. Calibrated 3D physical bounding-box height/width likelihoods from `camera_geom.Camera`.

Gracefully degrades offline (no LLM server) using YOLO + 3D physical size + lower-panel HSV color.
"""
import math
import os

import cv2
import numpy as np

from agents.stages.stage04_actor_interpretation import stage04_llm_backend as llm_backend
from agents.stages.stage04_actor_interpretation.stage04_vehicle_types import EGO_TYPES, EMERGENCY_TYPES, TYPE_SPECS, canonical_type, merge_vehicle_type, spec_for

BASE_VEHICLE_CLASSES = (
    "car",
    "hatchback",
    "suv",
    "pickup",
    "van",
    "truck",
    "bus",
    "motorcycle",
    "bike",
)

VTYPE_CHOICE_KEYS = {
    "A": "car",
    "B": "hatchback",
    "C": "suv",
    "D": "pickup",
    "E": "van",
    "F": "truck",
    "G": "bus",
    "H": "motorcycle",
    "I": "bike",
}

EMERGENCY_CHOICE_KEYS = {
    "A": "none",
    "B": "police",
    "C": "ambulance",
    "D": "firetruck",
}

COLOR_CHOICE_KEYS = {
    "A": "white",
    "B": "black",
    "C": "silver",
    "D": "gray",
    "E": "red",
    "F": "blue",
    "G": "green",
    "H": "brown",
    "I": "yellow",
    "J": "orange",
}

VIEW_CHOICE_KEYS = {
    "A": "rear",
    "B": "front",
    "C": "side_left",
    "D": "side_right",
    "E": "rear_left",
    "F": "rear_right",
    "G": "front_left",
    "H": "front_right",
}

CROP_DECISION_QS = {
    "vtype": {
        "type": "choice",
        "instructions": "Classify the exact body type of the vehicle shown in this cropped dashcam image.",
        "criteria": {
            "A": "sedan or coupe (low 4-door passenger car with a rear trunk)",
            "B": "hatchback or small compact car (short flat rear hatch)",
            "C": "SUV or crossover (tall 4-door sport-utility body, enclosed rear, no open cargo bed)",
            "D": "pickup truck (cab with an open rear cargo bed)",
            "E": "van or minivan (tall boxy body, sliding-door minivan or panel/cargo van)",
            "F": "large truck or semi-truck (box truck, flatbed, commercial lorry, or tractor-trailer)",
            "G": "bus (city transit bus, school bus, or passenger coach)",
            "H": "motorcycle or scooter",
            "I": "bicycle",
        },
    },
    "emergency": {
        "type": "choice",
        "instructions": "Is this vehicle a clearly marked emergency vehicle with emergency livery or lightbar?",
        "criteria": {
            "A": "ordinary civilian or commercial vehicle (not an emergency vehicle)",
            "B": "police car (roof lightbar or clear police markings)",
            "C": "ambulance (medical emergency markings and roof lights)",
            "D": "fire truck (red fire engine with ladders or fire equipment)",
        },
    },
    "color": {
        "type": "choice",
        "instructions": "What is the main body paint colour of this vehicle (ignore dark windows)?",
        "criteria": {
            "A": "white",
            "B": "black",
            "C": "silver",
            "D": "gray",
            "E": "red",
            "F": "blue",
            "G": "green",
            "H": "brown",
            "I": "yellow",
            "J": "orange",
        },
    },
    "view": {
        "type": "choice",
        "instructions": "Which side/3D orientation of the vehicle faces the camera?",
        "criteria": {
            "A": "directly rear (taillights and rear bumper facing camera, driving away)",
            "B": "directly front (headlights and grille facing camera, oncoming)",
            "C": "left side profile (moving right-to-left across camera)",
            "D": "right side profile (moving left-to-right across camera)",
            "E": "rear-left three-quarter view (angled left, driving away)",
            "F": "rear-right three-quarter view (angled right, driving away)",
            "G": "front-left three-quarter view (angled left, approaching)",
            "H": "front-right three-quarter view (angled right, approaching)",
        },
    },
}

# Soft likelihood distributions mapping each coarse COCO vehicle class onto BASE_VEHICLE_CLASSES.
# Notice COCO 'car' stays broad across sedan/hatchback/suv/van/pickup so visual + 3D cues decide cleanly.
_COCO_LIKELIHOOD = {
    "car":        {"car": 0.30, "hatchback": 0.20, "suv": 0.26, "van": 0.12, "pickup": 0.09, "truck": 0.015, "bus": 0.005, "motorcycle": 0.005, "bike": 0.005},
    "truck":      {"truck": 0.42, "pickup": 0.26, "van": 0.17, "bus": 0.08, "suv": 0.04, "car": 0.015, "hatchback": 0.005, "motorcycle": 0.005, "bike": 0.005},
    "bus":        {"bus": 0.72, "truck": 0.18, "van": 0.06, "suv": 0.015, "pickup": 0.01, "car": 0.005, "hatchback": 0.004, "motorcycle": 0.003, "bike": 0.003},
    "motorcycle": {"motorcycle": 0.84, "bike": 0.12, "car": 0.008, "hatchback": 0.007, "suv": 0.006, "pickup": 0.005, "van": 0.005, "truck": 0.005, "bus": 0.004},
    "bike":       {"bike": 0.84, "motorcycle": 0.12, "car": 0.008, "hatchback": 0.007, "suv": 0.006, "pickup": 0.005, "van": 0.005, "truck": 0.005, "bus": 0.004},
}

_EMERGENCY_COMPAT = {
    "police":    frozenset({"car", "hatchback", "suv", "pickup", "van"}),
    "ambulance": frozenset({"van", "truck", "suv", "pickup"}),
    "firetruck": frozenset({"truck", "bus", "van"}),
}

EMERGENCY_MIN_PROB = 0.72
MIN_CROP_W = 26.0
MIN_CROP_H = 20.0
DEFAULT_MAX_VLM_TRACKS = int(os.environ.get("AS_MAX_CLASSIFY_TRACKS", "28"))


def yolo_class_prior(coco_counts):
    """Turn a track's COCO class vote counts into a normalized prior over BASE_VEHICLE_CLASSES."""
    acc = {c: 0.0 for c in BASE_VEHICLE_CLASSES}
    tot = 0.0
    for k, cnt in (coco_counts or {}).items():
        w = float(cnt or 0.0)
        if w <= 0.0:
            continue
        ck = canonical_type(k, "car")
        row = _COCO_LIKELIHOOD.get(ck)
        if row is None:
            # Fine subtype already known
            if ck in acc:
                acc[ck] += 0.85 * w
                rem = 0.15 * w / max(len(BASE_VEHICLE_CLASSES) - 1, 1)
                for c in BASE_VEHICLE_CLASSES:
                    if c != ck:
                        acc[c] += rem
            else:
                row = _COCO_LIKELIHOOD["car"]
        if row is not None:
            for c, p in row.items():
                acc[c] += w * p
        tot += w
    if tot <= 0.0:
        return dict(_COCO_LIKELIHOOD["car"])
    s = sum(acc.values()) or 1.0
    return {c: acc[c] / s for c in BASE_VEHICLE_CLASSES}


def geometry_likelihood(phys_height_m=None, phys_width_m=None, orientation=None):
    """Gaussian physical-size likelihood over BASE_VEHICLE_CLASSES from calibrated 3D height & width.
    Returns None when no usable physical dimension is available."""
    has_h = phys_height_m is not None and 0.7 <= float(phys_height_m) <= 4.6
    has_w = (
        phys_width_m is not None
        and 0.35 <= float(phys_width_m) <= 3.6
        and orientation not in ("side_left", "side_right")
    )
    if not has_h and not has_w:
        return None
    out = {}
    for c in BASE_VEHICLE_CLASSES:
        sp = TYPE_SPECS[c]
        like = 1.0
        if has_h:
            mu_h = float(sp["height_m"])
            sig_h = max(float(sp["height_std_m"]), 0.22)
            zh = (float(phys_height_m) - mu_h) / sig_h
            like *= max(0.02, math.exp(-0.5 * zh * zh))
        if has_w:
            mu_w = float(sp["width_m"])
            sig_w = max(0.32, 0.22 * mu_w)
            zw = (float(phys_width_m) - mu_w) / sig_w
            like *= max(0.05, math.exp(-0.5 * zw * zw))
        out[c] = like
    s = sum(out.values()) or 1.0
    return {c: out[c] / s for c in BASE_VEHICLE_CLASSES}


def fuse_track_type(vlm_type_probs=None, coco_counts=None, phys_height_m=None, phys_width_m=None,
                    emergency_probs=None, orientation=None):
    """Fuse VLM crop probabilities + YOLO COCO prior + 3D physical size likelihood into
    `(best_type, confidence, probs_dict)`."""
    eps = 1e-4
    p_yolo = yolo_class_prior(coco_counts)
    p_geom = geometry_likelihood(phys_height_m, phys_width_m, orientation=orientation)

    has_vlm = isinstance(vlm_type_probs, dict) and bool(vlm_type_probs)
    # Normalize VLM probs onto BASE_VEHICLE_CLASSES
    p_vlm = None
    if has_vlm:
        raw_v = {c: max(0.0, float(vlm_type_probs.get(c, 0.0))) for c in BASE_VEHICLE_CLASSES}
        sv = sum(raw_v.values())
        if sv > 0.0:
            p_vlm = {c: raw_v[c] / sv for c in BASE_VEHICLE_CLASSES}

    log_scores = {}
    for c in BASE_VEHICLE_CLASSES:
        if p_vlm is not None:
            ls = 1.0 * math.log(p_vlm[c] + eps) + 0.45 * math.log(p_yolo[c] + eps)
            if p_geom is not None:
                ls += 0.55 * math.log(p_geom[c] + eps)
        else:
            ls = 1.0 * math.log(p_yolo[c] + eps)
            if p_geom is not None:
                ls += 0.65 * math.log(p_geom[c] + eps)
        log_scores[c] = ls

    m = max(log_scores.values())
    exps = {c: math.exp(v - m) for c, v in log_scores.items()}
    tot = sum(exps.values()) or 1.0
    probs = {c: exps[c] / tot for c in BASE_VEHICLE_CLASSES}
    best_type = max(probs, key=probs.get)
    best_conf = float(probs[best_type])

    # Emergency subtype promotion only under strong visual confidence + body-class compatibility
    if isinstance(emergency_probs, dict) and emergency_probs:
        best_em = max(
            ((k, float(v)) for k, v in emergency_probs.items() if k in EMERGENCY_TYPES),
            key=lambda kv: kv[1],
            default=(None, 0.0),
        )
        em_cls, em_p = best_em
        if em_cls and em_p >= EMERGENCY_MIN_PROB and best_type in _EMERGENCY_COMPAT.get(em_cls, ()):
            probs[em_cls] = em_p
            best_type = em_cls
            best_conf = em_p

    top3 = dict(sorted(((k, round(float(v), 3)) for k, v in probs.items()), key=lambda kv: -kv[1])[:3])
    return best_type, round(best_conf, 3), top3


def classify_crop_rich(crop_jpg):
    """Evaluate (vtype_probs, emergency_probs, color_probs, view_probs) on one padded vehicle JPEG crop
    in a single `/v1/systemone` forward pass (or Qwen chat logprobs fallback)."""
    if not crop_jpg:
        return None
    try:
        ans = llm_backend.decide(
            CROP_DECISION_QS,
            images=[crop_jpg],
            state="A zoomed crop of a single road vehicle taken from a front dashcam frame.",
        )
    except Exception:
        return None
    if not isinstance(ans, dict):
        return None

    def _remap(raw_d, keymap):
        if not isinstance(raw_d, dict) or not raw_d:
            return None
        out = {}
        for k, v in raw_d.items():
            target = keymap.get(str(k).upper(), str(k).lower())
            out[target] = out.get(target, 0.0) + float(v or 0.0)
        s = sum(out.values())
        return {k: v / s for k, v in out.items()} if s > 0.0 else None

    return {
        "vtype": _remap(ans.get("vtype"), VTYPE_CHOICE_KEYS),
        "emergency": _remap(ans.get("emergency"), EMERGENCY_CHOICE_KEYS),
        "color": _remap(ans.get("color"), COLOR_CHOICE_KEYS),
        "view": _remap(ans.get("view"), VIEW_CHOICE_KEYS),
    }


def select_best_frame_obs(frames, frame_w, frame_h, k=2, min_dt=0.30):
    """Select up to `k` clearest unclipped observations from a track's `frames` list, spaced >= `min_dt` s."""
    if not frames:
        return []
    w = max(float(frame_w or 960.0), 1.0)
    h = max(float(frame_h or 540.0), 1.0)
    mx = max(6.0, 0.015 * w)
    my = max(4.0, 0.015 * h)

    def _score(f):
        b = f["box"]
        bw, bh = max(b[2] - b[0], 0.0), max(b[3] - b[1], 0.0)
        unclipped = 1 if (b[0] >= mx and b[2] <= w - mx and b[1] >= my and b[3] <= h - my and not f.get("clipped")) else 0
        # Slight bonus for moderate oblique/side aspect ratios (1.35..2.3) where SUV/pickup/van profiles show clearly
        ar = bw / max(bh, 1.0)
        view_bonus = 1.15 if 1.35 <= ar <= 2.4 else 1.0
        return (unclipped, bw * bh * (0.5 + 0.5 * float(f.get("conf", 0.5))) * view_bonus)

    ranked = sorted(frames, key=_score, reverse=True)
    picked = []
    for f in ranked:
        b = f["box"]
        if (b[2] - b[0]) < MIN_CROP_W or (b[3] - b[1]) < MIN_CROP_H:
            continue
        if all(abs(float(f["t"]) - float(p["t"])) >= min_dt for p in picked):
            picked.append(f)
            if len(picked) >= k:
                break
    if not picked and ranked:
        b = ranked[0]["box"]
        if (b[2] - b[0]) >= MIN_CROP_W and (b[3] - b[1]) >= MIN_CROP_H:
            picked = [ranked[0]]
    return picked


def extract_crops_single_pass(video, requests_by_track, ana_w, ana_h, pad_x=0.22, pad_y=0.18):
    """Decode `video` in ONE sequential pass to extract full-res padded JPEG crops for all requested
    `(track_id, obs)` pairs not already present in memory. Returns `{tid: [{"t", "box", "conf", "jpg"}]}`."""
    from agents.stages.stage04_actor_interpretation import stage04_lane_lines as lane_lines
    from agents.stages.stage04_actor_interpretation import stage04_vehicle_tracks as vehicle_tracks
    if not video or not requests_by_track or not os.path.exists(str(video)):
        return {}
    flat = []
    for tid, obs_list in requests_by_track.items():
        for o in obs_list:
            flat.append((float(o["t"]), int(tid), o))
    if not flat:
        return {}
    flat.sort(key=lambda x: x[0])
    crop = lane_lines._video_crop(video)
    cap = cv2.VideoCapture(video)
    out = {}
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cur_idx = -1
        cur_fr = None
        for t_req, tid, o in flat:
            target = max(0, int(round(t_req * fps)))
            if n_frames > 0:
                target = min(target, n_frames - 1)
            if target != cur_idx:
                if target < cur_idx or target - cur_idx > 45:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                    ok, fr = cap.read()
                    cur_idx = target if ok else -1
                else:
                    ok, fr = False, None
                    while cur_idx < target:
                        ok, fr = cap.read()
                        cur_idx += 1
                        if not ok:
                            break
                if ok and fr is not None:
                    if crop is not None:
                        fr = fr[crop[0]:crop[1], crop[2]:crop[3]]
                    cur_fr = fr
                else:
                    cur_fr = None
            if cur_fr is None:
                continue
            jpg = vehicle_tracks._extract_padded_crop_jpg(
                cur_fr, o["box"], ana_w, ana_h, pad_x=pad_x, pad_y=pad_y,
            )
            if jpg:
                out.setdefault(tid, []).append({
                    "t": round(t_req, 3),
                    "box": o["box"],
                    "conf": float(o.get("conf", 0.5)),
                    "jpg": jpg,
                })
    finally:
        cap.release()
    return out


def _weighted_merge_probs(dicts, weights):
    if not dicts:
        return None
    acc = {}
    tot_w = 0.0
    for d, w in zip(dicts, weights):
        if not d:
            continue
        ww = max(float(w), 1e-3)
        for k, v in d.items():
            acc[k] = acc.get(k, 0.0) + ww * float(v)
        tot_w += ww
    if tot_w <= 0.0 or not acc:
        return None
    s = sum(acc.values()) or 1.0
    return {k: v / s for k, v in acc.items()}


def _track_priority(tr):
    frames = tr.get("frames") or []
    max_area = max(((f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]) for f in frames), default=0.0)
    min_z = min((float(z) for z in (tr.get("z") or []) if z is not None), default=99.0)
    return (max_area, int(tr.get("n_obs", 0)), -min_z)


def classify_all_tracks(tracks, video=None, crops_map=None, frame_hw=None, use_vlm=True,
                        max_vlm_tracks=DEFAULT_MAX_VLM_TRACKS, crop_fn=None):
    """Assign fine-grained `type`, `type_confidence`, `type_probs`, `color`, and `orientation` to EVERY
    track in `tracks` (in-place, returning `tracks`).

    Uses pre-captured full-res crops in `crops_map` when available; otherwise extracts missing crops in a
    single sequential pass over `video`. When `use_vlm=False`, runs fast pure YOLO + 3D-geometry fusion.
    """
    if not tracks:
        return tracks
    ana_h, ana_w = frame_hw if frame_hw else (540, 960)
    clf_fn = crop_fn or classify_crop_rich
    crops_map = dict(crops_map or {})

    # Rank eligible vehicle tracks for VLM budget
    veh_tracks = [tr for tr in tracks if canonical_type(tr.get("type"), "car") != "pedestrian"]
    ranked_ids = [int(tr["id"]) for tr in sorted(veh_tracks, key=_track_priority, reverse=True)]
    vlm_allowed = set(ranked_ids[:max(0, int(max_vlm_tracks))]) if use_vlm else set()

    # Determine which VLM-eligible tracks still need crops decoded from video
    need_decode = {}
    for tr in veh_tracks:
        tid = int(tr["id"])
        if tid not in vlm_allowed:
            continue
        frames = tr.get("frames") or []
        max_w = max((f["box"][2] - f["box"][0] for f in frames), default=0.0)
        max_h = max((f["box"][3] - f["box"][1] for f in frames), default=0.0)
        if frames and (max_w < MIN_CROP_W or max_h < MIN_CROP_H):
            vlm_allowed.discard(tid)
            continue
        k_want = 2 if (max_w >= 70.0 or int(tr.get("n_obs", 0)) >= 10) else 1
        existing = crops_map.get(tid) or []
        if not existing and frames:
            picked = select_best_frame_obs(frames, ana_w, ana_h, k=k_want)
            if picked:
                need_decode[tid] = picked
        elif existing:
            # Keep top k_want crops already captured during tracking
            ordered = sorted(existing, key=lambda c: c.get("key", (0, 0.0)), reverse=True)
            crops_map[tid] = ordered[:k_want]

    if need_decode and video:
        decoded = extract_crops_single_pass(video, need_decode, ana_w, ana_h)
        for tid, lst in decoded.items():
            crops_map[tid] = lst

    for tr in tracks:
        tid = int(tr["id"])
        cur_t = canonical_type(tr.get("type"), "car")
        if cur_t == "pedestrian":
            tr["type"] = "pedestrian"
            tr["type_confidence"] = round(float(tr.get("type_confidence") or 0.75), 3)
            tr["type_probs"] = {"pedestrian": tr["type_confidence"]}
            continue

        coco_counts = tr.get("coco_counts") or {cur_t: max(int(tr.get("n_obs", 1)), 1)}
        vlm_vt, vlm_em, vlm_col, vlm_view = None, None, None, None

        if tid in vlm_allowed:
            c_list = crops_map.get(tid) or []
            vt_ds, em_ds, col_ds, view_ds, ws = [], [], [], [], []
            for c_item in c_list:
                jpg = c_item.get("jpg")
                if not jpg:
                    continue
                res = clf_fn(jpg)
                if not isinstance(res, dict):
                    continue
                b = c_item.get("box") or [0, 0, 40, 40]
                area_w = math.sqrt(max((b[2] - b[0]) * (b[3] - b[1]), 100.0))
                if res.get("vtype"):
                    vt_ds.append(res["vtype"])
                if res.get("emergency"):
                    em_ds.append(res["emergency"])
                if res.get("color"):
                    col_ds.append(res["color"])
                if res.get("view"):
                    view_ds.append(res["view"])
                ws.append(area_w * (0.5 + 0.5 * float(c_item.get("conf", 0.5))))
            if vt_ds:
                vlm_vt = _weighted_merge_probs(vt_ds, ws[:len(vt_ds)])
            if em_ds:
                vlm_em = _weighted_merge_probs(em_ds, ws[:len(em_ds)])
            if col_ds:
                vlm_col = _weighted_merge_probs(col_ds, ws[:len(col_ds)])
            if view_ds:
                vlm_view = _weighted_merge_probs(view_ds, ws[:len(view_ds)])

        orient = max(vlm_view, key=vlm_view.get) if vlm_view else None
        best_type, best_conf, top3 = fuse_track_type(
            vlm_type_probs=vlm_vt,
            coco_counts=coco_counts,
            phys_height_m=tr.get("phys_height_m"),
            phys_width_m=tr.get("phys_width_m"),
            emergency_probs=vlm_em,
            orientation=orient,
        )
        # Never downgrade an already fine-classified track if VLM was disabled/failed
        if vlm_vt is None:
            best_type = merge_vehicle_type(tr.get("type"), best_type, tr.get("type_confidence") or 0.5, best_conf)
        tr["type"] = best_type
        tr["type_confidence"] = best_conf
        tr["type_probs"] = top3
        # Normalize elevation_ratio uniformly using each passenger/light-utility vehicle's true height spec
        # so branch_climbs compares branch vs main-road cars on one consistent scale regardless of COCO label.
        if tr.get("phys_height_m") and best_type in ("car", "hatchback", "suv", "pickup", "police"):
            h_ref = float(spec_for(best_type)["height_m"])
            if h_ref > 0.5:
                tr["elev_ratio"] = round(float(tr["phys_height_m"]) / h_ref, 3)
        if orient:
            from agents.stages.stage04_actor_interpretation import stage04_vehicle_signals as vehicle_signals
            tr["orientation"] = orient
            oy = vehicle_signals.orientation_rel_yaw_deg(orient)
            if oy is not None:
                tr["orientation_yaw_deg"] = oy
        if vlm_col:
            top_c = max(vlm_col, key=vlm_col.get)
            if vlm_col[top_c] >= 0.35:
                tr["color"] = top_c
    return tracks


def estimate_ego_type(cam, hood_crop_jpg=None, use_vlm=False):
    """Estimate ego vehicle type from calibrated dashcam camera height `cam.H`
    (optionally corroborated by a visible hood crop via VLM)."""
    if cam is None:
        return "car"
    H = float(getattr(cam, "H", 1.35) or 1.35)
    if H <= 1.48:
        guess = "car"
    elif H <= 1.82:
        guess = "suv"
    elif H <= 2.18:
        guess = "van"
    else:
        guess = "truck"
    if use_vlm and hood_crop_jpg:
        try:
            ans = llm_backend.decide({
                "ego_type": {
                    "type": "choice",
                    "instructions": "Based on the camera height and visible hood/dashboard of the camera vehicle, what type of vehicle is the ego dashcam mounted in?",
                    "criteria": {
                        "A": "sedan or hatchback car (low view)",
                        "B": "SUV or crossover (medium height view)",
                        "C": "pickup truck (tall squared hood)",
                        "D": "van or delivery van (high flat cab view)",
                        "E": "large truck or semi-truck (very high cab view)",
                    },
                }
            }, images=[hood_crop_jpg], state="Front dashcam image from inside the ego vehicle.")
            probs = ans.get("ego_type") or {}
            if probs:
                kmap = {"A": "car", "B": "suv", "C": "pickup", "D": "van", "E": "truck"}
                top_k = max(probs, key=probs.get)
                if float(probs[top_k]) >= 0.60 and kmap.get(top_k) in EGO_TYPES:
                    guess = kmap[top_k]
        except Exception:
            pass
    return guess if guess in EGO_TYPES else "car"
