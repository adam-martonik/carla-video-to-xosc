"""Grounded 2D-to-3D multi-frame vehicle detection, backward crash-anchored tracking, and occlusion identification."""
import json
import math
import re

from agents.stages.stage1_perception import llm_backend
from agents.stages.stage1_perception import video_events
from agents.stages.stage1_perception.vehicle_types import COCO_TO_VTYPE as _COCO_TO_VTYPE, canonical_type, merge_vehicle_type, spec_for

DET_PROMPT = (
    "Locate up to 6 closest, clearly visible vehicles (car, hatchback, suv, van, truck, pickup, bus, motorcycle) in this dashcam image. "
    "Ignore tiny distant dots on the horizon. "
    'Output ONLY a JSON list: [{"bbox_2d": [x1, y1, x2, y2], "label": "<color> <type>"}]'
)

OBJ_RE = re.compile(
    r'\{\s*"bbox_2d"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]'
    r'\s*,\s*"label"\s*:\s*"([^"]+)"\s*\}'
)

CROP_TYPE_Q = (
    "What type of vehicle is shown in this cropped dashcam image?\n"
    "A) car (sedan or coupe)\nB) SUV or crossover\nC) pickup truck\nD) van or minivan\n"
    "E) large truck or semi\nF) motorcycle\nG) bicycle\nH) bus\nI) hatchback or compact car"
)
# Keep A..G keys backward-compatible while promoting C=pickup, H=bus, I=hatchback
CROP_TYPE_KEYS = {
    "A": "car", "B": "suv", "C": "pickup", "D": "van",
    "E": "truck", "F": "motorcycle", "G": "bike", "H": "bus", "I": "hatchback",
}
CROP_COLOR_Q = (
    "What colour is the vehicle shown in this cropped dashcam image?\n"
    "A) white\nB) black\nC) silver\nD) gray\nE) red\nF) blue\nG) brown\nH) green\nI) yellow\nJ) orange"
)
CROP_COLOR_KEYS = {
    "A": "white", "B": "black", "C": "silver", "D": "gray",
    "E": "red", "F": "blue", "G": "brown", "H": "green", "I": "yellow", "J": "orange",
}

_COLORS = ("white", "black", "silver", "gray", "grey", "red", "blue", "green", "brown", "tan", "beige", "gold", "maroon", "yellow", "orange")
_TYPES = (
    ("firetruck", "firetruck"), ("fire truck", "firetruck"), ("fire engine", "firetruck"),
    ("ambulance", "ambulance"),
    ("police", "police"), ("cop car", "police"), ("patrol car", "police"),
    ("motorcycle", "motorcycle"), ("motorbike", "motorcycle"), ("scooter", "motorcycle"),
    ("bicycle", "bike"), ("bike", "bike"),
    ("school bus", "bus"), ("transit bus", "bus"), ("bus", "bus"), ("coach", "bus"),
    ("pickup", "pickup"),
    ("minivan", "van"), ("cargo van", "van"), ("van", "van"),
    ("semi", "truck"), ("lorry", "truck"), ("box truck", "truck"), ("truck", "truck"),
    ("suv", "suv"), ("crossover", "suv"), ("jeep", "suv"),
    ("hatchback", "hatchback"), ("compact", "hatchback"),
    ("sedan", "car"), ("coupe", "car"), ("taxi", "car"), ("car", "car"),
)


def parse_vehicle_label(label):
    """Map free-text label like 'brown van' or 'white police car' -> (color, canonical_type)."""
    low = " " + str(label or "").lower() + " "
    color = None
    for c in _COLORS:
        if re.search(r'\b' + re.escape(c) + r'\b', low):
            color = "gray" if c == "grey" else c
            break
    vtype = "car"
    for tok, canon in _TYPES:
        if re.search(r'\b' + re.escape(tok) + r'\b', low):
            vtype = canon
            break
    return color, vtype


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1e-6)


def _h_gap(a, b):
    if a[2] < b[0]:
        return b[0] - a[2]
    if b[2] < a[0]:
        return a[0] - b[2]
    return 0.0


def _v_overlap(a, b):
    return max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def project_box_3d(box, w, h, vtype):
    """Project 2D bounding box [x1, y1, x2, y2] in cropped active image -> (X_right_m, Z_ahead_m)."""
    x1, y1, x2, y2 = box
    bh = max(y2 - y1, 12.0)
    f = 0.85 * w
    yh = 0.45 * h
    hv = float(spec_for(vtype)["height_m"])
    zh = f * hv / bh
    zg = f * 1.35 / max(y2 - yh, 0.04 * h)
    z = max(3.0, min(70.0, 0.55 * zh + 0.45 * zg))
    xc = 0.5 * (x1 + x2)
    x = ((xc - 0.5 * w) / f) * z
    return round(x, 2), round(z, 2)


def _iter_raw_detections(txt):
    """Extract (x1, y1, x2, y2, label) tuples from a JSON list reply, falling back to regex on partial output."""
    m = re.search(r"\[.*\]", txt or "", re.DOTALL)
    if m:
        try:
            items = json.loads(m.group(0))
            if isinstance(items, list):
                parsed = []
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    bb = it.get("bbox_2d") or it.get("bbox")
                    lbl = it.get("label")
                    if isinstance(bb, (list, tuple)) and len(bb) == 4 and lbl is not None:
                        parsed.append((float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]), str(lbl)))
                if parsed:
                    return parsed
        except (ValueError, TypeError):
            pass
    return [(float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)), m.group(5))
            for m in OBJ_RE.finditer(txt or "")]


def _detect_with_image(video, t, width=896, think=False):
    import cv2
    import numpy as np

    raws = video_events.grab_frames(video, [t], width=width)
    if not raws:
        return [], (width, int(round(width * 9 / 16))), None
    arr = np.frombuffer(raws[0], np.uint8)
    im = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
    if im is None:
        return [], (width, int(round(width * 9 / 16))), None
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    y0, y1 = video_events.active_row_bounds(g)
    im = im[y0:y1, :]
    h, w = im.shape[:2]
    jpg = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
    txt = llm_backend.chat(DET_PROMPT, images=[jpg], json_mode=False, max_tokens=1536 if think else 400, temperature=0.0, think=think)
    dets = []
    for x1, ya, x2, yb, raw_label in _iter_raw_detections(txt):
        # Qwen3-VL / Qwen3.5 always emit normalized [0, 1000] coordinates.
        x1, x2 = x1 * w / 1000.0, x2 * w / 1000.0
        ya, yb = ya * h / 1000.0, yb * h / 1000.0
        if x1 > x2:
            x1, x2 = x2, x1
        if ya > yb:
            ya, yb = yb, ya
        x1, x2 = max(0.0, min(float(w), x1)), max(0.0, min(float(w), x2))
        ya, yb = max(0.0, min(float(h), ya)), max(0.0, min(float(h), yb))
        bw, bh = x2 - x1, yb - ya
        if bw < 22.0 or bh < 18.0 or bw > 0.95 * w or bh > 0.95 * h:
            continue
        box = [round(x1, 1), round(ya, 1), round(x2, 1), round(yb, 1)]
        if any(_iou(box, d["box"]) > 0.55 for d in dets):
            continue
        color, vtype = parse_vehicle_label(raw_label)
        x_m, z_m = project_box_3d(box, w, h, vtype)
        dets.append({
            "t": float(t),
            "box": box,
            "label": raw_label.strip(),
            "type": vtype,
            "color": color,
            "X": x_m,
            "Z": z_m,
            "ar": round(bw / bh, 2),
        })
    return dets, (w, h), im


def detect_frame_vehicles(video, t, width=896, think=False):
    """Detect and project vehicles in one frame at time t. Returns (detections, (w, h))."""
    dets, size, _ = _detect_with_image(video, t, width=width, think=think)
    return dets, size


def classify_crop_probs(im, box):
    """Zoomed classification on a vehicle crop returning (type_probs, color_probs) dicts via one batched decision call."""
    if im is None or box is None:
        return None, None
    import cv2

    h, w = im.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    pad_x, pad_y = 0.22 * bw, 0.18 * bh
    x1 = max(0, int(math.floor(box[0] - pad_x)))
    y1 = max(0, int(math.floor(box[1] - pad_y)))
    x2 = min(w, int(math.ceil(box[2] + pad_x)))
    y2 = min(h, int(math.ceil(box[3] + pad_y)))
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None, None
    jpg = cv2.imencode(".jpg", im[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    pt, pc = None, None
    if llm_backend.can_batch_decisions():
        try:
            ans = llm_backend.decide({
                "vtype": {
                    "type": "choice",
                    "instructions": "What type of vehicle is shown in this cropped dashcam image?",
                    "criteria": {
                        "A": "car (sedan or coupe)", "B": "SUV or crossover", "C": "pickup truck (open rear bed)",
                        "D": "van or minivan (tall boxy rear/body)", "E": "large truck or semi", "F": "motorcycle",
                        "G": "bicycle", "H": "bus (transit or school bus)", "I": "hatchback or small compact car",
                    },
                },
                "color": {
                    "type": "choice",
                    "instructions": "What colour is the vehicle shown in this cropped dashcam image?",
                    "criteria": {
                        "A": "white", "B": "black", "C": "silver", "D": "gray",
                        "E": "red", "F": "blue", "G": "brown", "H": "green", "I": "yellow", "J": "orange",
                    },
                },
            }, images=[jpg], state="A zoomed crop of a single vehicle from a dashcam frame.")
            pt = ans.get("vtype") or None
            pc = ans.get("color") or None
            return pt, pc
        except Exception:
            pass
    try:
        pt = llm_backend.choice_probabilities(CROP_TYPE_Q, [jpg], "ABCDEFGHI")
    except Exception:
        pass
    try:
        pc = llm_backend.choice_probabilities(CROP_COLOR_Q, [jpg], "ABCDEFGHIJ")
    except Exception:
        pass
    return pt, pc


def classify_crop(im, box):
    """Zoomed classification on a vehicle crop to refine (type, color) via one batched decision call."""
    pt, pc = classify_crop_probs(im, box)
    vtype = CROP_TYPE_KEYS[max(pt, key=pt.get)] if pt else None
    color = CROP_COLOR_KEYS[max(pc, key=pc.get)] if pc else None
    return vtype, color


def _select_best_crop_obs(tr, t_lo, t_hi, frame_w, k=2):
    """Select up to `k` clearest observations of track `tr` in [t_lo, t_hi], preferring full unclipped boxes
    (not cut off by the left/right frame edge) and largest pixel area, spaced >= 0.15 s apart."""
    cands = [o for o in tr["obs"] if t_lo <= o["t"] <= t_hi]
    if not cands:
        cands = list(tr["obs"])
    w = max(float(frame_w or 640.0), 1.0)
    margin = max(6.0, 0.015 * w)

    def _key(o):
        b = o["box"]
        area = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)
        unclipped = 1 if (b[0] >= margin and b[2] <= w - margin) else 0
        return (unclipped, area)

    ranked = sorted(cands, key=_key, reverse=True)
    picked = []
    for o in ranked:
        if all(abs(o["t"] - p["t"]) >= 0.15 for p in picked):
            picked.append(o)
            if len(picked) >= k:
                break
    return picked or ranked[:1]


def _classify_track_multi(tr, obs_list, crop_classifier=None, crop_probs_classifier=None):
    """Classify a track across `obs_list` by averaging probability distributions when `crop_probs_classifier` is
    available, else falling back to `crop_classifier(tr, obs_list[0])`."""
    if not obs_list:
        return None, None
    if crop_probs_classifier is not None:
        acc_t, acc_c = {}, {}
        nt = nc = 0
        for o in obs_list:
            pt, pc = crop_probs_classifier(tr, o)
            if pt:
                for k, v in pt.items():
                    acc_t[k] = acc_t.get(k, 0.0) + float(v)
                nt += 1
            if pc:
                for k, v in pc.items():
                    acc_c[k] = acc_c.get(k, 0.0) + float(v)
                nc += 1
        vt = CROP_TYPE_KEYS[max(acc_t, key=acc_t.get)] if (nt and acc_t) else None
        col = CROP_COLOR_KEYS[max(acc_c, key=acc_c.get)] if (nc and acc_c) else None
        return vt, col
    if crop_classifier is not None:
        return crop_classifier(tr, obs_list[0])
    return None, None


def _mode_vote(items, weights=None):
    counts = {}
    for idx, val in enumerate(items):
        if val:
            w = weights[idx] if weights else 1.0
            counts[val] = counts.get(val, 0.0) + w
    return max(counts, key=counts.get) if counts else None


def _median(vals):
    s = sorted(vals)
    return s[len(s) // 2] if s else 0.0


def _summarize_track(tid, obs):
    xs = [o["X"] for o in obs]
    zs = [o["Z"] for o in obs]
    ars = [o["ar"] for o in obs]
    d_x = obs[-1]["X"] - obs[0]["X"]
    d_z = obs[-1]["Z"] - obs[0]["Z"]
    max_ar = max(ars)
    min_z = min(zs)
    max_bw = max(o["box"][2] - o["box"][0] for o in obs)
    weights = [min(o["ar"], 3.0) for o in obs]
    c_dir = None
    if len(obs) >= 2 and min_z <= 16.0 and max_ar >= 1.75:
        if d_x >= 1.8:
            c_dir = "left"
        elif d_x <= -1.8:
            c_dir = "right"
    return {
        "id": tid,
        "type": _mode_vote([o["type"] for o in obs], weights) or "car",
        "color": _mode_vote([o["color"] for o in obs], weights),
        "n_frames": len(obs),
        "first_t": obs[0]["t"],
        "last_t": obs[-1]["t"],
        "min_Z": round(min_z, 2),
        "med_Z": round(_median(zs), 2),
        "med_X": round(_median(xs), 2),
        "first_X": obs[0]["X"],
        "last_X": obs[-1]["X"],
        "dX": round(d_x, 2),
        "dZ": round(d_z, 2),
        "max_ar": round(max_ar, 2),
        "max_box_w": round(max_bw, 1),
        "crossing_dir": c_dir,
        "stationary": bool(
            len(obs) >= 2
            and abs(d_z) < 2.5
            and (abs(d_x) < 1.0 or (max(obs[-1]["t"] - obs[0]["t"], 1e-3) >= 1.5 and abs(d_x) < 2.2 and abs(d_z) / max(obs[-1]["t"] - obs[0]["t"], 1e-3) < 0.6))
        ),
        "obs": obs,
    }


def build_tracks(frame_dets, frame_w):
    """Link per-frame detections [(t, dets), ...] into persistent multi-frame vehicle tracks."""
    tracks = []
    for t, dets in sorted(frame_dets, key=lambda kv: kv[0]):
        used_tracks = set()
        for d in dets:
            best_i, best_cost = None, 1e9
            for ti, tr in enumerate(tracks):
                if ti in used_tracks:
                    continue
                prev = tr[-1]
                if t - prev["t"] > 1.6 or t <= prev["t"]:
                    continue
                ov = _iou(prev["box"], d["box"])
                close_3d = (
                    abs(d["Z"] - prev["Z"]) <= 8.5
                    and abs(d["X"] - prev["X"]) <= 4.0
                    and abs(d["box"][3] - prev["box"][3]) <= 0.16 * frame_w
                    and ((d["X"] * prev["X"] >= -1.5) or ov > 0.05)
                )
                if ov > 0.40 or close_3d:
                    cost = (1.0 - ov) * 4.0 + abs(d["Z"] - prev["Z"]) * 1.2 + abs(d["X"] - prev["X"])
                    if cost < best_cost:
                        best_cost, best_i = cost, ti
            if best_i is not None:
                tracks[best_i].append(d)
                used_tracks.add(best_i)
            else:
                tracks.append([d])
    return [_summarize_track(tid, obs) for tid, obs in enumerate(tracks, start=1)]


def tracks_from_yolo(raw_tracks, frame_w, frame_h, t_lo, t_hi, cam=None, y_bottom=None, preclassified=None):
    """Convert YOLO26+BoT-SORT raw tracks (or pre-stitched/classified road tracks) into vehicle_tracker track dicts
    over [t_lo, t_hi]. Uses calibrated `cam` when provided, falling back to `project_box_3d` otherwise."""
    w = max(float(frame_w or 640.0), 1.0)
    h = max(float(frame_h or 360.0), 1.0)
    out = []
    if preclassified:
        for tr_in in preclassified:
            vtype = canonical_type(tr_in.get("type"), "car")
            color = tr_in.get("color")
            obs = []
            for f in tr_in.get("frames") or []:
                t = float(f["t"])
                if t < t_lo - 1e-3 or t > t_hi + 1e-3:
                    continue
                box = [float(v) for v in f["box"]]
                bw, bh = box[2] - box[0], box[3] - box[1]
                if bw < 16.0 or bh < 14.0 or bw > 0.96 * w or bh > 0.96 * h:
                    continue
                obs.append({
                    "t": round(t, 3),
                    "box": [round(v, 1) for v in box],
                    "label": f"{color or ''} {vtype}".strip(),
                    "type": vtype,
                    "color": color,
                    "X": round(float(f["X"]), 2),
                    "Z": round(float(f["Z"]), 2),
                    "ar": round(bw / max(bh, 1.0), 2),
                })
            if not obs:
                continue
            s_tr = _summarize_track(int(tr_in["id"]), obs)
            s_tr["type"] = vtype
            s_tr["color"] = color
            if tr_in.get("type_confidence") is not None:
                s_tr["type_confidence"] = float(tr_in["type_confidence"])
            s_tr["classified"] = bool(tr_in.get("type_probs"))
            out.append(s_tr)
        return out

    from agents.stages.stage1_perception import vehicle_tracks as _vt
    for tid, obs_raw in sorted((raw_tracks or {}).items()):
        if not obs_raw:
            continue
        # Reject permanent ego-hood boxes
        all_ws = [o["box"][2] - o["box"][0] for o in obs_raw]
        all_y2 = [o["box"][3] for o in obs_raw]
        span_all = float(obs_raw[-1]["t"]) - float(obs_raw[0]["t"])
        if _median(all_ws) > 0.70 * w and _median(all_y2) > 0.80 * h and span_all >= 2.0:
            continue
        obs = []
        for o in obs_raw:
            t = float(o["t"])
            if t < t_lo - 1e-3 or t > t_hi + 1e-3:
                continue
            box = [float(v) for v in o["box"]]
            bw, bh = box[2] - box[0], box[3] - box[1]
            if bw < 16.0 or bh < 14.0 or bw > 0.96 * w or bh > 0.96 * h:
                continue
            vtype = _COCO_TO_VTYPE.get(int(o.get("cls", 2)), "car")
            if cam is not None:
                gf = _vt.ground_point_with_fallback(cam, box, vtype, y_bottom=y_bottom)
                if gf is not None:
                    x_m, z_m = round(float(gf[0]), 2), round(float(gf[1]), 2)
                else:
                    x_m, z_m = project_box_3d(box, w, h, vtype)
            else:
                x_m, z_m = project_box_3d(box, w, h, vtype)
            obs.append({
                "t": round(t, 3),
                "box": [round(v, 1) for v in box],
                "label": f"{o.get('color') or ''} {vtype}".strip(),
                "type": vtype,
                "color": o.get("color"),
                "X": x_m,
                "Z": z_m,
                "ar": round(bw / max(bh, 1.0), 2),
            })
        if not obs:
            continue
        out.append(_summarize_track(int(tid), obs))
    return out


def _is_adjacent_queue_car(tr, tc):
    """True when a track is a queued/stationary vehicle sitting in an adjacent lane during the approach
    (not a crossing or looming crash actor)."""
    return bool(
        tr["crossing_dir"] is None
        and abs(tr["med_X"]) >= 1.7
        and abs(tr["dX"]) < 1.4
        and tr["first_t"] <= tc - 1.0
        and tr["last_t"] <= tc - 0.1
    )


def analyze_tracks(tracks, frame_w, t_crash, roads=None, ego_motion=None, edges=None,
                   yellow_left=0.0, ego_speed_kmh=50.0, crop_classifier=None, refine_c1=False,
                   yellow_px=None, crop_probs_classifier=None, pair=None):
    """Fuse grounded vehicle tracks with road probes and ego motion into structured scene evidence,
    using crash-anchored backward tracing to identify the colliding vehicle(s) and protect sightline occluders. pair: whether two other
    vehicles met (None: not known, then only looked for when the camera stands still)."""
    tc = float(t_crash)
    motion = ego_motion or {}
    camera_steady = bool(motion.get("camera_steady", False))
    ego_stopped = bool(motion.get("ego_stopped", False))
    lanes = int((roads or {}).get("lanes", 2))
    road_type = "crossroad" if (roads or {}).get("intersection", 0.0) >= 0.55 else "straight"
    one_way = bool((edges or {}).get("one_way", False))

    def _active_near(tr, lo_dt, hi_dt):
        return any(tc + lo_dt <= o["t"] <= tc + hi_dt for o in tr["obs"])

    def _near_impact_box_w(tr):
        near = [o["box"][2] - o["box"][0] for o in tr["obs"] if tc - 0.8 <= o["t"] <= tc + 0.5]
        return max(near) if near else 0.0

    # 1) Crash-anchored actor selection AT t_crash:
    # Prefer genuinely crossing tracks first (ONLY on crossroads or two-way roads — a one-way divided highway
    # has no cross-street or oncoming LTAP, so perspective aspect ratio on a curving highway must not trigger crossing).
    allow_cross = not (road_type == "straight" and one_way)
    cross_cands = [tr for tr in tracks if allow_cross and tr["crossing_dir"] is not None and _active_near(tr, -2.2, 0.8)]
    if not cross_cands and road_type == "crossroad":
        loom_cands = [
            tr for tr in tracks
            if _active_near(tr, -0.6, 0.5)
            and _near_impact_box_w(tr) >= 0.35 * frame_w
            and tr["max_ar"] >= 1.55
            and not _is_adjacent_queue_car(tr, tc)
        ]
        if loom_cands:
            c1_tr = max(loom_cands, key=lambda tr: (_near_impact_box_w(tr), -tr["min_Z"]))
        else:
            c1_tr = None
    elif cross_cands:
        c1_tr = min(cross_cands, key=lambda tr: (tr["min_Z"], -tr["n_frames"]))
    else:
        c1_tr = None

    if c1_tr is None:
        fg_cands = [
            tr for tr in tracks
            if (not ego_stopped or not tr["stationary"])
            and not (road_type == "crossroad" and _is_adjacent_queue_car(tr, tc))
            and tr["min_Z"] <= 13.0
            and _active_near(tr, -1.2, 0.8)
        ]
        c1_tr = min(fg_cands, key=lambda tr: (tr["min_Z"], -tr["n_frames"])) if fg_cands else None

    c2_tr = None
    ego_involved = True
    second_vehicle = None
    if camera_steady and c1_tr is not None and pair is not False:
        best_c2 = None
        for tr in tracks:
            if tr is c1_tr or tr["stationary"] or tr["min_Z"] > 15.0:
                continue
            for o2 in tr["obs"]:
                if o2["t"] < tc - 0.3:
                    continue
                for o1 in c1_tr["obs"]:
                    if abs(o1["t"] - o2["t"]) > 0.15:
                        continue
                    gap = _h_gap(o1["box"], o2["box"])
                    vov = _v_overlap(o1["box"], o2["box"])
                    z_diff = abs(o1["Z"] - o2["Z"])
                    # Reject duplicate / nested boxes on the exact same physical vehicle
                    # (high IoU or >=75% box containment while standing at nearly the same 3D X position;
                    # keeps distinct adjacent colliding vehicles whose bumpers overlap at impact).
                    ix1, iy1 = max(o1["box"][0], o2["box"][0]), max(o1["box"][1], o2["box"][1])
                    ix2, iy2 = min(o1["box"][2], o2["box"][2]), min(o1["box"][3], o2["box"][3])
                    inter_a = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    a1 = max((o1["box"][2] - o1["box"][0]) * (o1["box"][3] - o1["box"][1]), 1.0)
                    a2 = max((o2["box"][2] - o2["box"][0]) * (o2["box"][3] - o2["box"][1]), 1.0)
                    contain = inter_a / min(a1, a2)
                    same_x = abs(float(o2["X"]) - float(o1["X"])) < 2.0
                    if _iou(o1["box"], o2["box"]) >= 0.50 or (contain >= 0.75 and same_x):
                        continue
                    if gap <= 0.08 * frame_w and vov > 0.0 and z_diff <= 5.0:
                        score = (gap, z_diff, o2["Z"])
                        if best_c2 is None or score < best_c2[0]:
                            best_c2 = (score, tr, o2)
        if best_c2 is not None:
            _, c2_tr, o2_hit = best_c2
            ego_involved = False
            c2_type, c2_color = c2_tr["type"], c2_tr["color"]
            c2_conf = float(c2_tr.get("type_confidence") or 0.5)
            need_c2_clf = not (c2_tr.get("classified") and c2_conf >= 0.65)
            if need_c2_clf and (crop_probs_classifier is not None or crop_classifier is not None):
                c2_obs = _select_best_crop_obs(c2_tr, tc - 0.4, tc + 1.3, frame_w, k=2)
                rt, rc = _classify_track_multi(c2_tr, c2_obs, crop_classifier=crop_classifier,
                                               crop_probs_classifier=crop_probs_classifier)
                if rt:
                    c2_type = merge_vehicle_type(c2_type, rt, c2_conf, 0.80)
                    c2_conf = max(c2_conf, 0.78)
                c2_color = rc or c2_color
            c2_x = o2_hit["X"]
            if c2_x >= 2.0:
                c2_app, c2_spd = "right_lane_straight", "fast"
            elif c2_x <= -2.0:
                c2_app, c2_spd = "left_lane_straight", "fast"
            else:
                c2_app = "crossing_from_right" if c1_tr["crossing_dir"] == "left" else "crossing_from_left"
                c2_spd = "slow"
            second_vehicle = {
                "track_id": c2_tr["id"],
                "type": c2_type,
                "type_confidence": round(c2_conf, 3),
                "color": c2_color,
                "approach": c2_app,
                "speed": c2_spd,
                "distance_m": round(max(o2_hit["Z"], 5.0), 1),
            }

    first_vehicle = None
    c1_approach_side = None
    if c1_tr is not None:
        c1_type, c1_color = c1_tr["type"], c1_tr["color"]
        c1_conf = float(c1_tr.get("type_confidence") or 0.5)
        need_c1_clf = refine_c1 and not (c1_tr.get("classified") and c1_conf >= 0.65)
        if need_c1_clf and (crop_probs_classifier is not None or crop_classifier is not None):
            c1_obs = _select_best_crop_obs(c1_tr, tc - 1.5, tc + 0.6, frame_w, k=2)
            rt, rc = _classify_track_multi(c1_tr, c1_obs, crop_classifier=crop_classifier,
                                           crop_probs_classifier=crop_probs_classifier)
            if rt:
                c1_type = merge_vehicle_type(c1_type, rt, c1_conf, 0.80)
                c1_conf = max(c1_conf, 0.78)
            c1_color = rc or c1_color
        app = None
        if allow_cross and c1_tr["crossing_dir"] == "left":
            app = "crossing_from_left"
        elif allow_cross and c1_tr["crossing_dir"] == "right":
            app = "crossing_from_right"
        elif c1_tr["first_X"] <= -1.5 or (c1_tr["dX"] >= 1.2 and c1_tr["first_X"] < 0.5):
            app = "merging_from_left" if road_type == "straight" else "crossing_from_left"
        elif c1_tr["first_X"] >= 1.5 or (c1_tr["dX"] <= -1.2 and c1_tr["first_X"] > -0.5):
            app = "merging_from_right" if road_type == "straight" else "crossing_from_right"
        if app and "left" in app:
            c1_approach_side = "left"
        elif app and "right" in app:
            c1_approach_side = "right"
        first_vehicle = {
            "track_id": c1_tr["id"],
            "type": c1_type,
            "type_confidence": round(c1_conf, 3),
            "color": c1_color,
            "approach": app,
            "speed": "slow",
            "distance_m": round(max(c1_tr["min_Z"], 6.0), 1),
        }
        # On a two-way straight road, a vehicle crossing left-to-right from the opposite side is an oncoming
        # vehicle executing a left turn across path (LTAP), rather than emerging sideways from a non-existent cross street.
        if road_type == "straight" and not one_way and app == "crossing_from_left" and not ego_involved:
            first_vehicle["from_oncoming"] = True

    # Infer ego_lane ("left" vs "right")
    if yellow_px is not None:
        y_thresh = 0.50 if (llm_backend.is_decision_mode() and float(yellow_px) < 0.02) else 0.14
        has_yellow_left = float(yellow_px) >= 0.10 or float(yellow_left or 0.0) >= y_thresh
    else:
        has_yellow_left = float(yellow_left or 0.0) >= 0.14
    if lanes <= 1:
        ego_lane = "right"
    elif not ego_involved and second_vehicle and second_vehicle["approach"] == "right_lane_straight":
        ego_lane = "left"
    elif not ego_involved and second_vehicle and second_vehicle["approach"] == "left_lane_straight":
        ego_lane = "right"
    elif not one_way and has_yellow_left:
        ego_lane = "left"
    elif (edges or {}).get("edge_right") == "barrier":
        ego_lane = "right"
    else:
        parallel = [tr for tr in tracks if tr is not c1_tr and tr is not c2_tr
                    and tr["first_t"] <= tc - 0.5 and tr["max_ar"] < 1.8
                    and tr["crossing_dir"] is None and 4.0 <= tr["med_Z"] <= 55.0]
        n_left = sum(1 for tr in parallel if -5.5 <= tr["med_X"] < -1.6)
        n_right = sum(1 for tr in parallel if 1.6 < tr["med_X"] <= 5.5)
        ego_lane = "left" if n_right > n_left else "right"

    # 2) Backward occlusion identification: vehicles in the adjacent lane on c1's approach side during
    # [tc - 4.5, tc - 0.2] block the ego sightline and get highest priority in background_actors.
    occluder_ids = set()
    if c1_approach_side in ("left", "right") and ego_involved:
        for tr in tracks:
            if tr is c1_tr or tr is c2_tr:
                continue
            if tr["first_t"] > tc - 0.2 or tr["last_t"] < max(0.0, tc - 5.0):
                continue
            if not (3.5 <= tr["med_Z"] <= 40.0):
                continue
            if c1_approach_side == "left" and -5.8 <= tr["med_X"] <= -1.5 and ego_lane == "right":
                occluder_ids.add(tr["id"])
            elif c1_approach_side == "right" and 1.5 <= tr["med_X"] <= 5.8 and ego_lane == "left":
                occluder_ids.add(tr["id"])

    # Grounded non-crash background actors sorted by occlusion priority, track strength, & proximity
    cands = []
    for tr in tracks:
        if tr is c1_tr or tr is c2_tr:
            continue
        is_occ = tr["id"] in occluder_ids
        if not camera_steady and tr["first_t"] > tc + 0.1:
            continue
        z_lo = 3.5 if is_occ else 5.0
        if not (z_lo <= tr["med_Z"] <= 55.0):
            continue
        if not is_occ and tr["n_frames"] < 2 and not (tr["first_t"] <= tc - 0.5 and tr["max_box_w"] >= 35.0 * (float(frame_w) / 640.0)):
            continue
        x, z, ar = tr["med_X"], tr["med_Z"], tr["max_ar"]
        actor = None
        if road_type == "crossroad" and x >= 4.5 and ar >= 1.8:
            actor = {"relation": "cross_right", "lane": "same", "distance_m": round(max(z, 12.0), 1),
                     "behavior": "stopped", "speed_kmh": 0.0}
        elif road_type == "crossroad" and x <= -4.5 and ar >= 1.8:
            actor = {"relation": "cross_left", "lane": "same", "distance_m": round(max(z, 12.0), 1),
                     "behavior": "stopped", "speed_kmh": 0.0}
        elif -1.8 <= x <= 1.8 and not is_occ:
            stopped = ego_stopped and tr["stationary"]
            actor = {"relation": "ahead", "lane": "same", "distance_m": round(max(z, 8.0), 1),
                     "behavior": "stopped" if stopped else "driving",
                     "speed_kmh": 0.0 if stopped else max(float(ego_speed_kmh or 50.0), 35.0)}
        elif -5.8 <= x < -1.5 and ego_lane == "right" and lanes >= 2:
            stopped = (road_type == "crossroad") or ego_stopped
            d_place = z
            if road_type == "crossroad" and not ego_stopped and tr.get("obs"):
                # Project stopped adjacent-lane queue car back to sim start (t_sim0) so cars passed sequentially
                # during ego's approach keep their true world separation along the queue instead of stacking at med_Z.
                t_sim0 = max(0.0, tc - min(max(tc, 3.0), 8.0))
                v_e = max(float(ego_speed_kmh or 50.0), 20.0) / 3.6
                first_obs = tr["obs"][0]
                d_start = float(first_obs["Z"]) + v_e * max(0.0, float(first_obs["t"]) - t_sim0)
                max_stop_d = max(14.0, v_e * max(tc - t_sim0, 2.0) - 4.0)
                d_place = min(max(d_start, 6.0), max_stop_d)
            actor = {"relation": "ahead", "lane": "left", "distance_m": round(max(d_place, 6.0), 1),
                     "behavior": "stopped" if stopped else "driving",
                     "speed_kmh": 0.0 if stopped else max(float(ego_speed_kmh or 50.0) - 15.0, 20.0)}
        elif 1.5 < x <= 5.8 and ego_lane == "left" and lanes >= 2:
            stopped = (road_type == "crossroad") or ego_stopped
            d_place = z
            if road_type == "crossroad" and not ego_stopped and tr.get("obs"):
                t_sim0 = max(0.0, tc - min(max(tc, 3.0), 8.0))
                v_e = max(float(ego_speed_kmh or 50.0), 20.0) / 3.6
                first_obs = tr["obs"][0]
                d_start = float(first_obs["Z"]) + v_e * max(0.0, float(first_obs["t"]) - t_sim0)
                max_stop_d = max(14.0, v_e * max(tc - t_sim0, 2.0) - 4.0)
                d_place = min(max(d_start, 6.0), max_stop_d)
            actor = {"relation": "ahead", "lane": "right", "distance_m": round(max(d_place, 6.0), 1),
                     "behavior": "stopped" if stopped else "driving",
                     "speed_kmh": 0.0 if stopped else max(float(ego_speed_kmh or 50.0) - 15.0, 20.0)}
        elif not one_way and ((ego_lane == "right" and x < -5.5) or (ego_lane == "left" and x < -1.8)):
            if tr["n_frames"] >= 2 or (road_type == "crossroad" and abs(x) <= 8.0):
                stopped = (road_type == "crossroad")
                actor = {"relation": "oncoming", "lane": "same", "distance_m": round(max(z, 20.0), 1),
                         "behavior": "stopped" if stopped else "driving",
                         "speed_kmh": 0.0 if stopped else 40.0}
        if actor is not None:
            actor["track_id"] = tr["id"]
            actor["type"] = tr["type"]
            actor["color"] = tr["color"]
            if tr.get("type_confidence") is not None:
                actor["type_confidence"] = round(float(tr["type_confidence"]), 3)
            if is_occ:
                actor["occluder"] = True
            # Occluders always sort first (0 < 1) so tight sightline queues are preserved
            cands.append(((0 if is_occ else 1, -tr["n_frames"], actor["distance_m"]), actor))

    cands.sort(key=lambda kv: kv[0])
    bg = []
    by_group = {}
    max_bg = 8 if occluder_ids else 6
    for _, a in cands:
        key = (a["relation"], a["lane"])
        prev_ds = by_group.get(key, [])
        is_occ_a = bool(a.get("occluder"))
        grp_cap = 5 if (is_occ_a or (road_type == "crossroad" and a["behavior"] == "stopped" and a["lane"] in ("left", "right"))) else 3
        min_sep = 3.5 if (is_occ_a or (road_type == "crossroad" and a["behavior"] == "stopped" and a["lane"] in ("left", "right"))) else 6.0
        if len(prev_ds) >= grp_cap or any(abs(a["distance_m"] - d0) < min_sep for d0 in prev_ds):
            continue
        prev_ds.append(a["distance_m"])
        by_group[key] = prev_ds
        bg.append(a)
        if len(bg) >= max_bg:
            break

    return {
        "ego_involved": ego_involved,
        "ego_lane": ego_lane,
        "first_vehicle": first_vehicle,
        "second_vehicle": second_vehicle,
        "background_actors": bg,
        "occluder_count": sum(1 for a in bg if a.get("occluder")),
        "tracks": [{k: v for k, v in tr.items() if k != "obs"} for tr in tracks],
    }


def analyze_from_yolo(video, raw_tracks, frame_w, frame_h, t_crash, duration, roads=None,
                      ego_motion=None, edges=None, yellow_left=0.0, ego_speed_kmh=50.0, yellow_px=None,
                      cam=None, y_bottom=None, preclassified=None, crops_map=None, pair=None):
    """Fast grounded 3D vehicle analysis backed by YOLO26+BoT-SORT tracks (or pre-classified road tracks)."""
    if t_crash is None:
        return None
    tc = float(t_crash)
    dur = float(duration)
    t_lo = max(0.0, tc - 4.5)
    t_hi = min(max(dur - 0.05, 0.3), tc + 1.4)
    tracks = tracks_from_yolo(
        raw_tracks, frame_w, frame_h, t_lo, t_hi,
        cam=cam, y_bottom=y_bottom, preclassified=preclassified,
    )

    img_cache = {}
    crops_map = crops_map or {}

    def _get_crop_img(obs):
        import cv2
        import numpy as np
        t_obs = round(float(obs["t"]), 2)
        if t_obs not in img_cache:
            raws = video_events.grab_frames(video, [t_obs], width=int(frame_w))
            if raws:
                arr = np.frombuffer(raws[0], np.uint8)
                im = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
                if im is not None:
                    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                    y0, y1 = video_events.active_row_bounds(g)
                    im = im[y0:y1, :]
                img_cache[t_obs] = im
            else:
                img_cache[t_obs] = None
        return img_cache.get(t_obs)

    def _crop_probs_clf(tr, obs):
        # Reuse pre-captured full-res JPEG crop when cached near obs['t'] (zero extra video seek)
        cached = crops_map.get(int(tr["id"])) or []
        best_c = min(cached, key=lambda c: abs(float(c["t"]) - float(obs["t"])), default=None)
        if best_c is not None and abs(float(best_c["t"]) - float(obs["t"])) <= 0.35 and best_c.get("jpg"):
            from agents.stages.stage1_perception import vehicle_classifier
            rich = vehicle_classifier.classify_crop_rich(best_c["jpg"])
            if rich:
                inv_t = {v: k for k, v in CROP_TYPE_KEYS.items()}
                inv_c = {v: k for k, v in CROP_COLOR_KEYS.items()}
                pt = {inv_t[k]: v for k, v in (rich.get("vtype") or {}).items() if k in inv_t}
                pc = {inv_c[k]: v for k, v in (rich.get("color") or {}).items() if k in inv_c}
                return pt or None, pc or None
        return classify_crop_probs(_get_crop_img(obs), obs["box"])

    return analyze_tracks(
        tracks, frame_w, tc, roads=roads, ego_motion=ego_motion, edges=edges,
        yellow_left=yellow_left, ego_speed_kmh=ego_speed_kmh, crop_probs_classifier=_crop_probs_clf,
        refine_c1=True, yellow_px=yellow_px, pair=pair,
    )


def analyze_video(video, t_crash, duration, roads=None, ego_motion=None, edges=None,
                  yellow_left=0.0, ego_speed_kmh=50.0, raw_tracks=None, frame_hw=None, yellow_px=None,
                  cam=None, y_bottom=None, preclassified=None, crops_map=None, pair=None):
    """Run grounded multi-frame 3D vehicle detection and fusion over the crash approach window.
    Uses fast YOLO tracks when provided (or available), falling back to VLM frame detection."""
    if t_crash is None:
        return None
    if (raw_tracks is not None or preclassified) and frame_hw is not None:
        return analyze_from_yolo(
            video, raw_tracks, frame_hw[1], frame_hw[0], t_crash, duration,
            roads=roads, ego_motion=ego_motion, edges=edges,
            yellow_left=yellow_left, ego_speed_kmh=ego_speed_kmh, yellow_px=yellow_px,
            cam=cam, y_bottom=y_bottom, preclassified=preclassified, crops_map=crops_map, pair=pair,
        )
    tc = float(t_crash)
    dur = float(duration)
    times = sorted({round(min(max(tc - 2.2 + 0.7 * i, 0.3), max(dur - 0.1, 0.3)), 2) for i in range(5)})
    frame_dets, images = [], {}
    frame_w = 896
    for t in times:
        dets, (w, _), im = _detect_with_image(video, t, width=896, think=False)
        frame_w = w or frame_w
        frame_dets.append((t, dets))
        if im is not None:
            images[t] = im
    tracks = build_tracks(frame_dets, frame_w)

    def _crop_clf(tr, obs):
        return classify_crop(images.get(obs["t"]), obs["box"])

    return analyze_tracks(
        tracks, frame_w, tc, roads=roads, ego_motion=ego_motion, edges=edges,
        yellow_left=yellow_left, ego_speed_kmh=ego_speed_kmh, crop_classifier=_crop_clf,
        refine_c1=True, yellow_px=yellow_px, pair=pair,
    )
