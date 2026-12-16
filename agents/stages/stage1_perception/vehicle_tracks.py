"""
Vehicle tracks over the whole simulated stretch of a dashcam video, in road coordinates.

  1. detect + track   YOLO26 (models/yolo/yolo26n.pt or AS_YOLO_MODEL, optional ONNX via AS_YOLO_ONNX=1)
                      with dashcam-tuned BoT-SORT (Global Motion Compensation via sparse optical flow +
                      optional auto-ReID, models/yolo/dashcam_botsort.yaml) at ~10 fps and analysis resolution.
                      Extracts lower-body HSV paint color, compact appearance histograms, and full-res best
                      crops in the same sequential video pass (zero extra seeks).
  2. road position    the bottom centre of a box is where the vehicle touches the road; the flat-road camera
                      (agents/camera_geom) turns it into metres right (X) and ahead (Z) of the camera. When a
                      vehicle gets close and its wheels are clipped by the hood, scale-anchored size depth
                      (calibrated from its own earlier clean observations) smoothly continues tracking right up
                      to impact with elevated measurement uncertainty fed to the RTS Kalman smoother.
  3. stitching        post-tracking 3D kinematic + appearance tracklet stitching (Hungarian assignment) merges
                      brief occlusion splits (e.g. a vehicle occluded behind an adjacent queue for 0.5-2.5 s).
  4. smoothing        agents/traj_smoothing (Hampel outlier filter, heteroscedastic RTS Kalman smoother,
                      per-class kinematic limits) per stitched track.
  5. kind             same / oncoming / parked / crossing / turning from smoothed arc length, speed, and yaw.

Standalone CLI:
  python -m agents.vehicle_tracks <video> --out <folder> [--fps 10] [--classify] [--render-video]
"""
import argparse
import copy
import json
import math
import os

import cv2
import numpy as np

from agents.stages.stage1_perception.vehicle_types import COCO_TO_VTYPE, VEHICLE_HALF_LEN, canonical_type, classes_compatible, spec_for

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
WEIGHTS_SEG = os.path.join(ROOT, "models", "yolo", "yolo26s-seg.pt")
WEIGHTS_SEG_ONNX = os.path.join(ROOT, "models", "yolo", "yolo26s-seg.onnx")
WEIGHTS_SEG_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-seg.pt"
WEIGHTS = os.path.join(ROOT, "models", "yolo", "yolo26n.pt")
_DEFAULT_WEIGHTS = WEIGHTS
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
BOTSORT_CFG = os.path.join(ROOT, "models", "yolo", "dashcam_botsort.yaml")
BOTSORT_FAST_CFG = os.path.join(ROOT, "models", "yolo", "dashcam_botsort_fast.yaml")

# Vehicle COCO IDs (bus=5 kept distinct from truck=7!)
COCO = {1: "bike", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
COCO_ALL = {0: "pedestrian", **COCO}

HALF_LEN = VEHICLE_HALF_LEN
TRACK_FPS = 15.0              # exact stride=2 on 30 fps dashcams (50% denser than 10 fps with uniform dt)
MIN_OBS = 4
SIDE_VIEW_AR = 1.9            # width / height of a box above which the vehicle is seen from the side (crossing)
MAX_TRACK_Z_M = 100.0
CAR_HEIGHT_M = 1.5            # typical passenger car (sedan 1.48, SUV 1.78)

_MODEL = {}


def _download_weights(url=WEIGHTS_URL, dest=WEIGHTS, timeout=60):
    """Download YOLO weights atomically to `dest` (creating parent directories)."""
    import urllib.request
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".tmp"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "carla-video-to-xosc/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp, dest)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise
    return dest


def _resolve_weights_path(model_path=None):
    """Resolve YOLO weights path from explicit arg, AS_YOLO_MODEL env var, monkeypatched WEIGHTS,
    cached yolo26s-seg.pt, or default yolo26n.pt."""
    chosen = model_path or os.environ.get("AS_YOLO_MODEL", "").strip()
    if chosen:
        if os.path.isabs(chosen) or os.path.exists(chosen):
            return chosen
        return os.path.join(ROOT, "models", "yolo", chosen)
    if WEIGHTS != _DEFAULT_WEIGHTS:
        return WEIGHTS
    if os.path.exists(WEIGHTS_SEG):
        return WEIGHTS_SEG
    return WEIGHTS


def _has_directml():
    try:
        import onnxruntime as ort
        return "DmlExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


class _DirectMLOrtContext:
    """Temporarily inject DmlExecutionProvider into onnxruntime.InferenceSession while Ultralytics builds its predictor."""
    def __init__(self, enabled=True):
        self.enabled = bool(enabled and _has_directml())
        self._orig = None
        self._ort = None

    def __enter__(self):
        if not self.enabled:
            return self
        import onnxruntime as ort
        self._ort = ort
        self._orig = ort.InferenceSession
        orig = self._orig

        def _dml_sess(path_or_bytes, sess_options=None, providers=None, **kw):
            return orig(
                path_or_bytes, sess_options=sess_options,
                providers=["DmlExecutionProvider", "CPUExecutionProvider"], **kw,
            )

        ort.InferenceSession = _dml_sess
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._ort is not None and self._orig is not None:
            self._ort.InferenceSession = self._orig
        return False


def _yolo(model_path=None):
    wpath = _resolve_weights_path(model_path)
    onnx_env = os.environ.get("AS_YOLO_ONNX", "auto").strip().lower()
    want_dml_onnx = (
        onnx_env == "1"
        or (onnx_env == "auto" and _has_directml() and os.path.exists(os.path.splitext(wpath)[0] + ".onnx"))
    )
    cache_key = (wpath, want_dml_onnx)
    if cache_key not in _MODEL:
        from ultralytics import YOLO
        if not os.path.exists(wpath):
            if os.environ.get("AS_NO_DOWNLOAD") == "1":
                raise FileNotFoundError("YOLO weights missing (AS_NO_DOWNLOAD=1): %s" % wpath)
            if os.path.abspath(wpath) == os.path.abspath(WEIGHTS):
                print("[tracks] downloading %s -> %s" % (WEIGHTS_URL, wpath), flush=True)
                _download_weights(WEIGHTS_URL, wpath)
            else:
                # Let Ultralytics resolve/download named standard weights (e.g. yolo26s.pt)
                wpath = os.path.basename(wpath)
        model = None
        if want_dml_onnx and str(wpath).endswith(".pt"):
            onnx_path = os.path.splitext(wpath)[0] + ".onnx"
            if not os.path.exists(onnx_path) and onnx_env == "1":
                try:
                    exported = YOLO(wpath).export(format="onnx", imgsz=640, opset=17, simplify=False)
                    if exported and os.path.exists(str(exported)):
                        onnx_path = str(exported)
                except Exception:
                    onnx_path = None
            if onnx_path and os.path.exists(onnx_path):
                task = "segment" if "-seg" in os.path.basename(onnx_path).lower() else "detect"
                model = YOLO(onnx_path, task=task)
        if model is None:
            model = YOLO(wpath)
        _MODEL[cache_key] = model
    return _MODEL[cache_key]


def release_model():
    """Drop cached YOLO / ONNX Runtime DirectML sessions to free GPU memory before llama-server runs."""
    import gc
    _MODEL.clear()
    gc.collect()


def _resolve_tracker_cfg(tracker=None, is_onnx=False):
    """Pick tracker YAML: dashcam_botsort.yaml by default (or dashcam_botsort_fast.yaml on ONNX backends),
    overridable via arg or AS_TRACKER env var."""
    t_arg = (tracker or os.environ.get("AS_TRACKER", "")).strip()
    if t_arg:
        if t_arg == "bytetrack":
            return "bytetrack.yaml"
        if t_arg == "botsort":
            return BOTSORT_CFG if os.path.exists(BOTSORT_CFG) else "botsort.yaml"
        return t_arg
    if is_onnx and os.path.exists(BOTSORT_FAST_CFG):
        return BOTSORT_FAST_CFG
    if os.environ.get("AS_TRACKER_REID", "1").strip() == "0":
        return BOTSORT_FAST_CFG if os.path.exists(BOTSORT_FAST_CFG) else "botsort.yaml"
    return BOTSORT_CFG if os.path.exists(BOTSORT_CFG) else "botsort.yaml"


def box_color(frame, box):
    """Paint colour name of the vehicle in `box`, sampling the lower body panel (45%..80% height)
    to avoid dark windshield glass and wheel shadows, classified in HSV space."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, x2 = max(0, min(fw, x1)), max(0, min(fw, x2))
    y1, y2 = max(0, min(fh, y1)), max(0, min(fh, y2))
    w, h = x2 - x1, y2 - y1
    if w < 10 or h < 10:
        return None
    # Sample lower body panel to skip dark rear/front windshield in the upper 20-45%
    py1 = y1 + int(0.45 * h) if h >= 20 else y1 + int(0.30 * h)
    py2 = y1 + int(0.80 * h) if h >= 20 else y1 + int(0.75 * h)
    px1 = x1 + int(0.22 * w)
    px2 = x1 + int(0.78 * w)
    patch = frame[max(py1, y1):max(py2, py1 + 1), max(px1, x1):max(px2, px1 + 1)]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h_vals = hsv[:, 0].astype(np.float32)
    s_vals = hsv[:, 1].astype(np.float32)
    v_vals = hsv[:, 2].astype(np.float32)
    # Exclude deep tire/undercarriage shadows & pure specular blowouts when enough paint pixels exist
    keep = (v_vals >= 28.0) & ~((s_vals < 18.0) & (v_vals > 248.0))
    if int(keep.sum()) >= max(8, int(0.18 * len(v_vals))):
        h_use, s_use, v_use = h_vals[keep], s_vals[keep], v_vals[keep]
    else:
        h_use, s_use, v_use = h_vals, s_vals, v_vals
    s_med = float(np.median(s_use))
    v_med = float(np.median(v_use))
    if s_med < 36.0:
        if v_med >= 195.0:
            return "white"
        if v_med >= 135.0:
            return "silver"
        if v_med >= 68.0:
            return "gray"
        return "black"
    # Chromatic paint: compute circular median hue among saturated pixels
    sat_mask = s_use >= 36.0
    if int(sat_mask.sum()) >= 4:
        h_c = h_use[sat_mask]
        s_c = float(np.median(s_use[sat_mask]))
        v_c = float(np.median(v_use[sat_mask]))
    else:
        h_c, s_c, v_c = h_use, s_med, v_med
    ang = h_c * (2.0 * math.pi / 180.0)
    mean_ang = math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang))))
    h_med = (mean_ang * (180.0 / (2.0 * math.pi))) % 180.0
    if h_med < 10.0 or h_med >= 165.0:
        return "maroon" if v_c < 115.0 else "red"
    if 10.0 <= h_med < 22.0:
        if v_c < 130.0:
            return "brown"
        if s_c < 90.0 and v_c > 160.0:
            return "beige"
        return "orange"
    if 22.0 <= h_med < 36.0:
        if v_c < 120.0:
            return "brown"
        return "gold" if s_c < 120.0 else "yellow"
    if 36.0 <= h_med < 86.0:
        return "green"
    if 86.0 <= h_med < 138.0:
        return "blue"
    return "maroon" if v_c < 130.0 else "blue"


def box_appearance_feat(frame, box):
    """Compact 24-dim L2-normalized HSV + vertical luminance descriptor for fast tracklet stitching."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, x2 = max(0, min(fw, x1)), max(0, min(fw, x2))
    y1, y2 = max(0, min(fh, y1)), max(0, min(fh, y2))
    w, h = x2 - x1, y2 - y1
    if w < 12 or h < 12:
        return None
    patch = frame[y1 + int(0.15 * h):max(y1 + int(0.85 * h), y1 + 2), x1 + int(0.15 * w):max(x1 + int(0.85 * w), x1 + 2)]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # 16 saturation-weighted hue bins + 4 upper-half value bins + 4 lower-half value bins
    h_hist, _ = np.histogram(h_ch, bins=16, range=(0, 180), weights=s_ch.astype(np.float32) / 255.0)
    mid = max(1, v_ch.shape[0] // 2)
    vu_hist, _ = np.histogram(v_ch[:mid], bins=4, range=(0, 256))
    vl_hist, _ = np.histogram(v_ch[mid:], bins=4, range=(0, 256))
    vec = np.concatenate([
        h_hist.astype(np.float32) / (float(h_hist.sum()) + 1e-5),
        0.5 * vu_hist.astype(np.float32) / (float(vu_hist.sum()) + 1e-5),
        0.5 * vl_hist.astype(np.float32) / (float(vl_hist.sum()) + 1e-5),
    ])
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-6:
        return None
    vec = vec / norm
    return [round(float(x), 3) for x in vec]


def _crop_quality_key(box, frame_w, frame_h, conf):
    """Score a box for representative crop selection: prefer unclipped, larger area, higher confidence."""
    x1, y1, x2, y2 = box
    bw, bh = max(x2 - x1, 0.0), max(y2 - y1, 0.0)
    area = bw * bh
    mx = max(6.0, 0.015 * frame_w)
    my = max(4.0, 0.015 * frame_h)
    unclipped = 1 if (x1 >= mx and x2 <= frame_w - mx and y1 >= my and y2 <= frame_h - my) else 0
    return (unclipped, area * (0.5 + 0.5 * float(conf or 0.5)))


def _extract_padded_crop_jpg(fr_full, box_ana, ana_w, ana_h, pad_x=0.22, pad_y=0.18, max_side=320):
    """Crop `box_ana` (in analysis resolution) directly from full-res `fr_full` and encode as JPEG bytes."""
    fh, fw = fr_full.shape[:2]
    sx = fw / max(float(ana_w), 1.0)
    sy = fh / max(float(ana_h), 1.0)
    x1, y1, x2, y2 = box_ana[0] * sx, box_ana[1] * sy, box_ana[2] * sx, box_ana[3] * sy
    bw, bh = x2 - x1, y2 - y1
    cx1 = max(0, int(math.floor(x1 - pad_x * bw)))
    cy1 = max(0, int(math.floor(y1 - pad_y * bh)))
    cx2 = min(fw, int(math.ceil(x2 + pad_x * bw)))
    cy2 = min(fh, int(math.ceil(y2 + pad_y * bh)))
    if cx2 - cx1 < 16 or cy2 - cy1 < 16:
        return None
    crop_im = fr_full[cy1:cy2, cx1:cx2]
    ch, cw = crop_im.shape[:2]
    if max(ch, cw) > max_side:
        sc = max_side / float(max(ch, cw))
        crop_im = cv2.resize(crop_im, (max(16, int(round(cw * sc))), max(16, int(round(ch * sc)))))
    ok, buf = cv2.imencode(".jpg", crop_im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buf.tobytes() if ok else None


def _update_crop_cache(crops_out, tid, t, box, conf, fr_full, ana_w, ana_h, max_crops=3, min_dt=0.30):
    """Maintain top `max_crops` temporally-spaced full-res JPEG crops per track ID during the decode pass."""
    key = _crop_quality_key(box, ana_w, ana_h, conf)
    bw, bh = box[2] - box[0], box[3] - box[1]
    if bw < 18.0 or bh < 14.0:
        return
    lst = crops_out.setdefault(int(tid), [])
    # Replace an existing nearby-time entry if this one is noticeably better
    for idx, entry in enumerate(lst):
        if abs(entry["t"] - t) < min_dt:
            if key > entry["key"]:
                jpg = _extract_padded_crop_jpg(fr_full, box, ana_w, ana_h)
                if jpg:
                    lst[idx] = {"t": round(float(t), 3), "box": [round(float(v), 1) for v in box],
                                "conf": round(float(conf), 3), "key": key, "jpg": jpg}
            return
    if len(lst) < max_crops:
        jpg = _extract_padded_crop_jpg(fr_full, box, ana_w, ana_h)
        if jpg:
            lst.append({"t": round(float(t), 3), "box": [round(float(v), 1) for v in box],
                        "conf": round(float(conf), 3), "key": key, "jpg": jpg})
    else:
        worst_i = min(range(len(lst)), key=lambda i: lst[i]["key"])
        if key > lst[worst_i]["key"]:
            jpg = _extract_padded_crop_jpg(fr_full, box, ana_w, ana_h)
            if jpg:
                lst[worst_i] = {"t": round(float(t), 3), "box": [round(float(v), 1) for v in box],
                                "conf": round(float(conf), 3), "key": key, "jpg": jpg}


def filter_ego_hood_tracks(raw_tracks, frame_w, frame_h):
    """Remove tracks representing the ego vehicle's own hood/wiper/dashboard reflection
    (wide, bottom-anchored, stationary in image space over >= 1.5 s)."""
    w = max(float(frame_w or 640.0), 1.0)
    h = max(float(frame_h or 360.0), 1.0)
    clean = {}
    for tid, obs in (raw_tracks or {}).items():
        if not obs:
            continue
        span = float(obs[-1]["t"]) - float(obs[0]["t"])
        if span >= 1.5 and len(obs) >= 4:
            ws = [float(o["box"][2] - o["box"][0]) for o in obs]
            y2s = [float(o["box"][3]) for o in obs]
            xcs = [0.5 * (float(o["box"][0]) + float(o["box"][2])) for o in obs]
            med_w = float(np.median(ws))
            med_y2 = float(np.median(y2s))
            if med_w > 0.60 * w and med_y2 > 0.82 * h:
                if (med_w > 0.70 * w and span >= 2.0) or (float(np.std(xcs)) < 0.04 * w and float(np.std(y2s)) < 0.04 * h):
                    continue
        clean[tid] = obs
    return clean


def detect_tracks(path, t0, t1, width, fps_track=TRACK_FPS, conf=0.18, tracker=None,
                  include_pedestrians=False, model_path=None, capture_crops=False, crops_out=None):
    """Raw tracks {id: [{"t", "box": [x1, y1, x2, y2], "cls", "conf", "color", "feat"}]} between video times t0 and t1,
    with boxes in a picture `width` px wide (the analysis width). Frames are read in order (no seeking) so that BoT-SORT
    sees a steady frame rate and accurate sparse optical flow GMC.

    If `crops_out` is a dict (or `capture_crops=True` with `crops_out`), populates full-res top-K crops per track ID
    during the same sequential decode pass with zero extra seeks.
    """
    from agents.stages.stage1_perception import lane_lines
    crop = lane_lines._video_crop(path)
    model = _yolo(model_path=model_path)
    is_onnx = str(getattr(model, "model_name", "") or "").lower().endswith(".onnx")
    tracker_cfg = _resolve_tracker_cfg(tracker, is_onnx=is_onnx)
    classes = list(COCO_ALL if include_pedestrians else COCO)
    default_imgsz = 640 if is_onnx else max(640, min(960, int(width)))
    imgsz = int(os.environ.get("AS_YOLO_IMGSZ", str(default_imgsz)))
    cap = cv2.VideoCapture(path)
    tracks = {}
    ana_w, ana_h = int(width), int(round(width * 9 / 16))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        stride = max(int(round(fps / fps_track)), 1)
        i0 = int(max(t0, 0.0) * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
        i = i0
        reset = True
        while i <= t1 * fps:
            ok, fr_full = cap.read()
            if not ok:
                break
            if (i - i0) % stride == 0:
                if crop is not None:
                    fr_full = fr_full[crop[0]:crop[1], crop[2]:crop[3]]
                h, w = fr_full.shape[:2]
                ana_h = int(round(h * width / w))
                ana_w = int(width)
                fr = cv2.resize(fr_full, (ana_w, ana_h))
                try:
                    with _DirectMLOrtContext(enabled=bool(is_onnx and reset)):
                        res = model.track(
                            fr, persist=not reset, tracker=tracker_cfg, classes=classes,
                            conf=conf, agnostic_nms=True, verbose=False, imgsz=imgsz,
                        )
                except Exception:
                    # Graceful fallback if custom botsort ReID fails on an exotic environment
                    tracker_cfg = "botsort.yaml" if tracker_cfg != "botsort.yaml" else "bytetrack.yaml"
                    with _DirectMLOrtContext(enabled=bool(is_onnx)):
                        res = model.track(
                            fr, persist=not reset, tracker=tracker_cfg, classes=classes,
                            conf=conf, agnostic_nms=True, verbose=False, imgsz=imgsz,
                        )
                reset = False
                b = res[0].boxes
                masks_obj = getattr(res[0], "masks", None)
                mask_xys = getattr(masks_obj, "xy", None) if masks_obj is not None else None
                if b is not None and b.id is not None:
                    from agents.stages.stage1_perception import vehicle_signals
                    t_cur = round(i / fps, 3)
                    xyxys = b.xyxy.cpu().numpy() if hasattr(b.xyxy, "cpu") else b.xyxy.numpy()
                    tids = (b.id.cpu().numpy() if hasattr(b.id, "cpu") else b.id.numpy()).astype(int)
                    clss = (b.cls.cpu().numpy() if hasattr(b.cls, "cpu") else b.cls.numpy()).astype(int)
                    confs = b.conf.cpu().numpy() if hasattr(b.conf, "cpu") else b.conf.numpy()
                    for det_i, (box, tid, c, p) in enumerate(zip(xyxys, tids, clss, confs)):
                        box_f = [round(float(v), 1) for v in box]
                        obs_item = {
                            "t": t_cur,
                            "box": box_f,
                            "cls": int(c),
                            "conf": round(float(p), 3),
                            "color": box_color(fr, box_f),
                        }
                        if mask_xys is not None and det_i < len(mask_xys):
                            poly_raw = mask_xys[det_i]
                            if poly_raw is not None and len(poly_raw) >= 3:
                                step_m = max(1, len(poly_raw) // 16)
                                poly_s = [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in poly_raw[::step_m][:18]]
                                obs_item["mask"] = poly_s
                                ys_m = [pt[1] for pt in poly_raw]
                                obs_item["v_mask"] = round(float(np.percentile(ys_m, 97.0)), 1)
                        lf = vehicle_signals.measure_taillight_features(fr, box_f)
                        if lf is not None:
                            obs_item["lights"] = list(lf)
                        feat = box_appearance_feat(fr, box_f)
                        if feat is not None:
                            obs_item["feat"] = feat
                        tracks.setdefault(int(tid), []).append(obs_item)
                        if crops_out is not None:
                            _update_crop_cache(crops_out, tid, t_cur, box_f, float(p), fr_full, ana_w, ana_h)
            i += 1
    finally:
        cap.release()
    tracks = filter_ego_hood_tracks(tracks, ana_w, ana_h)
    if crops_out is not None:
        for dead in [k for k in list(crops_out) if k not in tracks]:
            crops_out.pop(dead, None)
    return tracks


def ground_point(cam, box, vtype, y_bottom=None):
    """(X right, Z ahead) of the vehicle's centre on the road from its box, or None. The box's bottom centre is where it touches
    the road (a box cut off by the hood has no usable bottom); seen from behind or in front, the centre is half a vehicle length
    further along the line of sight, seen from the side (crossing) it is about a metre further."""
    x1, y1, x2, y2 = box
    if (x2 - x1) > 0.75 * cam.w and y2 >= 0.90 * cam.h:
        return None
    if y_bottom is not None and y2 >= y_bottom - 2:
        xc = 0.5 * (x1 + x2)
        in_center = 0.20 * cam.w <= xc <= 0.80 * cam.w
        if in_center or y2 >= 0.92 * cam.h or (x2 - x1) >= 0.45 * cam.w:
            return None
    g = cam.ground_from_pixel(0.5 * (x1 + x2), y2)
    if g is None:
        return None
    X, Z = g
    side = (x2 - x1) / max(y2 - y1, 1.0) >= SIDE_VIEW_AR
    extra = 0.9 if side else HALF_LEN.get(canonical_type(vtype, "car"), 2.4)
    k = (Z + extra) / Z
    return X * k, Z + extra


def ground_point_with_fallback(cam, box, vtype, y_bottom=None, h_anchor=None, w_anchor=None):
    """Like `ground_point()`, but falls back to scale-anchored size depth when the vehicle's wheels are clipped
    by the ego hood or frame border. Returns `(X, Z, clipped)` or `None`."""
    g = ground_point(cam, box, vtype, y_bottom=y_bottom)
    if g is not None:
        return g[0], g[1], False
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    if bw < 14.0 or bh < 12.0 or (bw > 0.92 * cam.w and bh > 0.92 * cam.h):
        return None
    ct = canonical_type(vtype, "car")
    h_ref = float(h_anchor) if (h_anchor is not None and h_anchor > 0.5) else float(spec_for(ct)["height_m"])
    z_size = cam.f * h_ref / max(bh, 12.0)
    z_size = max(2.0, min(55.0, z_size))
    # Compensate horizontal centre when clipped on the left or right frame border
    left_clip = x1 <= 4.0 and x2 < cam.w - 4.0
    right_clip = x2 >= cam.w - 4.0 and x1 > 4.0
    if left_clip and w_anchor is not None and w_anchor > 0.5:
        est_bw = cam.f * float(w_anchor) / z_size
        xc = x2 - 0.5 * max(bw, min(est_bw, 2.2 * bw))
    elif right_clip and w_anchor is not None and w_anchor > 0.5:
        est_bw = cam.f * float(w_anchor) / z_size
        xc = x1 + 0.5 * max(bw, min(est_bw, 2.2 * bw))
    else:
        xc = 0.5 * (x1 + x2)
    X = ((xc - cam.vx) / max(cam.f, 1.0)) * z_size
    side = bw / max(bh, 1.0) >= SIDE_VIEW_AR
    extra = 0.9 if side else HALF_LEN.get(ct, 2.4)
    k = (z_size + extra) / z_size
    return X * k, z_size + extra, True


def elevation_ratio(cam, box, vtype, y_bottom=None, z_range=(8.0, 45.0)):
    """Distance from where the wheels touch the road (flat-ground assumption) divided by distance from the car's size in the
    picture (a car is about CAR_HEIGHT_M tall), or None. On the ego car's ground level the two agree (about 0.8 .. 1.2 with the
    spread of car heights); a car on a road that climbs above that level shows its wheels higher in the picture, so the
    ground distance grows like H / (H - rise) while its size does not: the ratio rises clearly above 1."""
    if canonical_type(vtype, "car") not in ("car", "hatchback"):
        return None
    x1, y1, x2, y2 = box
    if (y_bottom is not None and y2 >= y_bottom - 2) or y2 - y1 < 8:
        return None
    g = cam.ground_from_pixel(0.5 * (x1 + x2), y2)
    if g is None:
        return None
    z_size = cam.f * CAR_HEIGHT_M / (y2 - y1)
    if not z_range[0] <= z_size <= z_range[1]:
        return None
    return g[1] / z_size


SIZE_NOISE = 0.05             # of the height of a box
CUT_NOISE = 0.10              # ... more when the side of the picture cuts the vehicle: what is left may be its lower end
DEPTH_OFF = 0.35              # a depth map this far from two measures that agree is not used


def without_reflections(raw, y_bottom):
    """Raw detections without those on the ego car's own bonnet, which begins at y_bottom: the lights of the car ahead shine on it and look like a
    small car. Of a vehicle in front of the bonnet, at least a quarter is seen above it."""
    if y_bottom is None:
        return raw
    out = {tid: [o for o in obs if o["box"][1] < y_bottom - 0.25 * (o["box"][3] - o["box"][1])] for tid, obs in (raw or {}).items()}
    return {tid: obs for tid, obs in out.items() if obs}


def horizon_error(raw, cam, y_bottom=None, vy_at=None):
    """err(t): how far (px) the horizon is typically off around video time t, from the vehicles: their height in the picture says how far away
    they are, and so where the horizon is. None without enough of them."""
    rows = []
    y_lim = (y_bottom - 2) if y_bottom is not None else (cam.h - 4)
    for obs in (raw or {}).values():
        for o in obs:
            x1, y1, x2, y2 = o["box"]
            vt = COCO_TO_VTYPE.get(int(o.get("cls", 2)), "car")
            if vt != "car" or x1 < 4 or x2 > cam.w - 4 or y1 < 4 or y2 >= y_lim or y2 - y1 < 16:
                continue
            vy = vy_at(o["t"]) if vy_at is not None else cam.vy
            rows.append((float(o["t"]), (y2 - vy) - cam.H * (y2 - y1) / float(spec_for(vt)["height_m"])))
    if len(rows) < 20:
        return None
    rows = np.array(sorted(rows))

    def err(t):
        e = rows[np.abs(rows[:, 0] - t) <= 1.0, 1]
        return float(np.sqrt(np.mean(np.clip(e if len(e) >= 5 else rows[:, 1], -150.0, 150.0) ** 2)))
    return err


def body_offset(cam, box, z_near, vtype, side):
    """Metres to the right of the camera at which the middle of a vehicle is. Seen from behind (or in front) beside the camera, the box also
    holds its long side: only the outer edge belongs to the near end, whose distance z_near is."""
    x1, x2 = float(box[0]), float(box[2])
    mid = (0.5 * (x1 + x2) - cam.vx) * z_near / cam.f
    half = 0.5 * float(spec_for(canonical_type(vtype, "car"))["width_m"])
    if side or abs(mid) < half:
        return mid
    if mid < 0.0:
        return (x1 - cam.vx) * z_near / cam.f + half if x1 >= 4.0 else min((x2 - cam.vx) * z_near / cam.f - half, mid)
    return (x2 - cam.vx) * z_near / cam.f - half if x2 <= cam.w - 4.0 else max((x1 - cam.vx) * z_near / cam.f + half, mid)


def middle_when_cut(cam, box, z_near, vtype):
    """(X, Z) of the middle of a vehicle that drives along the road and is cut by the left or right side of the picture, or None. Beside the
    camera its near end leaves the picture first, and the lowest point that is left, z_near ahead, is somewhere along its side: how long
    that side is in the picture says where its far end is, and the middle is half a vehicle length back from there."""
    x1, x2 = float(box[0]), float(box[2])
    left, right = x1 < 4.0 and x2 < cam.vx - 1.0, x2 > cam.w - 4.0 and x1 > cam.vx + 1.0
    if left == right:
        return None
    far_px, edge_px = (cam.vx - x2, cam.vx - x1) if left else (x1 - cam.vx, x2 - cam.vx)
    half_len, half_wid = HALF_LEN.get(canonical_type(vtype, "car"), 2.4), 0.5 * float(spec_for(canonical_type(vtype, "car"))["width_m"])
    z_far = min(z_near * edge_px / far_px, z_near + 2.0 * half_len)
    # Across the road: its corners are round and it may stand turned a little, so the inner edge is, on average, the middle of that side.
    x = far_px * 0.5 * (z_near + z_far) / cam.f + half_wid
    return (-x if left else x), z_far - half_len


def mark_covered(raw):
    """Marks the detections ("covered") that another vehicle, closer to the camera, hides towards the middle of the picture: their inner
    edge is not the end of the vehicle."""
    at = {}
    for tid, obs in (raw or {}).items():
        for o in obs:
            at.setdefault(round(float(o["t"]), 3), []).append((tid, o["box"]))
    for tid, obs in (raw or {}).items():
        for o in obs:
            x1, y1, x2, y2 = o["box"]
            o["covered"] = any(k != tid and b[3] > y2 and b[1] < y2 and (b[0] - 8.0 < x2 < b[2] or b[0] < x1 < b[2] + 8.0)
                               for k, b in at[round(float(o["t"]), 3)])


SIZE_CONTRADICTS = 1.8      # a vehicle does not seem to grow or shrink by this much


def distance_from_size(pts, cam, vtype, max_z=MAX_TRACK_Z_M):
    """Distances that contradict the size in the picture are replaced by what the size says, in place. A vehicle that becomes smaller goes away.
    Where the road climbs or falls (an embankment, the far side of a roundabout), the row in which it stands says something else."""
    whole = [p["Z"] * (p["box"][3] - p["box"][1]) for p in pts
             if p["box"][0] > 4.0 and p["box"][1] > 4.0 and p["box"][2] < cam.w - 4.0 and p["box"][3] < cam.h - 4.0]
    k = len(whole) // 3
    if k < 3:
        return False
    parts = [float(np.median(whole[i * k:(i + 1) * k])) for i in range(3)]
    if max(parts) < SIZE_CONTRADICTS * min(parts):
        return False
    ct = canonical_type(vtype, "car")
    for p in pts:
        b = p["box"]
        side = (b[2] - b[0]) / max(b[3] - b[1], 1.0) >= SIDE_VIEW_AR
        z = cam.f * float(spec_for(ct)["height_m"]) / max(b[3] - b[1], 4.0) + (0.9 if side else HALF_LEN.get(ct, 2.4))
        z = min(z, max_z)
        x = p["X"] * z / max(p["Z"], 0.5)
        p["s"], p["d"] = p["s"] + z - p["Z"], p["d"] - (x - p["X"])
        p["X"], p["Z"], p["meas_std"] = round(x, 2), round(z, 2), round(max(p["meas_std"], 0.12 * z), 3)
    return True


def project_track_observations(obs, cam, vtype, y_bottom=None, curve=None, vx_at=None, s_ego=None,
                               max_z=MAX_TRACK_Z_M, vy_at=None, depth_scale=1.0, horizon_err=None, size_type=None):
    """Two-pass calibrated projection for a track's observations:
      Pass 1: clean ground-contact points establish empirical physical height/width anchors (k_h, k_w)
              using per-frame stabilized vanishing point `(vx(t), vy(t))` and instance mask wheel bottom when present.
      Pass 2: fuses metric monocular depth (`z_depth`, when annotated by `depth_geom`) with ground-plane depth
              via inverse-variance weighting, and handles hood-clipped boxes via metric depth or scale-anchored size.
    Where the horizon is known only roughly (horizon_err, e.g. a camera in the hand), the height of the vehicle in the picture counts more than
    the row in which it stands. Returns (pts_list, ratios, phys_height_m, phys_width_m).
    """
    from agents.stages.stage1_perception import depth_geom
    cam_local = copy.copy(cam)
    ct = canonical_type(size_type or vtype, "car")
    h_prior = float(spec_for(ct)["height_m"])
    ratios, kh_vals, kw_vals = [], [], []
    clean_hits = {}
    y_lim = (y_bottom - 2) if y_bottom is not None else (cam_local.h - 4)

    def _refined_box(o_):
        bx = list(o_["box"])
        vm = o_.get("v_mask")
        if vm is not None:
            bh_ = max(bx[3] - bx[1], 1.0)
            if bx[3] - 0.16 * bh_ <= float(vm) <= bx[3] + 2.0:
                bx[3] = float(vm)
        return bx

    for idx, o in enumerate(obs):
        if vx_at is not None:
            cam_local.vx = vx_at(o["t"])
        if vy_at is not None:
            cam_local.vy = vy_at(o["t"])
        bx = _refined_box(o)
        r = elevation_ratio(cam_local, bx, ct, y_bottom)
        if r is not None:
            ratios.append(r)
        g = ground_point(cam_local, bx, ct, y_bottom)
        if g is not None and 2.0 <= g[1] <= max_z:
            clean_hits[idx] = (g[0], g[1], cam_local.vx)
            x1, y1, x2, y2 = bx
            bw, bh = x2 - x1, y2 - y1
            unclipped = (x1 >= 4.0 and x2 <= cam_local.w - 4.0 and y1 >= 4.0 and y2 < y_lim)
            if unclipped and 4.0 <= g[1] <= 55.0 and bh >= 14.0 and bw >= 14.0:
                g_raw = cam_local.ground_from_pixel(0.5 * (x1 + x2), y2)
                if g_raw is not None and 4.0 <= g_raw[1] <= 55.0:
                    kh_vals.append(g_raw[1] * bh / max(cam_local.f, 1.0))
                    kw_vals.append(g_raw[1] * bw / max(cam_local.f, 1.0))

    phys_h = round(float(np.median(kh_vals)), 3) if len(kh_vals) >= 2 else None
    phys_w = round(float(np.median(kw_vals)), 3) if len(kw_vals) >= 2 else None
    h_anchor = max(0.65 * h_prior, min(1.60 * h_prior, phys_h)) if phys_h is not None else None
    w_anchor = phys_w
    # its height: what its type says, and what the ground says about it (a "truck" of the detector can be a pickup)
    h_std = 0.9 if not size_type and ct == "truck" else float(spec_for(ct)["height_std_m"])
    h_size, h_rel = h_prior, h_std / h_prior
    if phys_h is not None and 0.5 * h_prior <= phys_h <= 1.7 * h_prior:
        e_px = horizon_err(float(np.median([o["t"] for o in obs]))) if horizon_err is not None else 0.0
        z_typ = float(np.median([g[1] for g in clean_hits.values()])) if clean_hits else 20.0
        s_ph = phys_h * math.hypot(0.04, z_typ * e_px / max(cam.f * cam.H, 1.0))
        w_p, w_g = 1.0 / h_std ** 2, 1.0 / max(s_ph, 0.05) ** 2
        h_size, h_rel = (w_p * h_prior + w_g * phys_h) / (w_p + w_g), (w_p + w_g) ** -0.5 / h_prior

    whole = [(b[2] - b[0]) / max(b[3] - b[1], 1.0) for b in (o["box"] for o in obs) if b[0] >= 4.0 and b[2] <= cam.w - 4.0]
    crosses = bool(whole) and float(np.median(whole)) >= SIDE_VIEW_AR
    pts = []
    for idx, o in enumerate(obs):
        if vx_at is not None:
            cam_local.vx = vx_at(o["t"])
        if vy_at is not None:
            cam_local.vy = vy_at(o["t"])
        bx = _refined_box(o)
        z_d_raw = o.get("z_depth")
        z_d_iqr = o.get("z_depth_iqr", 1.0)
        side = (bx[2] - bx[0]) / max(bx[3] - bx[1], 1.0) >= SIDE_VIEW_AR
        extra = 0.9 if side else HALF_LEN.get(ct, 2.4)
        z_d_ctr = (float(z_d_raw) * float(depth_scale) + extra) if z_d_raw is not None else None

        if idx in clean_hits:
            X, Z, _ = clean_hits[idx]
            clipped = False
            if horizon_err is not None and bx[1] >= 4.0:        # also when the side of the picture cuts it: its height is still all there
                cut = bx[0] < 4.0 or bx[2] > cam_local.w - 4.0
                z_size = cam_local.f * h_size / max(bx[3] - bx[1], 4.0) + extra
                s_ground = math.hypot(0.3 + 0.03 * Z, Z * Z * horizon_err(o["t"]) / (cam_local.f * cam_local.H))
                s_size = math.hypot(0.3, z_size * math.hypot(SIZE_NOISE + (CUT_NOISE if cut else 0.0), h_rel))
                w_g, w_s = 1.0 / s_ground ** 2, 1.0 / s_size ** 2
                Z2 = (w_g * Z + w_s * z_size) / (w_g + w_s)
                if z_d_ctr is not None and abs(Z - z_size) <= 0.25 * Z2 and abs(z_d_ctr - Z2) > DEPTH_OFF * Z2:
                    z_d_ctr = None
                X, Z = X * Z2 / max(Z, 0.5), Z2
            if z_d_ctr is not None:
                Z_new, m_std = depth_geom.fuse_depth(Z, float(z_d_raw) + extra / max(float(depth_scale), 0.1),
                                                     scale=depth_scale, z_depth_iqr=z_d_iqr, ground_clipped=False)
                if Z_new is not None and 2.0 <= Z_new <= max_z:
                    X = X * (Z_new / max(Z, 0.5))
                    Z = Z_new
            else:
                m_std = max(0.45, 0.03 * Z)
        else:
            bw, bh = bx[2] - bx[0], bx[3] - bx[1]
            if h_anchor is None and z_d_ctr is None and bw < 0.16 * cam_local.w and bh < 0.14 * cam_local.h:
                continue
            gf = ground_point_with_fallback(cam_local, bx, ct, y_bottom=y_bottom,
                                            h_anchor=h_anchor, w_anchor=w_anchor)
            if gf is not None and 2.0 <= gf[1] <= max_z:
                X, Z, clipped = gf
                if z_d_ctr is not None and 2.0 <= z_d_ctr <= max_z:
                    Z_new, m_std = depth_geom.fuse_depth(Z, float(z_d_raw) + extra / max(float(depth_scale), 0.1),
                                                         scale=depth_scale, z_depth_iqr=z_d_iqr, ground_clipped=True)
                    if Z_new is not None:
                        X = X * (Z_new / max(Z, 0.5))
                        Z = Z_new
                else:
                    m_std = max(1.6, 0.10 * Z)
            elif z_d_ctr is not None and 2.0 <= z_d_ctr <= max_z:
                xc_u, _ = cam_local.undistort_pixel(0.5 * (bx[0] + bx[2]), bx[3])
                Z = z_d_ctr
                X = ((xc_u - cam_local.vx) / max(cam_local.f, 1.0)) * Z
                clipped = True
                m_std = max(1.1, 0.12 * Z)
            else:
                continue
        if not clipped:
            X = body_offset(cam_local, bx, max(Z - extra, 1.5), ct, side)
        cut = middle_when_cut(cam_local, bx, max(Z - extra, 1.5), ct) if not crosses and not side and not o.get("covered") else None
        if cut is not None:
            X, Z = cut
        se = float(s_ego(o["t"])) if s_ego is not None else 0.0
        off = float(curve.offset(se, Z)) if curve is not None else 0.0
        pts.append({
            "t": float(o["t"]),
            "s": se + float(Z),
            "d": -float(X) - off,
            "X": round(float(X), 2),
            "Z": round(float(Z), 2),
            "meas_std": round(float(m_std), 3),
            "clipped": bool(clipped),
            "box": [round(float(v), 1) for v in o["box"]],
            "conf": round(float(o.get("conf", 0.5)), 3),
        })
    if distance_from_size(pts, cam, size_type or vtype, max_z):
        phys_h = phys_w = None
    return pts, ratios, phys_h, phys_w


def _cosine_dist(a, b):
    if a is None or b is None:
        return None
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na <= 1e-6 or nb <= 1e-6:
        return None
    return max(0.0, min(1.0, 1.0 - float(np.dot(va, vb) / (na * nb))))


def _tracklet_endpoints(pts):
    """Estimate start/end (t, s, d, vs, vd) from a tracklet's projected points."""
    t0, s0, d0 = pts[0]["t"], pts[0]["s"], pts[0]["d"]
    t1, s1, d1 = pts[-1]["t"], pts[-1]["s"], pts[-1]["d"]
    k = min(len(pts), 6)
    if k >= 2:
        dt_a = max(pts[k - 1]["t"] - t0, 1e-3)
        vs0 = max(-35.0, min(35.0, (pts[k - 1]["s"] - s0) / dt_a))
        vd0 = max(-15.0, min(15.0, (pts[k - 1]["d"] - d0) / dt_a))
        dt_b = max(t1 - pts[-k]["t"], 1e-3)
        vs1 = max(-35.0, min(35.0, (s1 - pts[-k]["s"]) / dt_b))
        vd1 = max(-15.0, min(15.0, (d1 - pts[-k]["d"]) / dt_b))
    else:
        vs0 = vd0 = vs1 = vd1 = 0.0
    return {"t0": t0, "t1": t1, "s0": s0, "d0": d0, "s1": s1, "d1": d1,
            "vs0": vs0, "vd0": vd0, "vs1": vs1, "vd1": vd1}


def _median_feat(obs):
    feats = [o["feat"] for o in obs if o.get("feat") is not None]
    if not feats:
        return None
    m = np.median(np.asarray(feats, dtype=np.float32), axis=0)
    n = float(np.linalg.norm(m))
    return (m / n) if n > 1e-6 else None


def split_id_switches(obs, pts, frame_w=960.0):
    """Split a raw tracker ID when consecutive projected observations exhibit a physically impossible
    3D lateral + depth + visual-scale discontinuity (e.g. a foreground passing car exiting the left/right
    frame border right in front of an emerging background vehicle, causing 2D IoU ID-swap).

    Returns a list of `(seg_obs, seg_pts)` tuples. Normal smooth motion returns `[(obs, pts)]` unchanged.
    """
    if len(pts) < 4:
        return [(obs, pts)]
    w = max(float(frame_w or 960.0), 1.0)
    cuts = []
    for k in range(1, len(pts)):
        p0, p1 = pts[k - 1], pts[k]
        dt = float(p1["t"]) - float(p0["t"])
        if not (0.03 <= dt <= 0.35):
            continue
        dd = abs(float(p1["d"]) - float(p0["d"]))
        vd = dd / dt
        dZ = abs(float(p1["Z"]) - float(p0["Z"]))
        ds = float(p1["s"]) - float(p0["s"])
        b0, b1 = p0["box"], p1["box"]
        bh0 = max(float(b0[3]) - float(b0[1]), 1.0)
        bh1 = max(float(b1[3]) - float(b1[1]), 1.0)
        bh_ratio = min(bh0, bh1) / max(bh0, bh1)
        same_border = (b0[0] <= 4.0 and b1[0] <= 4.0) or (b0[2] >= w - 4.0 and b1[2] >= w - 4.0)
        unclipped_pair = (not p0.get("clipped")) and (not p1.get("clipped"))
        dist_3d = math.hypot(ds, dd)
        is_switch = (
            (same_border and dd >= 0.85 and vd >= 5.0 and dZ >= 0.9 and bh_ratio <= 0.78)
            or (unclipped_pair and dd >= 1.25 and vd >= 11.0 and dZ >= 1.4 and bh_ratio <= 0.74)
            or (unclipped_pair and dist_3d >= 5.0 and (dist_3d / dt) >= 55.0 and bh_ratio <= 0.72)
        )
        if is_switch:
            cuts.append(k)
    if not cuts:
        return [(obs, pts)]
    bounds = [0] + cuts + [len(pts)]
    segs = []
    for a, b in zip(bounds, bounds[1:]):
        seg_pts = pts[a:b]
        if len(seg_pts) < 2:
            continue
        t_lo, t_hi = float(seg_pts[0]["t"]), float(seg_pts[-1]["t"])
        seg_obs = [o for o in obs if t_lo - 1e-4 <= float(o["t"]) <= t_hi + 1e-4]
        if seg_obs:
            segs.append((seg_obs, seg_pts))
    return segs if segs else [(obs, pts)]


LONG_GONE = 0.2


def stitch_tracklets(tracklets, max_gap_s=3.0, max_rounds=3, frame_w=960.0):
    """Merge fragmented tracklets across brief occlusions using 3D kinematic extrapolation +
    appearance cosine similarity + class compatibility, solved globally with Hungarian assignment.

    Each element in `tracklets` is a dict with keys:
      `id`, `raw_ids`, `vtype`, `obs`, `pts`, `feat` (optional), `crops` (optional).
    Returns merged list of tracklets sorted by `id`.
    """
    if len(tracklets) < 2:
        return list(tracklets)
    from scipy.optimize import linear_sum_assignment

    fw = max(float(frame_w or 960.0), 1.0)
    items = [dict(tr) for tr in tracklets]
    for _ in range(max_rounds):
        n = len(items)
        if n < 2:
            break
        eps = [_tracklet_endpoints(tr["pts"]) for tr in items]
        BIG = 1e6
        cost = np.full((n, n), BIG, dtype=float)
        for i in range(n):
            ea, ta = eps[i], items[i]
            sg_a = set(ta.get("split_groups") or ())
            pa_last = ta["pts"][-1] if ta.get("pts") else None
            for j in range(n):
                if i == j:
                    continue
                eb, tb = eps[j], items[j]
                dt = eb["t0"] - ea["t1"]
                if not (0.04 <= dt <= max_gap_s):
                    continue
                # Never re-merge two segments that `split_id_switches()` explicitly separated
                sg_b = set(tb.get("split_groups") or ())
                if sg_a and sg_b and (sg_a & sg_b):
                    continue
                if not classes_compatible(ta["vtype"], tb["vtype"]):
                    continue
                # Never glue a foreground car exiting the left/right border onto a smaller car emerging behind it
                pb_first = tb["pts"][0] if tb.get("pts") else None
                if pa_last is not None and pb_first is not None and dt <= 0.8:
                    ba, bb = pa_last.get("box"), pb_first.get("box")
                    if ba and bb:
                        same_b = (float(ba[0]) <= 10.0 and float(bb[0]) <= 10.0) or (
                            float(ba[2]) >= fw - 10.0 and float(bb[2]) >= fw - 10.0
                        )
                        bh_a = max(float(ba[3]) - float(ba[1]), 1.0)
                        bh_b = max(float(bb[3]) - float(bb[1]), 1.0)
                        dZ_ab = float(pb_first.get("Z", 0.0)) - float(pa_last.get("Z", 0.0))
                        if same_b and (bh_b / bh_a) <= 0.78 and dZ_ab >= 0.8:
                            continue
                # Extrapolate both tracklets to midpoint of the occlusion gap (clamping noisy lateral velocity)
                half = 0.5 * dt
                vd_a = max(-3.5, min(3.5, ea["vd1"]))
                vd_b = max(-3.5, min(3.5, eb["vd0"]))
                sa = ea["s1"] + ea["vs1"] * half
                sb = eb["s0"] - eb["vs0"] * half
                da = ea["d1"] + vd_a * half
                db = eb["d0"] - vd_b * half
                ds_err = abs(sa - sb)
                dd_mid = abs(da - db)
                dt_lat = min(dt, 0.8)
                dd_fwd = abs((ea["d1"] + vd_a * dt_lat) - eb["d0"])
                dd_bwd = abs(ea["d1"] - (eb["d0"] - vd_b * dt_lat))
                dd_err = max(dd_mid, 0.5 * (dd_fwd + dd_bwd))
                dv_s = abs(ea["vs1"] - eb["vs0"])
                dv_d = abs(ea["vd1"] - eb["vd0"])
                app_d = _cosine_dist(ta.get("feat"), tb.get("feat"))
                if app_d is not None and app_d > 0.48:
                    continue
                # Allow realistic lane change behind a brief occluder when appearance strongly matches
                strong_app = (app_d is not None and app_d <= 0.36 and (ea["vs1"] * eb["vs0"] >= -2.0))
                gate_s = max(5.5, 5.0 + 4.0 * dt)
                gate_d = min(4.2, 1.5 + 1.4 * dt) if strong_app else min(2.0, 1.2 + 0.65 * dt)
                raw_d_lim = min(4.4, 1.8 + 1.4 * dt) if strong_app else min(2.6, 1.4 + 0.9 * dt)
                dv_s_gate = max(4.5, 3.5 * dt + 1.5)
                if ds_err > gate_s or dd_err > gate_d or abs(eb["d0"] - ea["d1"]) > raw_d_lim:
                    continue
                # Allow realistic braking/acceleration during brief occlusions; reject lane-swap speed teleports
                # (the speed at the end of a short track is noisy: it does not rule out what the way it made in the gap agrees with)
                v_gap = (eb["s0"] - ea["s1"]) / dt
                fits = 0.3 <= dt <= 1.0 and dd_err <= 1.0 and min(ea["vs1"], eb["vs0"]) - 1.0 <= v_gap <= max(ea["vs1"], eb["vs0"]) + 1.0 and dv_s <= 10.0
                if (ea["vs1"] * eb["vs0"] < -16.0) or (dv_s > dv_s_gate and not fits) or dv_d > 5.5:
                    continue
                app_term = (0.25 * app_d) if app_d is not None else 0.08
                c = (0.34 * (ds_err / gate_s) + 0.34 * (dd_err / gate_d)
                     + 0.16 * min(dv_s / dv_s_gate, 1.0) + app_term + 0.04 * (dt / max_gap_s))
                if c <= 0.75:
                    cost[i, j] = c
        for j in range(n):                                      # who was seen there just before is more likely than who has been gone for long
            gap = {i: eps[j]["t0"] - eps[i]["t1"] for i in range(n) if cost[i, j] < BIG}
            for i, dt in gap.items():
                if dt > 1.0 and min(gap.values()) < 0.5 * dt:
                    cost[i, j] += LONG_GONE
        row_ind, col_ind = linear_sum_assignment(cost)
        merges = []
        for r, c_idx in zip(row_ind, col_ind):
            if cost[r, c_idx] < 0.75:
                merges.append((r, c_idx))
        if not merges:
            break
        # Chain-resolve merges (if A->B and B->C in the same round, merge A<-B<-C into A)
        next_of = {r: c_idx for r, c_idx in merges}
        has_pred = set(next_of.values())
        consumed = set()
        new_items = []
        for i in range(n):
            if i in consumed or i in has_pred:
                continue
            chain = [i]
            cur = i
            while cur in next_of and next_of[cur] not in chain and next_of[cur] not in consumed:
                cur = next_of[cur]
                chain.append(cur)
            for idx_c in chain:
                consumed.add(idx_c)
            if len(chain) == 1:
                new_items.append(items[i])
                continue
            base = dict(items[chain[0]])
            merged_obs = list(base["obs"])
            merged_pts = list(base["pts"])
            merged_ids = list(base.get("raw_ids") or [base["id"]])
            merged_crops = list(base.get("crops") or [])
            merged_sg = set(base.get("split_groups") or ())
            for idx_c in chain[1:]:
                other = items[idx_c]
                merged_obs.extend(other["obs"])
                merged_pts.extend(other["pts"])
                merged_ids.extend(other.get("raw_ids") or [other["id"]])
                merged_crops.extend(other.get("crops") or [])
                merged_sg.update(other.get("split_groups") or ())
            merged_obs.sort(key=lambda o: o["t"])
            merged_pts.sort(key=lambda p: p["t"])
            # Deduplicate identical timestamps if any
            dedup_pts = []
            for p in merged_pts:
                if not dedup_pts or p["t"] > dedup_pts[-1]["t"] + 1e-4:
                    dedup_pts.append(p)
            base["obs"] = merged_obs
            base["pts"] = dedup_pts
            base["raw_ids"] = sorted(set(merged_ids))
            if merged_sg:
                base["split_groups"] = sorted(merged_sg)
            base["feat"] = _median_feat(merged_obs)
            if merged_crops:
                merged_crops.sort(key=lambda c_: c_.get("key", (0, 0.0)), reverse=True)
                base["crops"] = merged_crops[:4]
            types_all = [COCO_TO_VTYPE.get(int(o.get("cls", 2)), base["vtype"]) for o in merged_obs]
            base["vtype"] = max(set(types_all), key=types_all.count)
            new_items.append(base)
        # Keep any cyclic leftovers untouched
        for i in range(n):
            if i not in consumed:
                new_items.append(items[i])
        if len(new_items) == len(items):
            break
        items = new_items
    items.sort(key=lambda x: x["id"])
    return items


def classify(t, s, d, v_ego):
    """'same', 'oncoming', 'parked', 'crossing', or 'turning' from a smoothed track (t, s along the road,
    d across it). Uses path arc length, 85th-percentile speed, and heading change in addition to net
    displacement so turning/curved vehicles are never misclassified as 'parked'."""
    if len(t) < 2:
        return "same"
    ts = np.asarray(t, dtype=float)
    ss = np.asarray(s, dtype=float)
    ds = np.asarray(d, dtype=float)
    dur = max(float(ts[-1] - ts[0]), 1e-3)
    net_s = float(ss[-1] - ss[0])
    net_d = float(ds[-1] - ds[0])
    vs = net_s / dur
    vd = net_d / dur

    s_span = float(np.max(ss) - np.min(ss))
    d_span = float(np.max(ds) - np.min(ds))
    step_dt = np.maximum(np.diff(ts), 1e-3)
    step_dist = np.hypot(np.diff(ss), np.diff(ds))
    step_v = step_dist / step_dt
    v_p85 = float(np.percentile(step_v, 85)) if len(step_v) >= 4 else float(np.max(step_v))

    # Turning check (multi-point curved trajectory with >= 35 deg heading change and significant travel;
    # exclude straight-driving cars whose far-field tail drifts laterally while travelling >25 m along the road)
    if len(ts) >= 6 and s_span >= 4.0 and d_span >= 3.5 and v_p85 >= 2.0:
        m = max(2, len(ts) // 3)
        h_start = math.atan2(float(ds[m - 1] - ds[0]), float(ss[m - 1] - ss[0]))
        h_end = math.atan2(float(ds[-1] - ds[-m]), float(ss[-1] - ss[-m]))
        dh = abs(((h_end - h_start + math.pi) % (2.0 * math.pi)) - math.pi)
        first_half_d_span = float(np.max(ds[:max(3, len(ds) // 2)]) - np.min(ds[:max(3, len(ds) // 2)]))
        if dh >= math.radians(35.0) and not (s_span >= 25.0 and abs(vs) >= 3.5 and first_half_d_span < 2.2):
            return "turning"

    # Crossing check
    if (abs(vd) > 2.0 and abs(vd) > 0.6 * abs(vs)) or (
        d_span >= 4.5 and d_span > 1.2 * max(s_span, 1.0) and abs(net_d) >= 3.5 and v_p85 >= 1.8
    ):
        return "crossing"

    # Parked check: require both net velocity AND spatial extent / active speed to be genuinely small
    if abs(vs) < 1.5 and abs(vd) < 1.5 and s_span < 3.5 and d_span < 3.0 and (len(ts) <= 3 or v_p85 < 2.2):
        return "parked"

    if abs(vs) < 0.8 and d_span >= 3.5 and v_p85 >= 1.8:
        return "crossing"
    return "same" if vs >= 0.0 else "oncoming"


def to_road_tracks(raw, cam, s_ego, y_bottom=None, min_obs=MIN_OBS, curve=None, vx_at=None,
                   stitch=True, crops_map=None, max_z=MAX_TRACK_Z_M, vy_at=None, size_types=None):
    """Raw tracks -> smoothed, stitched road-coordinate track dicts.

    Preserves all legacy keys (`id`, `type`, `color`, `kind`, `t`, `s`, `z`, `d`, `v`, `first_t`,
    `last_t`, `n_obs`, `elev_ratio`) and enriches each track with `raw_ids`, `v_s`, `v_d`, `heading`,
    `phys_height_m`, `phys_width_m`, `coco_counts`, `type_confidence`, `signals`, and per-frame `frames`.
    size_types: {raw id: type} where the type is known better than from the detector; only the size of the vehicle is taken from it.
    """
    from agents.stages.stage1_perception import depth_geom
    from agents.stages.stage1_perception import traj_smoothing
    from agents.stages.stage1_perception import vehicle_signals
    raw = without_reflections(raw, y_bottom)
    mark_covered(raw)
    cam_base = copy.copy(cam)
    # Calibrate global metric-depth scale factor against clean mid-range pinhole anchors if z_depth is present
    anchor_pairs = []
    cam_probe = copy.copy(cam_base)
    for obs in (raw or {}).values():
        for o in obs:
            if o.get("z_depth") is None:
                continue
            if vx_at is not None:
                cam_probe.vx = vx_at(o["t"])
            if vy_at is not None:
                cam_probe.vy = vy_at(o["t"])
            g_a = cam_probe.ground_from_pixel(0.5 * (o["box"][0] + o["box"][2]), o.get("v_mask") or o["box"][3])
            if g_a is not None and 5.0 <= g_a[1] <= 38.0:
                anchor_pairs.append((float(o["z_depth"]), float(g_a[1])))
    depth_scale = depth_geom.calibrate_depth_scale(anchor_pairs)
    sizes = size_types or {}
    horizon_err = horizon_error(raw, cam_base, y_bottom, vy_at)

    tracklets = []
    min_pre = min(2, int(min_obs)) if stitch else int(min_obs)
    next_tid = max([int(k) for k in (raw or {})] + [0]) + 1
    for tid, obs in sorted((raw or {}).items()):
        if not obs:
            continue
        types = [COCO_TO_VTYPE.get(int(o.get("cls", 2)), "car") for o in obs]
        vtype = max(set(types), key=types.count)
        pts, ratios, phys_h, phys_w = project_track_observations(
            obs, cam_base, vtype, y_bottom=y_bottom, curve=curve, vx_at=vx_at, s_ego=s_ego,
            max_z=max_z, vy_at=vy_at, depth_scale=depth_scale, horizon_err=horizon_err, size_type=sizes.get(tid),
        )
        if len(pts) < min_pre:
            continue
        segs = split_id_switches(obs, pts, frame_w=cam_base.w)
        orig_crops = list(crops_map[int(tid)]) if (crops_map is not None and int(tid) in crops_map) else []
        for seg_idx, (seg_obs, seg_pts) in enumerate(segs):
            if len(segs) > 1:
                seg_types = [COCO_TO_VTYPE.get(int(o.get("cls", 2)), vtype) for o in seg_obs]
                seg_vt = max(set(seg_types), key=seg_types.count)
                seg_pts, seg_ratios, seg_ph, seg_pw = project_track_observations(
                    seg_obs, cam_base, seg_vt, y_bottom=y_bottom, curve=curve, vx_at=vx_at, s_ego=s_ego,
                    max_z=max_z, vy_at=vy_at, depth_scale=depth_scale, horizon_err=horizon_err, size_type=sizes.get(tid),
                )
                if len(seg_pts) < min_pre:
                    continue
                if seg_idx == 0:
                    seg_tid = int(tid)
                else:
                    seg_tid = next_tid
                    next_tid += 1
                t_lo, t_hi = float(seg_pts[0]["t"]), float(seg_pts[-1]["t"])
                seg_crops = [c for c in orig_crops if t_lo - 1e-3 <= float(c.get("t", -1.0)) <= t_hi + 1e-3]
            else:
                seg_tid = int(tid)
                seg_vt = vtype
                seg_ratios, seg_ph, seg_pw = ratios, phys_h, phys_w
                seg_crops = orig_crops
            tr_item = {
                "id": seg_tid,
                # Keep raw_ids disjoint across split segments so two distinct tracks never claim the same raw ID
                "raw_ids": [seg_tid] if (len(segs) > 1 and seg_idx > 0) else [int(tid)],
                "split_groups": [int(tid)] if len(segs) > 1 else [],
                "vtype": seg_vt,
                "obs": seg_obs,
                "pts": seg_pts,
                "ratios": seg_ratios,
                "phys_h": seg_ph,
                "phys_w": seg_pw,
                "feat": _median_feat(seg_obs),
            }
            if seg_crops:
                tr_item["crops"] = seg_crops
            tracklets.append(tr_item)

    if stitch and len(tracklets) >= 2:
        tracklets = stitch_tracklets(tracklets, frame_w=cam_base.w)

    out = []
    for tl in tracklets:
        obs = tl["obs"]
        pts = tl["pts"]
        if len(pts) < min_obs:
            continue
        vtype = tl["vtype"]
        # Re-aggregate ratios and physical sizes cleanly if tracklets were stitched
        if len(tl["raw_ids"]) > 1:
            pts, ratios, phys_h, phys_w = project_track_observations(
                obs, cam_base, vtype, y_bottom=y_bottom, curve=curve, vx_at=vx_at, s_ego=s_ego,
                max_z=max_z, vy_at=vy_at, depth_scale=depth_scale, horizon_err=horizon_err,
                size_type=next((sizes[i] for i in tl["raw_ids"] if i in sizes), None),
            )
            if len(pts) < min_obs:
                continue
        else:
            ratios, phys_h, phys_w = tl.get("ratios") or [], tl.get("phys_h"), tl.get("phys_w")

        ts = np.array([p["t"] for p in pts], dtype=float)
        ss = np.array([p["s"] for p in pts], dtype=float)
        ds = np.array([p["d"] for p in pts], dtype=float)
        ms = np.array([p["meas_std"] for p in pts], dtype=float)
        try:
            sm = traj_smoothing.smooth_trajectory(
                ts, ss, ds,
                vtype=vtype if vtype in traj_smoothing.LIMITS else "car",
                dt=0.1, meas_std=ms, process_std=1.5,
            )
            t_s, s_s, d_s, h_s, v_s = sm["times"], sm["x"], sm["y"], sm["h"], sm["v"]
        except Exception:
            continue

        # Prefer color from the largest unclipped observations
        cols = [
            o.get("color")
            for o in sorted(obs, key=lambda o_: -(o_["box"][2] - o_["box"][0]) * (o_["box"][3] - o_["box"][1]))[:7]
            if o.get("color")
        ]
        color = max(set(cols), key=cols.count) if cols else None
        kind = classify(t_s, s_s, d_s, None)
        dur = float(t_s[-1] - t_s[0]) if len(t_s) >= 2 else 0.0
        v_med = float(np.median(np.abs(v_s))) if len(v_s) else 0.0
        if kind != "parked" and dur < 0.6 and v_med > 25.0:
            continue
        sign = -1.0 if kind == "oncoming" else 1.0
        vs_arr = np.gradient(s_s, t_s) if len(t_s) >= 2 else np.zeros_like(s_s)
        vd_arr = np.gradient(d_s, t_s) if len(t_s) >= 2 else np.zeros_like(d_s)

        coco_counts = {}
        confs = []
        for o in obs:
            vt_o = COCO_TO_VTYPE.get(int(o.get("cls", 2)), "car")
            coco_counts[vt_o] = coco_counts.get(vt_o, 0) + 1
            if o.get("conf") is not None:
                confs.append(float(o["conf"]))
        mean_conf = float(np.mean(confs)) if confs else 0.5

        entry = {
            "id": int(tl["id"]),
            "raw_ids": [int(x) for x in tl.get("raw_ids") or [tl["id"]]],
            "split_from": [int(x) for x in tl.get("split_groups") or []],      # ids whose track was cut in pieces, one of which is this
            "type": vtype,
            "type_confidence": round(min(0.65, mean_conf) if vtype in ("car", "truck") else min(0.85, mean_conf), 3),
            "color": color,
            "kind": kind,
            "t": [round(float(x), 2) for x in t_s],
            "s": [round(float(x), 2) for x in s_s],
            "z": [round(float(x - s_ego(tt)), 2) for x, tt in zip(s_s, t_s)],
            "d": [round(float(x), 2) for x in d_s],
            "v": [round(float(x) * sign, 2) for x in v_s],
            "v_s": [round(float(x), 2) for x in vs_arr],
            "v_d": [round(float(x), 2) for x in vd_arr],
            "heading": [round(float(x), 3) for x in h_s],
            "first_t": round(float(t_s[0]), 2),
            "last_t": round(float(t_s[-1]), 2),
            "n_obs": len(pts),
            "elev_ratio": round(float(np.median(ratios)), 3) if len(ratios) >= 3 else None,
            "phys_height_m": phys_h,
            "phys_width_m": phys_w,
            "coco_counts": coco_counts,
            "signals": vehicle_signals.summarize_track_lights(obs),
            "frames": [
                {
                    "t": round(p["t"], 3),
                    "box": p["box"],
                    "conf": p["conf"],
                    "X": p["X"],
                    "Z": p["Z"],
                    "s": round(p["s"], 2),
                    "d": round(p["d"], 2),
                    "clipped": p["clipped"],
                    "std": p["meas_std"],
                }
                for p in pts
            ],
        }
        if crops_map is not None:
            # Update crops_map keyed by final stitched track ID
            merged_c = tl.get("crops")
            if merged_c:
                crops_map[int(tl["id"])] = merged_c
        if tl.get("feat") is not None:
            entry["_feat"] = tl["feat"]
        out.append(entry)
    out = deduplicate_tracks(out, frame_w=cam_base.w, frame_h=cam_base.h)
    for entry in out:
        entry.pop("_feat", None)
    return out


def _box_iou_2d(b1, b2):
    """2D IoU between `[x1, y1, x2, y2]` boxes."""
    ix1, iy1 = max(float(b1[0]), float(b2[0])), max(float(b1[1]), float(b2[1]))
    ix2, iy2 = min(float(b1[2]), float(b2[2])), min(float(b1[3]), float(b2[3]))
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a1 = max(0.0, float(b1[2]) - float(b1[0])) * max(0.0, float(b1[3]) - float(b1[1]))
    a2 = max(0.0, float(b2[2]) - float(b2[0])) * max(0.0, float(b2[3]) - float(b2[1]))
    return inter / max(a1 + a2 - inter, 1e-6)


def _merge_two_tracks(a, b):
    """Concatenate chronologically-disjoint tracks `a` (earlier) and `b` (later) into one track dict."""
    merged = dict(a)
    # Keep track `a` points before `b["first_t"]`, then `b` points
    t_cut = float(b["t"][0]) if b.get("t") else float(b.get("first_t", 0.0))
    keep_idx = [k for k, t_ in enumerate(a.get("t") or []) if float(t_) < t_cut - 1e-4]
    for key in ("t", "s", "z", "d", "v", "v_s", "v_d", "heading"):
        va = a.get(key) or []
        vb = b.get(key) or []
        if va or vb:
            merged[key] = [va[k] for k in keep_idx if k < len(va)] + list(vb)
    fa = [f for f in (a.get("frames") or []) if float(f.get("t", 0.0)) < t_cut - 1e-4]
    fb = list(b.get("frames") or [])
    merged["frames"] = fa + fb
    merged["first_t"] = round(float(merged["t"][0]), 2) if merged.get("t") else a.get("first_t")
    merged["last_t"] = round(float(merged["t"][-1]), 2) if merged.get("t") else b.get("last_t")
    merged["n_obs"] = int(a.get("n_obs", 0)) + int(b.get("n_obs", 0))
    merged["raw_ids"] = sorted(set((a.get("raw_ids") or [a["id"]]) + (b.get("raw_ids") or [b["id"]])))
    merged["split_from"] = sorted(set((a.get("split_from") or []) + (b.get("split_from") or [])))
    if not merged.get("color") and b.get("color"):
        merged["color"] = b["color"]
    return merged


def deduplicate_tracks(tracks, frame_w=960.0, frame_h=540.0):
    """Rule 3 (SCENARIO_RULES.md): Prevent creating extra/duplicate cars from:
    1. Temporally overlapping spatial or 2D-IoU double detections of the same physical vehicle.
    2. A vehicle exiting behind/beside the dashcam FOV (near camera bottom/side border), changing lanes
       behind the camera, and re-entering the FOV under a new tracker ID."""
    if not tracks or len(tracks) < 2:
        return list(tracks or [])

    items = [dict(tr) for tr in tracks]

    # Pass 1: Temporally overlapping spatial / 2D-IoU duplicates (keep richer track, absorb raw_ids)
    # Sort descending by quality so higher-quality tracks survive and absorb weaker duplicates
    order = sorted(
        range(len(items)),
        key=lambda i: (-(items[i].get("n_obs") or len(items[i].get("t") or [])),
                       -(float(items[i].get("last_t", 0.0)) - float(items[i].get("first_t", 0.0))),
                       int(items[i]["id"])),
    )
    dropped = set()
    for oi in range(len(order)):
        ia = order[oi]
        if ia in dropped:
            continue
        ta = items[ia]
        ta_t0, ta_t1 = float(ta.get("first_t", 0.0)), float(ta.get("last_t", 0.0))
        for oj in range(oi + 1, len(order)):
            ib = order[oj]
            if ib in dropped:
                continue
            tb = items[ib]
            tb_t0, tb_t1 = float(tb.get("first_t", 0.0)), float(tb.get("last_t", 0.0))
            ov_lo, ov_hi = max(ta_t0, tb_t0), min(ta_t1, tb_t1)
            t_ov = ov_hi - ov_lo
            if t_ov <= 0.05:
                continue
            min_dur = max(min(ta_t1 - ta_t0, tb_t1 - tb_t0), 0.1)
            if t_ov < 0.4 * min_dur and t_ov < 0.6:
                continue
            n_samp = max(2, int(round(t_ov / 0.2)) + 1)
            ts_c = [ov_lo + t_ov * k / (n_samp - 1) for k in range(n_samp)]
            ds_diffs, dd_diffs = [], []
            for tc in ts_c:
                pa, pb = position_at(ta, tc), position_at(tb, tc)
                if pa is not None and pb is not None:
                    ds_diffs.append(abs(pa[0] - pb[0]))
                    dd_diffs.append(abs(pa[1] - pb[1]))
            if not ds_diffs:
                continue
            med_ds = float(np.median(ds_diffs))
            med_dd = float(np.median(dd_diffs))
            fa = ta.get("frames") or []
            fb = tb.get("frames") or []
            ious = []
            if fa and fb and med_ds < 8.0 and med_dd < 3.5:
                for f_b in fb:
                    tb_f = float(f_b.get("t", -99.0))
                    if ov_lo - 0.1 <= tb_f <= ov_hi + 0.1 and f_b.get("box"):
                        best_a = min(fa, key=lambda f_a: abs(float(f_a.get("t", -99.0)) - tb_f), default=None)
                        if best_a and abs(float(best_a.get("t", -99.0)) - tb_f) <= 0.12 and best_a.get("box"):
                            ious.append(_box_iou_2d(best_a["box"], f_b["box"]))
            med_iou = float(np.median(ious)) if ious else None
            # When 2D image boxes exist for both simultaneous tracks, two visibly separate bumper-to-bumper
            # vehicles in a waiting queue (med_iou < 0.25, e.g. Video 3 T1 & T3) must NOT be merged as duplicates.
            if len(ious) >= 2:
                is_dup = (med_ds < 3.5 and med_dd < 2.0 and med_iou >= 0.25) or (
                    classes_compatible(ta.get("type", "car"), tb.get("type", "car"))
                    and med_ds < 8.0 and med_dd < 3.5 and med_iou >= 0.45
                )
            else:
                is_dup = (med_ds < 3.5 and med_dd < 2.0)
            if is_dup:
                ta["raw_ids"] = sorted(set((ta.get("raw_ids") or [ta["id"]]) + (tb.get("raw_ids") or [tb["id"]])))
                dropped.add(ib)

    items = [items[i] for i in range(len(items)) if i not in dropped]

    # Pass 2: Behind-camera exit & lane-change re-entry duplicate suppression.
    # If Track A leaves near the bottom/side border of the camera (Z <= 9 m or border-clipped) and Track B
    # emerges shortly after (0.15..4.0 s) on the same carriageway with matching class, consistent speed,
    # plausible behind-camera lane change (<= 6.5 m), and compatible appearance/color, merge B into A.
    def _near_camera_edge(tr, at_end=True):
        zs = tr.get("z") or []
        frames = tr.get("frames") or []
        z_val = float(zs[-1] if at_end else zs[0]) if zs else 99.0
        if z_val <= 9.0:
            return True
        if frames:
            fr = frames[-1] if at_end else frames[0]
            bx = fr.get("box")
            z_fr = float(fr.get("Z", z_val))
            if fr.get("clipped") and z_fr <= 15.0:
                return True
            if bx and z_fr <= 14.0 and (
                float(bx[0]) <= 14.0 or float(bx[2]) >= float(frame_w) - 14.0 or float(bx[3]) >= float(frame_h) - 18.0
            ):
                return True
        return False

    def _end_vs(tr, at_end=True):
        vs = tr.get("v_s") or []
        if vs:
            sl = vs[-4:] if at_end else vs[:4]
            return float(np.median(sl))
        ts_ = tr.get("t") or []
        ss_ = tr.get("s") or []
        if len(ts_) >= 2:
            if at_end:
                return (float(ss_[-1]) - float(ss_[-2])) / max(float(ts_[-1]) - float(ts_[-2]), 0.1)
            return (float(ss_[1]) - float(ss_[0])) / max(float(ts_[1]) - float(ts_[0]), 0.1)
        return 0.0

    changed = True
    while changed and len(items) >= 2:
        changed = False
        items.sort(key=lambda x: (float(x.get("first_t", 0.0)), int(x["id"])))
        best_pair = None
        for i in range(len(items)):
            ta = items[i]
            if ta.get("kind") not in ("same", "turning") or not _near_camera_edge(ta, at_end=True):
                continue
            va_end = _end_vs(ta, at_end=True)
            for j in range(len(items)):
                if i == j:
                    continue
                tb = items[j]
                if tb.get("kind") not in ("same", "turning"):
                    continue
                dt_gap = float(tb.get("first_t", 0.0)) - float(ta.get("last_t", 0.0))
                if not (0.15 <= dt_gap <= 4.0):
                    continue
                if not _near_camera_edge(tb, at_end=False):
                    continue
                # Never merge a foreground car exiting a left/right border with a smaller car immediately emerging behind it
                fa_l = (ta.get("frames") or [])[-1:]
                fb_f = (tb.get("frames") or [])[:1]
                if dt_gap <= 0.8 and fa_l and fb_f and fa_l[0].get("box") and fb_f[0].get("box"):
                    ba_d, bb_d = fa_l[0]["box"], fb_f[0]["box"]
                    same_b_d = (float(ba_d[0]) <= 10.0 and float(bb_d[0]) <= 10.0) or (
                        float(ba_d[2]) >= float(frame_w) - 10.0 and float(bb_d[2]) >= float(frame_w) - 10.0
                    )
                    bh_ad = max(float(ba_d[3]) - float(ba_d[1]), 1.0)
                    bh_bd = max(float(bb_d[3]) - float(bb_d[1]), 1.0)
                    dZ_d = float(fb_f[0].get("Z", 0.0)) - float(fa_l[0].get("Z", 0.0))
                    if same_b_d and (bh_bd / bh_ad) <= 0.78 and dZ_d >= 0.8:
                        continue
                if not classes_compatible(ta.get("type", "car"), tb.get("type", "car")):
                    continue
                vb_start = _end_vs(tb, at_end=False)
                if va_end * vb_start < -4.0:
                    continue
                if not ta.get("s") or not tb.get("s") or not ta.get("d") or not tb.get("d"):
                    continue
                # the speeds at the border are noisy: they do not rule out a car that was seen at this place less than a second before
                v_gap = (float(tb["s"][0]) - float(ta["s"][-1])) / dt_gap
                fits = dt_gap <= 1.0 and abs(float(tb["d"][0]) - float(ta["d"][-1])) <= 2.6 and (
                    min(va_end, vb_start) - 1.0 <= v_gap <= max(va_end, vb_start) + 1.0)
                if abs(va_end - vb_start) > max(6.5, 4.0 + 2.0 * dt_gap) and not fits:
                    continue
                s_pred = float(ta["s"][-1]) + 0.5 * (va_end + vb_start) * dt_gap
                ds_err = abs(s_pred - float(tb["s"][0]))
                dd_gap = abs(float(tb["d"][0]) - float(ta["d"][-1]))
                if ds_err > max(8.5, 5.0 + 4.0 * dt_gap) or dd_gap > 6.5:
                    continue
                app_d = _cosine_dist(ta.get("_feat"), tb.get("_feat"))
                ca, cb = ta.get("color"), tb.get("color")
                if app_d is not None:
                    if app_d > 0.38:
                        continue
                else:
                    # Without appearance embedding, require non-contradictory colors and at least one color match
                    if not (ca and cb and ca == cb):
                        continue
                if ca and cb and ca != cb and (app_d is None or app_d > 0.28):
                    continue
                score = ds_err / 10.0 + dd_gap / 7.0 + (app_d if app_d is not None else 0.15)
                if best_pair is None or score < best_pair[0]:
                    best_pair = (score, i, j)
        if best_pair is not None:
            _, bi, bj = best_pair
            items[bi] = _merge_two_tracks(items[bi], items[bj])
            items.pop(bj)
            changed = True

    items.sort(key=lambda x: int(x["id"]))
    return items


def position_at(track, t):
    """(s, d) of a road track at time t (inside its time range), or None."""
    if not track["t"] or t < track["t"][0] - 1e-6 or t > track["t"][-1] + 1e-6:
        return None
    return float(np.interp(t, track["t"], track["s"])), float(np.interp(t, track["t"], track["d"]))


def crash_tracks(tracks, t_crash, ego_involved=True, window=(-2.0, 0.5), max_ego_m=15.0, max_pair_m=6.0, color=None):
    """Ids of the tracks that are the crash vehicles, so that they are not replayed twice."""
    if ego_involved:
        ts = [t_crash + window[0] + 0.1 * i for i in range(int(round((window[1] - window[0]) / 0.1)) + 1)]
        cands = []
        for tr in tracks:
            dmin = min((math.hypot(z, d) for z, d in ego_relative(tr, ts)), default=None)
            if dmin is not None and dmin <= max_ego_m:
                cands.append((0 if color and tr.get("color") == color else 1, dmin, tr["id"]))
        return [min(cands)[2]] if cands else []
    best = None
    for i, a in enumerate(tracks):
        for b in tracks[i + 1:]:
            pa, pb = position_at(a, t_crash), position_at(b, t_crash)
            if pa is None or pb is None:
                continue
            dist = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            if dist <= max_pair_m and (best is None or dist < best[0]):
                best = (dist, [a["id"], b["id"]])
    return best[1] if best else []


def converging_cutin_track(tracks, t_crash, side="left", window=(-2.5, 2.5), color=None, lane_w=3.5):
    """Find the track actively cutting into the ego lane around `t_crash` (starting on `side` >= 0.4 lanes away and
    moving laterally toward d = 0), plus an optional occluded predecessor track slightly earlier on the same path."""
    sign = 1.0 if side != "right" else -1.0
    lo_t, hi_t = t_crash + window[0], t_crash + window[1]
    cands = []
    for tr in tracks:
        ts, ds, zs = tr.get("t") or [], tr.get("d") or [], tr.get("z") or []
        if len(ts) < 2 or not ds or not zs:
            continue
        if tr.get("last_t", ts[-1]) < lo_t or tr.get("first_t", ts[0]) > hi_t:
            continue
        i_pk = max(range(len(ds)), key=lambda i: ds[i] * sign)
        d_pk = ds[i_pk]
        if d_pk * sign < 0.4 * lane_w:
            continue
        d_inward = (d_pk - ds[-1]) * sign
        dur = max(ts[-1] - ts[i_pk], 0.1)
        min_z = min(zs)
        if d_inward >= 0.7 and d_inward / dur >= 0.8 and min_z <= 18.0 and abs(ds[-1]) <= 6.5:
            score = abs(ds[-1]) + 0.3 * min_z - 0.5 * d_inward
            cands.append((0 if (color and tr.get("color") == color) else 1, score, tr["id"], tr, d_pk))
    if not cands:
        return None
    _, _, _, tr, d_pk = min(cands)
    prev_cands = []
    for p in tracks:
        if p["id"] == tr["id"] or not p.get("d") or not p.get("z") or not p.get("t"):
            continue
        dt_gap = tr["t"][0] - p["t"][-1]
        if p.get("s") and tr.get("s"):                          # it has to get from there to here
            v_p = 0.5 * ((p.get("v") or [0.0])[-1] + (tr.get("v") or [0.0])[0])
            if abs(tr["s"][0] - p["s"][-1] - v_p * dt_gap) > 5.0 + 5.0 * max(dt_gap, 0.0):
                continue
        if 0.05 <= dt_gap <= 1.8 and p["d"][0] * sign >= 0.4 * lane_w and p["d"][-1] * sign >= d_pk * sign - 0.5:
            d_gap = min(abs(p["d"][-1] - tr["d"][0]), abs(p["d"][-1] - d_pk))
            if d_gap <= 3.0 and abs(p["z"][-1] - tr["z"][0]) <= 12.0:
                col_pen = 0 if (tr.get("color") and p.get("color") == tr.get("color")) else 1
                prev_cands.append((col_pen, d_gap, p["id"], p))
    prev = min(prev_cands)[-1] if prev_cands else None
    skip_ids = ([prev["id"]] if prev else []) + [tr["id"]]
    d_start = max(abs(d_pk), abs(prev["d"][0]) if prev else 0.0)
    lane_offset = max(1, int(round(d_start / max(lane_w, 1.0))))
    v_tr = [abs(v) for v in (tr.get("v") or [])]
    v_prev = [abs(v) for v in (prev.get("v") or [])] if prev else []
    if len(v_tr) >= 4:
        v_meas = float(np.median(v_tr))
    else:
        v_vals = v_tr + v_prev
        v_meas = float(np.median(v_vals)) if v_vals else 0.0
    t_impact = round(float(tr["t"][-1]) + 0.15, 2)
    side_strike = bool(abs(float(tr["d"][-1])) >= 1.8 and float(tr["z"][-1]) <= 12.0)
    return {"track": tr, "prev_track": prev, "skip_ids": skip_ids, "d_start": round(float(d_start), 2),
            "lane_offset": lane_offset, "v_meas": round(v_meas, 2), "t_impact": t_impact,
            "side_strike": side_strike}


TOUCH_WITHIN_S = 1.0          # a vehicle that touched the ego car was seen this close to the moment of it
COARSE_S = 1.5                # how far off the moment of an event can be that was found with a few frames a second
TOUCH_SIDE_M = 1.9            # centres of two cars side by side that touch
TOUCH_AHEAD_M = 4.7           # ... one behind the other
TOUCH_CLEAR_M = 1.5           # a vehicle that passes with more room than this did not touch


def touched_ego_track(tracks, t_event):
    """The track of the vehicle whose own motion brings it onto the ego car around t_event: each one is followed on with the speed it had
    against the camera when it was last seen, until it is beside (or at) the ego car, and the room that is left between them counts.
    {"track", "t_impact", "room_m"} or None. Most of the contact is outside the picture, so the last look at it has to say it."""
    best = None
    for tr in tracks:
        fr = [(float(f["t"]), float(f["X"]), float(f["Z"])) for f in tr.get("frames") or [] if f.get("X") is not None and f.get("Z") is not None]
        rows = np.array([r for r in fr if r[0] <= t_event + TOUCH_WITHIN_S])
        if len(rows) < 4 or rows[-1, 0] < t_event - TOUCH_WITHIN_S or tr.get("kind") == "parked":
            continue
        last = rows[rows[:, 0] >= rows[-1, 0] - 1.0]
        if len(last) < 4 or last[-1, 0] - last[0, 0] < 0.3:
            continue
        (vx, _), (vz, _) = np.polyfit(last[:, 0], last[:, 1], 1), np.polyfit(last[:, 0], last[:, 2], 1)
        t0, x, z = last[-1, 0], float(np.median(last[-3:, 1])), float(np.median(last[-3:, 2]))
        wait = 0.0 if abs(z) <= TOUCH_AHEAD_M else ((z - TOUCH_AHEAD_M) / -vz if vz < -0.3 else 99.0)
        if t0 + wait > t_event + 2.5:
            continue
        vx, after = float(np.clip(vx, -3.0, 3.0)), 0.0
        if vx * x < 0.0 and abs(vx) > 0.5:                      # side by side it still closes in, as long as they are beside each other
            after = float(np.clip((abs(x + vx * min(wait, 1.5)) - TOUCH_SIDE_M) / abs(vx), 0.0, 1.0))
            if abs(z + vz * (wait + after)) > TOUCH_AHEAD_M + 0.1:
                after = 0.0
        x_then, wait = x + vx * (min(wait, 1.5) + after), wait + after
        room = max(abs(x_then) - TOUCH_SIDE_M, 0.0) if x_then * x > 0.0 else 0.0
        cost = room + 0.3 * abs(t0 + wait - t_event)
        if room <= TOUCH_CLEAR_M and (best is None or cost < best[0]):
            best = (cost, tr, min(max(t0 + 0.15, t_event - TOUCH_WITHIN_S), t_event + TOUCH_WITHIN_S), room)
    return best and {"track": best[1], "t_impact": round(best[2], 2), "room_m": round(best[3], 2)}


def pieces_of(tracks, raw_ids):
    """The tracks of a vehicle that the detector followed as raw_ids, in order of time. A track that was cut at a jump goes on under another
    id ("split_from"); such a piece belongs to the vehicle when it goes on where the others stop, otherwise the detector had changed to another one."""
    ids = {int(i) for i in raw_ids}
    mine = [tr for tr in tracks if tr.get("t") and ids & ({int(tr["id"])} | {int(i) for i in tr.get("raw_ids") or []})]
    cut = sorted((tr for tr in tracks if tr.get("t") and tr not in mine and ids & {int(i) for i in tr.get("split_from") or []}), key=lambda tr: -len(tr["t"]))
    for tr in cut:
        def goes_on(q):
            a, b = (tr, q) if tr["t"][0] <= q["t"][0] else (q, tr)
            dt = b["t"][0] - a["t"][-1]
            ds = b["s"][0] - a["s"][-1] - (a.get("v") or [0.0])[-1] * max(dt, 0.0)
            return dt >= -0.3 and abs(b["d"][0] - a["d"][-1]) <= 3.0 + 2.0 * max(dt, 0.0) and abs(ds) <= 5.0 + 5.0 * max(dt, 0.0)
        near = min(mine, key=lambda q: max(q["t"][0] - tr["t"][-1], tr["t"][0] - q["t"][-1]), default=None)
        if near is None or goes_on(near):
            mine.append(tr)
    return sorted(mine, key=lambda tr: tr["t"][0])


def ego_relative(track, ts):
    """[(Z ahead of the ego car, d across)] of a track at the times it covers (needs track["z"] sampled like track["t"])."""
    out = []
    for t in ts:
        if track["t"] and track["t"][0] <= t <= track["t"][-1] and track.get("z"):
            out.append((float(np.interp(t, track["t"], track["z"])), float(np.interp(t, track["t"], track["d"]))))
    return out


def build_tracks_manifest(tracks, video=None, cam=None, ego_type="car", roles=None, duration_s=None):
    """Create a clean JSON-serializable `dashcam_tracks.json` manifest summarizing every tracked vehicle."""
    roles = roles or {}
    by_type = {}
    out_tracks = []
    for tr in tracks or []:
        tid = int(tr["id"])
        vt = tr.get("type") or "car"
        by_type[vt] = by_type.get(vt, 0) + 1
        rec = {
            "id": tid,
            "raw_ids": tr.get("raw_ids") or [tid],
            "type": vt,
            "type_confidence": tr.get("type_confidence"),
            "type_probs": tr.get("type_probs"),
            "color": tr.get("color"),
            "orientation": tr.get("orientation"),
            "kind": tr.get("kind"),
            "role": roles.get(tid, tr.get("role", "traffic")),
            "first_t": tr.get("first_t"),
            "last_t": tr.get("last_t"),
            "n_obs": tr.get("n_obs"),
            "phys_height_m": tr.get("phys_height_m"),
            "phys_width_m": tr.get("phys_width_m"),
            "t": tr.get("t") or [],
            "s": tr.get("s") or [],
            "z": tr.get("z") or [],
            "d": tr.get("d") or [],
            "v": tr.get("v") or [],
            "heading": tr.get("heading") or [],
            "frames": tr.get("frames") or [],
        }
        out_tracks.append(rec)
    return {
        "video": video,
        "duration_s": round(float(duration_s), 2) if duration_s is not None else None,
        "ego_type": ego_type,
        "camera": cam.to_dict() if (cam is not None and hasattr(cam, "to_dict")) else cam,
        "summary": {
            "total_tracks": len(out_tracks),
            "by_type": dict(sorted(by_type.items())),
        },
        "tracks": out_tracks,
    }


def main():
    """Standalone CLI for tracking and classifying every vehicle in a dashcam video."""
    from agents.stages.stage1_perception import camera_geom
    from agents.stages.stage1_perception import lane_lines
    from agents.stages.stage1_perception import llm_backend
    from agents.stages.stage1_perception import vehicle_classifier
    from agents.stages.stage1_perception import video_events
    from agents.stages.stage1_perception import track_visualizer

    ap = argparse.ArgumentParser(description="Track and classify every vehicle in a dashcam video.")
    ap.add_argument("video", help="Path to dashcam video (.mp4)")
    ap.add_argument("--out", required=True, help="Output folder for dashcam_tracks.json and optional video")
    ap.add_argument("--fps", type=float, default=TRACK_FPS, help="Tracking frame rate (default 10.0)")
    ap.add_argument("--t0", type=float, default=0.0, help="Start time (s)")
    ap.add_argument("--t1", type=float, default=None, help="End time (s, default full effective duration)")
    ap.add_argument("--yolo-model", default=None, help="Override YOLO weights path (default yolo26n.pt)")
    ap.add_argument("--classify", action="store_true", help="Run fine-grained VLM + 3D-geometry vehicle type classification")
    ap.add_argument("--include-pedestrians", action="store_true", help="Also track pedestrians (COCO class 0)")
    ap.add_argument("--render-video", action="store_true", help="Render annotated dashcam_tracked.mp4 with BEV radar")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    ev = video_events.analyze(a.video)
    dur = float(a.t1) if a.t1 is not None else float(ev.get("effective_duration_s") or ev["duration_s"])
    y_b, h = lane_lines.road_bottom(a.video)
    lane_rows = lane_lines.lane_timeline(a.video, a.t0, dur)
    cam, cnote = camera_geom.calibrate(lane_rows, (h or int(round(lane_lines.WIDTH * 9 / 16)), lane_lines.WIDTH))
    vx_at = camera_geom.vx_series(lane_rows, cam.vx)
    s_ego = camera_geom.travel([(a.t0, 0.0), (dur, 0.0)], a.t0)

    crops_map = {}
    raw = detect_tracks(
        a.video, a.t0, dur, lane_lines.WIDTH, fps_track=a.fps,
        include_pedestrians=a.include_pedestrians, model_path=a.yolo_model,
        crops_out=crops_map,
    )
    tracks = to_road_tracks(raw, cam, s_ego, y_bottom=y_b, vx_at=vx_at, stitch=True, crops_map=crops_map)

    use_vlm = False
    if a.classify:
        use_vlm = llm_backend.ensure_server()
    vehicle_classifier.classify_all_tracks(tracks, video=a.video, crops_map=crops_map, use_vlm=use_vlm)
    ego_type = vehicle_classifier.estimate_ego_type(cam)
    if use_vlm and os.environ.get("LLM_KEEP") != "1":
        llm_backend.stop_server()

    manifest = build_tracks_manifest(tracks, video=a.video, cam=cam, ego_type=ego_type, duration_s=dur)
    out_json = os.path.join(a.out, "dashcam_tracks.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print("[tracks] %s | ego=%s | %d tracks: %s -> %s" % (
        cnote, ego_type, len(tracks), manifest["summary"]["by_type"], out_json,
    ), flush=True)
    if a.render_video:
        out_mp4 = os.path.join(a.out, "dashcam_tracked.mp4")
        track_visualizer.render_tracked_video(a.video, manifest, out_mp4, t0=a.t0, t1=dur)
        print("[tracks] rendered %s" % out_mp4, flush=True)


if __name__ == "__main__":
    main()
