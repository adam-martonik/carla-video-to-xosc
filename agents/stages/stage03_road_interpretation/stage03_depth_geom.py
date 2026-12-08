"""
Metric monocular depth estimation and mask-anchored 3D vehicle depth fusion.

Uses Depth-Anything-V2-Metric-Outdoor-Small-hf (24.8 M params, cached in
`models/depth/da2_metric_outdoor_small`), automatically accelerating inference via
ONNX Runtime (`DmlExecutionProvider` on AMD/Intel/NVIDIA Windows GPUs, with CPU fallback)
and gracefully degrading offline (`AS_NO_DEPTH=1` or missing weights).

Key idea:
  1. Run metric depth on sparse keyframes (~2.5 fps, ~12-22 frames over the active clip).
  2. For each tracked vehicle observation near a depth keyframe, sample the robust lower-40%
     median depth inside the vehicle's instance segmentation mask (or eroded inner box),
     eliminating sky/road background bleed and surviving bottom-edge hood occlusion.
  3. Fit a robust per-video linear scale factor against clean mid-range pinhole anchors
     (`6 m <= Z_ground <= 30 m`) so metric depth aligns seamlessly with the calibrated road
     frame without overriding lateral lane geometry.
  4. Fuse `(Z_depth, Z_ground)` via inverse-variance weighting per observation.
"""
import math
import os
import threading

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
DEPTH_CACHE_DIR = os.path.join(ROOT, "models", "depth", "da2_metric_outdoor_small")
DEPTH_ONNX_PATH = os.path.join(ROOT, "models", "depth", "da2_metric_outdoor_small.onnx")
DEPTH_INPUT_SIZE = 392      # multiple of 14 (ViT patch size 14): 28x28 patches = fast & sharp
MAX_DEPTH_M = 80.0

_LOCK = threading.Lock()
_BACKEND = None             # ("onnx", sess) or ("torch", proc, model) or ("failed", reason)


def _select_ort_providers():
    try:
        import onnxruntime as ort
        avail = ort.get_available_providers()
        if os.environ.get("AS_DEPTH_CPU", "0").strip() == "1":
            return ["CPUExecutionProvider"]
        out = []
        for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"):
            if p in avail:
                out.append(p)
        return out or ["CPUExecutionProvider"]
    except Exception:
        return ["CPUExecutionProvider"]


def _load_backend():
    global _BACKEND
    if os.environ.get("AS_NO_DEPTH", "0").strip() == "1":
        return ("failed", "disabled via AS_NO_DEPTH=1")
    with _LOCK:
        if _BACKEND is not None:
            return _BACKEND
        # 1. Try cached ONNX first (fastest cold start + DirectML GPU support)
        if os.path.exists(DEPTH_ONNX_PATH) and os.environ.get("AS_DEPTH_NO_ONNX", "0").strip() != "1":
            try:
                import onnxruntime as ort
                so = ort.SessionOptions()
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess = ort.InferenceSession(DEPTH_ONNX_PATH, sess_options=so, providers=_select_ort_providers())
                _BACKEND = ("onnx", sess)
                return _BACKEND
            except Exception:
                pass
        # 2. Load PyTorch HuggingFace model (local cache preferred, download only if allowed)
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            src = DEPTH_CACHE_DIR if os.path.exists(os.path.join(DEPTH_CACHE_DIR, "config.json")) else None
            if src is None:
                if os.environ.get("AS_NO_DOWNLOAD", "0").strip() == "1":
                    _BACKEND = ("failed", "depth model not cached (AS_NO_DOWNLOAD=1)")
                    return _BACKEND
                src = DEPTH_MODEL_ID
            proc = AutoImageProcessor.from_pretrained(src)
            try:
                mod = AutoModelForDepthEstimation.from_pretrained(src, attn_implementation="eager")
            except TypeError:
                mod = AutoModelForDepthEstimation.from_pretrained(src)
            mod.eval()
            if src == DEPTH_MODEL_ID:
                try:
                    os.makedirs(DEPTH_CACHE_DIR, exist_ok=True)
                    proc.save_pretrained(DEPTH_CACHE_DIR)
                    mod.save_pretrained(DEPTH_CACHE_DIR)
                except Exception:
                    pass
            # Opportunistically export ONNX once for fast DirectML/CPU reuse on subsequent runs
            if not os.path.exists(DEPTH_ONNX_PATH) and os.environ.get("AS_DEPTH_NO_ONNX", "0").strip() != "1":
                try:
                    os.makedirs(os.path.dirname(DEPTH_ONNX_PATH), exist_ok=True)
                    dummy = torch.randn(1, 3, DEPTH_INPUT_SIZE, DEPTH_INPUT_SIZE)

                    class _Wrap(torch.nn.Module):
                        def __init__(self, m):
                            super().__init__()
                            self.m = m

                        def forward(self, pixel_values):
                            return self.m(pixel_values=pixel_values).predicted_depth

                    tmp_onnx = DEPTH_ONNX_PATH + ".tmp"
                    with torch.no_grad():
                        torch.onnx.export(
                            _Wrap(mod), dummy, tmp_onnx,
                            input_names=["pixel_values"], output_names=["predicted_depth"],
                            opset_version=17, do_constant_folding=True,
                        )
                    os.replace(tmp_onnx, DEPTH_ONNX_PATH)
                    import onnxruntime as ort
                    so = ort.SessionOptions()
                    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    sess = ort.InferenceSession(DEPTH_ONNX_PATH, sess_options=so, providers=_select_ort_providers())
                    _BACKEND = ("onnx", sess)
                    return _BACKEND
                except Exception:
                    pass
            _BACKEND = ("torch", proc, mod)
            return _BACKEND
        except Exception as e:
            _BACKEND = ("failed", str(e))
            return _BACKEND


def _prep_rgb_tensor(bgr, size=DEPTH_INPUT_SIZE):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm = (resized - mean) / std
    return np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)


def predict_depth_map(bgr, out_hw=None):
    """Predict metric depth map (float32, metres) for a single BGR image, or None if unavailable."""
    if bgr is None or getattr(bgr, "size", 0) == 0:
        return None
    be = _load_backend()
    if be[0] == "failed":
        return None
    target_hw = out_hw or (bgr.shape[0], bgr.shape[1])
    try:
        if be[0] == "onnx":
            sess = be[1]
            inp_name = sess.get_inputs()[0].name
            x = _prep_rgb_tensor(bgr, DEPTH_INPUT_SIZE)
            raw = sess.run(None, {inp_name: x})[0]
            dm = np.squeeze(raw).astype(np.float32)
        else:
            import torch
            from PIL import Image
            _, proc, mod = be
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            inputs = proc(images=Image.fromarray(rgb), return_tensors="pt")
            with torch.no_grad():
                dm = mod(**inputs).predicted_depth.squeeze().cpu().numpy().astype(np.float32)
        dm = np.clip(dm, 0.5, MAX_DEPTH_M)
        if dm.shape[:2] != (int(target_hw[0]), int(target_hw[1])):
            dm = cv2.resize(dm, (int(target_hw[1]), int(target_hw[0])), interpolation=cv2.INTER_LINEAR)
        return dm
    except Exception:
        return None


def sample_box_depth(depth_map, box, mask_poly=None):
    """Sample robust metric depth (m) for a vehicle detection in `depth_map`.
    Uses the lower-body region inside `mask_poly` when available (eliminating sky/windshield/road bleed),
    falling back to an eroded inner-center crop of `box`. Returns `(z_med_m, iqr_m)` or `(None, None)`."""
    if depth_map is None or box is None:
        return None, None
    h, w = depth_map.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    if bw < 8.0 or bh < 8.0:
        return None, None
    ix1, ix2 = max(0, int(round(x1))), min(w, int(round(x2)))
    iy1, iy2 = max(0, int(round(y1))), min(h, int(round(y2)))
    if ix2 - ix1 < 4 or iy2 - iy1 < 4:
        return None, None

    vals = None
    if mask_poly is not None and len(mask_poly) >= 3:
        try:
            roi_h, roi_w = iy2 - iy1, ix2 - ix1
            m = np.zeros((roi_h, roi_w), dtype=np.uint8)
            pts = np.asarray(mask_poly, dtype=np.float32).copy()
            pts[:, 0] -= ix1
            pts[:, 1] -= iy1
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
            # Restrict to lower-mid body (35%..90% height) to avoid sky/roof reflections & ground seam
            m[:int(0.35 * roi_h), :] = 0
            m[int(0.92 * roi_h):, :] = 0
            if int(m.sum()) >= 12:
                patch = depth_map[iy1:iy2, ix1:ix2]
                vals = patch[m > 0]
        except Exception:
            vals = None

    if vals is None or len(vals) < 8:
        px1 = max(ix1, int(round(x1 + 0.22 * bw)))
        px2 = min(ix2, int(round(x2 - 0.22 * bw)))
        py1 = max(iy1, int(round(y1 + 0.42 * bh)))
        py2 = min(iy2, int(round(y2 - 0.14 * bh)))
        if px2 <= px1 or py2 <= py1:
            return None, None
        vals = depth_map[py1:py2, px1:px2].reshape(-1)

    vals = vals[np.isfinite(vals) & (vals >= 1.2) & (vals <= MAX_DEPTH_M)]
    if len(vals) < 6:
        return None, None
    # Use 35th percentile (front/near vehicle body surface) rather than high-tail background pixels
    q25, q35, q75 = np.percentile(vals, [25.0, 35.0, 75.0])
    return float(q35), float(max(q75 - q25, 0.3))


def extract_keyframe_depths(video, t0, t1, ana_w, ana_h, sample_fps=2.5, max_frames=22, crop=None):
    """Run metric depth on evenly spaced keyframes across `[t0, t1]` in a single sequential pass.
    Returns `[(t_s, depth_map_f32), ...]` (empty list if depth backend is unavailable)."""
    be = _load_backend()
    if be[0] == "failed":
        return []
    span = max(float(t1) - float(t0), 0.1)
    n_want = max(2, min(int(max_frames), int(round(span * float(sample_fps))) + 1))
    times = [float(t0) + span * k / max(n_want - 1, 1) for k in range(n_want)]

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return []
    out = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        for t in times:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(max(t, 0.0) * fps))
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            if crop is not None:
                fr = fr[crop[0]:crop[1], crop[2]:crop[3]]
            dm = predict_depth_map(fr, out_hw=(int(ana_h), int(ana_w)))
            if dm is not None:
                out.append((round(float(t), 3), dm))
    finally:
        cap.release()
    return out


def annotate_tracks_with_depth(raw_tracks, keyframe_depths, max_dt=0.35):
    """Attach `z_depth` and `z_depth_iqr` (raw metric depth in metres) to every observation near a depth keyframe.
    Modifies observation dicts in-place and returns the count of annotated observations."""
    if not raw_tracks or not keyframe_depths:
        return 0
    k_ts = np.array([t for t, _ in keyframe_depths], dtype=float)
    n_ok = 0
    for obs_list in raw_tracks.values():
        for o in obs_list:
            t = float(o["t"])
            idx = int(np.argmin(np.abs(k_ts - t)))
            if abs(float(k_ts[idx]) - t) > max_dt:
                continue
            z_d, iqr_d = sample_box_depth(keyframe_depths[idx][1], o.get("box"), mask_poly=o.get("mask"))
            if z_d is not None:
                o["z_depth"] = round(z_d, 3)
                o["z_depth_iqr"] = round(iqr_d, 3)
                n_ok += 1
    return n_ok


def calibrate_depth_scale(pairs, min_pairs=4):
    """Fit a robust multiplicative scale factor `alpha` so `alpha * z_depth ≈ z_ground` across
    clean mid-range pinhole anchors `(z_depth, z_ground)`. Clamped to `[0.55, 1.85]`."""
    ratios = [
        float(zg) / float(zd)
        for zd, zg in (pairs or [])
        if zd is not None and zg is not None and 2.5 <= float(zd) <= 50.0 and 5.0 <= float(zg) <= 40.0
    ]
    if len(ratios) < min_pairs:
        return 1.0
    alpha = float(np.median(ratios))
    return float(max(0.55, min(1.85, alpha)))


def fuse_depth(z_ground, z_depth, scale=1.0, z_depth_iqr=1.0, ground_clipped=False):
    """Inverse-variance fusion of pinhole ground depth `z_ground` and calibrated metric depth `z_depth`.
    Returns `(z_fused, meas_std_m)`."""
    zd = (float(z_depth) * float(scale)) if z_depth is not None else None
    zg = float(z_ground) if z_ground is not None else None
    if zg is None and zd is None:
        return None, 2.5
    if zg is None:
        std_d = max(0.8, 0.12 * zd + 0.35 * float(z_depth_iqr or 1.0))
        return zd, std_d
    if zd is None:
        std_g = max(0.5, 0.04 * zg + 0.0012 * zg * zg)
        return zg, std_g

    # Pinhole ground-plane error grows quadratically with Z (sensitive to pitch); metric depth error grows ~linearly.
    std_g = max(0.6, (2.2 if ground_clipped else 0.045) * zg + 0.0018 * zg * zg)
    std_d = max(0.7, 0.11 * zd + 0.30 * float(z_depth_iqr or 1.0))
    # Guard against wild foreground/background mismatch (> 55% relative discrepancy -> trust closer-to-plausible sensor)
    rel_diff = abs(zd - zg) / max(min(zd, zg), 2.0)
    if rel_diff > 0.60 and not ground_clipped:
        return zg, std_g * 1.2
    wg = 1.0 / (std_g * std_g)
    wd = 1.0 / (std_d * std_d)
    z_out = (wg * zg + wd * zd) / (wg + wd)
    std_out = math.sqrt(1.0 / (wg + wd))
    return float(z_out), float(max(0.45, std_out))


def estimate_road_grade_from_depths(keyframe_depths, cam, y_bottom=None, depth_scale=1.0, max_grade=0.07):
    """Estimate longitudinal road grade (`dz/ds`, positive = uphill) from metric depth keyframes along
    the central ego lane strip (`u ≈ cam.vx`, below horizon `cam.vy`).

    On a flat road at height `H`, `Z_d * (v - vy) / f == H`, so `z_road(v) = H - Z_d * (v - vy) / f`.
    Fitting `z_road` vs forward distance `Z_d` across `[6 m, 38 m]` recovers sustained road slopes while
    ignoring flat streets via a strict deadband (`|grade| < 0.018` -> `hint='flat'`).
    Returns `{"grade": float, "hint": "flat"|"uphill"|"downhill", "n_keyframes": int}`."""
    if not keyframe_depths or cam is None:
        return {"grade": 0.0, "hint": "flat", "n_keyframes": 0}
    slopes = []
    scale = float(depth_scale or 1.0)
    for _, dm in keyframe_depths:
        if dm is None or getattr(dm, "ndim", 0) != 2:
            continue
        h, w = dm.shape[:2]
        vx = float(cam.vx) * (w / max(float(cam.w), 1.0))
        vy = float(cam.vy) * (h / max(float(cam.h), 1.0))
        f_px = float(cam.f) * (w / max(float(cam.w), 1.0))
        H_m = float(cam.H)
        y_hi = int(min(h - 4, (float(y_bottom) * (h / max(float(cam.h), 1.0)) - 6.0) if y_bottom else 0.88 * h))
        y_lo = int(max(0, math.ceil(vy + 0.06 * h)))
        x_lo = max(0, int(round(vx - 0.06 * w)))
        x_hi = min(w, int(round(vx + 0.06 * w)) + 1)
        if y_hi - y_lo < 10 or x_hi - x_lo < 3 or f_px < 10.0:
            continue
        strip = dm[y_lo:y_hi, x_lo:x_hi]
        zs_row = np.median(strip, axis=1).astype(float) * scale
        vs_row = np.arange(y_lo, y_hi, dtype=float)
        ok = np.isfinite(zs_row) & (zs_row >= 6.0) & (zs_row <= 38.0)
        if int(ok.sum()) < 8:
            continue
        z_f = zs_row[ok]
        # Reject frames occluded by a close lead car (non-monotonic depth along road rows)
        if float(np.max(z_f) - np.min(z_f)) < 8.0:
            continue
        elev = H_m - z_f * (vs_row[ok] - vy) / f_px
        # Robust pairwise Theil-Sen median slope over sufficiently separated stations (dZ >= 4 m)
        pair_s = []
        step = max(1, len(z_f) // 20)
        zf_s, el_s = z_f[::step], elev[::step]
        for ia in range(len(zf_s)):
            for ib in range(ia + 1, len(zf_s)):
                dz_fwd = zf_s[ib] - zf_s[ia]
                if abs(dz_fwd) >= 4.0:
                    pair_s.append((el_s[ib] - el_s[ia]) / dz_fwd)
        if len(pair_s) >= 4:
            sl = float(np.median(pair_s))
            if abs(sl) <= 0.15:
                slopes.append(sl)
    if len(slopes) < 2:
        return {"grade": 0.0, "hint": "flat", "n_keyframes": len(slopes)}
    med_g = float(np.median(slopes))
    # Require consistent sign across >= 70% of keyframes to filter pitch jitter on flat roads
    same_sign = sum(1 for s in slopes if (s > 0.012 if med_g > 0 else s < -0.012))
    if abs(med_g) < 0.018 or same_sign < 0.7 * len(slopes):
        return {"grade": 0.0, "hint": "flat", "n_keyframes": len(slopes)}
    clamped = max(-float(max_grade), min(float(max_grade), med_g))
    hint = "uphill" if clamped > 0.0 else "downhill"
    return {"grade": round(clamped, 4), "hint": hint, "n_keyframes": len(slopes)}
