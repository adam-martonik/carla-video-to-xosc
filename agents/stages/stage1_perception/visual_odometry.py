"""
Monocular 3-DoF + pitch Visual Odometry (VO) for dashcam videos.

Jointly estimates over the active driving window:
  1. `yaw_rate(t)`    : horizontal road curvature (upgrade of agents/road_curve.py)
  2. `pitch_rate(t)`  : camera nose-dive / road slope changes, producing both:
                        - per-frame horizon delta `dvy(t)` for camera pitch stabilization
                        - smooth road elevation profile `z(s)` for OpenDRIVE `<elevationProfile>`
  3. `vo_speed(t)`    : optical-flow ground-plane forward ego speed (calibrated to metric depth
                        or camera height `H` when no HUD speedometer overlay is present).

Runs in < 1.0 s on CPU using OpenCV dense Farneback optical flow + robust median filtering.
"""
import math

import cv2
import numpy as np

from agents.stages.stage1_perception import road_curve

VO_WIDTH = 320
VO_FPS = 15.0
MAX_PITCH_RATE = 0.25       # rad/s (ignore single-frame crash impact jolt spikes)
MAX_GRADE = 0.07            # 7% max drivable road slope for OpenDRIVE elevationProfile


def estimate_ego_vo(video, t0, t1, fov_deg=100.0, cam_height_m=1.35, vy_frac=0.45):
    """Estimate per-frame ego yaw rate, pitch rate, horizon shift, and uncalibrated ground flow speed.
    Returns dict:
      {t, yaw_rate, pitch_rate, dvy_norm, flow_speed_ms, confidence, moving_frac}
    """
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return {"t": [], "yaw_rate": [], "pitch_rate": [], "dvy_norm": [],
                "flow_speed_ms": [], "confidence": 0.0, "moving_frac": 0.0}
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        crop = road_curve._content_crop(cap, n)
        stride = max(int(round(fps / VO_FPS)), 1)
        dt = stride / fps
        first = int(max(t0, 0.0) * fps)
        last = int(max(t1, t0 + 0.1) * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)

        f_px = (VO_WIDTH / 2.0) / math.tan(math.radians(float(fov_deg) / 2.0))
        prev = None
        ts, yaws, pitches, dvys, spds, moving = [], [], [], [], [], []
        idx = first
        while idx <= last:
            if not cap.grab():
                break
            if (idx - first) % stride == 0:
                ok, fr = cap.retrieve()
                if not ok or fr is None:
                    break
                if crop is not None:
                    fr = fr[crop[0]:crop[1], crop[2]:crop[3]]
                h_full, w_full = fr.shape[:2]
                vo_h = max(int(round(h_full * VO_WIDTH / max(w_full, 1))), 64)
                small = cv2.resize(fr, (VO_WIDTH, vo_h))
                g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                if prev is not None:
                    flow = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                    # Upper-mid far-field band (12%..48% height, central 40% width): pure rotation (yaw & pitch)
                    r0, r1 = int(0.12 * vo_h), max(int(0.48 * vo_h), int(0.12 * vo_h) + 8)
                    c0, c1 = int(0.30 * VO_WIDTH), int(0.70 * VO_WIDTH)
                    far_fx = float(np.median(flow[r0:r1, c0:c1, 0]))
                    far_fy = float(np.median(flow[r0:r1, c0:c1, 1]))
                    mag_all = float(np.median(np.hypot(flow[r0:r1, :, 0], flow[r0:r1, :, 1])))

                    yaw_r = far_fx / (f_px * dt)
                    # Camera pitching UP shifts image content DOWN (+far_fy)
                    pitch_r = far_fy / (f_px * dt)

                    # Lower road-surface band (62%..84% height, center lane): forward optical expansion -> speed
                    # For a flat road at height H, vertical flow of ground at row y below horizon vy is:
                    #   fy_road = (y - vy)^2 * v / (f * H)   =>   v = fy_road * f * H / (y - vy)^2
                    gr0 = int(0.62 * vo_h)
                    gr1 = max(int(0.84 * vo_h), gr0 + 6)
                    gc0, gc1 = int(0.32 * VO_WIDTH), int(0.68 * VO_WIDTH)
                    # Subtract pure pitch component from ground band vertical flow
                    road_fy = flow[gr0:gr1, gc0:gc1, 1] - far_fy
                    ys_band = np.arange(gr0, gr1, dtype=np.float32)[:, None]
                    vy_px = float(vy_frac) * vo_h
                    dy_hor = np.maximum(ys_band - vy_px, 12.0)
                    # Only keep positive downward-moving ground pixels
                    v_grid = (road_fy / dt) * (f_px * float(cam_height_m)) / (dy_hor * dy_hor)
                    pos = v_grid[(road_fy > 0.15) & (v_grid > 0.5) & (v_grid < 42.0)]
                    v_est = float(np.median(pos)) if len(pos) >= 20 else 0.0

                    yaws.append(yaw_r if abs(yaw_r) < road_curve.MAX_YAW_RATE else 0.0)
                    pitches.append(pitch_r if abs(pitch_r) < MAX_PITCH_RATE else 0.0)
                    dvys.append(far_fy / max(float(vo_h), 1.0))
                    spds.append(v_est)
                    moving.append(mag_all > road_curve.MOVING_FLOW_PX or v_est > 1.5)
                    ts.append(round(idx / fps, 3))
                prev = g
            idx += 1
    finally:
        cap.release()

    if not ts:
        return {"t": [], "yaw_rate": [], "pitch_rate": [], "dvy_norm": [],
                "flow_speed_ms": [], "confidence": 0.0, "moving_frac": 0.0}

    # Integrate high-pass / damped pitch deviation into normalized horizon offset dvy(t)
    # (decaying back toward 0 with tau ~ 2.0 s so steady road slope stays separated from transient braking dip)
    dt_med = float(np.median(np.diff(ts))) if len(ts) >= 2 else (1.0 / VO_FPS)
    decay = math.exp(-dt_med / 2.0)
    dvy_cum = []
    acc = 0.0
    for d_i in dvys:
        acc = acc * decay + float(d_i)
        acc = max(-0.08, min(0.08, acc))
        dvy_cum.append(round(acc, 5))

    # Smooth flow speed with a 7-sample median
    spds_sm = []
    for i in range(len(spds)):
        lo, hi = max(0, i - 3), min(len(spds), i + 4)
        spds_sm.append(round(float(np.median(spds[lo:hi])), 2))

    mov_frac = float(np.mean(moving))
    ok_frac = float(np.mean([m and abs(w) < road_curve.MAX_YAW_RATE for m, w in zip(moving, yaws)]))
    return {
        "t": ts,
        "yaw_rate": [round(float(w), 5) for w in yaws],
        "pitch_rate": [round(float(p), 5) for p in pitches],
        "dvy_norm": dvy_cum,
        "flow_speed_ms": spds_sm,
        "confidence": round(ok_frac, 3),
        "moving_frac": round(mov_frac, 3),
    }


def camera_turn(video, t0, t1, width, rows, boxes_at=None):
    """pan(t): how far (px, in a picture `width` px wide) what is far away moved to the right since t0, because the camera turned. Points near the
    horizon (rows: from, to) are followed from frame to frame; what is far away moves together, near things and vehicles do not."""
    from agents.stages.stage1_perception import lane_lines
    crop = lane_lines._video_crop(video)
    cap = cv2.VideoCapture(video)
    times, moved, prev = [float(t0)], [0.0], None
    win = {"winSize": (31, 31), "maxLevel": 4}
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        i = int(max(t0, 0.0) * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        while i / fps <= t1:
            ok, img = cap.read()
            if not ok:
                break
            if crop is not None:
                img = img[crop[0]:crop[1], crop[2]:crop[3]]
            g = cv2.cvtColor(cv2.resize(img, (width, int(round(img.shape[0] * width / img.shape[1])))), cv2.COLOR_BGR2GRAY)
            if prev is not None:
                step = 0.0
                mask = np.zeros_like(g)
                mask[max(int(rows[0]), 0):int(rows[1])] = 255
                for b in (boxes_at(i / fps) if boxes_at else ()):
                    mask[max(int(b[1]) - 6, 0):int(b[3]) + 6, max(int(b[0]) - 6, 0):int(b[2]) + 6] = 0
                p = cv2.goodFeaturesToTrack(prev, 300, 0.01, 8, mask=mask)
                if p is not None:
                    q, s1, _ = cv2.calcOpticalFlowPyrLK(prev, g, p, None, **win)
                    back, s2, _ = cv2.calcOpticalFlowPyrLK(g, prev, q, None, **win)
                    good = (s1[:, 0] > 0) & (s2[:, 0] > 0) & (np.abs(back - p).max(axis=(1, 2)) < 1.0)
                    d = (q - p)[good][:, 0]
                    if len(d) >= 6:
                        dist = np.hypot(d[:, None, 0] - d[None, :, 0], d[:, None, 1] - d[None, :, 1])
                        step = float(np.median(d[dist[(dist < 1.5).sum(axis=1).argmax()] < 2.0][:, 0]))
                times.append(i / fps)
                moved.append(moved[-1] + step)
            prev = g
            i += 1
    finally:
        cap.release()
    return lambda t: float(np.interp(t, times, moved))


def elevation_profile_from_vo(vo, speeds_ms, road_grade_hint="flat", total_len_m=300.0, depth_grade=None):
    """Integrate smoothed road pitch into an elevation profile `[[s_m, z_m], ...]` sampled every 20 m.
    Anchored cleanly to VLM `road_grade_hint` ('flat' | 'uphill' | 'downhill' | 'overpass_ramp') and
    optional calibrated `depth_grade` (`dz/ds` from metric depth keyframes) so flat urban streets never
    accumulate optical-flow vertical drift."""
    hint = str(road_grade_hint or "flat").strip().lower()
    if isinstance(depth_grade, dict):
        dg_raw = depth_grade.get("grade") if depth_grade.get("hint") != "flat" else None
    else:
        dg_raw = depth_grade
    dg = float(dg_raw) if (dg_raw is not None and math.isfinite(float(dg_raw))) else None
    if hint == "flat":
        if dg is not None and abs(dg) >= 0.022:
            hint = "uphill" if dg > 0.0 else "downhill"
        else:
            return []
    ts = (vo or {}).get("t") or []
    pr = (vo or {}).get("pitch_rate") or []
    if len(ts) < 5:
        # Semantic / depth-grade fallback when VO is too short
        if dg is not None and abs(dg) >= 0.012:
            slope = max(-MAX_GRADE, min(MAX_GRADE, dg))
        else:
            slope = {"uphill": 0.032, "downhill": -0.032, "overpass_ramp": 0.040}.get(hint, 0.0)
        if abs(slope) < 1e-4:
            return []
        return [[round(float(s), 1), round(float(s * slope), 3)] for s in range(0, int(total_len_m) + 1, 20)]

    # Smooth pitch rate & integrate grade angle theta(t), damped to prevent runaway integration
    k_win = max(5, len(pr) // 6)
    pr_sm = road_curve._smooth(pr, k_win)
    s_cur = 0.0
    z_cur = 0.0
    if dg is not None and abs(dg) >= 0.012:
        theta = max(-MAX_GRADE, min(MAX_GRADE, dg))
    else:
        theta = {"uphill": 0.025, "downhill": -0.025, "overpass_ramp": 0.020}.get(hint, 0.0)
    raw_sz = [(0.0, 0.0)]
    for i in range(len(ts) - 1):
        dt = max(float(ts[i + 1]) - float(ts[i]), 1e-3)
        v = float(speeds_ms[i]) if (speeds_ms and i < len(speeds_ms) and speeds_ms[i] is not None) else 12.0
        if v < 1.5:
            continue
        theta = max(-MAX_GRADE, min(MAX_GRADE, 0.96 * theta + float(pr_sm[i]) * dt))
        # Keep sign consistent with visual grade hint when VO is noisy
        if hint == "uphill":
            theta = max(0.012, theta)
        elif hint == "downhill":
            theta = min(-0.012, theta)
        elif hint == "overpass_ramp":
            theta = max(0.0, theta)
        ds = v * dt
        s_cur += ds
        z_cur += ds * math.sin(theta)
        raw_sz.append((s_cur, z_cur))

    if s_cur < 20.0:
        return []
    ss_raw = np.array([p[0] for p in raw_sz], dtype=float)
    zs_raw = np.array([p[1] for p in raw_sz], dtype=float)
    # Continue gently to total_len_m using final clamped slope
    end_slope = max(-0.04, min(0.04, (zs_raw[-1] - zs_raw[max(0, len(zs_raw) - 5)]) / max(ss_raw[-1] - ss_raw[max(0, len(ss_raw) - 5)], 5.0)))
    grid = np.arange(0.0, float(total_len_m) + 1e-6, 20.0)
    out = []
    for s_g in grid:
        if s_g <= ss_raw[-1]:
            zg = float(np.interp(s_g, ss_raw, zs_raw))
        else:
            zg = float(zs_raw[-1] + end_slope * (s_g - ss_raw[-1]))
        out.append([round(float(s_g), 1), round(zg, 3)])
    # Drop negligible profiles (< 0.4 m total relief)
    z_vals = [p[1] for p in out]
    if max(z_vals) - min(z_vals) < 0.4:
        return []
    return out
