"""
Lightweight vehicle brake-light, turn-signal, and 3D orientation heading extraction.

Runs purely on already-decoded dashcam frames/boxes in milliseconds:
  - Brake lights: tracks bright saturated-red luminance spikes in the rear taillight band
    (42%..70% box height, outer 30% left/right strips + high-mount center stop lamp).
  - Turn signals: detects oscillating bright amber/yellow pulses in the left or right rear
    corner strip (characteristic ~1.0-2.5 Hz blinker cadence).
  - 3D orientation mapping: turns 8-way visual view labels (`rear`, `front`, `side_left`,
    `side_right`, `rear_left`, `rear_right`, `front_left`, `front_right`) into initial
    road-relative yaw priors (degrees) for crossing/turning vehicles.
"""
import cv2
import numpy as np

# Road-relative yaw offset (degrees, 0 = same direction as ego, 180 = oncoming, +90 = crossing right-to-left)
ORIENTATION_TO_REL_YAW_DEG = {
    "rear": 0.0,
    "rear_left": 35.0,
    "rear_right": -35.0,
    "side_left": 90.0,
    "side_right": -90.0,
    "front_left": 145.0,
    "front_right": -145.0,
    "front": 180.0,
    "oblique": None,
}


def measure_taillight_features(frame, box):
    """Extract compact red brake-lamp & left/right amber blinker intensity scores from a vehicle box.
    Returns `(brake_red_score, left_amber_score, right_amber_score)` in `[0, 1]` or `None`."""
    if frame is None or getattr(frame, "size", 0) == 0 or box is None:
        return None
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    x1, x2 = max(0, min(fw, x1)), max(0, min(fw, x2))
    y1, y2 = max(0, min(fh, y1)), max(0, min(fh, y2))
    bw, bh = x2 - x1, y2 - y1
    if bw < 24 or bh < 18:
        return None

    ty1 = y1 + int(0.38 * bh)
    ty2 = y1 + int(0.72 * bh)
    if ty2 <= ty1 + 2:
        return None
    band = frame[ty1:ty2, x1:x2]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    b_ch = band[:, :, 0].astype(np.int16)
    g_ch = band[:, :, 1].astype(np.int16)
    r_ch = band[:, :, 2].astype(np.int16)

    # Bright amber/orange blinker pixels
    amber_bright = (h_ch >= 12) & (h_ch <= 34) & (s_ch >= 120) & (v_ch >= 180)
    # Bright saturated red OR exposure-clipped dashcam brake glow (strictly red, never amber turn signals)
    red_hsv = ((h_ch <= 11) | (h_ch >= 166)) & (s_ch >= 100) & (v_ch >= 165)
    red_rgb = (r_ch >= 150) & ((r_ch - np.maximum(g_ch, b_ch)) >= 45) & (r_ch * 100 >= g_ch * 135) & (~amber_bright)
    red_bright = red_hsv | red_rgb

    w_b = max(band.shape[1], 1)
    c_l = max(1, int(0.34 * w_b))
    c_r = min(w_b - 1, int(0.66 * w_b))

    left_red = float(np.mean(red_bright[:, :c_l]))
    right_red = float(np.mean(red_bright[:, c_r:]))
    # Symmetry bonus: real brake lights illuminate both left and right lamps simultaneously
    brake_score = min(1.0, 8.0 * (0.5 * (left_red + right_red) + 0.5 * min(left_red, right_red)))

    left_amb = min(1.0, 6.0 * float(np.mean(amber_bright[:, :c_l])))
    right_amb = min(1.0, 6.0 * float(np.mean(amber_bright[:, c_r:])))
    return round(brake_score, 3), round(left_amb, 3), round(right_amb, 3)


def summarize_track_lights(obs_list):
    """Summarize per-observation taillight measurements into track-level brake/turn signal events.
    Returns `{'brake_active_times': [...], 'brake_at_s': float|None, 'turn_signal': 'left'|'right'|None}`."""
    ts, brks, l_amb, r_amb = [], [], [], []
    for o in (obs_list or []):
        lf = o.get("lights")
        if not lf or len(lf) != 3:
            continue
        ts.append(float(o["t"]))
        brks.append(float(lf[0]))
        l_amb.append(float(lf[1]))
        r_amb.append(float(lf[2]))
    if len(ts) < 4:
        return {"brake_at_s": None, "brake_active_times": [], "turn_signal": None}

    brks_a = np.asarray(brks, dtype=float)
    base_b = float(np.percentile(brks_a, 25.0))
    thr_b = max(0.22, base_b + 0.12)
    brake_ts = [round(t, 2) for t, b in zip(ts, brks_a) if b >= thr_b]
    brake_at = brake_ts[0] if len(brake_ts) >= 2 else None

    # Turn signal: asymmetric oscillating amber pulse on one side (high std + peak vs opposite side)
    l_a = np.asarray(l_amb, dtype=float)
    r_a = np.asarray(r_amb, dtype=float)
    l_peak, r_peak = float(np.percentile(l_a, 90.0)), float(np.percentile(r_a, 90.0))
    l_std, r_std = float(np.std(l_a)), float(np.std(r_a))
    turn_sig = None
    if l_peak >= 0.25 and l_std >= 0.06 and l_peak > r_peak * 1.6 + 0.08:
        turn_sig = "left"
    elif r_peak >= 0.25 and r_std >= 0.06 and r_peak > l_peak * 1.6 + 0.08:
        turn_sig = "right"
    return {
        "brake_at_s": brake_at,
        "brake_active_times": brake_ts[:20],
        "turn_signal": turn_sig,
    }


def orientation_rel_yaw_deg(orientation):
    """Map an 8-way visual orientation label to a road-relative yaw angle (deg), or None."""
    if not orientation:
        return None
    return ORIENTATION_TO_REL_YAW_DEG.get(str(orientation).strip().lower())
