"""
Visual debug overlay renderer for dashcam multi-vehicle tracking & vehicle-type detection.

Renders an annotated `<out>/dashcam_tracked.mp4` showing:
  - Per-vehicle-type color-coded bounding boxes
  - Persistent stitched track ID, detected fine-grained type + confidence, color, distance Z (m), speed (km/h)
  - Recent 2D motion trail behind each vehicle
  - Top-left HUD summary bar with active/total track counts & vehicle-type breakdown
  - Top-right real-time Bird's-Eye View (BEV) radar panel plotting every tracked vehicle around ego
"""
import math
import os

import cv2
import numpy as np

from agents.stages.stage04_actor_interpretation.stage04_vehicle_types import canonical_type

# Distinct BGR colors per vehicle class for crisp visual verification
TYPE_BGR = {
    "car":        (240, 200, 40),    # cyan-gold
    "hatchback":  (255, 190, 110),   # sky blue
    "suv":        (40, 145, 255),    # orange
    "pickup":     (60, 220, 100),    # lime green
    "van":        (40, 230, 250),    # yellow
    "truck":      (50, 60, 240),     # red
    "bus":        (210, 60, 230),    # magenta
    "motorcycle": (235, 110, 175),   # violet
    "bike":       (190, 225, 50),    # teal
    "police":     (255, 100, 40),    # royal blue
    "ambulance":  (245, 245, 255),   # bright white
    "firetruck":  (35, 35, 210),     # crimson
    "pedestrian": (175, 130, 255),   # pink
}


def color_for_type(vtype):
    return TYPE_BGR.get(canonical_type(vtype, "car"), (220, 220, 220))


def _interp_box(frames, t_q, max_gap=0.22):
    """Interpolate (box, Z, d) for a track at query timestamp `t_q`, or None outside observed frames."""
    if not frames:
        return None
    if t_q < frames[0]["t"] - 0.05 or t_q > frames[-1]["t"] + 0.05:
        return None
    # Binary search nearest bracket
    lo, hi = 0, len(frames) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if frames[mid]["t"] < t_q:
            lo = mid + 1
        else:
            hi = mid
    if lo == 0:
        f = frames[0]
        return (list(f["box"]), f.get("Z"), f.get("d")) if abs(f["t"] - t_q) <= max_gap else None
    a, b = frames[lo - 1], frames[lo]
    dt = b["t"] - a["t"]
    if dt <= 1e-4:
        return list(b["box"]), b.get("Z"), b.get("d")
    if dt > max_gap * 2.5:
        # Don't draw a ghost box across a long occlusion gap; pick nearest if close enough
        if abs(t_q - a["t"]) <= max_gap:
            return list(a["box"]), a.get("Z"), a.get("d")
        if abs(b["t"] - t_q) <= max_gap:
            return list(b["box"]), b.get("Z"), b.get("d")
        return None
    u = max(0.0, min(1.0, (t_q - a["t"]) / dt))
    box = [a["box"][k] + u * (b["box"][k] - a["box"][k]) for k in range(4)]
    z = (a["Z"] + u * (b["Z"] - a["Z"])) if (a.get("Z") is not None and b.get("Z") is not None) else a.get("Z")
    d = (a["d"] + u * (b["d"] - a["d"])) if (a.get("d") is not None and b.get("d") is not None) else a.get("d")
    return box, z, d


def _track_speed_kmh_at(tr, t_q):
    ts = tr.get("t") or []
    vs = tr.get("v") or []
    if not ts or not vs or t_q < ts[0] - 0.1 or t_q > ts[-1] + 0.1:
        return None
    return abs(float(np.interp(t_q, ts, vs))) * 3.6


def _track_zd_at(tr, t_q):
    ts = tr.get("t") or []
    zs = tr.get("z") or []
    ds = tr.get("d") or []
    if not ts or not zs or not ds or t_q < ts[0] - 0.1 or t_q > ts[-1] + 0.1:
        return None, None
    return float(np.interp(t_q, ts, zs)), float(np.interp(t_q, ts, ds))


def _draw_bev_radar(img, active_bev, ego_type="car"):
    """Draw a compact translucent BEV radar panel in the top-right corner."""
    fh, fw = img.shape[:2]
    pw = min(190, max(130, fw // 5))
    ph = min(230, max(160, int(fh * 0.44)))
    x0 = fw - pw - 10
    y0 = 10
    if x0 < 0 or y0 + ph > fh:
        return
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + pw, y0 + ph), (20, 22, 26), -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0.0, img)
    cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), (120, 125, 135), 1)

    # Radar coordinate bounds: X_right in [-18, +18] m, Z_ahead in [-6, 66] m
    x_span = 36.0
    z_min, z_max = -6.0, 66.0

    def _to_px(x_right, z_ahead):
        px = int(round(x0 + pw * (0.5 + x_right / x_span)))
        py = int(round(y0 + ph * (1.0 - (z_ahead - z_min) / (z_max - z_min))))
        return px, py

    # Grid lines: 20m, 40m, 60m rings & lane guides every 3.5 m
    for zm in (0, 20, 40, 60):
        _, gy = _to_px(0.0, zm)
        if y0 + 26 < gy < y0 + ph - 4:
            cv2.line(img, (x0 + 2, gy), (x0 + pw - 2, gy), (55, 60, 68), 1)
            cv2.putText(img, "%dm" % zm, (x0 + 4, gy - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (130, 135, 145), 1, cv2.LINE_AA)
    for xm in (-10.5, -7.0, -3.5, 0.0, 3.5, 7.0, 10.5):
        gx, _ = _to_px(xm, 0.0)
        if x0 + 4 < gx < x0 + pw - 4:
            col_l = (75, 80, 90) if abs(xm) > 0.1 else (95, 105, 115)
            cv2.line(img, (gx, y0 + 16), (gx, y0 + ph - 2), col_l, 1)

    cv2.putText(img, "BEV RADAR (%s)" % ego_type.upper(), (x0 + 6, y0 + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (215, 220, 230), 1, cv2.LINE_AA)

    # Draw ego triangle at (0, 0)
    ex, ey = _to_px(0.0, 0.0)
    tri = np.array([[ex, ey - 7], [ex - 5, ey + 5], [ex + 5, ey + 5]], dtype=np.int32)
    cv2.fillPoly(img, [tri], (255, 255, 255))

    # Draw each active vehicle
    for item in active_bev:
        z_m, d_left = item["z"], item["d"]
        x_right = -d_left
        if not (-17.5 <= x_right <= 17.5 and -5.0 <= z_m <= 64.0):
            continue
        px, py = _to_px(x_right, z_m)
        col = color_for_type(item["type"])
        sz = 5 if item["type"] in ("truck", "bus", "firetruck") else 4
        cv2.rectangle(img, (px - sz, py - sz - 1), (px + sz, py + sz + 1), col, -1)
        cv2.putText(img, str(item["id"]), (px + sz + 2, py + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (235, 235, 235), 1, cv2.LINE_AA)


def render_tracked_video(video_path, manifest, out_mp4, t0=0.0, t1=None, width=960, max_fps=15.0):
    """Render an annotated verification video (`dashcam_tracked.mp4`) from `video_path` and a
    `dashcam_tracks.json` manifest dict. Returns `out_mp4`."""
    from agents.stages.stage04_actor_interpretation import stage04_lane_lines as lane_lines

    tracks = (manifest or {}).get("tracks") or []
    cam = (manifest or {}).get("camera") or {}
    ana_w = int(cam.get("w") or lane_lines.WIDTH)
    ana_h = int(cam.get("h") or round(ana_w * 9 / 16))
    ego_type = (manifest or {}).get("ego_type") or "car"
    crop = lane_lines._video_crop(video_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video for track visualization: %s" % video_path)
    try:
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur_in = n_total / fps_in if n_total > 0 else float((manifest or {}).get("duration_s") or 10.0)
        t_end = min(float(t1) if t1 is not None else dur_in, dur_in)
        stride = max(1, int(round(fps_in / max_fps))) if fps_in > max_fps + 1.0 else 1
        fps_out = fps_in / stride

        i0 = int(max(float(t0), 0.0) * fps_in)
        cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
        ok, first = cap.read()
        if not ok or first is None:
            raise RuntimeError("Could not read first frame from %s" % video_path)
        if crop is not None:
            first = first[crop[0]:crop[1], crop[2]:crop[3]]
        out_w = int(width)
        out_h = max(64, int(round(first.shape[0] * out_w / max(first.shape[1], 1))))
        sx = out_w / max(float(ana_w), 1.0)
        sy = out_h / max(float(ana_h), 1.0)

        os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
        writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (out_w, out_h))
        try:
            trails = {}  # tid -> [(t, cx, by)]
            i = i0
            fr = first
            while True:
                t_cur = i / fps_in
                if t_cur > t_end + 1e-3:
                    break
                if (i - i0) % stride == 0:
                    if crop is not None and i > i0:
                        fr = fr[crop[0]:crop[1], crop[2]:crop[3]]
                    canvas = cv2.resize(fr, (out_w, out_h))
                    active_bev = []
                    active_cnt = 0
                    for tr in tracks:
                        tid = int(tr["id"])
                        vtype = tr.get("type") or "car"
                        col_bgr = color_for_type(vtype)
                        frames_tr = tr.get("frames") or []
                        interp = _interp_box(frames_tr, t_cur)
                        if interp is None:
                            continue
                        box_a, z_f, d_f = interp
                        active_cnt += 1
                        x1 = max(0, min(out_w - 1, int(round(box_a[0] * sx))))
                        y1 = max(0, min(out_h - 1, int(round(box_a[1] * sy))))
                        x2 = max(0, min(out_w - 1, int(round(box_a[2] * sx))))
                        y2 = max(0, min(out_h - 1, int(round(box_a[3] * sy))))
                        cx, by = (x1 + x2) // 2, y2
                        trails.setdefault(tid, []).append((t_cur, cx, by))
                        trails[tid] = [pt for pt in trails[tid] if t_cur - pt[0] <= 1.5]

                        # Draw motion trail (break polyline across temporal gaps > 0.35 s)
                        pts_tr = trails[tid]
                        if len(pts_tr) >= 2:
                            seg = [[pts_tr[0][1], pts_tr[0][2]]]
                            for pa, pb in zip(pts_tr, pts_tr[1:]):
                                if pb[0] - pa[0] <= 0.35 and math.hypot(pb[1] - pa[1], pb[2] - pa[2]) <= 120.0:
                                    seg.append([pb[1], pb[2]])
                                else:
                                    if len(seg) >= 2:
                                        cv2.polylines(canvas, [np.array(seg, dtype=np.int32)], False, col_bgr, 2, cv2.LINE_AA)
                                    seg = [[pb[1], pb[2]]]
                            if len(seg) >= 2:
                                cv2.polylines(canvas, [np.array(seg, dtype=np.int32)], False, col_bgr, 2, cv2.LINE_AA)

                        # Draw box (thicker for crash/occluder roles)
                        role = tr.get("role") or "traffic"
                        thick = 3 if role in ("ego_crash_c1", "crash_c2") else 2
                        cv2.rectangle(canvas, (x1, y1), (x2, y2), col_bgr, thick)

                        # Top label pill: "#14 SUV 91%"
                        conf = tr.get("type_confidence")
                        tag = "#%d %s" % (tid, vtype.upper())
                        if conf is not None:
                            tag += " %d%%" % int(round(float(conf) * 100))
                        if role in ("ego_crash_c1", "crash_c2"):
                            tag += " [CRASH]"
                        elif role == "occluder":
                            tag += " [OCC]"
                        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
                        ty1 = max(0, y1 - th - 6)
                        cv2.rectangle(canvas, (x1, ty1), (min(out_w - 1, x1 + tw + 6), ty1 + th + 6), col_bgr, -1)
                        cv2.putText(canvas, tag, (x1 + 3, ty1 + th + 2),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (15, 15, 15), 1, cv2.LINE_AA)

                        # Bottom sub-label: "silver | 18m | 52km/h"
                        z_sm, d_sm = _track_zd_at(tr, t_cur)
                        z_show = z_sm if z_sm is not None else z_f
                        d_show = d_sm if d_sm is not None else d_f
                        spd = _track_speed_kmh_at(tr, t_cur)
                        sub_parts = []
                        if tr.get("color"):
                            sub_parts.append(str(tr["color"]))
                        if z_show is not None:
                            sub_parts.append("%.0fm" % float(z_show))
                        if spd is not None:
                            sub_parts.append("%.0fkm/h" % spd)
                        if sub_parts:
                            sub = " | ".join(sub_parts)
                            cv2.putText(canvas, sub, (x1 + 2, min(out_h - 4, y2 + 13)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, col_bgr, 1, cv2.LINE_AA)
                        if z_show is not None and d_show is not None:
                            active_bev.append({"id": tid, "type": vtype, "z": float(z_show), "d": float(d_show)})

                    # Top-left HUD header bar
                    hud_bg = canvas.copy()
                    cv2.rectangle(hud_bg, (8, 8), (min(out_w - 205, 430), 54), (18, 20, 24), -1)
                    cv2.addWeighted(hud_bg, 0.72, canvas, 0.28, 0.0, canvas)
                    by_type = ((manifest or {}).get("summary") or {}).get("by_type") or {}
                    t_sum = ", ".join("%d %s" % (cnt, k) for k, cnt in list(by_type.items())[:5])
                    cv2.putText(canvas, "t=%.2fs | Active: %d / Total: %d" % (t_cur, active_cnt, len(tracks)),
                                (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 255), 1, cv2.LINE_AA)
                    cv2.putText(canvas, "Types: %s" % (t_sum or "none"),
                                (16, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 215, 235), 1, cv2.LINE_AA)

                    _draw_bev_radar(canvas, active_bev, ego_type=ego_type)
                    writer.write(canvas)
                i += 1
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
        finally:
            writer.release()
    finally:
        cap.release()
    return out_mp4
