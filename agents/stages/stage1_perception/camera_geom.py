"""
Camera geometry and ego motion shared by the vehicle tracks (agents/vehicle_tracks.py) and the bird's-eye lane map
(agents/bev_lanes.py). Flat-road pinhole camera at the analysis width of agents/lane_lines (WIDTH px):

  a ground point X metres to the right and Z metres ahead of the camera is seen at
      u = vx + f * X / Z,      v = vy + f * H / Z
  (vx, vy) = vanishing point of the road (horizon row vy), f = focal length in px, H = camera height in m.

Calibration (calibrate()):
  vx, vy  from the lane detector's vanishing points (median over the video)
  H       from the lane-width ratio the lane detector measures: lane px / (y - vy) = lane width / H
  f       where the overlay prints the ego speed: from dashed lane lines (focal_from_dashes(): a dash pattern in a top view
          made with a focal guess moves between frames by the ego travel scaled by f_guess / f); otherwise a typical dashcam
          field of view. Lateral positions X = (u - vx) H / (v - vy) do not depend on f, so lanes and the lane a car is in are
          measured either way; f scales the distances ahead (Z), and so the speeds of other cars relative to the ego car.

The ego speed comes from the speed the video overlay prints (agents/local_pipeline); measuring it from the road motion was
tried and is not reliable on these videos (see calibrate()).
"""
import math

import cv2
import numpy as np

LANE_W_M = 3.5
DEFAULT_HFOV_DEG = 100.0        # horizontal field of view of a typical dashcam (the focal length cannot be measured here)
PHONE_LONG_FOV_DEG = 65.0       # a phone held upright: field of view along the long side of the picture
UPRIGHT = 1.2                   # a picture this much higher than wide comes from one; dashcams record wide pictures
H_RANGE = (0.9, 2.2)            # plausible camera heights in m (car .. van / truck cab)
BEV_X = (-15.0, 15.0)           # lateral range of a top view (m, + right)
BEV_Z = (4.0, 40.0)             # range ahead (m)
BEV_RES = 0.1                   # m per top-view pixel


class Camera:
    def __init__(self, w, h, f, vx, vy, height_m, k1=0.0):
        self.w, self.h, self.f, self.vx, self.vy, self.H = int(w), int(h), float(f), float(vx), float(vy), float(height_m)
        self.k1 = float(k1 or 0.0)

    def to_dict(self):
        d = {"w": self.w, "h": self.h, "f": round(self.f, 2), "vx": round(self.vx, 2), "vy": round(self.vy, 2),
             "H": round(self.H, 3)}
        if abs(self.k1) > 1e-5:
            d["k1"] = round(self.k1, 5)
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(d["w"], d["h"], d["f"], d["vx"], d["vy"], d["H"], k1=d.get("k1", 0.0))

    def undistort_pixel(self, u, v):
        """Apply radial barrel-distortion correction `k1` around the principal point (vx, vy)."""
        if abs(self.k1) <= 1e-6:
            return float(u), float(v)
        cx, cy = 0.5 * self.w, 0.5 * self.h
        scale = max(float(self.f), 0.5 * self.w, 1.0)
        xn = (float(u) - cx) / scale
        yn = (float(v) - cy) / scale
        r2 = min(xn * xn + yn * yn, 1.5)
        fac = max(0.70, min(1.35, 1.0 + self.k1 * r2))
        return cx + xn * fac * scale, cy + yn * fac * scale

    def ground_from_pixel(self, u, v, min_dv=2.0):
        """(X right, Z ahead) in m of the ground point seen at pixel (u, v), or None above (or too near) the horizon."""
        uu, vv = self.undistort_pixel(u, v)
        dv = vv - self.vy
        if dv < min_dv:
            return None
        z = self.f * self.H / dv
        return (uu - self.vx) * z / self.f, z

    def pixel_from_ground(self, x, z):
        """Pixel (u, v) where the ground point (X right, Z ahead) is seen, or None behind the camera."""
        if z <= 0.1:
            return None
        return self.vx + self.f * x / z, self.vy + self.f * self.H / z

    def lane_px(self, v, lane_w=LANE_W_M):
        """Width in px of a lane on row v."""
        return lane_w * max(float(v) - self.vy, 0.0) / self.H


def default_focal(w, hfov_deg=DEFAULT_HFOV_DEG):
    return 0.5 * w / math.tan(math.radians(0.5 * hfov_deg))


def typical_hfov(w, h):
    """Horizontal field of view (deg) to assume for a picture of this shape (without black bars)."""
    if h > UPRIGHT * w:
        return 2.0 * math.degrees(math.atan(math.tan(math.radians(0.5 * PHONE_LONG_FOV_DEG)) * w / h))
    return DEFAULT_HFOV_DEG


def height_from_ratio(ratio):
    """Camera height from the lane-width ratio (lane px per px below the horizon), clamped to a plausible range."""
    if not ratio or ratio <= 0:
        return 1.3
    return min(max(LANE_W_M / float(ratio), H_RANGE[0]), H_RANGE[1])


# ----------------------------------------------------------------------------------------- top view of the road
def bev_homography(cam, x_range=BEV_X, z_range=BEV_Z, res=BEV_RES):
    """(3x3 homography from top-view pixel to image pixel, (width, height)) for a top view of the road: column i is
    X = x0 + i res (right), row j is Z = z_far - j res (far at the top)."""
    x0, x1 = x_range
    z0, z1 = z_range
    size = (int(round((x1 - x0) / res)), int(round((z1 - z0) / res)))
    A = np.array([[res, 0.0, x0], [0.0, -res, z1], [0.0, 0.0, 1.0]])                  # top-view pixel -> (X, Z, 1)
    M = np.array([[cam.f, cam.vx, 0.0], [0.0, cam.vy, cam.f * cam.H], [0.0, 1.0, 0.0]])  # (X, Z, 1) -> image (homogeneous)
    return M @ A, size


def to_bev(img, cam, x_range=BEV_X, z_range=BEV_Z, res=BEV_RES, interp=cv2.INTER_LINEAR):
    Hm, size = bev_homography(cam, x_range, z_range, res)
    return cv2.warpPerspective(img, Hm, size, flags=interp | cv2.WARP_INVERSE_MAP, borderValue=0)


def calibrate(lane_rows, frame_hw, hfov_deg=None):
    """Camera for a video from the lane detector's windows (vp, ratio). The focal length is that of a typical dashcam, or of
    a phone when the picture is upright:
    measuring it from the ego car's motion against the overlay speed was tried (top-view phase correlation, dash corners) and
    is not reliable on these low-resolution videos. Returns (Camera, note)."""
    h, w = frame_hw
    vps = [r["vp"] for r in lane_rows if r.get("vp")]
    ratios = [r["ratio"] for r in lane_rows if r.get("ratio")]
    # Prefer plausible single-lane width ratios (2.0..3.85, i.e. camera height 0.91..1.75 m) when enough exist,
    # avoiding 2-lane-merged detections (ratio ~4.5-5.5) that crush H toward 0.9 m and distort elevation ratios.
    plausible = [r for r in ratios if 2.0 <= r <= 3.85]
    use_ratios = plausible if len(plausible) >= 3 else ratios
    vx = float(np.median([p[0] for p in vps])) if vps else 0.5 * w
    vy = float(np.median([p[1] for p in vps])) if vps else 0.42 * h
    H = height_from_ratio(float(np.median(use_ratios)) if use_ratios else None)
    hfov = hfov_deg or typical_hfov(w, h)
    f = default_focal(w, hfov)
    cam = Camera(w, h, f, vx, vy, H)
    return cam, "camera: horizon row %.0f (from %d windows), height %.2f m (lane ratio), focal %.0f px (%.0f deg field of view)" % (
        vy, len(vps), H, f, hfov)


def travel(speeds, t0):
    """Distance driven since video time t0 as a function f(t) (trapezoid over the speed series; constant speed outside it)."""
    if not speeds:
        return lambda t: 0.0
    ts = np.array([t for t, _ in speeds], dtype=float)
    vs = np.array([v for _, v in speeds], dtype=float)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (vs[1:] + vs[:-1]) * np.diff(ts))])

    def s_at(t):
        t = float(t)
        if t <= ts[0]:
            return (t - ts[0]) * vs[0]
        if t >= ts[-1]:
            return cum[-1] + (t - ts[-1]) * vs[-1]
        i = int(np.searchsorted(ts, t, side="right")) - 1              # speed linear between samples: exact integral
        dt = t - ts[i]
        a = (vs[i + 1] - vs[i]) / max(ts[i + 1] - ts[i], 1e-9)
        return float(cum[i] + vs[i] * dt + 0.5 * a * dt * dt)
    base = s_at(t0)
    return lambda t: s_at(t) - base


class RoadCurve:
    """The road's bend along the ego car's path (the scene's centre line, which starts where the simulated stretch starts).
    A point Z metres ahead along the camera's line of sight, with the car at travel s, lies off the curved road's centre line
    by offset(s, Z) = integral_0^Z (psi(s + u) - psi(s)) du  (psi = road heading; + when the road bends left), so its offset
    across the road is d = -X - offset(s, Z). Straight road (no centre line): offset 0."""

    def __init__(self, centerline=None, step=1.0):
        self.ok = bool(centerline) and len(centerline) >= 3
        if not self.ok:
            return
        from agents.stages.stage1_perception.road_frame import RoadFrame
        fr = RoadFrame(centerline)
        self.s = np.arange(0.0, fr.length + step, step)
        psi = np.unwrap(np.radians([fr.heading(x) for x in self.s]))
        self.psi = psi
        self.I = np.concatenate([[0.0], np.cumsum(0.5 * (psi[1:] + psi[:-1]) * np.diff(self.s))])

    def offset(self, s, Z):
        if not self.ok:
            return np.zeros_like(np.asarray(Z, dtype=float))
        s = np.asarray(s, dtype=float)
        Z = np.asarray(Z, dtype=float)
        return np.interp(s + Z, self.s, self.I) - np.interp(s, self.s, self.I) - np.interp(s, self.s, self.psi) * Z


TURNS_SHARE = 0.10           # a camera that turns by more than this share of the picture within a second is held in the hand


STANDS_MS, STANDS_S = 0.3, 1.0


def standing(speeds):
    """[(from, to)] in which the ego car stood, from [(t, m/s)]."""
    out, since, last = [], None, None
    for t, v in list(speeds) + [(None, 99.0)]:
        if v <= STANDS_MS:
            since = t if since is None else since
            last = t
        elif since is not None:
            if last - since >= STANDS_S:
                out.append((since, last))
            since = None
    return out


def _held(lane_rows, pts, stands, default):
    """[(from, to, value)]: what the windows [(t, value)] showed when the car stopped; of all of them when it stood from the start."""
    out = []
    for a, b in stands:
        from_the_start = a <= min(r["t"] for r in lane_rows) + 0.5
        rows = [x for t, x in pts if (a <= t <= b if from_the_start else a - 2.0 <= t <= a + 0.5)]
        out.append((a, b, float(np.median(rows)) if rows else default))
    return out


def vx_series(lane_rows, default, pan=None, width=None, stands=(), t_turn=None):
    """vx(t): the vanishing point's column over time from the lane detector's windows (median of the windows within 1 s, so a
    single bad window does not tilt a frame), the video's median where none is near. pan(t) (visual_odometry.camera_turn): how far the picture
    moved; when the camera is turned quickly, the windows only say where the road is in the picture that pan has moved.
    stands: [(from, to)] in which the ego car stood. Its camera does not turn then, so the point stays where it was when the car stopped,
    whatever lines of a crossing road the windows show meanwhile. t_turn: when it leaves its road, e.g. into a roundabout. From then on the
    windows show other roads and the turn is in the path it drove: straight ahead is where it is for the camera (default)."""
    if t_turn is not None:
        before = vx_series([r for r in lane_rows if r["t"] < t_turn], default, pan, width, stands)
        return lambda t: before(t) if t < t_turn else default
    pts = sorted((r["t"], r["vp"][0]) for r in lane_rows if r.get("vp"))
    if not pts:
        return lambda t: default
    if pan is not None and width and max(abs(pan(t + 1.0) - pan(t)) for t in np.arange(pts[0][0], pts[-1][0] + 0.1, 0.25)) > TURNS_SHARE * width:
        seen = [(t, x) for t, x in pts if not any(a + 0.5 < t <= b for a, b in stands)]
        rest = [(t, x - pan(t)) for t, x in seen or pts]
        smooth = [(t, float(np.median([q for u, q in rest if abs(u - t) <= 1.3]))) for t, _ in rest]
        ts, qs = [p[0] for p in smooth], [p[1] for p in smooth]
        # while it stands: as when it stopped
        when = lambda t: next((a for a, b in stands if a <= t <= b), t)
        return lambda t: float(np.interp(when(t), ts, qs)) + pan(t)

    held = _held(lane_rows, pts, stands, default)

    def vx(t):
        for a, b, x in held:
            if a <= t <= b:
                return x
        near = [x for tt, x in pts if abs(tt - t) <= 1.0 and not any(a < tt < b for a, b, _ in held)]
        return float(np.median(near)) if near else default
    return vx


def vy_series(lane_rows, default_vy, vo=None, frame_h=None, stands=(), t_leaves=None):
    """Per-frame pitch-stabilized horizon row `vy(t)` combining lane vanishing-point vertical trend
    with high-pass visual-odometry pitch deviations (`dvy_norm`), cancelling braking nose-dive and road bumps.
    stands, t_leaves: as for vx_series (t_turn), the windows do not count while the car stands and after it left its road."""
    pts = sorted((float(r["t"]), float(r["vp"][1])) for r in (lane_rows or []) if r.get("vp"))
    vo_ts = np.asarray((vo or {}).get("t") or [], dtype=float)
    vo_dvy = np.asarray((vo or {}).get("dvy_norm") or [], dtype=float)
    h_px = float(frame_h or 540.0)
    max_shift = 0.06 * h_px
    if t_leaves is not None:
        pts = [p for p in pts if p[0] < t_leaves]
    held = _held(lane_rows, pts, stands, float(default_vy)) if pts else []

    def vy(t):
        t = float(t)
        base = float(default_vy)
        if pts:
            near = [y for tt, y in pts if abs(tt - t) <= 1.2 and not any(a < tt < b for a, b, _ in held)]
            near = next(([y, y] for a, b, y in held if a <= t <= b), near)
            if len(near) >= 2 and (t_leaves is None or t < t_leaves):
                med_y = float(np.median(near))
                # Gently track low-frequency horizon drift while rejecting outliers
                if abs(med_y - default_vy) <= max_shift:
                    base = 0.65 * default_vy + 0.35 * med_y
        if len(vo_ts) >= 2 and len(vo_ts) == len(vo_dvy):
            if vo_ts[0] - 0.5 <= t <= vo_ts[-1] + 0.5:
                d_norm = float(np.interp(t, vo_ts, vo_dvy))
                base += max(-max_shift, min(max_shift, d_norm * h_px))
        return max(default_vy - max_shift, min(default_vy + max_shift, base))

    return vy


def estimate_radial_k1(lane_rows, frame_hw):
    """Estimate mild wide-angle barrel distortion coefficient `k1` in `[-0.18, 0.02]` from outer lane ratios
    (or `0.0` when lane widths stay uniform across image rows)."""
    ratios_far, ratios_near = [], []
    for r in (lane_rows or []):
        rt = r.get("ratio")
        if rt is None or not (1.5 <= float(rt) <= 5.5):
            continue
        vp = r.get("vp")
        if vp and frame_hw and len(frame_hw) >= 2:
            # Wide-angle barrel distortion inflates apparent lane width near frame edges (larger ratio near bottom)
            if float(vp[1]) > 0.45 * float(frame_hw[0]):
                ratios_near.append(float(rt))
            else:
                ratios_far.append(float(rt))
    if len(ratios_far) >= 3 and len(ratios_near) >= 3:
        diff = (float(np.median(ratios_near)) - float(np.median(ratios_far))) / max(float(np.median(ratios_far)), 1.0)
        if abs(diff) > 0.06:
            return round(max(-0.16, min(0.02, -0.35 * diff)), 4)
    return 0.0


# ----------------------------------------------------------------------------------------- focal length from dashed lines
DASH_RES = 0.05               # m per top-view row
DASH_X = (-12.0, 12.0)
DASH_Z = (6.0, 26.0)
DASH_DT = 0.1                 # s between the two frames compared
DASH_MIN_CORR = 0.95          # only clear matches of the dash pattern


def dash_shift(profile_a, profile_b, max_shift):
    """(shift in rows, correlation) of a 1-D dash pattern along the road between two frames: forward motion moves road marks
    toward the camera, so b is a shifted by k >= 1 rows. (0, -1) when there is no clear match."""
    a = (profile_a - profile_a.mean()) / (profile_a.std() + 1e-6)
    b = (profile_b - profile_b.mean()) / (profile_b.std() + 1e-6)
    best, best_k = -1e9, 0
    for k in range(1, max_shift):
        n = len(a) - k
        if n < 20:
            break
        r = float(np.dot(a[:n], b[k:k + n]) / n)
        if r > best:
            best, best_k = r, k
    return best_k, best


def focal_from_dashes(path, cam, times, speed_fn, y_bottom, vx_at=None):
    """Focal length from dashed lane lines: in a top view made with cam's focal guess f0, a dashed line's pattern moves between
    two frames by the ego car's travel scaled by f0 / f, so f = f0 * V * dt / shift. Columns of the top view that hold a dashed
    line (bright, varying strongly along the road; a solid line does not vary) are matched between frames DASH_DT apart wherever
    the overlay gives the speed V. Returns (f or None, number of clear matches)."""
    import copy
    from agents.stages.stage1_perception import lane_lines
    crop = lane_lines._video_crop(path)
    ests = []
    cap = cv2.VideoCapture(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = max(int(round(DASH_DT * fps)), 1)
        for t in times:
            V = speed_fn(t)
            if V is None or V < 4.0:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(max(t, 0.0) * fps))
            ok, a = cap.read()
            b = None
            for _ in range(n):
                ok, b = cap.read()
            if a is None or b is None:
                continue
            c = copy.copy(cam)
            if vx_at is not None:
                c.vx = vx_at(t)
            views = []
            for img in (a, b):
                if crop is not None:
                    img = img[crop[0]:crop[1], crop[2]:crop[3]]
                img = cv2.resize(img, (cam.w, int(round(img.shape[0] * cam.w / img.shape[1]))))
                g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (31, 1))).astype(np.float32)
                th[int(y_bottom):] = 0
                views.append(to_bev(th, c, DASH_X, DASH_Z, DASH_RES))
            A, B = views
            strength = A.mean(0)
            for i in range(3, A.shape[1] - 3):
                if strength[i] != strength[i - 3:i + 4].max() or strength[i] <= 4.0:
                    continue
                pa, pb = A[:, i - 2:i + 3].mean(1), B[:, i - 2:i + 3].mean(1)
                if pa.std() < 0.35 * pa.mean():
                    continue                                     # a solid line: no dash pattern to follow
                k, r = dash_shift(pa, pb, int(4.0 / DASH_RES))
                # Reject tiny/static shift matches (k < 3 -> <15 cm in 0.1 s, typically car edges/reflections that
                # produce f ~ 10,000+ px) and per-match focal outliers outside plausible dashcam FOV before median.
                if r >= DASH_MIN_CORR and k >= 3:
                    f_i = cam.f * V * (n / fps) / (k * DASH_RES)
                    if 0.35 * cam.w <= f_i <= 1.05 * cam.w:
                        ests.append(f_i)
    finally:
        cap.release()
    if len(ests) < 20:
        return None, len(ests)
    f = float(np.median(ests))
    return (f if 0.4 * cam.w <= f <= 1.6 * cam.w else None), len(ests)
