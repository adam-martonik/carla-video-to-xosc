"""
Trajectory smoothing and kinematic limiting for recorded actor paths (numpy only, no CARLA).

Ported from carla-video-to-xosc (kinematics.py). That code works in a Frenet frame (s along the road, d across it);
AutoScenario has no such frame for its recorded runs, so everything here works on world x/y instead:

  1. Hampel (rolling-MAD) filter removes single-sample spikes.
  2. A Rauch-Tung-Striebel Kalman smoother (constant-acceleration model) smooths x(t) and y(t).
  3. Heading comes from the smoothed velocity, rate limited and held while the vehicle is (almost) standing.
  4. The speed along the smoothed path is limited: top speed, acceleration, braking, and a cornering cap
     v <= sqrt(a_lat / curvature). The path SHAPE is kept, only the timing along it changes, and it stays as close to
     the measured timing as the limits allow (fit_arc_length).
"""
import math

import numpy as np

from agents.stages.stage1_perception.vehicle_types import KINEMATIC_LIMITS as LIMITS


def limits_for(vtype):
    return LIMITS.get(vtype, LIMITS["car"])


def hampel(values, window=11, thresh=3.0):
    """Replace single-sample spikes by the local median (rolling median absolute deviation). Input is not modified."""
    arr = np.asarray(values, dtype=float).copy()
    n = len(arr)
    if n < 5:
        return arr
    half = max(2, window // 2)
    out = arr.copy()
    for i in range(n):
        seg = arr[max(0, i - half):min(n, i + half + 1)]
        med = float(np.median(seg))
        sigma = 1.4826 * float(np.median(np.abs(seg - med)))
        if sigma > 1e-4 and abs(arr[i] - med) > thresh * sigma:
            out[i] = med
    return out


def rts_smoother_1d(times, observations, meas_std=0.3, process_std=0.5):
    """
    Fixed-interval Rauch-Tung-Striebel smoother with a constant-acceleration model x = [p, v, a].
    Handles non-uniform time steps. Returns (position, velocity, acceleration) arrays.
    """
    t = np.asarray(times, dtype=float)
    z = np.asarray(observations, dtype=float)
    n = len(t)
    if n == 0:
        return np.array([]), np.array([]), np.array([])
    if n == 1:
        return z.copy(), np.zeros(1), np.zeros(1)

    r = np.full(n, float(meas_std) ** 2) if np.isscalar(meas_std) else np.maximum(np.asarray(meas_std, dtype=float), 1e-3) ** 2
    q = float(process_std) ** 2
    H = np.array([1.0, 0.0, 0.0])
    eye = np.eye(3)

    x_f, x_p = np.zeros((n, 3)), np.zeros((n, 3))
    P_f, P_p = np.zeros((n, 3, 3)), np.zeros((n, 3, 3))
    Fs = [None]
    x_f[0] = [z[0], (z[1] - z[0]) / max(t[1] - t[0], 1e-3), 0.0]
    P_f[0] = np.diag([r[0], 4.0, 2.0])

    for k in range(1, n):
        dt = max(float(t[k] - t[k - 1]), 1e-3)
        F = np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
        Q = q * np.array([[dt ** 5 / 20.0, dt ** 4 / 8.0, dt ** 3 / 6.0],
                          [dt ** 4 / 8.0, dt ** 3 / 3.0, dt ** 2 / 2.0],
                          [dt ** 3 / 6.0, dt ** 2 / 2.0, dt]])
        Fs.append(F)
        xp = F @ x_f[k - 1]
        Pp = F @ P_f[k - 1] @ F.T + Q
        x_p[k], P_p[k] = xp, Pp
        K = (Pp @ H) / max(float(H @ Pp @ H) + r[k], 1e-9)
        x_f[k] = xp + K * (z[k] - xp[0])
        IKH = eye - np.outer(K, H)
        P_f[k] = IKH @ Pp @ IKH.T + r[k] * np.outer(K, K)      # Joseph form

    x_s = x_f.copy()
    for k in range(n - 2, -1, -1):
        try:
            G = P_f[k] @ Fs[k + 1].T @ np.linalg.inv(P_p[k + 1] + 1e-9 * eye)
        except np.linalg.LinAlgError:
            G = np.zeros((3, 3))
        x_s[k] = x_f[k] + G @ (x_s[k + 1] - x_p[k + 1])
    return x_s[:, 0], x_s[:, 1], x_s[:, 2]


def limit_speed_profile(times, v_target, max_speed, max_accel, max_decel, max_jerk, v_min=0.0):
    """
    Forward pass that makes a speed profile feasible: bounded speed, acceleration, braking and jerk
    (0.85 margin on the jerk bound for the discretisation). Returns the feasible speed array.
    """
    t = np.asarray(times, dtype=float)
    v_t = np.clip(np.asarray(v_target, dtype=float), v_min, max_speed)
    n = len(t)
    if n < 2:
        return v_t.copy()
    dt = np.maximum(np.diff(t), 1e-3)
    v = np.zeros(n)
    v[0] = v_t[0]
    j_max = 0.85 * max_jerk
    a_prev = float(np.clip((v_t[1] - v_t[0]) / dt[0], -max_decel, max_accel))
    for k in range(1, n):
        a_des = float(np.clip((v_t[k] - v[k - 1]) / dt[k - 1], -max_decel, max_accel))
        a_cur = float(np.clip(a_des, a_prev - j_max * dt[k - 1], a_prev + j_max * dt[k - 1]))
        v[k] = float(np.clip(v[k - 1] + a_cur * dt[k - 1], v_min, max_speed))
        a_prev = (v[k] - v[k - 1]) / dt[k - 1]
    return v


def fit_arc_length(times, s_ref, v_cap, max_accel, max_decel, weights=None, iterations=40):
    """
    Distance driven along a path at every time: as close as possible to the measured distance `s_ref` (weighted least
    squares) while the speed stays within [0, v_cap] and the acceleration within [-max_decel, max_accel].

    The limits only bend the motion where the measurement breaks them, and the error is spread to both sides of that
    place. (Limiting the speed forward in time and integrating it instead never returns to the measurement: every metre
    lost at one spike is missing for the rest of the track.)
    """
    t = np.asarray(times, dtype=float)
    ref = np.asarray(s_ref, dtype=float)
    n = len(t)
    if n < 3:
        return ref.copy()
    dt = np.maximum(np.diff(t), 1e-3)
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    cap = np.asarray(v_cap, dtype=float) * np.ones(n)
    cap_seg = np.minimum(cap[1:], cap[:-1])
    D1 = np.zeros((n - 1, n))
    idx = np.arange(n - 1)
    D1[idx, idx], D1[idx, idx + 1] = -1.0 / dt, 1.0 / dt
    D2 = (D1[1:] - D1[:-1]) / (0.5 * (dt[1:] + dt[:-1]))[:, None]
    base = np.diag(w)
    if n > 3:                                                     # a little jerk cost: no bang-bang accelerations
        J = np.diff(D2, axis=0) / float(np.median(dt))
        base = base + 1e-5 * float(np.median(w)) * J.T @ J
    rhs0 = w * ref
    k_v, k_a = 1e4 * float(np.max(w)), 1e3 * float(np.max(w))
    s = ref.copy()
    active = None
    for _ in range(iterations):
        v, a = D1 @ s, D2 @ s
        lo_v, hi_v, lo_a, hi_a = v < 0.0, v > cap_seg, a < -max_decel, a > max_accel
        now = np.concatenate([lo_v, hi_v, lo_a, hi_a])
        if active is not None and np.array_equal(now, active):
            break
        active = now
        A, b = base.copy(), rhs0.copy()
        for rows, mask, bound, k in ((D1, lo_v, np.zeros(n - 1), k_v), (D1, hi_v, cap_seg, k_v),
                                     (D2, lo_a, np.full(n - 2, -max_decel), k_a), (D2, hi_a, np.full(n - 2, max_accel), k_a)):
            if mask.any():
                R = rows[mask]
                A += k * R.T @ R
                b += k * R.T @ bound[mask]
        s = np.linalg.solve(A, b)
    return np.maximum.accumulate(s)


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def smooth_heading(times, vx, vy, h0=0.0, v_min=0.5, max_yaw_rate=1.2):
    """Heading from the velocity direction. Held while speed < v_min, rate limited to max_yaw_rate (rad/s)."""
    n = len(times)
    h = np.zeros(n)
    cur = float(h0)
    for k in range(n):
        if math.hypot(vx[k], vy[k]) >= v_min:
            raw = math.atan2(vy[k], vx[k])
            dt = max(float(times[k] - times[k - 1]), 1e-3) if k > 0 else 0.1
            step = max_yaw_rate * dt
            cur += float(np.clip(_wrap(raw - cur), -step, step))
        h[k] = cur
    return h


def _arc_lengths(x, y):
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])


def smooth_trajectory(times, x, y, vtype="car", dt=0.1, meas_std=0.15, process_std=1.0, initial_heading=None):
    """
    Smooth one recorded path and make its timing kinematically feasible.

    times, x, y: raw samples (any spacing). Returns a dict with uniformly sampled
    times, x, y, h (heading, rad, world frame), v (speed, m/s) and max_deviation_m
    (largest distance between the raw path and the returned one, so the caller can see how much the limits changed).
    """
    t_raw = np.asarray(times, dtype=float)
    x_raw = np.asarray(x, dtype=float)
    y_raw = np.asarray(y, dtype=float)
    if len(t_raw) < 2:
        raise ValueError("a trajectory needs at least 2 samples")
    lim = limits_for(vtype)

    t = np.arange(t_raw[0], t_raw[-1] + 1e-9, dt)
    if t[-1] < t_raw[-1] - 1e-6:
        t = np.append(t, t_raw[-1])
    xs = hampel(np.interp(t, t_raw, x_raw))
    ys = hampel(np.interp(t, t_raw, y_raw))
    if np.isscalar(meas_std):
        ms = np.full(len(t), float(meas_std), dtype=float)
    else:
        ms = np.interp(t, t_raw, np.asarray(meas_std, dtype=float))
    # Inflate measurement std inside interpolated temporal gaps (> 0.35 s without raw observations)
    # so stitched tracklets curve smoothly across brief occlusions rather than kinking linearly.
    if len(t_raw) >= 2:
        idx_hi = np.searchsorted(t_raw, t, side="right")
        for k_t in range(len(t)):
            hi = int(idx_hi[k_t])
            if 0 < hi < len(t_raw):
                gap = float(t_raw[hi] - t_raw[hi - 1])
                if gap > 0.35 and (t[k_t] - t_raw[hi - 1]) > 0.12 and (t_raw[hi] - t[k_t]) > 0.12:
                    ms[k_t] = max(ms[k_t], 3.5)
    xs, vx, ax = rts_smoother_1d(t, xs, ms, process_std)
    ys, vy, ay = rts_smoother_1d(t, ys, ms, process_std)

    speed = np.hypot(vx, vy)
    s_path = _arc_lengths(xs, ys)
    if s_path[-1] < 0.05:                                   # not moving at all
        h0 = float(initial_heading) if initial_heading is not None else 0.0
        n = len(t)
        return {"times": t, "x": np.full(n, xs[0]), "y": np.full(n, ys[0]), "h": np.full(n, h0),
                "v": np.zeros(n), "max_deviation_m": 0.0}

    if initial_heading is None:                             # the direction of the first half second it really moves
        k0 = int(np.argmax(speed >= min(0.5, 0.5 * float(speed.max()))))
        k1 = max(k0 + 1, int(np.searchsorted(t, t[k0] + 0.5)))
        initial_heading = math.atan2(float(np.sum(vy[k0:k1])), float(np.sum(vx[k0:k1])))
    h = smooth_heading(t, vx, vy, h0=initial_heading)
    # cornering: the sideways part of the measured acceleration, v x a / |v|, may not exceed what the tyres hold
    a_lat = np.abs(vx * ay - vy * ax) / np.maximum(speed, 0.5)
    k = int(np.searchsorted(t, t[0] + 0.5))                 # the smoother starts and ends without knowing the acceleration
    if 2 * k < len(t):
        a_lat[:k] = np.maximum(a_lat[:k], a_lat[k])
        a_lat[-k:] = np.maximum(a_lat[-k:], a_lat[-k - 1])
    v_curve = np.where(a_lat > lim["max_lat_accel"],
                       speed * np.sqrt(lim["max_lat_accel"] / np.maximum(a_lat, 1e-6)), np.inf)
    # the distance driven, held to the measured one within the limits; then the path is read back at that distance
    s_new = fit_arc_length(t, s_path, np.minimum(lim["max_speed"], v_curve), lim["max_accel"], lim["max_decel"],
                           weights=1.0 / np.maximum(ms, 0.05) ** 2)
    s_new = np.maximum(s_new, 0.0)
    s_ref, x_ref, y_ref = s_path, xs, ys
    if s_new[-1] > s_path[-1]:
        k = len(s_path) - 2
        while k > 0 and s_path[-1] - s_path[k] < 0.5:
            k -= 1
        dx, dy = float(xs[-1] - xs[k]), float(ys[-1] - ys[k])
        norm = math.hypot(dx, dy)
        if norm > 1e-6:
            s_ext = float(s_new[-1]) + 1.0
            extra = s_ext - float(s_path[-1])
            s_ref = np.append(s_path, s_ext)
            x_ref = np.append(xs, float(xs[-1]) + extra * dx / norm)
            y_ref = np.append(ys, float(ys[-1]) + extra * dy / norm)
        else:
            s_new = np.clip(s_new, 0.0, s_path[-1])
    x_out = np.interp(s_new, s_ref, x_ref)
    y_out = np.interp(s_new, s_ref, y_ref)
    v_out = np.hypot(np.gradient(x_out, t), np.gradient(y_out, t))
    dev = float(np.max(np.hypot(np.interp(t, t_raw, x_raw) - x_out, np.interp(t, t_raw, y_raw) - y_out)))
    return {"times": t, "x": x_out, "y": y_out, "h": h, "v": v_out, "max_deviation_m": dev}


COMFORT = {"max_accel": 2.5, "max_decel": 4.0, "max_jerk": 3.0}      # m/s^2, m/s^2, m/s^3: everyday driving


def smooth_speed_series(times, speeds, vtype="car", window_s=1.5):
    """A measured speed series (m/s) made fit for a driver to follow: single misreadings (e.g. an overlay digit read wrong)
    replaced by the local median, a centred moving average over window_s, then comfortable acceleration, braking and jerk
    limits. Returns an array of speeds (m/s) at the same times."""
    t = np.asarray(times, dtype=float)
    v = np.asarray(speeds, dtype=float)
    if len(v) < 3:
        return v.copy()
    v = hampel(v, window=7, thresh=2.5)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.5
    k = max(int(round(window_s / max(dt, 1e-3))), 1)
    if k > 1:
        pad = np.concatenate([np.full(k // 2, v[0]), v, np.full(k - 1 - k // 2, v[-1])])
        v = np.convolve(pad, np.ones(k) / k, mode="valid")
    lim = limits_for(vtype)
    return limit_speed_profile(t, v, lim["max_speed"], COMFORT["max_accel"], COMFORT["max_decel"], COMFORT["max_jerk"])


def smooth_offsets(values, window=5):
    """Lateral offsets with spikes removed and a short moving average (a car keeps its lane line; detection jitter does not)."""
    v = hampel(np.asarray(values, dtype=float), window=7, thresh=2.5)
    if len(v) < 3:
        return v
    k = min(window, len(v))
    pad = np.concatenate([np.full(k // 2, v[0]), v, np.full(k - 1 - k // 2, v[-1])])
    return np.convolve(pad, np.ones(k) / k, mode="valid")
