"""
Time/distance helpers: interpolation, ego travel along its speed profile, polyline arrival time.
"""
import math


def _interp(t, ts, vs):
    import numpy as np
    return float(np.interp(t, ts, vs))


def _ego_travel(plan_ego, v_e):
    """s(t): distance the ego car drives in the simulation, from its speed profile or its constant speed."""
    prof = plan_ego.get("speed_profile")
    if not prof or plan_ego.get("mode") != "drive":
        return (lambda t: v_e * t) if plan_ego.get("mode") == "drive" else (lambda t: 0.0)
    ts = [p[0] for p in prof]
    vs = [p[1] / 3.6 for p in prof]

    def s(t, dt=0.1):
        n = int(max(t, 0.0) / dt)
        total = sum(_interp((k + 0.5) * dt, ts, vs) * dt for k in range(n))
        return total + _interp(n * dt, ts, vs) * (max(t, 0.0) - n * dt)
    return s


def _estimate_polyline_arrival_s(pts_xy, speed_profile, target_idx, v_init_ms=None):
    """Travel time (s) from pts_xy[0] to pts_xy[target_idx], see arrival_times."""
    return arrival_times(pts_xy, speed_profile, target_idx, v_init_ms)[-1]


def arrival_times(pts_xy, speed_profile, target_idx, v_init_ms=None):
    """Estimate the realistic CARLA RouteFollower travel time (s) from pts_xy[0] to each point up to pts_xy[target_idx],
    accounting for RouteFollower's 15-waypoint curvature lookahead (A_LAT=3.0 m/s^2) and accel/decel limits."""
    if not pts_xy or target_idx <= 0:
        return [0.0]
    n = len(pts_xy)
    tgt = min(int(target_idx), n - 1)
    A_LAT, ACC, DEC = 3.0, 3.0, 3.5

    def _prof_v(t_):
        if not speed_profile:
            return float(v_init_ms or 6.0)
        if t_ <= speed_profile[0][0]:
            return float(speed_profile[0][1]) / 3.6
        for (t0, v0), (t1, v1) in zip(speed_profile, speed_profile[1:]):
            if t_ <= t1:
                return (float(v0) + (float(v1) - float(v0)) * (t_ - t0) / max(t1 - t0, 1e-6)) / 3.6
        return float(speed_profile[-1][1]) / 3.6

    def _curve_v(idx_i):
        end = min(idx_i + 15, n - 2)
        worst = 0.0
        for k in range(idx_i, end):
            ax, ay = pts_xy[k]
            bx, by = pts_xy[k + 1]
            cx, cy = pts_xy[k + 2]
            h1 = math.atan2(by - ay, bx - ax)
            h2 = math.atan2(cy - by, cx - bx)
            dh = abs((h2 - h1 + math.pi) % (2.0 * math.pi) - math.pi)
            ds = 0.5 * (math.hypot(bx - ax, by - ay) + math.hypot(cx - bx, cy - by))
            worst = max(worst, dh / max(ds, 0.5))
        return max(3.0, math.sqrt(A_LAT / worst)) if worst > 1e-3 else 1e9

    spd = float(v_init_ms) if v_init_ms is not None else _prof_v(0.0)
    t_acc, times = 0.0, [0.0]
    for i in range(tgt):
        seg = math.hypot(pts_xy[i + 1][0] - pts_xy[i][0], pts_xy[i + 1][1] - pts_xy[i][1])
        if seg <= 1e-4:
            times.append(t_acc)
            continue
        rem = seg
        while rem > 1e-4:
            dt_step = 0.05
            v_des = min(_prof_v(t_acc), _curve_v(i))
            if v_des < spd:
                spd = max(v_des, spd - DEC * dt_step)
            else:
                spd = min(v_des, spd + ACC * dt_step)
            # it creeps to the target at the least, except while the profile lets it stand or go slower than that
            spd = max(spd, min(2.0, _prof_v(t_acc)) if speed_profile and t_acc < speed_profile[-1][0] else 2.0)
            step_d = spd * dt_step
            if step_d >= rem:
                t_acc += rem / spd
                rem = 0.0
            else:
                t_acc += dt_step
                rem -= step_d
        times.append(t_acc)
    return times
