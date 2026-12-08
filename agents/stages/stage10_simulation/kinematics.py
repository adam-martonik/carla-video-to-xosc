"""Pure kinematic helpers: time to collision, frame transforms, speed profiles, launch velocities.

Moved verbatim from the former agents/motion_runner.py."""
import math

from agents.stages.stage10_simulation.constants import DT


def ttc(gap_m, closing_speed_ms):
    """Time to collision; infinite when the gap does not close."""
    if closing_speed_ms <= 0.0:
        return math.inf
    return max(gap_m, 0.0) / closing_speed_ms


def rel_in_frame(dx, dy, yaw_deg):
    """(forward, right) of a point (dx, dy) seen from an actor with the given CARLA yaw (+y is right at yaw 0)."""
    yaw = math.radians(yaw_deg)
    return dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)


def _wrap_deg(angle_deg):
    """Wrap an angle or angle delta in degrees into (-180, 180]."""
    a = ((float(angle_deg) + 180.0) % 360.0) - 180.0
    return 180.0 if a == -180.0 else a


def angular_rate_pyr(prev_pyr, cur_pyr, dt=DT, max_yaw_rate=300.0, max_tilt_rate=100.0):
    """Finite-difference (pitch_rate, yaw_rate, roll_rate) in deg/s between two CARLA rotations, wrapped and clamped."""
    if prev_pyr is None or cur_pyr is None or dt <= 1e-6:
        return (0.0, 0.0, 0.0)
    dp = max(-max_tilt_rate, min(max_tilt_rate, _wrap_deg(float(cur_pyr[0]) - float(prev_pyr[0])) / float(dt)))
    dy = max(-max_yaw_rate, min(max_yaw_rate, _wrap_deg(float(cur_pyr[1]) - float(prev_pyr[1])) / float(dt)))
    dr = max(-max_tilt_rate, min(max_tilt_rate, _wrap_deg(float(cur_pyr[2]) - float(prev_pyr[2])) / float(dt)))
    return (dp, dy, dr)


def _predict_point_and_yaw(actor, follower, speed_kmh, t_s):
    loc = actor.get_location()
    yaw0 = actor.get_transform().rotation.yaw
    if follower is None or not follower.route or speed_kmh <= 0.1 or t_s <= 0.0:
        return loc.x, loc.y, yaw0
    rem = (float(speed_kmh) / 3.6) * float(t_s)
    px, py, yaw = loc.x, loc.y, yaw0
    for wp in follower.route:
        wx, wy = wp.transform.location.x, wp.transform.location.y
        seg = math.hypot(wx - px, wy - py)
        if seg > 1e-6:
            yaw = math.degrees(math.atan2(wy - py, wx - px))
        if seg >= rem and seg > 1e-6:
            f = rem / seg
            return px + f * (wx - px), py + f * (wy - py), yaw
        rem -= seg
        px, py = wx, wy
    return px, py, yaw


def _predict_point_at(actor, follower, speed_kmh, t_s):
    x, y, _ = _predict_point_and_yaw(actor, follower, speed_kmh, t_s)
    return x, y


def profile_speed(profile, t):
    """Speed in km/h of a speed profile [[t, km/h], ...] at time t (linear in between, held before and after)."""
    if t <= profile[0][0]:
        return float(profile[0][1])
    for (t0, v0), (t1, v1) in zip(profile, profile[1:]):
        if t <= t1:
            return float(v0 + (v1 - v0) * (t - t0) / max(t1 - t0, 1e-6))
    return float(profile[-1][1])


def _smooth_step(x):
    x = max(0.0, min(1.0, float(x)))
    return x * x * (3.0 - 2.0 * x)


def _fork_disp(fork, s):
    """(lateral_shift_m >= 0, elevation_z_m) of a diverging branch at distance s along the road frame."""
    if not fork or s is None or s <= float(fork.get("s_b", 1e9)):
        return 0.0, 0.0
    s_b = float(fork["s_b"])
    div_d = float(fork.get("diverge_d_m", 10.0)) * _smooth_step((s - s_b) / max(float(fork.get("diverge_len_m", 100.0)), 1.0))
    rise_m = float(fork.get("rise_m", 0.0))
    z = rise_m * _smooth_step((s - s_b - float(fork.get("rise_start_m", 55.0))) / max(float(fork.get("rise_len_m", 100.0)), 1.0))
    return div_d, z


def _launch_velocity_vec(actor, follower, spec, now=0.0):
    """(vx, vy) initial velocity vector along follower.route for an already_moving vehicle."""
    tl = follower.route[min(follower.i + 3, len(follower.route) - 1)].transform.location
    vl = actor.get_location()
    dd = max(math.hypot(tl.x - vl.x, tl.y - vl.y), 1e-3)
    prof = spec.get("speed_profile")
    sp = (profile_speed(prof, now) if prof and not spec.get("intercept") else float(spec.get("speed_kmh", 40))) / 3.6
    return (tl.x - vl.x) / dd * sp, (tl.y - vl.y) / dd * sp


def _has_delayed_start(spec):
    """True when an actor's motion plan specifies a non-zero start delay or TTC trigger."""
    trig = (spec or {}).get("start")
    if not isinstance(trig, dict):
        return False
    ttype = trig.get("type", "time")
    if ttype == "ttc":
        return True
    return float(trig.get("t", 0.0) or 0.0) > 1e-6


def _dist2d(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)
