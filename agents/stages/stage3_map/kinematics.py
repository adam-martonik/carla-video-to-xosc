"""
Ego travel along its speed profile (sizes the road).
"""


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
