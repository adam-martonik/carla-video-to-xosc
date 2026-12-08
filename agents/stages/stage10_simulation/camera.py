"""Spectator / dashcam camera geometry and the choice of which vehicles carry a dashcam.

Moved verbatim from the former agents/motion_runner.py."""
import math

from agents.stages.stage10_simulation.stage10_vehicle_types import DASHCAM_MOUNTS
from agents.stages.stage10_simulation.constants import DT
from agents.stages.stage10_simulation.kinematics import _wrap_deg


def crash_focus_transform(cx, cy, approach_yaw_deg, back_m=22.0, side_m=6.0, height_m=15.0):
    """Compute spectator (x, y, z, pitch, yaw) behind/above (cx, cy) aiming directly at the crash site."""
    rad = math.radians(approach_yaw_deg)
    fx, fy = math.cos(rad), math.sin(rad)
    rx, ry = -fy, fx
    cam_x = cx - back_m * fx + side_m * rx
    cam_y = cy - back_m * fy + side_m * ry
    yaw = math.degrees(math.atan2(cy - cam_y, cx - cam_x))
    pitch = math.degrees(math.atan2(0.8 - height_m, max(math.hypot(cx - cam_x, cy - cam_y), 1.0)))
    return round(cam_x, 3), round(cam_y, 3), round(height_m, 3), round(pitch, 2), round(yaw, 2)


def smooth_camera_pose(cur_pose, target_pose, alpha=0.12):
    """Exponentially interpolate (x, y, z, pitch, yaw) with wrapped shortest-arc yaw."""
    a = max(0.0, min(1.0, float(alpha)))
    cx, cy, cz, cpitch, cyaw = cur_pose
    tx, ty, tz, tpitch, tyaw = target_pose
    dyaw = ((tyaw - cyaw + 180.0) % 360.0) - 180.0
    dpitch = ((tpitch - cpitch + 180.0) % 360.0) - 180.0
    return (
        round(cx + a * (tx - cx), 3),
        round(cy + a * (ty - cy), 3),
        round(cz + a * (tz - cz), 3),
        round(cpitch + a * dpitch, 2),
        round(cyaw + a * dyaw, 2),
    )


def bgra_bytes_to_bgr(raw_bytes, width, height):
    """Convert raw CARLA BGRA sensor bytes into a contiguous HxWx3 uint8 BGR frame."""
    import numpy as np
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((height, width, 4))
    return arr[:, :, :3].copy()


def dashcam_mount_transform(vtype, bbox_extent=None):
    """Return (x, y, z, pitch_deg) for a clear forward windshield dashcam mount for `vtype`.
    Calibrated per vehicle class so vans, SUVs and trucks never clip inside the cab/dashboard."""
    key = str(vtype or "car").strip().lower()
    if key in DASHCAM_MOUNTS:
        return DASHCAM_MOUNTS[key]
    if bbox_extent is not None:
        ex = float(getattr(bbox_extent, "x", 0.0) or 0.0)
        ez = float(getattr(bbox_extent, "z", 0.0) or 0.0)
        if ex > 0.5 and ez > 0.4:
            return (round(max(0.4, 0.55 * ex), 2), 0.0, round(max(1.15, 2.0 * ez - 0.12), 2), -3.5)
    return DASHCAM_MOUNTS["car"]


def world_dashcam_pose(loc_xyz, rot_pyr, mount_xyzp):
    """Compute world-frame (x, y, z, pitch, yaw, roll) of a windshield dashcam mounted at local offset
    `mount_xyzp = (mx, my, mz, mpitch)` on a vehicle at CARLA `(loc_xyz, rot_pyr = (pitch, yaw, roll))`."""
    lx, ly, lz = float(loc_xyz[0]), float(loc_xyz[1]), float(loc_xyz[2])
    vpitch, vyaw, vroll = float(rot_pyr[0]), float(rot_pyr[1]), float(rot_pyr[2])
    mx, my, mz, mpitch = float(mount_xyzp[0]), float(mount_xyzp[1]), float(mount_xyzp[2]), float(mount_xyzp[3])
    cy, sy = math.cos(math.radians(vyaw)), math.sin(math.radians(vyaw))
    cp, sp = math.cos(math.radians(vpitch)), math.sin(math.radians(vpitch))
    cr, sr = math.cos(math.radians(vroll)), math.sin(math.radians(vroll))
    # Full CARLA/UE left-handed rotation basis (Forward +X, Right +Y, Up +Z)
    fx, fy, fz = cy * cp, sy * cp, sp
    rx, ry, rz = cy * sp * sr - sy * cr, sy * sp * sr + cy * cr, -cp * sr
    ux, uy, uz = -cy * sp * cr - sy * sr, -sy * sp * cr + cy * sr, cp * cr
    wx = lx + mx * fx + my * rx + mz * ux
    wy = ly + mx * fy + my * ry + mz * uy
    wz = lz + mx * fz + my * rz + mz * uz
    return (round(wx, 3), round(wy, 3), round(wz, 3), round(vpitch + mpitch, 2), round(vyaw, 2), round(vroll, 2))


def predict_dashcam_pose(loc_xyz, rot_pyr, mount_xyzp, vel_xyz=(0.0, 0.0, 0.0), acc_xyz=(0.0, 0.0, 0.0),
                         rot_rate_pyr=(0.0, 0.0, 0.0), lead_s=DT, max_accel=8.0):
    """Predict world-frame dashcam pose `lead_s` seconds ahead so CARLA's unattached spectator stays locked to
    the vehicle's windshield mount across synchronous `world.tick()` physics steps (eliminating the 1-tick
    `v * DT` lag that otherwise pulls the camera behind the rearview mirror at speed and slides it forward out
    of the car as the vehicle slows down)."""
    dt = max(0.0, float(lead_s))
    if dt <= 1e-9:
        return world_dashcam_pose(loc_xyz, rot_pyr, mount_xyzp)
    pred_loc = []
    for i in range(3):
        p0 = float(loc_xyz[i])
        v0 = float(vel_xyz[i]) if vel_xyz is not None else 0.0
        a0 = float(acc_xyz[i]) if acc_xyz is not None else 0.0
        a0 = max(-max_accel, min(max_accel, a0))
        if a0 * v0 < 0.0 and abs(a0) * dt > abs(v0):
            t_stop = abs(v0) / abs(a0)
            disp = 0.5 * v0 * t_stop
        else:
            disp = v0 * dt + 0.5 * a0 * dt * dt
        pred_loc.append(p0 + disp)
    rr = rot_rate_pyr if rot_rate_pyr is not None else (0.0, 0.0, 0.0)
    pred_rot = (
        float(rot_pyr[0]) + float(rr[0]) * dt,
        _wrap_deg(float(rot_pyr[1]) + float(rr[1]) * dt),
        float(rot_pyr[2]) + float(rr[2]) * dt,
    )
    return world_dashcam_pose(pred_loc, pred_rot, mount_xyzp)


def should_use_first_person_spectator(camera, dashcam=False):
    """True when the live CARLA spectator viewport should sit in first-person dashcam view on the primary
    colliding vehicle instead of the third-person chase camera."""
    return camera in ("dashcam", "dashcam_all") or (bool(dashcam) and camera == "chase")


def resolve_dashcam_actors(plan, actors, agents_meta=None, mode="colliders"):
    """Choose the vehicle actor ID(s) that carry the dashcam, guaranteeing dashcams sit on the
    colliding/interacting vehicles rather than on a third-party bystander camera car.

    Ordering: [primary, secondary] where primary is ego if ego is part of the colliding pair,
    or the straight-driving/victim colliding vehicle in a third-party crash. Walkers are excluded.
    mode: 'colliders' / 'all_colliders' / 'all' (up to 2 colliding vehicles), 'primary' (1 vehicle),
          or an explicit actor id (e.g. 'v2').
    """
    plan = plan or {}
    pa = plan.get("agents") or {}
    ego = plan.get("ego", "v1")
    idmap = plan.get("idmap") or {}
    rev_id = {vid: sid for sid, vid in idmap.items()}

    if mode and mode not in ("colliders", "all_colliders", "all", "primary", "auto"):
        if mode in actors and _is_vehicle_actor(mode, actors[mode], agents_meta):
            return [mode]

    # Prefer explicit dashcam_actors (set by variants even when aggressor is absent), else expect.actors
    raw_cands = []
    for src in (plan.get("dashcam_actors"), (plan.get("expect") or {}).get("actors")):
        if isinstance(src, (list, tuple)) and src:
            raw_cands = [str(x) for x in src]
            break

    cands = []
    for aid in raw_cands:
        if aid in actors and _is_vehicle_actor(aid, actors[aid], agents_meta) and aid not in cands:
            cands.append(aid)

    if not cands:
        if ego in actors and _is_vehicle_actor(ego, actors[ego], agents_meta):
            cands = [ego]
        else:
            for aid in sorted(actors):
                if _is_vehicle_actor(aid, actors[aid], agents_meta):
                    cands = [aid]
                    break

    def _priority(aid):
        if aid == ego and aid in raw_cands:
            return (-1, 0, 0.0, aid)
        spec = pa.get(aid) or {}
        is_aggressor = bool(spec.get("intercept")) or (bool(spec.get("polyline")) and rev_id.get(aid) == "c1")
        if not is_aggressor and rev_id.get(aid) == "c1" and any(rev_id.get(x) == "c2" for x in cands):
            is_aggressor = True
        spd = float(spec.get("speed_kmh", 0.0) or 0.0)
        is_static = 1 if spec.get("mode") == "static" else 0
        return (1 if is_aggressor else 0, is_static, -spd, aid)

    if len(cands) > 1:
        cands.sort(key=_priority)

    if mode == "primary":
        return cands[:1]
    return cands[:2]


def _is_vehicle_actor(aid, actor, agents_meta=None):
    if actor is None or not getattr(actor, "is_alive", True):
        return False
    tid = str(getattr(actor, "type_id", "") or "")
    if tid:
        return tid.startswith("vehicle.")
    meta = (agents_meta or {}).get(aid) or {}
    return meta.get("type", "car") != "pedestrian"
