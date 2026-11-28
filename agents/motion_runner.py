"""
Executes a motion plan (agents/motion_planner.py) in CARLA:

  net.xml -> OpenDRIVE map -> spawn actors from *_scene_obj.txt -> drive / walk them -> collision result

  python -m agents.motion_runner <scene_id> [--out auto_result] [--no-map] [--hold 5]

Files used/written in --out:  <scene_id>.net.xml, <scene_id>_scene_obj.txt, <scene_id>_motion.json (plan),
<scene_id>_motion_result.json (outcome), <scene_id>_motion_ids.json (actors to clean up on the next run).
"""
import argparse
import ast
import json
import math
import os
import time

from agents.intercept import CutInConfig, CutInController
from agents.road_frame import RoadFrame
from agents.vehicle_types import DASHCAM_MOUNTS, VEHICLE_BLUEPRINTS, resolve_carla_blueprint
from agents.xosc_export import TRAJ_SUFFIX, TrajectoryRecorder

DT = 0.05
MAX_CONTACTS = 200      # contacts kept in the result (all of them are counted in contacts_total)
LANE_WIDTH = 3.5
CAR_LENGTH = 4.8


def ttc(gap_m, closing_speed_ms):
    """Time to collision; infinite when the gap does not close."""
    if closing_speed_ms <= 0.0:
        return math.inf
    return max(gap_m, 0.0) / closing_speed_ms


def rel_in_frame(dx, dy, yaw_deg):
    """(forward, right) of a point (dx, dy) seen from an actor with the given CARLA yaw (+y is right at yaw 0)."""
    yaw = math.radians(yaw_deg)
    return dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)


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


def freeze_actors_for_exit(actors, carla_mod):
    """Halt every live vehicle and walker (handbrake + zero target velocity) before leaving synchronous mode
    so cars never coast out from under the spectator camera at the end of a scenario."""
    for a in list((actors or {}).values()):
        if a is None or not getattr(a, "is_alive", False):
            continue
        tid = str(getattr(a, "type_id", "") or "")
        if tid.startswith("vehicle"):
            try:
                if hasattr(a, "set_autopilot"):
                    a.set_autopilot(False)
                a.apply_control(carla_mod.VehicleControl(throttle=0.0, steer=0.0, brake=1.0, hand_brake=True))
                if hasattr(a, "set_target_velocity"):
                    a.set_target_velocity(carla_mod.Vector3D(0.0, 0.0, 0.0))
                if hasattr(a, "set_target_angular_velocity"):
                    a.set_target_angular_velocity(carla_mod.Vector3D(0.0, 0.0, 0.0))
            except Exception:
                pass
        elif tid.startswith("walker"):
            try:
                a.apply_control(carla_mod.WalkerControl(speed=0.0))
            except Exception:
                pass


def should_use_first_person_spectator(camera, dashcam=False):
    """True when the live CARLA spectator viewport should sit in first-person dashcam view on the primary
    colliding vehicle instead of the third-person chase camera."""
    return camera in ("dashcam", "dashcam_all") or (bool(dashcam) and camera == "chase")


def _is_vehicle_actor(aid, actor, agents_meta=None):
    if actor is None or not getattr(actor, "is_alive", True):
        return False
    tid = str(getattr(actor, "type_id", "") or "")
    if tid:
        return tid.startswith("vehicle.")
    meta = (agents_meta or {}).get(aid) or {}
    return meta.get("type", "car") != "pedestrian"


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


def _has_delayed_start(spec):
    """True when an actor's motion plan specifies a non-zero start delay or TTC trigger."""
    trig = (spec or {}).get("start")
    if not isinstance(trig, dict):
        return False
    ttype = trig.get("type", "time")
    if ttype == "ttc":
        return True
    return float(trig.get("t", 0.0) or 0.0) > 1e-6


def _launch_velocity_vec(actor, follower, spec, now=0.0):
    """(vx, vy) initial velocity vector along follower.route for an already_moving vehicle."""
    tl = follower.route[min(follower.i + 3, len(follower.route) - 1)].transform.location
    vl = actor.get_location()
    dd = max(math.hypot(tl.x - vl.x, tl.y - vl.y), 1e-3)
    prof = spec.get("speed_profile")
    sp = (profile_speed(prof, now) if prof and not spec.get("intercept") else float(spec.get("speed_kmh", 40))) / 3.6
    return (tl.x - vl.x) / dd * sp, (tl.y - vl.y) / dd * sp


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


def barrier_offsets(road_plan, s=None):
    """Lateral offsets d (+ = left) of the outer barrier lines: just outside the shoulder, on the ego carriageway's outer edges.
    When the lane count changes along the road (road_plan["sections"]), the offsets follow the section at distance s, and on a
    diverging fork (road_plan["fork"]) the branch-side outer barrier follows the outer edge of the branch instead of cutting
    across its driving lanes."""
    if not road_plan:
        return []
    lanes, shoulder = int(road_plan.get("lanes", 2)), float(road_plan.get("shoulder_m", 3.0))
    left_m = 0
    secs = road_plan.get("sections")
    if secs and s is not None:
        sc = next((x for x in secs if s < float(x["s1"])), secs[-1])
        lanes, left_m = int(sc["m"]) + int(sc["n"]), int(sc["m"])
    fork = road_plan.get("fork")
    div_d, _ = _fork_disp(fork, s) if (fork and s is not None) else (0.0, 0.0)
    out = []
    if road_plan.get("edge_right") == "barrier":
        if fork and s is not None and s >= float(fork["s_b"]) and fork.get("side") == "right" and fork.get("leave_j"):
            right_edge = (max(fork["leave_j"]) + 1) * LANE_WIDTH + div_d
            out.append(-(right_edge + shoulder + 0.3))
        else:
            out.append(-(lanes * LANE_WIDTH + shoulder + 0.3))
    if road_plan.get("edge_left") == "barrier" and road_plan.get("one_way"):
        if fork and s is not None and s >= float(fork["s_b"]) and fork.get("side") == "left" and fork.get("leave_j"):
            left_edge = -min(fork["leave_j"]) * LANE_WIDTH + div_d
            out.append(left_edge + shoulder + 0.3)
        else:
            out.append(-left_m * LANE_WIDTH + shoulder + 0.3)    # with two carriageways the left side is the median: no barrier
    return out


def gore_barrier_specs(road_plan, s):
    """Optional gore divider barrier offset (d, z_hint) between the ego road and a diverging branch once lateral separation
    exceeds safe clearance (>= 3.2 m), or None before clearance is reached."""
    fork = (road_plan or {}).get("fork")
    if not fork or s is None or s < float(fork.get("s_b", 1e9)):
        return None
    div_d, _ = _fork_disp(fork, s)
    if div_d < 3.2:
        return None
    secs = road_plan.get("sections") or []
    sc = next((x for x in secs if s < float(x["s1"])), secs[-1]) if secs else {"m": 0, "n": int(road_plan.get("lanes", 2))}
    if fork.get("side") == "left":
        return (-int(sc["m"]) * LANE_WIDTH + 0.7, 0.2)
    return (-(int(sc["m"]) + int(sc["n"])) * LANE_WIDTH - 0.7, 0.2)


def weather_for(env):
    """Map spec['environment'] ({'time_of_day', 'weather'}) to CARLA WeatherParameters keyword dict."""
    env = env if isinstance(env, dict) else {}
    tod = str(env.get("time_of_day", "day")).lower()
    w = str(env.get("weather", "clear")).lower()
    sun_alt = {"day": 45.0, "dawn": 6.0, "dusk": 8.0, "night": -15.0}.get(tod, 45.0)
    sun_az = {"dawn": 75.0, "dusk": 270.0}.get(tod, 180.0)
    sun_dir = str(env.get("sun_direction", "") or "").strip().lower()
    if tod == "day":
        if sun_dir == "high_noon":
            sun_alt, sun_az = 62.0, 175.0
        elif sun_dir == "front_low":
            sun_alt, sun_az = 18.0, 180.0
        elif sun_dir == "side":
            sun_alt, sun_az = 34.0, 115.0
        elif sun_dir == "overcast_night" and w == "clear":
            w = "cloudy"
    presets = {
        "clear":  {"cloudiness": 15.0, "precipitation": 0.0, "precipitation_deposits": 0.0, "fog_density": 0.0, "fog_distance": 100.0, "wetness": 0.0, "wind_intensity": 10.0},
        "cloudy": {"cloudiness": 85.0, "precipitation": 0.0, "precipitation_deposits": 0.0, "fog_density": 5.0, "fog_distance": 75.0, "wetness": 10.0, "wind_intensity": 20.0},
        "rain":   {"cloudiness": 90.0, "precipitation": 60.0, "precipitation_deposits": 40.0, "fog_density": 10.0, "fog_distance": 50.0, "wetness": 70.0, "wind_intensity": 35.0},
        "storm":  {"cloudiness": 98.0, "precipitation": 88.0, "precipitation_deposits": 75.0, "fog_density": 18.0, "fog_distance": 35.0, "wetness": 95.0, "wind_intensity": 65.0},
        "fog":    {"cloudiness": 70.0, "precipitation": 0.0, "precipitation_deposits": 0.0, "fog_density": 45.0, "fog_distance": 18.0, "wetness": 15.0, "wind_intensity": 10.0},
    }
    out = dict(presets.get(w, presets["clear"]))
    out["sun_altitude_angle"] = sun_alt
    out["sun_azimuth_angle"] = sun_az
    return out


def vehicle_lights_for(env):
    """Return ('low_beam', ...) flags needed for realistic vehicle headlights in low-light / adverse weather."""
    env = env if isinstance(env, dict) else {}
    tod = str(env.get("time_of_day", "day")).lower()
    w = str(env.get("weather", "clear")).lower()
    flags = []
    if tod in ("night", "dusk", "dawn") or w in ("rain", "storm", "fog"):
        flags.extend(("position", "low_beam"))
    if w in ("fog", "storm"):
        flags.append("fog")
    return tuple(flags)


def _apply_vehicle_lights(actor, env, braking=False, blinker=None):
    """Set CARLA vehicle headlights (low-light/weather) plus dynamic brake lights and left/right turn signals."""
    if actor is None or not getattr(actor, "is_alive", True):
        return
    if not str(getattr(actor, "type_id", "")).startswith("vehicle."):
        return
    flags = vehicle_lights_for(env)
    if not flags and not braking and not blinker:
        return
    try:
        import carla
        vls = carla.VehicleLightState
        mask = vls.NONE
        if "position" in flags:
            mask = mask | vls.Position
        if "low_beam" in flags:
            mask = mask | vls.LowBeam
        if "fog" in flags:
            mask = mask | vls.Fog
        if braking:
            mask = mask | vls.Brake
        if blinker == "left":
            mask = mask | vls.LeftBlinker
        elif blinker == "right":
            mask = mask | vls.RightBlinker
        actor.set_light_state(vls(mask))
    except Exception:
        pass


def compute_dynamic_light_state(actor_spec, speed_ms, prev_speed_ms, dt, t_sim, brake_cmd=0.0, steer_cmd=0.0,
                                crashed=False):
    """Determine `(braking: bool, blinker: 'left'|'right'|None)` for a vehicle at tick `t_sim`."""
    accel = (float(speed_ms) - float(prev_speed_ms)) / max(float(dt), 1e-3) if prev_speed_ms is not None else 0.0
    sig = (actor_spec or {}).get("signals") or {}
    sig_brake = sig.get("brake_at_s") is not None and float(t_sim) >= float(sig["brake_at_s"]) - 0.1
    braking = bool(crashed or brake_cmd > 0.15 or accel < -1.2 or (sig_brake and speed_ms < 18.0))

    blinker = sig.get("turn_signal") if sig.get("turn_signal") in ("left", "right") else None
    if blinker is None and not crashed:
        ic = (actor_spec or {}).get("intercept")
        if isinstance(ic, dict) and float(t_sim) >= float(ic.get("t_event_s", 0.0)) - float(ic.get("lead_s", 1.4)) - 0.6:
            dd = float(ic.get("lane_dst_d", 0.0)) - float(ic.get("lane_src_d", 0.0))
            if abs(dd) > 1.5:
                blinker = "left" if dd > 0.0 else "right"
        elif abs(float(steer_cmd)) > 0.22 and float(speed_ms) > 1.0:
            blinker = "right" if float(steer_cmd) > 0.0 else "left"
    return braking, blinker


# Realistic Unreal static mesh candidates per detected roadside barrier style (CARLA 1.0).
# Never falls back to wooden construction sawhorses (SM_StreetBarrier).
BARRIER_MESH_CANDIDATES = {
    "jersey": (
        "/Game/Carla/Static/Wall/SM_BarrierCurb01.SM_BarrierCurb01",
        "/Game/Carla/Static/Wall/SM_WallBarrier.SM_WallBarrier",
        "/Game/Carla/Static/Dynamic/Construction/SM_ConcreteFence01.SM_ConcreteFence01",
        "/Game/Carla/Static/Static/Town_C/Props/SM_RoadBarrier02.SM_RoadBarrier02",
    ),
    "guardrail": (
        "/Game/Carla/Static/GuardRail/SM_Guardrail.SM_Guardrail",
        "/Game/Carla/Static/GuardRail/SM_Guardrail02.SM_Guardrail02",
        "/Game/Carla/Static/GuardRail/SM_GuardRail_high.SM_GuardRail_high",
        "/Game/Carla/Static/Wall/SM_BarrierCurb01.SM_BarrierCurb01",
    ),
    "none": (),
}


def resolve_barrier_style(road_plan, side="right"):
    """Resolve the roadside barrier style ('jersey', 'guardrail', or 'none') for `side` ('right'|'left'|'gore'),
    honouring optional `AS_BARRIER_STYLE` env override."""
    env_style = str(os.getenv("AS_BARRIER_STYLE", "") or "").strip().lower()
    if env_style in BARRIER_MESH_CANDIDATES:
        return env_style
    rp = road_plan or {}
    if side == "gore":
        for k in ("barrier_right", "barrier_left", "barrier_style"):
            v = str(rp.get(k, "") or "").strip().lower()
            if v in ("jersey", "guardrail"):
                return v
            if v == "none" and k == "barrier_style":
                return "none"
        return "jersey" if (rp.get("edge_right") == "barrier" or rp.get("edge_left") == "barrier") else "none"
    edge_key = "edge_right" if side == "right" else "edge_left"
    bar_key = "barrier_right" if side == "right" else "barrier_left"
    if rp.get(edge_key) != "barrier":
        return "none"
    val = str(rp.get(bar_key, rp.get("barrier_style", "")) or "").strip().lower()
    if val in BARRIER_MESH_CANDIDATES:
        return val
    return "jersey"


def _prepare_barrier_blueprint(bp_lib, style, world=None):
    """Build a static-prop blueprint configured with a realistic highway jersey-barrier or metal-guardrail mesh
    and probe its bounding box so segments align seamlessly along the road. Returns `(bp, seg_len, yaw_off, z_off)`
    or `None` when `style == 'none'` or no realistic mesh is available (never falls back to wooden sawhorses)."""
    import carla
    candidates = BARRIER_MESH_CANDIDATES.get(style) or ()
    if not candidates:
        return None
    base_bps = list(bp_lib.filter("static.prop.streetbarrier"))
    if not base_bps:
        base_bps = [b for b in bp_lib.filter("static.prop.*") if b.has_attribute("mesh_path")]
    if not base_bps or not base_bps[0].has_attribute("mesh_path"):
        return None
    for mesh_path in candidates:
        bp = base_bps[0]
        try:
            bp.set_attribute("mesh_path", mesh_path)
            if bp.has_attribute("role_name"):
                bp.set_attribute("role_name", "road_barrier")
        except Exception:
            continue
        if world is None:
            return bp, 4.0, 0.0, 0.0
        probe = world.try_spawn_actor(bp, carla.Transform(carla.Location(0.0, 0.0, 200.0), carla.Rotation()))
        if probe is None:
            continue
        try:
            bb = probe.bounding_box
            ex, ey, ez = float(bb.extent.x), float(bb.extent.y), float(bb.extent.z)
            bz = float(bb.location.z)
        except Exception:
            ex, ey, ez, bz = 2.0, 0.3, 0.5, 0.5
        finally:
            try:
                probe.destroy()
            except Exception:
                pass
        if max(ex, ey) < 0.25 or ez < 0.15:
            continue
        if ey > ex * 1.25:
            yaw_off = 90.0
            seg_len = max(1.6, min(8.0, 2.0 * ey * 0.96))
        else:
            yaw_off = 0.0
            seg_len = max(1.6, min(8.0, 2.0 * ex * 0.96))
        # Align mesh bottom cleanly with ground surface
        bottom_rel = bz - ez
        z_off = max(0.0, -bottom_rel) if bottom_rel < -0.05 else 0.0
        return bp, round(seg_len, 2), yaw_off, round(z_off, 2)
    return None


def spawn_barriers(world, bp_lib, road_plan, spawned_ids, step=None):
    """Spawn realistic concrete Jersey barriers or metal guardrails along road edges marked 'barrier'
    (plus gore dividers on diverging forks when barriers are enabled). Skips spawning when style is 'none'
    or no realistic mesh is available — never spawns wooden construction sawhorses."""
    import carla
    offsets = barrier_offsets(road_plan)
    fork = (road_plan or {}).get("fork")
    if (not offsets and not fork) or not (road_plan or {}).get("centerline"):
        return 0, 0
    frame = RoadFrame(road_plan["centerline"])
    cmap = world.get_map() if hasattr(world, "get_map") else None
    placed = failed = 0
    bp_cache = {}

    def _get_spec(style):
        if style not in bp_cache:
            bp_cache[style] = _prepare_barrier_blueprint(bp_lib, style, world=world)
        return bp_cache[style]

    def _place(s_, d, bp_spec, z_hint=0.0):
        nonlocal placed, failed
        bp, _, yaw_off, z_off = bp_spec
        x, y = frame.to_xy(s_, d)
        z_use = z_hint + z_off
        if cmap is not None:
            try:
                wp = cmap.get_waypoint(carla.Location(x, -y, z_hint), project_to_road=True)
                if wp is not None and math.hypot(wp.transform.location.x - x, wp.transform.location.y - (-y)) < 6.5:
                    z_use = wp.transform.location.z + z_off
            except Exception:
                pass
        tf = carla.Transform(carla.Location(x, -y, z_use), carla.Rotation(yaw=-frame.heading(s_) + yaw_off))
        p = world.try_spawn_actor(bp, tf)
        if p is None:
            failed += 1
        else:
            placed += 1
            spawned_ids.append(p.id)

    for i in range(len(offsets)):
        is_left_line = (i == 1) or (i == 0 and road_plan.get("edge_right") != "barrier" and road_plan.get("edge_left") == "barrier")
        side_name = "left" if is_left_line else "right"
        style = resolve_barrier_style(road_plan, side_name)
        bp_spec = _get_spec(style)
        if bp_spec is None:
            continue
        line_step = float(step) if step is not None else bp_spec[1]
        s_ = 0.0
        while s_ <= frame.length:
            here = barrier_offsets(road_plan, s_)
            d = here[i] if len(here) == len(offsets) else offsets[i]
            z_hint = 0.0
            if fork and s_ >= float(fork["s_b"]):
                if (is_left_line and fork.get("side") == "left") or ((not is_left_line) and fork.get("side") == "right"):
                    _, z_br = _fork_disp(fork, s_)
                    z_hint = z_br
            _place(s_, d, bp_spec, z_hint)
            s_ += line_step
    if fork:
        gore_style = resolve_barrier_style(road_plan, "gore")
        bp_gore = _get_spec(gore_style)
        if bp_gore is not None:
            gore_step = float(step) if step is not None else bp_gore[1]
            s_ = float(fork["s_b"])
            while s_ <= frame.length:
                gb = gore_barrier_specs(road_plan, s_)
                if gb is not None:
                    _place(s_, gb[0], bp_gore, max(0.0, gb[1] - 0.2))
                s_ += gore_step
    return placed, failed


def read_objects(obj_fn):
    """*_scene_obj.txt holds two printed dict literals: agents and static objects (CARLA frame)."""
    dicts = []
    for line in open(obj_fn, encoding="utf-8"):
        line = line.strip()
        if line.startswith("{"):
            dicts.append(ast.literal_eval(line))
    if not dicts:
        raise ValueError("no object dictionaries found in " + obj_fn)
    return dicts[0], (dicts[1] if len(dicts) > 1 else {})


class _RoutePoint:
    """Minimal stand-in for a map waypoint: the route follower only needs transform.location."""

    def __init__(self, loc):
        import types
        self.transform = types.SimpleNamespace(location=loc)


def polyline_shift(spec):
    """Shift (dx, dy) in the SUMO frame that the timing search applies to a polyline route (along its first segment)."""
    pts = spec.get("polyline")
    off = float(spec.get("offset_m", 0.0))
    if not pts or not off or len(pts) < 2:
        return 0.0, 0.0
    dx, dy = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
    d = math.hypot(dx, dy) or 1.0
    return dx / d * off, dy / d * off


def _to_carla(p):
    return (float(p[0]), -float(p[1]))


def _cleanup(client, ids_fn, world=None):
    import carla
    ids = []
    if os.path.exists(ids_fn):
        ids.extend(json.load(open(ids_fn)))
    seen = set(ids)
    if world is not None:
        try:
            for a in world.get_actors():
                tid = getattr(a, "type_id", "")
                role = (getattr(a, "attributes", None) or {}).get("role_name", "")
                if (tid.startswith(("vehicle.", "walker.", "sensor.", "static.prop.streetbarrier"))
                or role in ("road_barrier", "road_scenery")) and a.id not in seen:
                    ids.append(a.id)
                    seen.add(a.id)
        except Exception:
            pass
    if ids:
        client.apply_batch([carla.command.DestroyActor(i) for i in ids])
        print(f"[motion] removed {len(ids)} actors of the previous run")
        time.sleep(1)


def release_kinematic_to_physics(kin_actor, pose_xyhs, hitter_actor=None, impulse_vec=None, carla_mod=None):
    """Hand a previously kinematic background vehicle over to live CARLA physics upon collision or
    imminent impact, preserving its forward momentum and applying a realistic collision velocity & yaw kick."""
    if kin_actor is None or not getattr(kin_actor, "is_alive", False):
        return False
    if carla_mod is None:
        import carla as carla_mod
    try:
        kin_actor.set_simulate_physics(True)
    except Exception:
        return False
    _, _, kh_deg, kspd = pose_xyhs
    yaw_rad = math.radians(-float(kh_deg))
    vx_k = float(kspd) * math.cos(yaw_rad)
    vy_k = float(kspd) * math.sin(yaw_rad)
    vx_out, vy_out, wz_deg = vx_k, vy_k, 0.0
    if hitter_actor is not None and getattr(hitter_actor, "is_alive", False):
        try:
            hv = hitter_actor.get_velocity()
            hl = hitter_actor.get_location()
            kl = kin_actor.get_location()
            hvx, hvy = float(hv.x), float(hv.y)
            h_spd = math.hypot(hvx, hvy)
            # If the hitter already decelerated on the exact contact frame, derive kick direction from hitter -> kin
            dx, dy = float(kl.x - hl.x), float(kl.y - hl.y)
            dist = max(math.hypot(dx, dy), 0.5)
            if h_spd < 2.5 and impulse_vec is not None:
                imp_mag = math.hypot(float(impulse_vec[0]), float(impulse_vec[1]))
                if imp_mag > 100.0:
                    h_spd = min(14.0, max(4.5, imp_mag / 1800.0))
                    hvx, hvy = dx / dist * h_spd, dy / dist * h_spd
            if h_spd >= 1.5:
                vx_out = 0.50 * vx_k + 0.55 * hvx
                vy_out = 0.50 * vy_k + 0.55 * hvy
                # Yaw spin from offset hit lever arm (cross product of hit offset and impact velocity)
                rel_x, rel_y = -dx / dist, -dy / dist
                cross_z = rel_x * hvy - rel_y * hvx
                wz_deg = max(-110.0, min(110.0, cross_z * 14.0))
        except Exception:
            pass
    spd_out = math.hypot(vx_out, vy_out)
    if spd_out > 22.0:
        sc = 22.0 / spd_out
        vx_out *= sc
        vy_out *= sc
    try:
        kin_actor.set_target_velocity(carla_mod.Vector3D(vx_out, vy_out, 0.0))
        if abs(wz_deg) > 1.0:
            kin_actor.set_target_angular_velocity(carla_mod.Vector3D(0.0, 0.0, wz_deg))
        kin_actor.apply_control(carla_mod.VehicleControl(throttle=0.0, steer=0.0, brake=0.15, hand_brake=False))
    except Exception:
        pass
    return True


def detect_obb_contact(actor_a, actor_b, margin=0.06):
    """Exact 2D SAT oriented-bounding-box contact check between two live CARLA actors.
    Catches glancing Chaos-physics bumper contacts (e.g. side-swipe PIT taps) on the exact tick
    of physical impact even if `sensor.other.collision` fires late or misses a low-impulse graze."""
    if actor_a is None or actor_b is None:
        return False
    if not getattr(actor_a, "is_alive", False) or not getattr(actor_b, "is_alive", False):
        return False
    try:
        la, lb = actor_a.get_location(), actor_b.get_location()
        if abs(float(la.z) - float(lb.z)) > 2.5:
            return False
        dx, dy = float(lb.x - la.x), float(lb.y - la.y)
        if dx * dx + dy * dy > 49.0:
            return False
        bba = getattr(actor_a, "bounding_box", None)
        bbb = getattr(actor_b, "bounding_box", None)
        ea_x = max(float(getattr(getattr(bba, "extent", None), "x", 2.35)), 0.4) + margin
        ea_y = max(float(getattr(getattr(bba, "extent", None), "y", 0.95)), 0.3) + margin
        eb_x = max(float(getattr(getattr(bbb, "extent", None), "x", 2.35)), 0.4) + margin
        eb_y = max(float(getattr(getattr(bbb, "extent", None), "y", 0.95)), 0.3) + margin
        ya = math.radians(float(actor_a.get_transform().rotation.yaw))
        yb = math.radians(float(actor_b.get_transform().rotation.yaw))
        ax0, ay0 = math.cos(ya), math.sin(ya)
        ax1, ay1 = -ay0, ax0
        bx0, by0 = math.cos(yb), math.sin(yb)
        bx1, by1 = -by0, bx0
        for ux, uy in ((ax0, ay0), (ax1, ay1), (bx0, by0), (bx1, by1)):
            proj_d = abs(dx * ux + dy * uy)
            ra = ea_x * abs(ax0 * ux + ay0 * uy) + ea_y * abs(ax1 * ux + ay1 * uy)
            rb = eb_x * abs(bx0 * ux + by0 * uy) + eb_y * abs(bx1 * ux + by1 * uy)
            if proj_d > ra + rb:
                return False
        return True
    except Exception:
        return False


def imminent_kinematic_contact(dyn_actor, kin_actor, kin_speed_ms, dyn_crashed=False):
    """True when a live dynamic vehicle is on an immediate collision course with a kinematic or static vehicle.
    Uses oriented bounding-box projection (both vehicles' yaws) with short lookahead so parallel adjacent-lane
    traffic (3.5 m apart > ~2.35 m threshold) NEVER triggers, while T-bone, angled, and spinning impacts release
    the struck vehicle to live physics BEFORE bumper contact."""
    if dyn_actor is None or kin_actor is None:
        return False
    if not getattr(dyn_actor, "is_alive", False) or not getattr(kin_actor, "is_alive", False):
        return False
    try:
        dl = dyn_actor.get_location()
        kl = kin_actor.get_location()
        if abs(float(dl.z) - float(kl.z)) > 2.5:
            return False
        dx0, dy0 = float(dl.x - kl.x), float(dl.y - kl.y)
        if math.hypot(dx0, dy0) > 8.5:
            return False
        kyaw = math.radians(float(kin_actor.get_transform().rotation.yaw))
        dyaw = math.radians(float(dyn_actor.get_transform().rotation.yaw))
        ck, sk = math.cos(kyaw), math.sin(kyaw)
        # Project dyn vehicle half-extents (2.4 m x 1.0 m) onto kin vehicle's (along, across) axes
        rel_ang = dyaw - kyaw
        cr, sr = abs(math.cos(rel_ang)), abs(math.sin(rel_ang))
        lim_along = 2.4 + (2.4 * cr + 1.0 * sr) + 0.55
        lim_across = 1.0 + (2.4 * sr + 1.0 * cr) + (0.45 if sr > 0.35 else 0.35)
        dv = dyn_actor.get_velocity()
        rvx = float(dv.x) - float(kin_speed_ms) * ck
        rvy = float(dv.y) - float(kin_speed_ms) * sk
        for dt_look in (0.0, 0.1, 0.2):
            dx = dx0 + rvx * dt_look
            dy = dy0 + rvy * dt_look
            along = abs(dx * ck + dy * sk)
            across = abs(-dx * sk + dy * ck)
            if along <= lim_along and across <= lim_across:
                if dyn_crashed or dt_look > 0.0:
                    return True
                dist = max(math.hypot(dx0, dy0), 0.25)
                closing = -(dx0 * rvx + dy0 * rvy) / dist
                if closing > 0.8:
                    return True
        return False
    except Exception:
        return False


def sample_kinematic_track(track, t):
    """Interpolate (x, y, heading_deg, speed_ms) along [[t, x, y, heading_deg, speed_ms], ...] at time t, or None outside."""
    if not track or t < track[0][0] - 1e-6 or t > track[-1][0] + 1e-6:
        return None
    if t <= track[0][0]:
        _, x, y, h, s = track[0]
        return float(x), float(y), float(h), float(s)
    if t >= track[-1][0]:
        _, x, y, h, s = track[-1]
        return float(x), float(y), float(h), float(s)
    lo, hi = 0, len(track) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if track[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    t0, x0, y0, h0, s0 = track[lo]
    t1, x1, y1, h1, s1 = track[hi]
    f = (t - t0) / max(t1 - t0, 1e-6)
    dh = ((h1 - h0 + 180.0) % 360.0) - 180.0
    return (x0 + f * (x1 - x0), y0 + f * (y1 - y0), h0 + f * dh, s0 + f * (s1 - s0))


def _dist2d(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def extend_route_along_frame(route, target_xy_carla, road_frame, route_point_cls=_RoutePoint, loc_cls=None, step=2.0):
    """Extend a CARLA waypoint route that stops early at a road-section change along `road_frame` at its lane offset."""
    if not route or road_frame is None:
        return route
    if loc_cls is None:
        loc_cls = type(route[-1].transform.location)
    last_loc = route[-1].transform.location
    tx, ty = float(target_xy_carla[0]), float(target_xy_carla[1])
    if math.hypot(tx - last_loc.x, ty - last_loc.y) <= 15.0:
        return route
    s_last, d_last = road_frame.to_sd(last_loc.x, -last_loc.y)
    s_tgt, _ = road_frame.to_sd(tx, -ty)
    if s_tgt <= s_last + 10.0:
        return route
    s_ = s_last + step
    s_cap = min(s_tgt, road_frame.length - 2.0)
    while s_ <= s_cap:
        rx, ry = road_frame.to_xy(s_, d_last)
        route.append(route_point_cls(loc_cls(rx, -ry, 0.0)))
        s_ += step
    return route


def sanitize_straight_route(route, start_xy_carla, target_xy_carla, road_frame, route_point_cls=_RoutePoint, loc_cls=None, step=2.0, road_plan=None):
    """Ensure a straight-road route stays in its starting lane (rebuilding along `road_frame` if CARLA's OpenDRIVE
    waypoint graph jumps laterally > 2 m onto a shoulder or neighbouring lane) and reaches the target. Waypoints following
    a diverging fork branch in `road_plan['fork']` are preserved instead of being flattened back onto `d0`."""
    if road_frame is None:
        return route
    if loc_cls is None and route:
        loc_cls = type(route[-1].transform.location)
    s0, d0 = road_frame.to_sd(float(start_xy_carla[0]), -float(start_xy_carla[1]))
    s_tgt, _ = road_frame.to_sd(float(target_xy_carla[0]), -float(target_xy_carla[1]))
    fork = (road_plan or {}).get("fork")
    jumped = not route
    if route:
        for wp in route:
            loc = wp.transform.location
            sw, dw = road_frame.to_sd(loc.x, -loc.y)
            if abs(dw - d0) > 2.0:
                on_branch = False
                if fork and sw >= float(fork.get("s_b", 1e9)) and fork.get("leave_j"):
                    div_d, _ = _fork_disp(fork, sw)
                    sign = 1.0 if fork.get("side") == "left" else -1.0
                    br_ds = [-(j + 0.5) * LANE_WIDTH + sign * div_d for j in fork["leave_j"]]
                    on_branch = any(abs(dw - bd) <= 2.0 for bd in br_ds)
                if not on_branch:
                    jumped = True
                    break
    if jumped and loc_cls is not None and s_tgt > s0 + 5.0:
        out = []
        s_ = s0
        s_cap = min(s_tgt, road_frame.length - 2.0)
        while s_ <= s_cap:
            rx, ry = road_frame.to_xy(s_, d0)
            out.append(route_point_cls(loc_cls(rx, -ry, 0.0)))
            s_ += step
        return out
    return extend_route_along_frame(route, target_xy_carla, road_frame, route_point_cls, loc_cls, step)


def build_route(cmap, start_loc, targets, step=2.0, look=15, max_len=800.0):
    """Waypoint route from start_loc through the target points. At every fork the branch is chosen by following
    each candidate `look` steps ahead and keeping the one that ends closest to the current target."""
    import carla
    import math as _m
    wp = cmap.get_waypoint(start_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
    route, length = [wp], 0.0
    if wp.is_junction:
        # Inside a junction several connecting lanes overlap. Pick the one that passes through the start position
        # and leads toward the first target, then continue from its exit.
        tgt0 = carla.Location(targets[0][0], targets[0][1], 0.0)
        best, best_d = None, 1e9
        for entry, _exit in wp.get_junction().get_waypoints(carla.LaneType.Driving):
            poly, w = [entry], entry
            while w.is_junction:
                n = w.next(step)
                if not n:
                    break
                w = n[0]
                poly.append(w)
            near = min(range(len(poly)), key=lambda k: poly[k].transform.location.distance(start_loc))
            if poly[near].transform.location.distance(start_loc) > 2.5:
                continue
            tail = w
            for _ in range(look):
                n = tail.next(step)
                if not n:
                    break
                tail = n[0]
            d = tail.transform.location.distance(tgt0)
            if d < best_d:
                best, best_d = poly[near:], d
        if best:
            route = best
            wp = route[-1]
    for tx, ty in targets:
        tgt = carla.Location(tx, ty, 0.0)
        while length < max_len:
            nxt = wp.next(step)
            if not nxt:
                break
            if len(nxt) > 1:
                best, best_d = None, 1e9
                for cand in nxt:
                    w = cand
                    for _ in range(look):
                        n = w.next(step)
                        if not n:
                            break
                        w = n[0]
                    d = w.transform.location.distance(tgt)
                    if d < best_d:
                        best, best_d = cand, d
                wp = best
            else:
                wp = nxt[0]
            route.append(wp)
            length += step
            if wp.transform.location.distance(tgt) < step * 1.5:
                break
    return route


class RouteFollower:
    """Route follower with road-vehicle limits: comfortable acceleration and braking, speed reduction in curves
    (lateral acceleration limit), pedal and steering rate limits, brake-for-obstacle headway, and braking after a crash."""

    ACC = 3.0            # m/s^2 comfortable acceleration of a passenger car
    DEC = 3.5            # m/s^2 comfortable braking
    DEC_EMERGENCY = 6.0  # m/s^2 emergency braking (measured: brake pedal 1.0 gives about 6.3 m/s^2 in CARLA)
    A_LAT = 3.0          # m/s^2 comfortable lateral acceleration in curves
    HEADWAY = 1.2        # s distance kept to an obstacle ahead when avoid=True

    def __init__(self, vehicle, route, speed_kmh, avoid=False, step=2.0, road_frame=None):
        self.v, self.route, self.speed, self.avoid, self.step = vehicle, route, speed_kmh / 3.6, avoid, step
        self.road_frame = road_frame
        self.i = 0
        self.thr = self.brk = self.str = 0.0
        self.crash_time = None
        try:
            self.max_steer = math.radians(vehicle.get_physics_control().wheels[0].max_steer_angle)
        except Exception:
            self.max_steer = math.radians(70.0)
        self.wheelbase = 2.8

    def curve_speed(self):
        """Speed that keeps lateral acceleration below A_LAT over the next ~30 m of the route."""
        end = min(self.i + 15, len(self.route) - 2)
        worst = 0.0
        for k in range(self.i, end):
            a = self.route[k].transform.location
            b = self.route[k + 1].transform.location
            c = self.route[k + 2].transform.location
            h1 = math.atan2(b.y - a.y, b.x - a.x)
            h2 = math.atan2(c.y - b.y, c.x - b.x)
            dh = abs((h2 - h1 + math.pi) % (2 * math.pi) - math.pi)
            ds = 0.5 * (math.hypot(b.x - a.x, b.y - a.y) + math.hypot(c.x - b.x, c.y - b.y))      # real point spacing
            worst = max(worst, dh / max(ds, 0.5))
        return max(3.0, math.sqrt(self.A_LAT / worst)) if worst > 1e-3 else 1e9

    def pursuit_point(self, loc, spd, look, t_sim):
        """Point on the route that the steering aims at."""
        j = self.i
        while j < len(self.route) - 1 and _dist2d(self.route[j].transform.location, loc) < look:
            j += 1
        return self.route[j].transform.location

    stop_at = None          # simulation time after which the vehicle brakes to a stop (braking lead vehicle)
    profile = None          # [[t_sim, km/h], ...]: speed measured in the video (ego overlay speed, replayed vehicles)

    def control(self, others, dt, now_abs, t_sim=0.0):
        import carla
        loc, yaw = self.v.get_location(), math.radians(self.v.get_transform().rotation.yaw)
        # After a crash cut throttle immediately and apply strong ABS emergency braking (~7.5 m/s^2)
        # with yaw-spin & lateral-skid stabilization so crashed vehicles stop cleanly near the impact
        # site instead of careening 30+ m across lanes into downstream traffic.
        if self.crash_time is not None and now_abs >= self.crash_time:
            dt_crash = now_abs - self.crash_time
            self.thr = 0.0
            self.brk = 1.0 if dt_crash > 0.08 else max(self.brk, 0.85)
            spd_c = self.v.get_velocity().length()
            if dt_crash > 0.35:
                steer_c = 0.0
            else:
                # Counter-steer gently toward road/lane direction so a side-swipe PIT tap doesn't
                # lock the wheel into an adjacent lane.
                while self.i < len(self.route) - 1 and _dist2d(self.route[self.i + 1].transform.location, loc) < _dist2d(self.route[self.i].transform.location, loc):
                    self.i += 1
                look_c = max(6.0, 0.8 * spd_c)
                tl_c = self.pursuit_point(loc, spd_c, look_c, t_sim)
                alpha_c = ((math.atan2(tl_c.y - loc.y, tl_c.x - loc.x) - yaw + math.pi) % (2 * math.pi)) - math.pi
                steer_t = max(-0.6, min(0.6, math.atan2(2 * self.wheelbase * math.sin(alpha_c), max(look_c, 1.0)) / max(self.max_steer, 0.1)))
                self.str += max(-2.5 * dt, min(2.5 * dt, steer_t - self.str))
                steer_c = self.str
            if dt_crash >= 0.08 and hasattr(self.v, "set_target_velocity"):
                try:
                    vel_c = self.v.get_velocity()
                    if spd_c <= 0.45 and dt_crash >= 0.35:
                        self.v.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
                    elif spd_c > 0.2:
                        vx_n, vy_n = float(vel_c.x), float(vel_c.y)
                        # Damp cross-lane sideways skid relative to road direction while applying 7.5 m/s^2 ABS braking
                        if self.road_frame is not None and dt_crash >= 0.15:
                            s_c, _ = self.road_frame.to_sd(loc.x, -loc.y)
                            h_r = math.radians(-self.road_frame.heading(s_c))
                            rx_u, ry_u = math.cos(h_r), math.sin(h_r)
                            lx_u, ly_u = -ry_u, rx_u
                            v_long = vx_n * rx_u + vy_n * ry_u
                            v_lat = (vx_n * lx_u + vy_n * ly_u) * 0.82
                            vx_n = v_long * rx_u + v_lat * lx_u
                            vy_n = v_long * ry_u + v_lat * ly_u
                            spd_n = math.hypot(vx_n, vy_n)
                        else:
                            spd_n = spd_c
                        scale_v = max(0.0, (spd_n - 7.5 * dt) / max(spd_n, 1e-3))
                        self.v.set_target_velocity(carla.Vector3D(vx_n * scale_v, vy_n * scale_v, vel_c.z))
                    if dt_crash >= 0.15 and hasattr(self.v, "get_angular_velocity") and hasattr(self.v, "set_target_angular_velocity"):
                        av = self.v.get_angular_velocity()
                        self.v.set_target_angular_velocity(carla.Vector3D(av.x * 0.5, av.y * 0.5, av.z * 0.55))
                except Exception:
                    pass
            return carla.VehicleControl(throttle=0.0, steer=steer_c, brake=self.brk, hand_brake=(spd_c < 6.0 or dt_crash > 0.35))
        while self.i < len(self.route) - 1 and _dist2d(self.route[self.i + 1].transform.location, loc) < _dist2d(self.route[self.i].transform.location, loc):
            self.i += 1
        spd = self.v.get_velocity().length()
        look = max(5.0, 0.8 * spd)
        tl = self.pursuit_point(loc, spd, look, t_sim)
        alpha = math.atan2(tl.y - loc.y, tl.x - loc.x) - yaw
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
        steer_t = math.atan2(2 * self.wheelbase * math.sin(alpha), max(look, 1.0)) / max(self.max_steer, 0.1)
        steer_t = max(-1.0, min(1.0, steer_t))
        self.str += max(-2.0 * dt, min(2.0 * dt, steer_t - self.str))     # steering rate limit (2 / s)

        # target speed: planned speed (or the measured speed profile at this time), limited by curvature, stop at the route end
        if self.profile:
            self.speed = profile_speed(self.profile, t_sim) / 3.6
        remaining = _dist2d(self.route[-1].transform.location, loc)
        target = min(self.speed, self.curve_speed())
        if (remaining < spd * spd / (2 * self.DEC) + 2.0 and self.i >= len(self.route) - 3) or getattr(self, "ended", False):
            target = 0.0
            if self.i >= len(self.route) - 2 and remaining < 8.0:
                self.ended = True                       # stay stopped once the end of the route is reached
        dec = self.DEC
        if self.stop_at is not None and t_sim >= self.stop_at:
            target = 0.0
            dec = self.DEC_EMERGENCY * 0.8
        if self.avoid:
            # nearest obstacle in the own lane corridor ahead; keep a 2 m gap with a comfortable braking curve
            fx, fy = math.cos(yaw), math.sin(yaw)
            s_me = d_me = dir_sign = None
            if self.road_frame is not None:
                s_me, d_me = self.road_frame.to_sd(loc.x, -loc.y)
                h_fr = math.radians(-self.road_frame.heading(s_me))
                dir_sign = 1.0 if (math.cos(h_fr) * fx + math.sin(h_fr) * fy) >= 0.0 else -1.0
            best = None
            for o in others:
                ol = o.get_location()
                if abs(getattr(ol, "z", 0.0) - getattr(loc, "z", 0.0)) > 2.5:
                    continue
                if hasattr(o, "get_transform") and not getattr(o, "type_id", "").startswith("walker"):
                    o_yaw = math.radians(o.get_transform().rotation.yaw)
                    if math.cos(o_yaw) * fx + math.sin(o_yaw) * fy < -0.3:
                        continue
                if self.road_frame is not None:
                    s_o, d_o = self.road_frame.to_sd(ol.x, -ol.y)
                    ahead = (s_o - s_me) * dir_sign
                    lateral = d_o - d_me
                else:
                    rx, ry = ol.x - loc.x, ol.y - loc.y
                    ahead = rx * fx + ry * fy
                    lateral = -rx * fy + ry * fx
                if 0.0 < ahead < 60.0 and abs(lateral) < 1.8:
                    half = 1.0 if o.type_id.startswith("walker") else 2.4
                    gap = ahead - half - 2.4
                    if best is None or gap < best[0]:
                        ov = o.get_velocity()
                        best = (gap, max(0.0, ov.x * fx + ov.y * fy))
            if best is not None:
                gap, v_lead = best
                gap -= 0.35 * spd                      # brakes need about 0.35 s to build up pressure
                v_safe = v_lead + math.sqrt(2 * 2.5 * max(gap - 3.5, 0.0))
                target = min(target, v_safe)
                a_req = (spd * spd - v_lead * v_lead) / (2 * max(gap - 2.5, 0.1)) if spd > v_lead else 0.0
                if a_req > dec:                        # comfortable braking is not enough: brake as hard as needed
                    dec = min(self.DEC_EMERGENCY, a_req * 1.15)
        a_des = max(-dec, min(self.ACC, (2.0 if target < spd else 1.2) * (target - spd)))
        thr_t = max(0.0, min(1.0, 0.0145 * spd + 0.3 * max(a_des, 0.0))) if a_des > -0.2 else 0.0
        brk_t = max(0.0, min(1.0, -a_des / 6.5)) if a_des < -0.3 else 0.0       # pedal 1.0 ~ 6.5 m/s^2
        self.thr += max(-1.5 * dt, min(1.0 * dt, thr_t - self.thr))        # throttle slew
        self.brk += max(-4.0 * dt, min(4.0 * dt, brk_t - self.brk))        # brake slew
        return carla.VehicleControl(throttle=self.thr, steer=self.str, brake=self.brk, hand_brake=False)


class IDMBackgroundFollower(RouteFollower):
    """Intelligent Driver Model (IDM) closed-loop physics controller for background traffic.
    Follows its remaining lane waypoints with realistic headway spacing (`s0 + v*T + v*dv/(2*sqrt(a*b))`),
    smoothly yielding for vehicles ahead, red traffic lights, and upstream crash hazards."""

    IDM_S0 = 3.2      # minimum bumper gap (m)
    IDM_T = 1.3       # desired time headway (s)
    IDM_A = 2.2       # comfortable accel (m/s^2)
    IDM_B = 3.2       # comfortable decel (m/s^2)

    def __init__(self, vehicle, route, speed_kmh, road_frame=None):
        super().__init__(vehicle, route, speed_kmh, avoid=True, road_frame=road_frame)
        self.hazard_stop = False

    def idm_accel(self, spd, v0, gap=None, dv=0.0):
        """Standard Treiber IDM longitudinal acceleration (m/s^2)."""
        v0_eff = max(float(v0), 0.5)
        free_term = 1.0 - (max(float(spd), 0.0) / v0_eff) ** 4
        int_term = 0.0
        if gap is not None:
            s_star = self.IDM_S0 + max(0.0, float(spd) * self.IDM_T + float(spd) * float(dv) / (2.0 * math.sqrt(self.IDM_A * self.IDM_B)))
            int_term = (s_star / max(float(gap), 0.4)) ** 2
        return max(-self.DEC_EMERGENCY, min(self.IDM_A, self.IDM_A * (free_term - int_term)))

    def control(self, others, dt, now_abs, t_sim=0.0):
        import carla
        if self.crash_time is not None:
            return super().control(others, dt, now_abs, t_sim=t_sim)
        loc = self.v.get_location()
        yaw = math.radians(self.v.get_transform().rotation.yaw)
        while self.i < len(self.route) - 1 and _dist2d(self.route[self.i + 1].transform.location, loc) < _dist2d(self.route[self.i].transform.location, loc):
            self.i += 1
        spd = self.v.get_velocity().length()
        look = max(5.5, 0.85 * spd)
        tl = self.pursuit_point(loc, spd, look, t_sim)
        alpha = ((math.atan2(tl.y - loc.y, tl.x - loc.x) - yaw + math.pi) % (2 * math.pi)) - math.pi
        steer_t = max(-1.0, min(1.0, math.atan2(2.0 * self.wheelbase * math.sin(alpha), max(look, 1.0)) / max(self.max_steer, 0.1)))
        self.str += max(-2.0 * dt, min(2.0 * dt, steer_t - self.str))

        fx, fy = math.cos(yaw), math.sin(yaw)
        gap_min, dv_lead = None, 0.0
        for o in others:
            ol = o.get_location()
            if abs(getattr(ol, "z", 0.0) - getattr(loc, "z", 0.0)) > 2.5:
                continue
            rx, ry = ol.x - loc.x, ol.y - loc.y
            ahead = rx * fx + ry * fy
            lateral = abs(-rx * fy + ry * fx)
            if 0.5 < ahead < 55.0 and lateral < 2.2:
                gap = ahead - 4.8
                if gap_min is None or gap < gap_min:
                    ov = o.get_velocity()
                    v_lead = max(0.0, ov.x * fx + ov.y * fy)
                    gap_min = gap
                    dv_lead = spd - v_lead
        v0_des = 0.0 if self.hazard_stop else min(self.speed, self.curve_speed())
        # Respect CARLA red traffic light ahead
        try:
            if hasattr(self.v, "is_at_traffic_light") and self.v.is_at_traffic_light():
                tl_act = self.v.get_traffic_light()
                if tl_act is not None and tl_act.get_state() == carla.TrafficLightState.Red:
                    v0_des = 0.0
        except Exception:
            pass
        if v0_des <= 0.1:
            a_des = -self.DEC if spd > 0.3 else 0.0
        else:
            a_des = self.idm_accel(spd, v0_des, gap=gap_min, dv=dv_lead)
        thr_t = max(0.0, min(1.0, 0.0145 * spd + 0.3 * max(a_des, 0.0))) if a_des > -0.15 else 0.0
        brk_t = max(0.0, min(1.0, -a_des / 6.5)) if a_des < -0.25 else 0.0
        self.thr += max(-1.5 * dt, min(1.0 * dt, thr_t - self.thr))
        self.brk += max(-4.0 * dt, min(4.0 * dt, brk_t - self.brk))
        return carla.VehicleControl(throttle=self.thr, steer=self.str, brake=self.brk, hand_brake=False)


class InterceptFollower(RouteFollower):
    """Cut-in car: steered from live positions by agents/intercept.CutInController instead of following a pre-computed path.
    The route (along the source lane) is only used for the end-of-road stop; the contact feedback is the crash time.
    When `nominal_target` (agents.ego_control.NominalTargetTrack) is provided, the cutter merges relative to the
    target vehicle's planned reference trajectory so a controllable/RL ego can realistically avoid the cut-in."""

    def __init__(self, vehicle, route, speed_kmh, ego, frame, controller, nominal_target=None):
        super().__init__(vehicle, route, speed_kmh, False)
        self.ego, self.frame, self.ctl = ego, frame, controller
        self.nominal_target = nominal_target

    def curve_speed(self):
        return 1e9

    def pursuit_point(self, loc, spd, look, t_sim):
        import carla
        if self.nominal_target is not None:
            s_e, d_e, v_e = self.nominal_target.pose_at(t_sim)
        else:
            el = self.ego.get_location()
            s_e, d_e = self.frame.to_sd(el.x, -el.y)
            v_e = self.ego.get_velocity().length()
        s_m, d_m = self.frame.to_sd(loc.x, -loc.y)
        d_t, v_t = self.ctl.update(t_sim, (s_e, d_e, v_e), (s_m, d_m, spd), self.crash_time is not None)
        self.speed = v_t
        if getattr(self.ctl.cfg, "side_strike", False) and abs(d_t - d_m) > 0.25:
            look_eff = max(4.5, 0.45 * spd)
        elif abs(d_t - d_m) > 0.25 and spd < 10.0:
            look_eff = max(3.5, 0.55 * spd)
        else:
            look_eff = look
        x, y = self.frame.to_xy(s_m + look_eff, d_t)
        return carla.Location(x, -y, 0.0)


def run_motion(out_dir, scene_id, load_map=True, hold_sec=5.0, host="localhost", port=2000, seed=0, record_video=None,
               real_time=True, camera="chase", dashcam=False, dashcam_mode="colliders",
               sensors=None, sensor_res=(320, 180), save_sensors=False, sensor_video=None,
               control_mode="auto", control_actor=None, action_space="continuous", controller=None,
               adversarial_cutter=False):
    """real_time: every simulation step takes at least DT of wall time, so the scene plays at the speed of the video in the CARLA
    window (synchronous mode would otherwise run it as fast as the server can step).
    camera: 'chase' (smooth chase/crash-focus), 'dashcam' (colliding vehicle windshield mount), 'dashcam_all' (side-by-side of
    colliding vehicles), or 'both' (primary colliding vehicle dashcam + chase).
    dashcam: when True, ensures dashcam footage is recorded from the colliding vehicle(s) (never a third-party bystander).
    sensors: optional smart-car sensor preset or comma-separated sensor names (e.g. 'tesla', 'tesla_lidar', 'surround_lidar',
             'front_lidar', 'lidar', 'tesla_full').
    control_mode: 'auto' (default scripted playback), 'keyboard' (interactive WASD driving), or 'external' (external user controller)."""
    import carla
    from agents import ego_control, sensor_suite
    from agents.map_builder import build_and_load_map

    ctrl_mode = str(control_mode or "auto").strip().lower()
    if ctrl_mode == "manual":
        ctrl_mode = "keyboard"
    if ctrl_mode not in ("auto", "keyboard", "external"):
        raise ValueError("unknown control_mode %r (expected auto, keyboard, or external)" % (control_mode,))
    is_controlled = ctrl_mode != "auto"
    sensor_spec = "front_lidar" if (ctrl_mode == "keyboard" and sensors is None) else sensors
    sensor_cfgs = sensor_suite.resolve_sensor_spec(sensor_spec)
    want_sensors = bool(sensor_cfgs)
    sensor_res_xy = sensor_suite.parse_resolution(sensor_res, default=(320, 180))
    use_tesla_bp = sensor_suite.wants_tesla_blueprint(sensor_spec)

    pace = {"last": None}

    def paced_tick(world):
        world.tick()
        if real_time:
            now = time.perf_counter()
            if pace["last"] is not None:
                wait = DT - (now - pace["last"])
                if wait > 0:
                    time.sleep(wait)
            pace["last"] = time.perf_counter()

    if record_video is None:
        env_rec = os.getenv("AS_RECORD_VIDEO")
        record_video = bool(env_rec and env_rec != "0")
    if dashcam and not record_video:
        record_video = True
        if camera == "chase":
            camera = "dashcam"
    if record_video is True:
        record_path = os.path.join(out_dir, f"{scene_id}_carla.mp4")
    elif isinstance(record_video, str) and record_video:
        record_path = record_video
    else:
        record_path = None
    want_dashcam = bool(dashcam) or (bool(record_path) and camera in ("dashcam", "both", "dashcam_all"))

    obj_fn = os.path.join(out_dir, f"{scene_id}_scene_obj.txt")
    plan_fn = os.path.join(out_dir, f"{scene_id}_motion.json")
    net_fn = os.path.join(out_dir, f"{scene_id}.net.xml")
    ids_fn = os.path.join(out_dir, f"{scene_id}_motion_ids.json")
    agents, statics = read_objects(obj_fn)
    plan = json.load(open(plan_fn))

    client = carla.Client(host, port)
    client.set_timeout(120.0)
    try:
        client.get_world()
    except RuntimeError as e:
        raise RuntimeError("CARLA server not reachable on %s:%s (start the editor and press Play)" % (host, port)) from e

    world = client.get_world()
    if load_map:
        world = build_and_load_map(client, net_fn, out_dir, plan.get("road"))
    else:
        _cleanup(client, ids_fn, world)
    if isinstance(plan.get("environment"), dict):
        try:
            world.set_weather(carla.WeatherParameters(**weather_for(plan["environment"])))
        except Exception:
            try:
                wp_dict = weather_for(plan["environment"])
                wp_dict.pop("fog_distance", None)
                wp_dict.pop("wind_intensity", None)
                world.set_weather(carla.WeatherParameters(**wp_dict))
            except Exception:
                pass
    bp_lib = world.get_blueprint_library()
    tm = client.get_trafficmanager()

    try:
        world.apply_settings(carla.WorldSettings(synchronous_mode=True, fixed_delta_seconds=DT, substepping=True,
                                                 max_substep_delta_time=0.01, max_substeps=10))
    except TypeError:
        world.apply_settings(carla.WorldSettings(synchronous_mode=True, fixed_delta_seconds=DT))
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(seed)

    actors, sensors, spawned_ids = {}, [], []
    collisions, overflow, t0_abs = [], [0], [None]

    def record_contact(ev, aid):
        """Collision callback: one record per contact with the geometry the checker needs (all contacts, not just the first)."""
        t = world.get_snapshot().timestamp.elapsed_seconds
        rec = {"t": round(t, 2), "t_sim": round(t - t0_abs[0], 2) if t0_abs[0] is not None else 0.0, "actor": aid,
               "other": ev.other_actor.type_id, "other_id": ev.other_actor.id, "impulse": round(ev.normal_impulse.length(), 1),
               "impulse_vec": [round(ev.normal_impulse.x, 1), round(ev.normal_impulse.y, 1), round(ev.normal_impulse.z, 1)],
               "ego_yaw": round(ev.transform.rotation.yaw, 1)}
        try:
            me, ot = ev.transform.location, ev.other_actor.get_location()
            rec["rel"] = [round(v, 2) for v in rel_in_frame(ot.x - me.x, ot.y - me.y, ev.transform.rotation.yaw)]
            ot_yaw = ev.other_actor.get_transform().rotation.yaw
            rec["other_yaw"] = round(ot_yaw, 1)
            rec["other_rel"] = [round(v, 2) for v in rel_in_frame(me.x - ot.x, me.y - ot.y, ot_yaw)]
        except Exception:
            rec.setdefault("rel", None)
            rec.setdefault("other_yaw", None)
            rec.setdefault("other_rel", None)
        if len(collisions) < MAX_CONTACTS:
            collisions.append(rec)
        else:
            overflow[0] += 1

    result = {"scene_id": scene_id, "outcome": "no_collision", "events": [], "plan_note": plan.get("note")}
    cam_sensor, cam_q, cam_writer, last_frame = None, None, None, [None]
    dash_targets = []
    dash_streams = []          # list of {"aid", "sensor", "q", "last", "writer", "path"}
    first_person_spectator = should_use_first_person_spectator(camera, dashcam=dashcam) or (ctrl_mode == "keyboard" and camera == "chase")
    fp_sync_fn = [None]
    smart_rig = None
    smart_target_id = None
    sensor_video_path = None
    sensor_save_dir = None
    ctrl_policy = None
    ctrl_adapter = None
    ctrl_route_xy = []
    ctrl_target_speed_ms = 14.0
    ctrl_prev_yaw = None
    ctrl_last_obs = None
    ctrl_last_raw_sensor = {}
    ctrl_quit = False

    def _capture_tick():
        if cam_writer is None and not dash_streams:
            return
        import queue
        import numpy as np

        def _drain(q, slot):
            if q is None:
                return
            frame = None
            while not q.empty():
                frame = q.get_nowait()
            if frame is None:
                try:
                    frame = q.get(timeout=0.5)
                except queue.Empty:
                    frame = None
            if frame is not None:
                slot[0] = bgra_bytes_to_bgr(frame.raw_data, frame.width, frame.height)

        _drain(cam_q, last_frame)
        for ds in dash_streams:
            _drain(ds["q"], ds["last"])
            if ds["writer"] is not None and ds["last"][0] is not None:
                ds["writer"].write(ds["last"][0])
        if cam_writer is None:
            return
        primary_dash = dash_streams[0]["last"][0] if dash_streams else None
        if camera == "both":
            if last_frame[0] is not None and primary_dash is not None:
                cam_writer.write(np.hstack([primary_dash, last_frame[0]]))
        elif camera == "dashcam_all":
            frames = [ds["last"][0] for ds in dash_streams if ds["last"][0] is not None]
            if len(frames) == len(dash_streams) and frames:
                cam_writer.write(np.hstack(frames) if len(frames) > 1 else frames[0])
        elif camera == "dashcam":
            if primary_dash is not None:
                cam_writer.write(primary_dash)
        else:
            if last_frame[0] is not None:
                cam_writer.write(last_frame[0])

    try:
        provisional_smart_id = None
        if want_sensors or is_controlled:
            pa_pre = plan.get("agents") or {}
            prov_stub = {
                aid: type("_Stub", (), {"type_id": "walker.pedestrian" if a.get("type") == "pedestrian" else "vehicle.car", "is_alive": True})()
                for aid, a in agents.items()
                if (pa_pre.get(aid) or {}).get("mode") != "skip" and float((pa_pre.get(aid) or {}).get("spawn_at_s") or 0.0) <= 0.0
            }
            if control_actor and control_actor in prov_stub:
                provisional_smart_id = control_actor
            else:
                cands_p = resolve_dashcam_actors(plan, prov_stub, agents, mode="primary")
                provisional_smart_id = cands_p[0] if cands_p else plan.get("ego", "v1")

        def _spawn_one(aid, a):
            x, y, z = a["location"]
            yaw = a["rotation"][1]
            if a["type"] == "pedestrian":
                bp = resolve_carla_blueprint(bp_lib, "pedestrian")
            else:
                bp = resolve_carla_blueprint(
                    bp_lib,
                    a["type"],
                    prefer_tesla=bool(use_tesla_bp and aid == provisional_smart_id),
                )
                color = plan["agents"].get(aid, {}).get("color")
                if color and bp.has_attribute("color"):
                    bp.set_attribute("color", color)
            pspec = plan["agents"].get(aid, {})
            off = float(pspec.get("offset_m", 0.0))
            if pspec.get("polyline") and off:
                sx, sy = polyline_shift(pspec)
                x, y = x + sx, y - sy                         # obj coordinates are CARLA frame (y negated)
                off = 0.0
            if off:                                          # timing search: move the spawn point along the lane
                wp0 = world.get_map().get_waypoint(carla.Location(x, y, 0.0), project_to_road=True)
                cand = wp0.next(off) if off > 0 else wp0.previous(-off)
                if cand:
                    x, y = cand[0].transform.location.x, cand[0].transform.location.y
            heights = (z, 1.0, 0.5)
            if a["type"] != "pedestrian":
                # just above the road surface under the spawn point, so that the car does not drop onto it (and is not put
                # under a road that climbs)
                wp_z = world.get_map().get_waypoint(carla.Location(x, y, 0.0), project_to_road=True)
                if wp_z is not None and math.hypot(wp_z.transform.location.x - x, wp_z.transform.location.y - y) < 4.0:
                    gz = wp_z.transform.location.z
                    heights = (gz + 0.25, gz + 0.5, gz + 1.0, z)
            for zz in heights:                              # big vehicles may not fit at the first height
                actor = world.try_spawn_actor(bp, carla.Transform(carla.Location(x, y, zz), carla.Rotation(yaw=yaw)))
                if actor is not None:
                    return actor
            return None

        pending_spawns = {}
        kin_z, kin_spd = {}, {}
        kin_released = {}     # aid -> t_sim when kinematic vehicle was released to live physics on collision
        static_hit = {}       # aid -> t_sim when static parked/stopped vehicle was struck by another vehicle
        is_kinematic = lambda aid_: bool((plan["agents"].get(aid_) or {}).get("kinematic_track")) and aid_ not in kin_released
        # ---- spawn (Rule 1: every active actor spawns at t = 0.0; mid-sim pop-in spawning is prohibited)
        for aid, a in agents.items():
            pspec = plan["agents"].get(aid, {})
            if pspec.get("mode") == "skip":      # a replayed vehicle the checker took out
                continue
            spawn_at_s = float(pspec.get("spawn_at_s") or 0.0)
            if spawn_at_s > 0.0:
                print(f"[motion] warning: ignoring legacy spawn_at_s={spawn_at_s} for {aid}; spawning at t=0.0")
            actor = _spawn_one(aid, a)
            if actor is None:
                print(f"[motion] spawn failed for {aid}")
                continue
            if is_kinematic(aid):
                try:
                    actor.set_simulate_physics(False)
                except Exception:
                    pass
                kin_z[aid] = actor.get_location().z
                kin_spd[aid] = float(pspec["kinematic_track"][0][4])
            actors[aid] = actor
            spawned_ids.append(actor.id)
        for oid, o in statics.items():
            bps = bp_lib.filter("static.prop." + o["type"])
            if bps:
                x, y, z = o["location"]
                p = world.try_spawn_actor(bps[0], carla.Transform(carla.Location(x, y, z), carla.Rotation(yaw=o["rotation"][1])))
                if p is not None:
                    spawned_ids.append(p.id)
        n_bar, n_bar_failed = spawn_barriers(world, bp_lib, plan.get("road"), spawned_ids)
        if n_bar or n_bar_failed:
            print(f"[motion] barrier props: {n_bar} placed, {n_bar_failed} could not be spawned")
        try:
            from agents import scenery_builder
            n_sc, n_sc_fail = scenery_builder.spawn_scenery(world, bp_lib, plan.get("road"), spawned_ids)
            if n_sc:
                print(f"[motion] biome scenery ({(plan.get('road') or {}).get('biome', 'default')}): {n_sc} props placed")
        except Exception:
            pass
        for aid, actor in actors.items():
            _apply_vehicle_lights(actor, plan.get("environment"))
            if actor.type_id.startswith("vehicle") and not is_kinematic(aid):
                is_static_v = (plan["agents"].get(aid) or {}).get("mode") == "static"
                # Keep static parked/stopped cars stationary with gentle service brake (no locked handbrake)
                # so they realistically jolt/move if struck by a colliding vehicle.
                actor.apply_control(carla.VehicleControl(brake=0.25 if is_static_v else 1.0, hand_brake=not is_static_v))
                s = world.spawn_actor(bp_lib.find("sensor.other.collision"), carla.Transform(), attach_to=actor)
                s.listen(lambda ev, aid=aid: record_contact(ev, aid))
                sensors.append(s)
                spawned_ids.append(s.id)
        json.dump(spawned_ids, open(ids_fn, "w"))
        id_of = {a.id: k for k, a in actors.items()}

        for _ in range(10):          # in synchronous mode new actors report (0, 0) until the world has ticked
            world.tick()
        t0_abs[0] = world.get_snapshot().timestamp.elapsed_seconds      # scenario time zero for the contact records

        # ---- behaviour
        pa = plan["agents"]
        ego = plan.get("ego") if plan.get("ego") in actors else next(iter(actors))
        followers = {}
        road_pl = plan.get("road") or {}
        road_frame = RoadFrame(road_pl["centerline"]) if road_pl.get("centerline") else RoadFrame.straight()

        if want_sensors or is_controlled:
            if control_actor and control_actor in actors and _is_vehicle_actor(control_actor, actors[control_actor], agents):
                smart_target_id = control_actor
            else:
                scands = resolve_dashcam_actors(plan, actors, agents, mode="primary")
                smart_target_id = scands[0] if scands else ego

        nominal_targets = {}
        ctrl_ref_fol = None

        def make_follower(aid, v, spec):
            speed = float(spec.get("speed_kmh", 40))
            ic = spec.get("intercept")
            target_id = ic.get("target", ego) if ic else None
            target = actors.get(target_id) if target_id else None
            if ic and target is not None:
                vl = v.get_location()
                s0 = road_frame.to_sd(vl.x, -vl.y)[0]
                route = []
                s_ = s0
                while s_ < road_frame.length - 2.0:
                    x, y = road_frame.to_xy(s_, ic["lane_src_d"])
                    route.append(_RoutePoint(carla.Location(x, -y, 0.0)))
                    s_ += 2.0
                cfg = CutInConfig(lane_src_d=float(ic["lane_src_d"]), lane_dst_d=float(ic["lane_dst_d"]), t_event_s=float(ic["t_event_s"]),
                                  lead_s=float(ic.get("lead_s", 1.4)), aim_offset_m=float(ic.get("aim_offset_m", 0.0)),
                                  max_lateral_speed_ms=float(ic.get("max_lateral_speed_ms", 1.5)),
                                  cruise_speed_ms=float(ic["cruise_speed_ms"]) if ic.get("cruise_speed_ms") is not None else None,
                                  long_offset_m=float(ic.get("long_offset_m", 1.0)),
                                  side_strike=bool(ic.get("side_strike", False)))
                return InterceptFollower(
                    v, route, speed, target, road_frame, CutInController(cfg),
                    nominal_target=nominal_targets.get(target_id),
                )
            if spec.get("polyline"):
                sx, sy = polyline_shift(spec)
                route = [_RoutePoint(carla.Location(p_[0] + sx, -(p_[1] + sy), 0.0)) for p_ in spec["polyline"]]
            elif spec.get("path"):
                tgt_carla = [_to_carla(pt) for pt in spec["path"]]
                v_loc = v.get_location()
                route = build_route(world.get_map(), v_loc, tgt_carla,
                                    max_len=max(250.0, road_frame.length + 50.0))
                if road_pl.get("centerline") and tgt_carla:
                    route = sanitize_straight_route(route, (v_loc.x, v_loc.y), tgt_carla[-1], road_frame, _RoutePoint, carla.Location,
                                                    road_plan=road_pl)
            else:
                route = [_RoutePoint(v.get_location())]
            return RouteFollower(v, route, speed, bool(spec.get("avoid", False)),
                                 road_frame=(road_frame if road_pl.get("centerline") else None))

        if is_controlled and smart_target_id in actors:
            cspec = pa.get(smart_target_id) or {}
            cactor = actors[smart_target_id]
            ctrl_target_speed_ms = max(float(cspec.get("speed_kmh", 50.0)) / 3.6, 4.0)
            ctrl_ref_fol = make_follower(smart_target_id, cactor, cspec)
            ctrl_route_xy = [(wp.transform.location.x, wp.transform.location.y) for wp in ctrl_ref_fol.route]
            ctrl_prev_yaw = float(cactor.get_transform().rotation.yaw)
            if not adversarial_cutter:
                cloc = cactor.get_location()
                s_c0, d_c0 = road_frame.to_sd(cloc.x, -cloc.y)
                nominal_targets[smart_target_id] = ego_control.NominalTargetTrack(
                    s0=s_c0, d0=d_c0,
                    speed_kmh=float(cspec.get("speed_kmh", 50.0)),
                    speed_profile=cspec.get("speed_profile"),
                )
            ctrl_adapter = ego_control.ControlAdapter(action_space=action_space, dt=DT)
            ctrl_spec = "keyboard" if ctrl_mode == "keyboard" else controller
            ctrl_policy = ego_control.load_controller(ctrl_spec)
            ctrl_policy.reset({"scene_id": scene_id, "control_actor": smart_target_id, "action_space": action_space})
            print(f"[motion] controllable vehicle: {smart_target_id} (mode={ctrl_mode}, action_space={action_space})")

        for aid, spec in pa.items():
            if is_controlled and aid == smart_target_id:
                continue
            if aid in actors and spec["mode"] == "drive" and not is_kinematic(aid):
                followers[aid] = make_follower(aid, actors[aid], spec)
                followers[aid].stop_at = spec.get("stop_at_s")
                if spec.get("speed_profile") and not spec.get("intercept"):
                    followers[aid].profile = spec["speed_profile"]
                print(f"[motion] {aid}: route of {len(followers[aid].route)} waypoints" + (" (closed-loop cut-in)" if spec.get("intercept") else ""))

        # focus spectator camera smoothly along the approach and glide onto the impact site
        ego_yaw = 0.0
        cur_cam_pose = None
        locked_cam_target = None
        exp = plan.get("expect") or {}
        exp_actors = exp.get("actors") or []

        def _chase_target_pose():
            if locked_cam_target is not None:
                # after the contact: follow the crash pair (the cars keep moving while they brake), looking the way the ego
                # car looked at the moment of contact so that the framing stays steady
                ha, hb, yaw0 = locked_cam_target
                if ha in actors and hb in actors and actors[ha].is_alive and actors[hb].is_alive:
                    la, lb = actors[ha].get_location(), actors[hb].get_location()
                    return crash_focus_transform(0.5 * (la.x + lb.x), 0.5 * (la.y + lb.y), yaw0, back_m=16.0, side_m=0.0, height_m=7.5)
                return cur_cam_pose
            if ego in actors and actors[ego].is_alive:
                el = actors[ego].get_location()
                ey = actors[ego].get_transform().rotation.yaw
                if len(exp_actors) >= 2 and ego not in exp_actors and exp_actors[0] in actors and exp_actors[1] in actors:
                    la, lb = actors[exp_actors[0]].get_location(), actors[exp_actors[1]].get_location()
                    return crash_focus_transform(0.5 * (la.x + lb.x), 0.5 * (la.y + lb.y), ey,
                                                 back_m=16.0, side_m=0.0, height_m=7.5)
                spd_ego = float(pa.get(ego, {}).get("speed_kmh", 0.0))
                if spd_ego >= 5.0:
                    # Look slightly ahead of moving ego so crossing/cut-in vehicles stay centered
                    rad = math.radians(ey)
                    return crash_focus_transform(el.x + 8.0 * math.cos(rad), el.y + 8.0 * math.sin(rad), ey,
                                                 back_m=16.0, side_m=0.0, height_m=7.5)
                if len(exp_actors) >= 2 and exp_actors[0] in actors and exp_actors[1] in actors:
                    la, lb = actors[exp_actors[0]].get_location(), actors[exp_actors[1]].get_location()
                    return crash_focus_transform(0.5 * (la.x + lb.x), 0.5 * (la.y + lb.y), ey,
                                                 back_m=16.0, side_m=0.0, height_m=7.5)
                if len(exp_actors) == 1 and exp_actors[0] != ego and exp_actors[0] in actors and actors[exp_actors[0]].is_alive:
                    tl_a = actors[exp_actors[0]].get_location()
                    ty_a = actors[exp_actors[0]].get_transform().rotation.yaw
                    rad = math.radians(ty_a)
                    return crash_focus_transform(tl_a.x + 8.0 * math.cos(rad), tl_a.y + 8.0 * math.sin(rad), ty_a,
                                                 back_m=16.0, side_m=0.0, height_m=7.5)
                rad = math.radians(ey)
                return crash_focus_transform(el.x + 12.0 * math.cos(rad), el.y + 12.0 * math.sin(rad), ey,
                                             back_m=16.0, side_m=0.0, height_m=7.5)
            return None

        fp_actor_id = None
        fp_prev_rot = {}
        pending_launch_vel = {}

        def _first_person_tf(lead_s=DT, update_history=False):
            if fp_actor_id and fp_actor_id in actors and actors[fp_actor_id].is_alive:
                da = actors[fp_actor_id]
                vtype_d = (agents.get(fp_actor_id) or {}).get("type", "car")
                bbox_ext = getattr(getattr(da, "bounding_box", None), "extent", None)
                mount = dashcam_mount_transform(vtype_d, bbox_ext)
                tf = da.get_transform()
                loc = (tf.location.x, tf.location.y, tf.location.z)
                rot = (tf.rotation.pitch, tf.rotation.yaw, tf.rotation.roll)
                eff_lead = 0.0 if (lead_s <= 0.0 or is_kinematic(fp_actor_id)) else float(lead_s)
                if eff_lead > 0.0:
                    pvel = pending_launch_vel.get(fp_actor_id)
                    if pvel is not None:
                        vel = pvel
                        acc = (0.0, 0.0, 0.0)
                    else:
                        v_obj = da.get_velocity()
                        vel = (v_obj.x, v_obj.y, v_obj.z)
                        try:
                            a_obj = da.get_acceleration()
                            acc = (a_obj.x, a_obj.y, a_obj.z)
                        except Exception:
                            acc = (0.0, 0.0, 0.0)
                    prev_r = fp_prev_rot.get(fp_actor_id)
                    rot_rate = angular_rate_pyr(prev_r, rot, DT) if prev_r is not None else (0.0, 0.0, 0.0)
                else:
                    vel = (0.0, 0.0, 0.0)
                    acc = (0.0, 0.0, 0.0)
                    rot_rate = (0.0, 0.0, 0.0)
                if update_history:
                    fp_prev_rot[fp_actor_id] = rot
                wx, wy, wz, wp, wyaw, wroll = predict_dashcam_pose(
                    loc, rot, mount, vel_xyz=vel, acc_xyz=acc, rot_rate_pyr=rot_rate, lead_s=eff_lead,
                )
                return carla.Transform(carla.Location(wx, wy, wz), carla.Rotation(pitch=wp, yaw=wyaw, roll=wroll))
            if dash_streams and dash_streams[0]["sensor"] is not None and dash_streams[0]["sensor"].is_alive:
                return dash_streams[0]["sensor"].get_transform()
            return None

        def _sync_first_person_spectator(lead_s=DT, update_history=False):
            if not first_person_spectator:
                return
            fp_tf = _first_person_tf(lead_s=lead_s, update_history=update_history)
            if fp_tf is not None:
                world.get_spectator().set_transform(fp_tf)

        fp_sync_fn[0] = _sync_first_person_spectator

        def _apply_cam_pose(pose):
            if first_person_spectator:
                if cam_sensor is not None and cam_sensor.is_alive and pose is not None:
                    tf = carla.Transform(carla.Location(pose[0], pose[1], pose[2]), carla.Rotation(pitch=pose[3], yaw=pose[4]))
                    cam_sensor.set_transform(tf)
                return
            tf = carla.Transform(carla.Location(pose[0], pose[1], pose[2]), carla.Rotation(pitch=pose[3], yaw=pose[4]))
            world.get_spectator().set_transform(tf)
            if cam_sensor is not None and cam_sensor.is_alive:
                cam_sensor.set_transform(tf)

        # On crossroad scenarios, align traffic signals with VLM-detected ego signal state (default Green)
        if not road_pl.get("centerline") and ego in actors and actors[ego].is_alive:
            try:
                el = actors[ego].get_location()
                ey_rad = math.radians(actors[ego].get_transform().rotation.yaw)
                efx, efy = math.cos(ey_rad), math.sin(ey_rad)
                tls = list(world.get_actors().filter("traffic.traffic_light*"))
                ego_tl = actors[ego].get_traffic_light() if hasattr(actors[ego], "get_traffic_light") else None
                tl_hint = str(road_pl.get("traffic_light_ego") or "green").strip().lower()
                ego_st = {"red": carla.TrafficLightState.Red, "yellow": carla.TrafficLightState.Yellow}.get(
                    tl_hint, carla.TrafficLightState.Green
                )
                cross_st = carla.TrafficLightState.Green if ego_st == carla.TrafficLightState.Red else carla.TrafficLightState.Red
                for tl in tls:
                    tl.freeze(True)
                    tl_loc = tl.get_location()
                    ahead = (tl_loc.x - el.x) * efx + (tl_loc.y - el.y) * efy
                    same_dir = (tl == ego_tl) or (ahead > 0.0 and abs(math.cos(math.radians(tl.get_transform().rotation.yaw)) * efx +
                                                                      math.sin(math.radians(tl.get_transform().rotation.yaw)) * efy) < 0.5)
                    tl.set_state(ego_st if same_dir else cross_st)
            except Exception:
                pass

        try:
            ego_yaw = actors[ego].get_transform().rotation.yaw
            if want_dashcam or first_person_spectator:
                dash_targets = resolve_dashcam_actors(plan, actors, agents, mode=dashcam_mode)
                fp_actor_id = smart_target_id if (is_controlled and smart_target_id in actors) else (dash_targets[0] if dash_targets else None)
            cur_cam_pose = _chase_target_pose()
            spec_tf = (
                carla.Transform(
                    carla.Location(cur_cam_pose[0], cur_cam_pose[1], cur_cam_pose[2]),
                    carla.Rotation(pitch=cur_cam_pose[3], yaw=cur_cam_pose[4]),
                )
                if cur_cam_pose is not None else None
            )
            if first_person_spectator:
                fp_tf = _first_person_tf(lead_s=0.0)
                if fp_tf is not None:
                    world.get_spectator().set_transform(fp_tf)
                elif spec_tf is not None:
                    world.get_spectator().set_transform(spec_tf)
            elif spec_tf is not None:
                world.get_spectator().set_transform(spec_tf)
            if want_sensors and smart_target_id in actors and actors[smart_target_id].is_alive:
                if sensor_video is True:
                    sensor_video_path = os.path.join(out_dir, f"{scene_id}_sensors_{smart_target_id}.mp4")
                elif isinstance(sensor_video, str) and sensor_video:
                    sensor_video_path = sensor_video
                elif sensor_video is None and (record_path or save_sensors):
                    sensor_video_path = os.path.join(out_dir, f"{scene_id}_sensors_{smart_target_id}.mp4")
                if save_sensors is True:
                    sensor_save_dir = os.path.join(out_dir, "sensor_data", f"{scene_id}_{smart_target_id}")
                elif isinstance(save_sensors, str) and save_sensors:
                    sensor_save_dir = save_sensors
                vtype_s = (agents.get(smart_target_id) or {}).get("type", "car")
                smart_rig = sensor_suite.SmartCarSensorRig(
                    world, bp_lib, actors[smart_target_id], sensor_spec, vtype=vtype_s, dt=DT,
                    image_size=sensor_res_xy, video_path=sensor_video_path, save_dir=sensor_save_dir,
                    spawned_ids=spawned_ids,
                )
                sensors.extend(smart_rig.sensor_actors)
                print("[motion] smart-car sensors on %s (%s): %s" % (
                    smart_target_id, sensor_spec if isinstance(sensor_spec, str) else ",".join(sensor_spec),
                    ", ".join(smart_rig.active_names),
                ))
            if record_path or want_dashcam or smart_rig is not None:
                import queue, cv2
                split_main = (camera == "both") or (camera == "dashcam_all" and len(dash_targets) >= 2)
                cam_w, cam_h = (640, 360) if split_main else (1280, 720)
                if record_path or want_dashcam:
                    cam_bp = bp_lib.find("sensor.camera.rgb")
                    cam_bp.set_attribute("image_size_x", str(cam_w))
                    cam_bp.set_attribute("image_size_y", str(cam_h))
                    cam_bp.set_attribute("fov", "90")
                    if record_path and camera in ("chase", "both") and spec_tf is not None:
                        cam_sensor = world.try_spawn_actor(cam_bp, spec_tf)
                        if cam_sensor is not None:
                            cam_q = queue.Queue()
                            cam_sensor.listen(cam_q.put)
                            sensors.append(cam_sensor)
                            spawned_ids.append(cam_sensor.id)
                    if want_dashcam:
                        rigid_att = getattr(getattr(carla, "AttachmentType", None), "Rigid", None)
                        for daid in dash_targets:
                            dactor = actors.get(daid)
                            if dactor is None or not dactor.is_alive:
                                continue
                            dash_bp = bp_lib.find("sensor.camera.rgb")
                            dash_bp.set_attribute("image_size_x", str(cam_w))
                            dash_bp.set_attribute("image_size_y", str(cam_h))
                            dash_bp.set_attribute("fov", "100")
                            vtype_d = (agents.get(daid) or {}).get("type", "car")
                            bbox_ext = getattr(getattr(dactor, "bounding_box", None), "extent", None)
                            mx, my, mz, mpitch = dashcam_mount_transform(vtype_d, bbox_ext)
                            dash_tf = carla.Transform(carla.Location(x=mx, y=my, z=mz), carla.Rotation(pitch=mpitch))
                            if rigid_att is not None:
                                dsensor = world.try_spawn_actor(dash_bp, dash_tf, attach_to=dactor, attachment_type=rigid_att)
                            else:
                                dsensor = world.try_spawn_actor(dash_bp, dash_tf, attach_to=dactor)
                            if dsensor is not None:
                                dq = queue.Queue()
                                dsensor.listen(dq.put)
                                sensors.append(dsensor)
                                spawned_ids.append(dsensor.id)
                                dpath = os.path.join(out_dir, f"{scene_id}_dashcam_{daid}.mp4")
                                dwriter = cv2.VideoWriter(dpath, cv2.VideoWriter_fourcc(*"mp4v"), round(1.0 / DT, 1), (cam_w, cam_h))
                                dash_streams.append({"aid": daid, "sensor": dsensor, "q": dq, "last": [None],
                                                     "writer": dwriter, "path": dpath})
                if cam_sensor is not None or dash_streams or smart_rig is not None:
                    json.dump(spawned_ids, open(ids_fn, "w"))
                    # Warm up camera post-processing / auto-exposure while vehicles are still braked so frame 0 is clean
                    n_warm = 5 if smart_rig is not None else 2
                    for warm_i in range(n_warm):
                        world.tick()
                        for q_w in [cam_q] + [ds["q"] for ds in dash_streams]:
                            if q_w is None:
                                continue
                            try:
                                q_w.get(timeout=0.5)
                            except queue.Empty:
                                pass
                            while not q_w.empty():
                                q_w.get_nowait()
                        if smart_rig is not None:
                            if warm_i == n_warm - 1:
                                ctrl_last_raw_sensor = smart_rig.read_tick(timeout=0.25, record_frame=False)
                            else:
                                smart_rig.flush_queues(timeout=0.25)
                    t0_abs[0] = world.get_snapshot().timestamp.elapsed_seconds
                    if record_path:
                        if camera == "both" and cam_sensor is not None and dash_streams:
                            out_w = cam_w * 2
                        elif camera == "dashcam_all" and len(dash_streams) >= 2:
                            out_w = cam_w * len(dash_streams)
                        else:
                            out_w = cam_w
                        cam_writer = cv2.VideoWriter(record_path, cv2.VideoWriter_fourcc(*"mp4v"), round(1.0 / DT, 1), (out_w, cam_h))
                        print(f"[motion] recording CARLA {camera} video -> {record_path}")
                    if dash_streams:
                        print("[motion] dashcam mounted on colliding vehicle(s): " + ", ".join(
                            "%s (%s)" % (ds["aid"], os.path.basename(ds["path"])) for ds in dash_streams))
        except Exception as e:
            print(f"[motion] camera/sensor setup warning: {e}")

        def ref_ttc(trig):
            ref = actors.get(trig.get("who", ego))
            if ref is None:
                return 1e9
            px, py = _to_carla(trig["point"])
            loc = ref.get_location()
            spd = ref.get_velocity().length()
            if spd < 1.0:
                spd = max(float(pa.get(trig.get("who", ego), {}).get("speed_kmh", 30)) / 3.6, 1.0)
            return math.hypot(loc.x - px, loc.y - py) / spd

        started, wp_idx, start_time, trace = {}, {}, {}, []
        walker_speed, peak = {}, {aid: {"long": 0.0, "lat": 0.0} for aid in followers}
        min_pair = {}                                    # closest approach (centre to centre) of every pair of actors
        # vehicles that are already driving when the scene begins start with their planned speed along the route
        # (unless they carry a delayed start trigger); all others pull away from rest with the controller's accel limit
        for aid, fol in followers.items():
            if pa[aid].get("already_moving", False) and not _has_delayed_start(pa[aid]):
                v = actors[aid]
                v.apply_control(carla.VehicleControl(brake=0.0, hand_brake=False))
                vx, vy = _launch_velocity_vec(v, fol, pa[aid], now=0.0)
                v.set_target_velocity(carla.Vector3D(vx, vy, 0.0))
                pending_launch_vel[aid] = (vx, vy, 0.0)
                started[aid], start_time[aid] = True, 0.0
        if is_controlled and smart_target_id in actors and ctrl_ref_fol is not None:
            cspec = pa.get(smart_target_id) or {}
            cv = actors[smart_target_id]
            cv.apply_control(carla.VehicleControl(brake=0.0, hand_brake=False))
            if cspec.get("already_moving", False) and not _has_delayed_start(cspec):
                vx, vy = _launch_velocity_vec(cv, ctrl_ref_fol, cspec, now=0.0)
                cv.set_target_velocity(carla.Vector3D(vx, vy, 0.0))
                pending_launch_vel[smart_target_id] = (vx, vy, 0.0)
            started[smart_target_id], start_time[smart_target_id] = True, 0.0
            peak[smart_target_id] = {"long": 0.0, "lat": 0.0}

        def _nearest_to_smart():
            if not smart_target_id or smart_target_id not in actors or not actors[smart_target_id].is_alive:
                return math.inf, None
            me_a = actors[smart_target_id]
            mloc = me_a.get_location()
            myaw = me_a.get_transform().rotation.yaw
            best_d, best_rel = math.inf, None
            for k_o, a_o in actors.items():
                if k_o == smart_target_id or not a_o.is_alive:
                    continue
                ol = a_o.get_location()
                if abs(getattr(ol, "z", 0.0) - getattr(mloc, "z", 0.0)) > 3.0:
                    continue
                d_o = math.hypot(ol.x - mloc.x, ol.y - mloc.y)
                if d_o < best_d:
                    best_d = d_o
                    best_rel = rel_in_frame(ol.x - mloc.x, ol.y - mloc.y, myaw)
            return best_d, best_rel

        def _smart_telemetry(t_now, st_vec=None, st_meta=None, min_d=None):
            aid_s = smart_target_id
            if not aid_s or aid_s not in actors or not actors[aid_s].is_alive:
                return None
            a_s = actors[aid_s]
            spd = st_meta["speed_ms"] if st_meta else a_s.get_velocity().length()
            if is_controlled and ctrl_adapter is not None:
                st_c, th_c, br_c = ctrl_adapter.prev_steer, ctrl_adapter.prev_throttle, ctrl_adapter.prev_brake
            elif aid_s in followers:
                st_c, th_c, br_c = followers[aid_s].str, followers[aid_s].thr, followers[aid_s].brk
            else:
                st_c = th_c = br_c = 0.0
            coll_s = any(
                (c["actor"] == aid_s or id_of.get(c["other_id"]) == aid_s) and c["other"] != "static.road"
                for c in collisions
            )
            tel = {
                "t_sim": round(float(t_now), 3),
                "control_mode": ctrl_mode,
                "speed_ms": round(float(spd), 3),
                "steer": round(float(st_c), 4),
                "throttle": round(float(th_c), 4),
                "brake": round(float(br_c), 4),
                "min_obstacle_dist_m": round(float(min_d), 3) if (min_d is not None and math.isfinite(min_d)) else None,
                "collided": coll_s,
            }
            if st_meta:
                tel["lane_offset_m"] = st_meta["lane_offset_m"]
                tel["heading_err_rad"] = st_meta["heading_err_rad"]
            if st_vec is not None:
                tel["ego_state"] = [round(float(x), 4) for x in st_vec]
            return tel

        bg_physics_mode = str(os.environ.get("AS_BG_PHYSICS", "hybrid") or "hybrid").strip().lower()
        idm_active = set()
        prev_spd_light = {}
        last_light_key = {}

        def _promote_kin_to_idm(k_aid, t_sim_cur, hazard=False):
            """Hand a kinematic background vehicle cleanly over to live CARLA IDM physics so it yields
            and stops smoothly behind an upstream crash or traffic hazard."""
            k_act = actors.get(k_aid)
            if k_act is None or not getattr(k_act, "is_alive", False):
                return False
            kt_r = (pa.get(k_aid) or {}).get("kinematic_track") or []
            pose_r = sample_kinematic_track(kt_r, t_sim_cur)
            if pose_r is None:
                return False
            try:
                k_act.set_simulate_physics(True)
                _, _, kh_d, ksp = pose_r
                y_rad = math.radians(-float(kh_d))
                k_act.set_target_velocity(carla.Vector3D(ksp * math.cos(y_rad), ksp * math.sin(y_rad), 0.0))
                k_act.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.0, hand_brake=False))
            except Exception:
                return False
            rem_pts = [_RoutePoint(carla.Location(r[1], -r[2], 0.0)) for r in kt_r if r[0] >= t_sim_cur - 0.1]
            if len(rem_pts) < 2:
                rem_pts = [_RoutePoint(k_act.get_location())]
            fol_idm = IDMBackgroundFollower(
                k_act, rem_pts, max(float(ksp) * 3.6, 15.0),
                road_frame=(road_frame if road_pl.get("centerline") else None),
            )
            fol_idm.hazard_stop = bool(hazard)
            followers[k_aid] = fol_idm
            started[k_aid] = True
            kin_released[k_aid] = t_sim_cur
            idm_active.add(k_aid)
            return True

        def _sync_all_vehicle_lights(t_sim_cur):
            env_pl = plan.get("environment")
            for aid_l, act_l in list(actors.items()):
                if not getattr(act_l, "is_alive", False) or not str(getattr(act_l, "type_id", "")).startswith("vehicle."):
                    continue
                spd_l = kin_spd.get(aid_l, 0.0) if is_kinematic(aid_l) else act_l.get_velocity().length()
                fol_l = followers.get(aid_l)
                brk_cmd = fol_l.brk if fol_l is not None else 0.0
                str_cmd = fol_l.str if fol_l is not None else 0.0
                crashed_l = bool(fol_l is not None and fol_l.crash_time is not None)
                is_brk, blnk = compute_dynamic_light_state(
                    pa.get(aid_l), spd_l, prev_spd_light.get(aid_l), DT, t_sim_cur,
                    brake_cmd=brk_cmd, steer_cmd=str_cmd, crashed=crashed_l,
                )
                prev_spd_light[aid_l] = spd_l
                lkey = (is_brk, blnk)
                if last_light_key.get(aid_l) != lkey:
                    last_light_key[aid_l] = lkey
                    _apply_vehicle_lights(act_l, env_pl, braking=is_brk, blinker=blnk)

        def _step_bg_and_handover(t_sim_cur, new_colls_slice):
            """Keep background kinematic traffic moving smoothly, promote approaching background cars
            to live IDM physics behind upstream crashes (hybrid mode), run pre/post-contact physics
            handover, and sync dynamic brake/blinker lights."""
            dyn_vids = [k for k in actors if not is_kinematic(k) and getattr(actors[k], "is_alive", False)
                        and ((pa.get(k) or {}).get("mode") == "drive" or k in kin_released or k in static_hit)]
            # Hybrid kinematic -> IDM transition: after a crash, approaching background vehicles 6..45 m behind
            # the crash site switch to live IDM physics so they smoothly brake and queue instead of driving on rails.
            if bg_physics_mode in ("hybrid", "idm") and first_hit is not None:
                crashed_locs = [
                    actors[k].get_location() for k in followers
                    if followers[k].crash_time is not None and k in actors and actors[k].is_alive
                ]
                for k_aid in [k for k in list(actors) if is_kinematic(k)]:
                    k_act = actors[k_aid]
                    if not k_act.is_alive:
                        continue
                    kl = k_act.get_location()
                    ky = math.radians(k_act.get_transform().rotation.yaw)
                    fx_k, fy_k = math.cos(ky), math.sin(ky)
                    for cl_ in crashed_locs:
                        rx, ry = cl_.x - kl.x, cl_.y - kl.y
                        ahead_k = rx * fx_k + ry * fy_k
                        lat_k = abs(-rx * fy_k + ry * fx_k)
                        if 6.0 <= ahead_k <= 45.0 and lat_k <= 4.5:
                            if _promote_kin_to_idm(k_aid, t_sim_cur, hazard=(ahead_k <= 22.0 and lat_k <= 2.6)):
                                print(f"[motion] IDM handover: {k_aid} switched to live IDM physics behind crash at {t_sim_cur:.2f} s")
                            break
            for c_ev in new_colls_slice:
                hit_a = c_ev.get("actor")
                hit_b = id_of.get(c_ev.get("other_id"))
                for tgt_id, src_id in ((hit_b, hit_a), (hit_a, hit_b)):
                    if not tgt_id or tgt_id not in actors:
                        continue
                    if is_kinematic(tgt_id):
                        kt_h = pa[tgt_id]["kinematic_track"]
                        pose_h = sample_kinematic_track(kt_h, t_sim_cur) or (0.0, 0.0, 0.0, kin_spd.get(tgt_id, 0.0))
                        if release_kinematic_to_physics(actors[tgt_id], pose_h, hitter_actor=actors.get(src_id),
                                                        impulse_vec=c_ev.get("impulse_vec"), carla_mod=carla):
                            kin_released[tgt_id] = t_sim_cur
                            print(f"[motion] physics handover: {tgt_id} released on contact with {src_id} at {t_sim_cur:.2f} s")
                    elif (pa.get(tgt_id) or {}).get("mode") == "static" and tgt_id not in static_hit and c_ev.get("other", "").startswith("vehicle"):
                        static_hit[tgt_id] = t_sim_cur
                        try:
                            actors[tgt_id].apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.0, hand_brake=False))
                        except Exception:
                            pass
            for k_aid in [k for k in list(actors) if is_kinematic(k)]:
                k_act = actors[k_aid]
                if not k_act.is_alive:
                    continue
                for d_aid in dyn_vids:
                    if d_aid == k_aid:
                        continue
                    d_fol = followers.get(d_aid)
                    d_crashed = bool((d_fol is not None and d_fol.crash_time is not None) or d_aid in kin_released or d_aid in static_hit)
                    if imminent_kinematic_contact(actors[d_aid], k_act, kin_spd.get(k_aid, 0.0), dyn_crashed=d_crashed):
                        kt_h = pa[k_aid]["kinematic_track"]
                        pose_h = sample_kinematic_track(kt_h, t_sim_cur) or (0.0, 0.0, 0.0, kin_spd.get(k_aid, 0.0))
                        if release_kinematic_to_physics(k_act, pose_h, hitter_actor=None, carla_mod=carla):
                            kin_released[k_aid] = t_sim_cur
                            print(f"[motion] physics handover: {k_aid} released before impact with {d_aid} at {t_sim_cur:.2f} s")
                        break
            for s_aid in [k for k in list(actors) if (pa.get(k) or {}).get("mode") == "static" and k not in static_hit]:
                s_act = actors[s_aid]
                if not s_act.is_alive or not s_act.type_id.startswith("vehicle"):
                    continue
                for d_aid in dyn_vids:
                    if d_aid == s_aid:
                        continue
                    d_fol = followers.get(d_aid)
                    d_crashed = bool((d_fol is not None and d_fol.crash_time is not None) or d_aid in kin_released or d_aid in static_hit)
                    if imminent_kinematic_contact(actors[d_aid], s_act, 0.0, dyn_crashed=d_crashed):
                        static_hit[s_aid] = t_sim_cur
                        try:
                            s_act.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.0, hand_brake=False))
                        except Exception:
                            pass
                        break
            for r_aid, t_rel in list(kin_released.items()):
                if r_aid in idm_active:
                    continue
                r_act = actors.get(r_aid)
                if r_act is not None and r_act.is_alive:
                    try:
                        kin_spd[r_aid] = r_act.get_velocity().length()
                        if t_sim_cur - t_rel >= 0.65:
                            r_act.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.55, hand_brake=False))
                    except Exception:
                        pass
            for s_aid, t_sh in list(static_hit.items()):
                s_act = actors.get(s_aid)
                if s_act is not None and s_act.is_alive and t_sim_cur - t_sh >= 0.8:
                    try:
                        s_act.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.55, hand_brake=False))
                    except Exception:
                        pass
            for aid in [k for k in list(actors) if is_kinematic(k)]:
                actor = actors[aid]
                if not actor.is_alive:
                    continue
                kt = pa[aid]["kinematic_track"]
                pose = sample_kinematic_track(kt, t_sim_cur)
                if pose is None:
                    # Rule 1: never despawn vehicles mid-scenario; clamp smoothly to start/end pose with zero speed
                    ref_row = kt[0] if t_sim_cur < kt[0][0] else kt[-1]
                    pose = (float(ref_row[1]), float(ref_row[2]), float(ref_row[3]), 0.0)
                kx, ky, kh_deg, kspd = pose
                z_hint = kin_z.get(aid, 0.0)
                fk = road_pl.get("fork")
                if fk and road_pl.get("centerline"):
                    ks_f, kd_f = road_frame.to_sd(kx, ky)
                    if ks_f >= float(fk.get("s_b", 1e9)):
                        secs_f = road_pl.get("sections") or []
                        sc_f = next((x for x in secs_f if ks_f < float(x["s1"])), secs_f[-1]) if secs_f else {"m": 0, "n": int(road_pl.get("lanes", 2))}
                        on_br = (kd_f > -int(sc_f["m"]) * LANE_WIDTH) if fk.get("side") == "left" else (kd_f < -(int(sc_f["m"]) + int(sc_f["n"])) * LANE_WIDTH)
                        if on_br:
                            _, z_br = _fork_disp(fk, ks_f)
                            z_hint = z_br
                wp = world.get_map().get_waypoint(carla.Location(kx, -ky, z_hint), project_to_road=True)
                z_road = (wp.transform.location.z + 0.05) if wp is not None else max(z_hint, kin_z.get(aid, 0.2))
                pitch = wp.transform.rotation.pitch if wp is not None else 0.0
                if wp is not None:
                    w_rad = math.radians(wp.transform.rotation.yaw)
                    c_rad = math.radians(-kh_deg)
                    if math.cos(w_rad) * math.cos(c_rad) + math.sin(w_rad) * math.sin(c_rad) < 0.0:
                        pitch = -pitch
                kin_z[aid], kin_spd[aid] = z_road, kspd
                actor.set_transform(carla.Transform(carla.Location(kx, -ky, z_road), carla.Rotation(pitch=pitch, yaw=-kh_deg, roll=0.0)))
            _sync_all_vehicle_lights(t_sim_cur)

        t_end, first_hit = float(plan.get("duration_s", 15)), None
        tick, printed = 0, 0
        recorder = TrajectoryRecorder()                 # raw poses of every actor, every tick -> <scene>_trajectories.json
        while tick * DT < t_end + 3.0:
            now = tick * DT
            for aid in list(pending_spawns):
                if now < pending_spawns[aid]:
                    continue
                pending_spawns.pop(aid)
                actor = _spawn_one(aid, agents[aid])
                if actor is None:
                    continue
                actors[aid] = actor
                _apply_vehicle_lights(actor, plan.get("environment"))
                spawned_ids.append(actor.id)
                id_of[actor.id] = aid
                spec_d = pa[aid]
                if is_kinematic(aid):
                    try:
                        actor.set_simulate_physics(False)
                    except Exception:
                        pass
                    kin_z[aid] = actor.get_location().z
                    kin_spd[aid] = float(spec_d["kinematic_track"][0][4])
                    json.dump(spawned_ids, open(ids_fn, "w"))
                else:
                    if actor.type_id.startswith("vehicle"):
                        s = world.spawn_actor(bp_lib.find("sensor.other.collision"), carla.Transform(), attach_to=actor)
                        s.listen(lambda ev, aid=aid: record_contact(ev, aid))
                        sensors.append(s)
                        spawned_ids.append(s.id)
                        actor.apply_control(carla.VehicleControl(brake=0.0, hand_brake=False))
                    json.dump(spawned_ids, open(ids_fn, "w"))
                    if spec_d["mode"] == "drive":
                        fol = make_follower(aid, actor, spec_d)
                        fol.stop_at = spec_d.get("stop_at_s")
                        if spec_d.get("speed_profile") and not spec_d.get("intercept"):
                            fol.profile = spec_d["speed_profile"]
                        followers[aid] = fol
                        peak[aid] = {"long": 0.0, "lat": 0.0}
                        if spec_d.get("already_moving", False):
                            tl = fol.route[min(fol.i + 3, len(fol.route) - 1)].transform.location
                            vl_x, vl_y = agents[aid]["location"][0], agents[aid]["location"][1]
                            dd = max(math.hypot(tl.x - vl_x, tl.y - vl_y), 1e-3)
                            prof = spec_d.get("speed_profile")
                            sp = (profile_speed(prof, now) if prof and not spec_d.get("intercept") else float(spec_d.get("speed_kmh", 40))) / 3.6
                            lvx, lvy = (tl.x - vl_x) / dd * sp, (tl.y - vl_y) / dd * sp
                            actor.set_target_velocity(carla.Vector3D(lvx, lvy, 0.0))
                            pending_launch_vel[aid] = (lvx, lvy, 0.0)
                started[aid], start_time[aid] = True, round(now, 2)
            _step_bg_and_handover(now, collisions[printed:])
            for aid, spec in pa.items():
                if aid not in actors or spec["mode"] == "static" or aid in started:
                    continue
                trig = spec.get("start") or {"type": "time", "t": 0.0}
                go = (now >= float(trig.get("t", 0))) if trig["type"] == "time" else (ref_ttc(trig) <= float(trig.get("seconds", 2)))
                if go:
                    started[aid] = True
                    start_time[aid] = round(now, 2)
                    if spec["mode"] == "drive":
                        actors[aid].apply_control(carla.VehicleControl(brake=0.0, hand_brake=False))
                        if spec.get("already_moving", False) and aid in followers:
                            vx, vy = _launch_velocity_vec(actors[aid], followers[aid], spec, now=now)
                            actors[aid].set_target_velocity(carla.Vector3D(vx, vy, 0.0))
                            pending_launch_vel[aid] = (vx, vy, 0.0)
            now_abs = world.get_snapshot().timestamp.elapsed_seconds
            for c in collisions[printed:]:
                if c["actor"] == ego and not c["other"].startswith(("vehicle", "walker")):
                    print(f"[motion] the ego car touched {c['other']} at {c['t_sim']} s")
            printed = len(collisions)
            for aid, fol in followers.items():            # a lead car that brakes when the ego car is about ttc_s away
                bt = pa[aid].get("brake_trigger")
                ref = actors.get(bt.get("who", ego)) if bt else None
                if ref is not None and aid in started and fol.v.is_alive and ref.is_alive and (fol.stop_at is None or fol.stop_at > now):
                    rl, ll, tf = ref.get_location(), fol.v.get_location(), ref.get_transform().get_forward_vector()
                    ahead = (ll.x - rl.x) * tf.x + (ll.y - rl.y) * tf.y
                    if ahead > 0.0:
                        vr, vl = ref.get_velocity(), fol.v.get_velocity()
                        closing = (vr.x - vl.x) * tf.x + (vr.y - vl.y) * tf.y
                        if ttc(ahead - CAR_LENGTH, closing) <= float(bt.get("ttc_s", 2.0)):
                            fol.stop_at = now
            # Catch physical bumper contact between the expected collision pair on the exact tick it occurs
            # (UE5 Chaos physics can impart a glancing PIT torque 0.5+ s before sensor.other.collision fires).
            exp_chk = plan.get("expect") or {}
            exp_pair_chk = exp_chk.get("actors") or []
            if exp_chk.get("type") == "collision" and len(exp_pair_chk) == 2 and now > 0.4:
                ea_id, eb_id = exp_pair_chk[0], exp_pair_chk[1]
                has_pair_rec = any({c["actor"], id_of.get(c["other_id"])} == {ea_id, eb_id} for c in collisions)
                if not has_pair_rec and ea_id in actors and eb_id in actors and detect_obb_contact(actors[ea_id], actors[eb_id], margin=0.06):
                    for a_k, b_k in ((ea_id, eb_id), (eb_id, ea_id)):
                        aa, ab = actors[a_k], actors[b_k]
                        la, lb = aa.get_location(), ab.get_location()
                        ya, yb = aa.get_transform().rotation.yaw, ab.get_transform().rotation.yaw
                        collisions.append({
                            "t": round(now_abs, 2),
                            "t_sim": round(now_abs - t0_abs[0], 2) if t0_abs[0] is not None else round(now, 2),
                            "actor": a_k,
                            "other": getattr(ab, "type_id", "vehicle.car"),
                            "other_id": ab.id,
                            "impulse": 250.0,
                            "impulse_vec": [0.0, 0.0, 0.0],
                            "ego_yaw": round(ya, 1),
                            "rel": [round(v, 2) for v in rel_in_frame(lb.x - la.x, lb.y - la.y, ya)],
                            "other_yaw": round(yb, 1),
                            "other_rel": [round(v, 2) for v in rel_in_frame(la.x - lb.x, la.y - lb.y, yb)],
                        })
            for c in collisions:                          # both vehicles involved in a collision start braking immediately
                if c["other"].startswith(("vehicle", "walker")):
                    for cid_ in (c["actor"], id_of.get(c["other_id"])):
                        f_ = followers.get(cid_)
                        if f_ is not None and f_.crash_time is None:
                            f_.crash_time = c["t"]
            for aid, fol in followers.items():
                if aid in started and fol.v.is_alive:
                    fol.v.apply_control(fol.control([a for k, a in actors.items() if k != aid and a.is_alive], DT, now_abs, now))
            if is_controlled and smart_target_id in actors and actors[smart_target_id].is_alive and ctrl_policy is not None:
                c_actor = actors[smart_target_id]
                prev_c = (ctrl_adapter.prev_steer, ctrl_adapter.prev_throttle, ctrl_adapter.prev_brake)
                st_vec, st_meta = ego_control.extract_ego_state(
                    c_actor, target_speed_ms=ctrl_target_speed_ms, route_xy=ctrl_route_xy,
                    prev_control=prev_c, prev_yaw_deg=ctrl_prev_yaw, dt=DT,
                )
                ctrl_prev_yaw = st_meta["yaw_deg"]
                min_d_c, near_rel_c = _nearest_to_smart()
                obs_c = {"state": st_vec}
                if ctrl_last_raw_sensor:
                    if ctrl_last_raw_sensor.get("cameras"):
                        obs_c["cameras"] = ctrl_last_raw_sensor["cameras"]
                    for k_s in ("lidar", "lidar_bev", "lidar_sectors", "semantic_lidar", "radar_front"):
                        if k_s in ctrl_last_raw_sensor:
                            obs_c[k_s] = ctrl_last_raw_sensor[k_s]
                info_c = {
                    "t_sim": round(now, 3), "ego": st_meta, "control_actor": smart_target_id,
                    "min_obstacle_dist_m": round(min_d_c, 3) if math.isfinite(min_d_c) else None,
                    "nearest_obstacle_rel": near_rel_c,
                }
                raw_act = ctrl_policy.act(obs_c, info_c)
                if getattr(ctrl_policy, "quit_requested", False):
                    ctrl_quit = True
                    break
                c_actor.apply_control(ctrl_adapter.to_carla_control(raw_act, carla, speed_ms=st_meta["speed_ms"]))
                ctrl_last_obs = (st_vec, st_meta, min_d_c)
            for aid, spec in pa.items():
                if aid in actors and spec["mode"] == "walk" and aid in started:
                    w = actors[aid]
                    i = wp_idx.get(aid, 0)
                    if i < len(spec["path"]):
                        tx, ty = _to_carla(spec["path"][i])
                        loc = w.get_location()
                        dx, dy = tx - loc.x, ty - loc.y
                        d = math.hypot(dx, dy)
                        if d < 0.4:
                            wp_idx[aid] = i + 1
                        else:
                            cur = walker_speed.get(aid, 0.0)           # pedestrians accelerate at about 1.5 m/s^2
                            cur = min(float(spec.get("speed_ms", 1.4)), cur + 1.5 * DT)
                            walker_speed[aid] = cur
                            w.apply_control(carla.WalkerControl(direction=carla.Vector3D(dx / d, dy / d, 0.0), speed=cur))
                    else:
                        w.apply_control(carla.WalkerControl(speed=0.0))
            if first_person_spectator:
                try:
                    _sync_first_person_spectator(lead_s=DT, update_history=True)
                except Exception:
                    pass
            paced_tick(world)
            pending_launch_vel.clear()
            _capture_tick()
            if smart_rig is not None:
                if is_controlled and ctrl_last_obs is not None:
                    tel_s = _smart_telemetry(now + DT, st_vec=ctrl_last_obs[0], st_meta=ctrl_last_obs[1], min_d=ctrl_last_obs[2])
                else:
                    md_s, _ = _nearest_to_smart()
                    tel_s = _smart_telemetry(now + DT, min_d=md_s)
                ctrl_last_raw_sensor = smart_rig.read_tick(timeout=0.5, telemetry=tel_s, record_frame=True)
                if ctrl_mode == "keyboard" and ctrl_policy is not None and hasattr(ctrl_policy, "update_hud"):
                    try:
                        ctrl_policy.update_hud(smart_rig.render_mosaic(ctrl_last_raw_sensor, telemetry=tel_s))
                    except Exception:
                        pass
            tick += 1
            recorder.record(tick * DT, actors, speed_overrides=kin_spd)
            alive = {k: a.get_location() for k, a in actors.items() if a.is_alive}
            ks = sorted(alive)
            for ia in range(len(ks)):
                for ib in range(ia + 1, len(ks)):
                    d_ = alive[ks[ia]].distance(alive[ks[ib]])
                    key = ks[ia] + "-" + ks[ib]
                    if d_ < min_pair.get(key, 1e9):
                        min_pair[key] = d_
            if tick % 10 == 0:                              # trace every 0.5 s: position and speed, None once destroyed
                trace.append({"t": round(tick * DT, 2), **{k: ([round(a.get_location().x, 1), round(a.get_location().y, 1),
                              round(kin_spd[k] if is_kinematic(k) else a.get_velocity().length(), 1)] if a.is_alive else None)
                              for k, a in actors.items()}})
            hits = [c for c in collisions if not c["other"].startswith("static")
                    or c["other"].startswith("static.prop")]
            exp = plan.get("expect") or {}
            exp_pair = set(exp.get("actors", [])) if exp.get("type") in ("collision", "near_miss") and len(exp.get("actors", [])) == 2 else None
            if exp_pair is not None:
                # the run ends 1.5 s after the expected event; other collisions are recorded but do not end it
                hits = [c for c in collisions if {c["actor"], id_of.get(c["other_id"])} == exp_pair]
            if hits and first_hit is None:
                first_hit = now
                try:
                    c0 = hits[0]
                    ha, hb = c0["actor"], id_of.get(c0["other_id"])
                    if ha in actors and hb in actors and actors[ha].is_alive and actors[hb].is_alive:
                        cur_yaw = actors[ego].get_transform().rotation.yaw if ego in actors and actors[ego].is_alive else ego_yaw
                        locked_cam_target = (ha, hb, cur_yaw)
                except Exception:
                    pass
            try:
                tgt_pose = _chase_target_pose()
                if tgt_pose is not None:
                    cur_cam_pose = tgt_pose if cur_cam_pose is None else smooth_camera_pose(cur_cam_pose, tgt_pose, alpha=0.14)
                    _apply_cam_pose(cur_cam_pose)
            except Exception:
                pass
            if not hits and now > 0.5:      # skip the start-up jump caused by the initial velocity
                for aid, fol in followers.items():
                    if aid in started and fol.v.is_alive:
                        acc, tf = fol.v.get_acceleration(), fol.v.get_transform()
                        fw, rt = tf.get_forward_vector(), tf.get_right_vector()
                        peak[aid]["long"] = max(peak[aid]["long"], abs(acc.x * fw.x + acc.y * fw.y))
                        peak[aid]["lat"] = max(peak[aid]["lat"], abs(acc.x * rt.x + acc.y * rt.y))
            if first_hit is not None and now > first_hit + 1.5:
                break

        for c in collisions:
            c["other_actor"] = id_of.get(c["other_id"], c["other"])
        result["peak_accel_before_first_collision_ms2"] = {k: {a: round(b, 1) for a, b in v_.items()} for k, v_ in peak.items()}
        result["min_pair_dist_m"] = {k: round(v, 2) for k, v in sorted(min_pair.items(), key=lambda kv: kv[1])[:12]}
        result.update({"trace": trace, "events": collisions[:MAX_CONTACTS], "contacts_total": len(collisions) + overflow[0], "started_at_s": start_time, "sim_time_s": round(tick * DT, 2),
                       "actors_spawned": sorted(actors), "ego": ego})
        pair = [c for c in collisions if c["other"].startswith(("vehicle", "walker"))]
        if pair:
            result["outcome"] = "collision"
            result["first_collision"] = pair[0]
        elif collisions:
            result["outcome"] = "contact_with_scenery"
        if is_controlled:
            ctrl_hits = [
                c for c in collisions
                if (c["actor"] == smart_target_id or c.get("other_actor") == smart_target_id)
                and c["other"] != "static.road"
            ]
            result["control_mode"] = ctrl_mode
            result["control_actor"] = smart_target_id
            result["action_space"] = action_space
            result["avoided_crash"] = len(ctrl_hits) == 0
        if smart_rig is not None:
            result["sensor_preset"] = sensor_spec if isinstance(sensor_spec, str) else ",".join(sensor_spec)
            result["sensors_active"] = list(smart_rig.active_names)
            result["sensor_actor"] = smart_target_id
        # let the final scene stay visible while finishing any camera glide
        hold_ticks = 0 if ctrl_quit else int(hold_sec / DT)
        hold_printed = len(collisions)
        for hold_i in range(hold_ticks):
            hold_now = (tick + hold_i) * DT
            hold_now_abs = world.get_snapshot().timestamp.elapsed_seconds
            _step_bg_and_handover(hold_now, collisions[hold_printed:])
            hold_printed = len(collisions)
            for aid, fol in followers.items():
                if aid in started and fol.v.is_alive:
                    fol.v.apply_control(fol.control([a for k, a in actors.items() if k != aid and a.is_alive], DT, hold_now_abs, hold_now))
            if is_controlled and smart_target_id in actors and actors[smart_target_id].is_alive:
                actors[smart_target_id].apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.6))
            try:
                tgt_pose = _chase_target_pose()
                if tgt_pose is not None and cur_cam_pose is not None:
                    cur_cam_pose = smooth_camera_pose(cur_cam_pose, tgt_pose, alpha=0.12)
                    _apply_cam_pose(cur_cam_pose)
            except Exception:
                pass
            if first_person_spectator:
                try:
                    _sync_first_person_spectator(lead_s=DT, update_history=True)
                except Exception:
                    pass
            paced_tick(world)
            pending_launch_vel.clear()
            _capture_tick()
            if smart_rig is not None:
                md_h, _ = _nearest_to_smart()
                smart_rig.read_tick(timeout=0.5, telemetry=_smart_telemetry(hold_now + DT, min_d=md_h), record_frame=True)
        result["actors_alive_at_end"] = sorted(k for k, a in actors.items() if a.is_alive)
    finally:
        try:
            if spawned_ids:
                json.dump(spawned_ids, open(ids_fn, "w"))
        except Exception:
            pass
        if cam_writer is not None:
            try:
                cam_writer.release()
                if record_path and os.path.exists(record_path):
                    result["video_path"] = record_path
            except Exception:
                pass
        if smart_rig is not None:
            try:
                smart_rig.close()
                if sensor_video_path and os.path.exists(sensor_video_path):
                    result["sensor_video_path"] = sensor_video_path
                if sensor_save_dir and os.path.exists(sensor_save_dir):
                    result["sensor_data_dir"] = sensor_save_dir
            except Exception:
                pass
        if ctrl_policy is not None:
            try:
                ctrl_policy.close()
            except Exception:
                pass
        if dash_streams:
            dash_vids = {}
            for ds in dash_streams:
                try:
                    if ds["writer"] is not None:
                        ds["writer"].release()
                    if ds["path"] and os.path.exists(ds["path"]):
                        dash_vids[ds["aid"]] = ds["path"]
                except Exception:
                    pass
            result["dashcam_actors"] = [ds["aid"] for ds in dash_streams]
            if dash_vids:
                result["dashcam_videos"] = dash_vids
        for s in sensors:
            try:
                s.stop()
            except Exception:
                pass
        # Halt all live vehicles/walkers and lock the first-person spectator to the stationary vehicle BEFORE
        # restoring asynchronous mode so the car never coasts away from the camera at the end of a scenario.
        try:
            freeze_actors_for_exit(actors, carla)
            if first_person_spectator and fp_sync_fn[0] is not None:
                fp_sync_fn[0](lead_s=0.0, update_history=False)
            world.tick()
            if first_person_spectator and fp_sync_fn[0] is not None:
                fp_sync_fn[0](lead_s=0.0, update_history=False)
                world.tick()
        except Exception:
            pass
        try:
            world.apply_settings(carla.WorldSettings(synchronous_mode=False, fixed_delta_seconds=0.0))
            tm.set_synchronous_mode(False)
        except Exception as e:
            print("[motion] could not restore asynchronous mode:", e)
    res_fn = os.path.join(out_dir, f"{scene_id}_motion_result.json")
    json.dump(result, open(res_fn, "w"), indent=1)
    try:                                                # a failed export must never lose the run result
        meta = {aid: {"type": a["type"], "blueprint": actors[aid].type_id if aid in actors else None,
                      "color": plan["agents"].get(aid, {}).get("color")} for aid, a in agents.items()}
        recorder.save(os.path.join(out_dir, scene_id + TRAJ_SUFFIX), meta, DT)
        print(f"[motion] trajectories -> {scene_id}{TRAJ_SUFFIX}  (python -m agents.xosc_export {out_dir} {scene_id})")
    except Exception as e:
        print("[motion] could not save trajectories:", e)
    print(f"[motion] outcome: {result['outcome']}  ({res_fn})")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_id")
    ap.add_argument("--out", default="auto_result")
    ap.add_argument("--no-map", action="store_true", help="keep the currently loaded CARLA map")
    ap.add_argument("--hold", type=float, default=5.0)
    ap.add_argument("--record", action="store_true", help="save CARLA camera video")
    ap.add_argument("--camera", choices=("chase", "dashcam", "both", "dashcam_all"), default="chase", help="camera view for --record")
    ap.add_argument("--dashcam", action="store_true", help="record dashcam footage mounted on the colliding vehicle(s)")
    ap.add_argument("--dashcam-mode", default="colliders", help="which vehicle(s) carry the dashcam: colliders (default), primary, or actor id")
    ap.add_argument("--sensors", default=None, help="smart-car sensor suite preset (tesla, tesla_lidar, surround_lidar, front_lidar, lidar, tesla_full) or comma-separated sensor names")
    ap.add_argument("--sensor-res", default="320x180", help="camera WxH resolution for --sensors (default 320x180)")
    ap.add_argument("--save-sensors", action="store_true", help="save synchronized camera frames, LiDAR .npy clouds, and telemetry to sensor_data/")
    ap.add_argument("--sensor-video", action="store_true", help="record a multi-camera + LiDAR BEV mosaic MP4")
    ap.add_argument("--control", choices=("auto", "keyboard", "external"), default="auto", help="vehicle control mode: auto (scripted), keyboard (WASD), or external (user controller)")
    ap.add_argument("--control-actor", default=None, help="explicit actor id to control & equip with sensors (default: primary colliding vehicle)")
    ap.add_argument("--action-space", choices=("continuous", "discrete", "target_speed"), default="continuous", help="action space for --control external")
    ap.add_argument("--controller", default=None, help="external controller for --control external (e.g. module:ClassOrFunc or path/to/file.py:act)")
    ap.add_argument("--adversarial-cutter", action="store_true", help="keep cut-in aggressor actively homing onto an evading controllable vehicle")
    args = ap.parse_args()
    run_motion(
        args.out, args.scene_id, load_map=not args.no_map, hold_sec=args.hold, record_video=args.record,
        camera=args.camera, dashcam=args.dashcam, dashcam_mode=args.dashcam_mode,
        sensors=args.sensors, sensor_res=args.sensor_res, save_sensors=args.save_sensors,
        sensor_video=True if args.sensor_video else None,
        control_mode=args.control, control_actor=args.control_actor, action_space=args.action_space,
        controller=args.controller, adversarial_cutter=args.adversarial_cutter,
    )
