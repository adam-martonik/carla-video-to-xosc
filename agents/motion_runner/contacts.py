"""Contact detection, kinematic -> physics handover, kinematic track sampling and actor cleanup.

Moved verbatim from the former agents/motion_runner.py."""
import json
import math
import os
import time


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
