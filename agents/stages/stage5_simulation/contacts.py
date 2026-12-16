"""Contact detection, kinematic -> physics handover, kinematic track sampling and actor cleanup.

Moved verbatim from the former agents/motion_runner.py."""
import json
import math
import os
import time

GROUND_LABELS = ("terrain", "ground", "roads", "sidewalks", "roadlines", "static", "other", "none")


def release_kinematic_to_physics(kin_actor, pose_xyhs, hitter_actor=None, impulse_vec=None, carla_mod=None, hitter_vel=None):
    """Hand a previously kinematic background vehicle over to live CARLA physics upon collision or
    imminent impact, preserving its forward momentum and applying a realistic collision velocity & yaw kick.
    hitter_vel: (vx, vy) of a hitter that was moved without physics itself, whose own velocity reads zero."""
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
            hvx, hvy = (float(hv.x), float(hv.y)) if hitter_vel is None else hitter_vel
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
                cross_z = rel_x * (hvy - vy_k) - rel_y * (hvx - vx_k)     # cars that only graze each other do not spin
                wz_deg = max(-110.0, min(110.0, cross_z * 14.0))
        except Exception:
            pass
    spd_out = math.hypot(vx_out, vy_out)
    v_max = max(22.0, abs(float(kspd)))                 # never slower just because it was hit
    if spd_out > v_max:
        sc = v_max / spd_out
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


def contact_normal(loc_a, yaw_a, ext_a, loc_b, yaw_b, ext_b):
    """Unit vector (x, y) across the surfaces that touch, from b to a: the axis along which two overlapping boxes overlap least.
    yaw in degrees, ext: (half length, half width)."""
    dx, dy = loc_a[0] - loc_b[0], loc_a[1] - loc_b[1]
    axes = []
    for yaw in (math.radians(yaw_a), math.radians(yaw_b)):
        axes += [(math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw))]
    best = None
    for k, (ux, uy) in enumerate(axes):
        reach = sum(ext_a[j] * abs(axes[j][0] * ux + axes[j][1] * uy) + ext_b[j] * abs(axes[2 + j][0] * ux + axes[2 + j][1] * uy) for j in (0, 1))
        p = dx * ux + dy * uy
        if best is None or reach - abs(p) < best[0] - 1e-9:
            best = reach - abs(p), (ux, uy) if p >= 0.0 else (-ux, -uy)
    return best[1]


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
    """(x, y, heading_deg, speed_ms) at time t on a smooth way through [[t, x, y, heading_deg, speed_ms], ...], or None outside: between two
    points neither speed nor direction jumps."""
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
    a, b = track[lo], track[hi]
    before, after = track[max(lo - 1, 0)], track[min(hi + 1, len(track) - 1)]
    dt = max(b[0] - a[0], 1e-6)
    f = (t - a[0]) / dt
    turn = lambda p, q: ((q - p + 180.0) % 360.0) - 180.0
    way = lambda i, diff: a[i] + _between(diff(a[i], b[i]), _rate(before, a, b, i, diff), _rate(a, b, after, i, diff), dt, f)
    return way(1, lambda p, q: q - p), way(2, lambda p, q: q - p), way(3, turn), a[4] + f * (b[4] - a[4])


def _rate(p, q, r, i, diff):
    """Rate of change of column i at the point q between p and r. None at the first and last point. 0 at the end of a stand, so that nothing
    creeps while it stands."""
    if p[0] == q[0] or q[0] == r[0]:
        return None
    if p[1:4] == q[1:4] or q[1:4] == r[1:4]:
        return 0.0
    u, w = q[0] - p[0], r[0] - q[0]
    return (w * diff(p[i], q[i]) / u + u * diff(q[i], r[i]) / w) / (u + w)


def _between(step, rate_a, rate_b, dt, f):
    """Cubic from 0 to step with these rates at its ends, at the share f of the time dt. Where a rate is not known the curve runs out evenly."""
    if rate_a is None and rate_b is None:
        return step * f
    if rate_a is None:
        rate_a = 1.5 * step / dt - 0.5 * rate_b
    elif rate_b is None:
        rate_b = 1.5 * step / dt - 0.5 * rate_a
    return step * f * f * (3.0 - 2.0 * f) + dt * (rate_a * f * (1.0 - f) ** 2 - rate_b * f * f * (1.0 - f))


def wheel_angles(track, t, wheelbase):
    """Steering angle of the front wheels (degrees, to the right) that leads along the track at time t; None while the vehicle stands."""
    a, b = (sample_kinematic_track(track, max(track[0][0], min(q, track[-1][0]))) for q in (t - 0.1, t + 0.1))
    dist = math.hypot(b[0] - a[0], b[1] - a[1])
    if dist < 0.04:
        return None
    turn = math.radians(((b[2] - a[2] + 180.0) % 360.0) - 180.0)
    back = -1.0 if 0.5 * (a[3] + b[3]) < -0.05 else 1.0
    return -math.degrees(max(-0.7, min(0.7, back * math.atan(wheelbase * turn / dist))))


class SteeredWheels:
    """The front wheels of a vehicle that is moved along a track. The simulator rolls the wheels of such a vehicle but does not steer them, and
    who sets one angle has to set the others too."""

    def __init__(self, actor, carla_mod):
        self.actor, self.ok, self.roll, self.steer = actor, False, 0.0, 0.0
        try:
            at = carla_mod.VehicleWheelLocation
            self.front, self.all = (at.FL_Wheel, at.FR_Wheel), (at.FL_Wheel, at.FR_Wheel, at.BL_Wheel, at.BR_Wheel)
            wheels = actor.get_physics_control().wheels
            if len(wheels) != 4:
                return
            self.radius = max(float(wheels[0].wheel_radius) * 0.01, 0.15)
            self.wheelbase = 1.2 * float(actor.bounding_box.extent.x)
            actor.set_wheel_animation_override(True)
            self.ok = True
        except Exception:
            pass

    def update(self, track, t, dt):
        if not self.ok or not track[0][0] <= t <= track[-1][0]:
            return
        a, b = sample_kinematic_track(track, max(t - dt, track[0][0])), sample_kinematic_track(track, t)
        h = math.radians(b[2])
        gone = (b[0] - a[0]) * math.cos(h) + (b[1] - a[1]) * math.sin(h)
        want = wheel_angles(track, t, self.wheelbase)
        if want is not None:
            self.steer += max(-60.0 * dt, min(60.0 * dt, want - self.steer))
        self.roll = (self.roll - math.degrees(gone / self.radius) + 180.0) % 360.0 - 180.0
        try:
            for w in self.all:
                self.actor.set_wheel_pitch_angle(w, self.roll)
            for w in self.front:
                self.actor.set_wheel_steer_direction(w, self.steer)
        except Exception:
            self.ok = False

    def release(self):
        if self.ok:
            self.ok = False
            try:
                self.actor.set_wheel_animation_override(False)
            except Exception:
                pass


BACK_S = 0.8                # a vehicle that was hit aims at the place where it was measured this much later


def back_on_track(actor, track, t, carla_mod, wheelbase=2.9, max_steer=1.2):
    """Pedals and steering with which a vehicle that was hit goes on as it was measured: to the place where it was BACK_S later. None when it
    stands across its way: then it has spun and can only stop."""
    pose, loc = sample_kinematic_track(track, t + BACK_S), actor.get_location()
    if pose is None or pose[3] < -0.1:
        return None
    v, (vx, vy) = actor.get_velocity(), track_velocity(pose)
    speed, want = math.hypot(v.x, v.y), math.hypot(vx, vy)
    dx, dy, yaw = pose[0] - loc.x, -pose[1] - loc.y, math.radians(actor.get_transform().rotation.yaw)
    dist, steer = math.hypot(dx, dy), 0.0
    if dist > 2.0:
        off = wrap_rad(math.atan2(dy, dx) - yaw)
        if abs(off) > math.radians(60.0):
            return None
        steer = max(-0.5, min(0.5, math.atan2(2.0 * wheelbase * math.sin(off), max(dist, 5.0)) / max_steer))
        want = dist / BACK_S
    acc = max(-7.0, min(2.5, 2.0 * (want - speed)))
    return carla_mod.VehicleControl(throttle=max(0.0, min(1.0, 0.0145 * speed + 0.3 * acc)) if acc > -0.2 else 0.0, steer=steer,
                                    brake=max(0.0, min(1.0, -acc / 6.5)) if acc < -0.3 else 0.0, hand_brake=False)


def wrap_rad(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def track_velocity(pose):
    """(vx, vy) in CARLA of a pose (x, y, heading, speed) on a kinematic track; the speed is negative while it reverses."""
    yaw = math.radians(-float(pose[2]))
    return float(pose[3]) * math.cos(yaw), float(pose[3]) * math.sin(yaw)


def ground_height(world, x, y, z_road, carla_mod, reach=4.0):
    """Height of the ground beside the road under (x, y), or the height of the road when there is none near it. Vehicles do not count."""
    try:
        hits = world.cast_ray(carla_mod.Location(x, y, z_road + reach), carla_mod.Location(x, y, z_road - reach))
        zs = [float(h.location.z) for h in hits if str(h.label).split(".")[-1].lower() in GROUND_LABELS]
        return max(zs) if zs else z_road
    except Exception:
        return z_road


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
