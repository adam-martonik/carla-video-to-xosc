"""Per-vehicle controllers: route following, IDM background traffic and closed-loop cut-in interception.

Moved verbatim from the former agents/motion_runner.py."""
import math

from agents.stages.stage5_simulation.kinematics import _dist2d, profile_speed


class RouteFollower:
    """Route follower with road-vehicle limits: comfortable acceleration and braking, speed reduction in curves
    (lateral acceleration limit), pedal and steering rate limits, brake-for-obstacle headway, and braking after a crash."""

    ACC = 3.0            # m/s^2 comfortable acceleration of a passenger car
    DEC = 3.5            # m/s^2 comfortable braking
    DEC_EMERGENCY = 6.0  # m/s^2 emergency braking (measured: brake pedal 1.0 gives about 6.3 m/s^2 in CARLA)
    A_LAT = 3.0          # m/s^2 comfortable lateral acceleration in curves
    A_LAT_SEEN = 6.0     # m/s^2 in wide curves for a vehicle that was seen to drive that fast (timeline)
    CATCH_UP = 0.8       # 1/s: speed added per metre that it is behind its timeline ...
    CATCH_UP_MAX = 4.0   # m/s ... and at most this much
    CHORD_M = 9.9        # m of road over which a wide curve is measured: points rounded to 1 cm look like bends from one to the next
    TIGHT = 1.0 / 40.0   # 1/m, from here on it is a turn
    HEADWAY = 1.2        # s distance kept to an obstacle ahead when avoid=True

    def __init__(self, vehicle, route, speed_kmh, avoid=False, step=2.0, road_frame=None):
        self.v, self.route, self.speed, self.avoid, self.step = vehicle, route, speed_kmh / 3.6, avoid, step
        self.road_frame = road_frame
        self.i = 0
        self.thr = self.brk = self.str = 0.0
        self.crash_time = None
        self._s0 = None
        try:
            self.max_steer = math.radians(vehicle.get_physics_control().wheels[0].max_steer_angle)
        except Exception:
            self.max_steer = math.radians(70.0)
        self.wheelbase = 2.8

    @staticmethod
    def _bend(loc, chord):
        """Largest curvature (1/m) at the next 15 points, from headings over `chord` metres (0: from point to point)."""
        worst = 0.0
        for k in range(min(15, len(loc) - 2)):
            m = next((j for j in range(k + 1, len(loc) - 1) if _dist2d(loc[k], loc[j]) >= chord), len(loc) - 2)
            n = next((j for j in range(m + 1, len(loc)) if _dist2d(loc[m], loc[j]) >= chord), len(loc) - 1)
            m = max(m, k + 1)
            a, b, c = loc[k], loc[m], loc[n]
            dh = abs((math.atan2(c.y - b.y, c.x - b.x) - math.atan2(b.y - a.y, b.x - a.x) + math.pi) % (2 * math.pi) - math.pi)
            worst = max(worst, dh / max(0.5 * (_dist2d(a, b) + _dist2d(b, c)), 0.5))
        return worst

    def curve_speed(self):
        """Speed that keeps lateral acceleration below A_LAT over the next ~30 m of the route."""
        loc = [w.transform.location for w in self.route[self.i:self.i + 30]]
        worst = self._bend(loc, self.CHORD_M)
        if self.timeline and worst <= self.TIGHT:
            return math.sqrt(self.A_LAT_SEEN / worst) if worst > 1e-3 else 1e9
        if worst > self.TIGHT:
            worst = self._bend(loc, 0.0)                     # stage 4 plans the arrival at a turn with this measure
        return max(3.0, math.sqrt(self.A_LAT / worst)) if worst > 1e-3 else 1e9

    def pursuit_point(self, loc, spd, look, t_sim):
        """Point on the route that the steering aims at."""
        j = self.i
        while j < len(self.route) - 1 and _dist2d(self.route[j].transform.location, loc) < look:
            j += 1
        return self.route[j].transform.location

    stop_at = None          # simulation time after which the vehicle brakes to a stop (braking lead vehicle)
    profile = None          # [[t_sim, km/h], ...]: speed measured in the video (ego overlay speed, replayed vehicles)

    timeline = None         # [[t_sim, m], ...]: how far along the road it is at every time; the others were measured from where it was
    timeline_frame = None   # the road

    moved = None            # {actor id: m/s} of the cars that are moved along a path without physics: CARLA says they stand

    def speed_of(self, o):
        v = (self.moved or {}).get(getattr(o, "id", None))
        return abs(v) if v is not None else o.get_velocity().length()

    def speed_along(self, o, fx, fy):
        """Speed (m/s) of another road user in the direction (fx, fy), 0 when it comes the other way."""
        v = (self.moved or {}).get(getattr(o, "id", None))
        if v is not None:
            h = math.radians(o.get_transform().rotation.yaw)
            return max(0.0, v * (math.cos(h) * fx + math.sin(h) * fy))
        ov = o.get_velocity()
        return max(0.0, ov.x * fx + ov.y * fy)

    def driven(self, loc):
        """Distance (m) along the road."""
        return float(self.timeline_frame.to_sd(loc.x, -loc.y)[0])

    def timeline_speed(self, loc, t_sim):
        """Speed (m/s) with which it is where its timeline wants it."""
        if self._s0 is None:
            self._s0 = self.driven(loc) - profile_speed(self.timeline, t_sim)
        ahead = 0.25                                        # the pedals answer late
        v = (profile_speed(self.timeline, t_sim + ahead + 0.5) - profile_speed(self.timeline, t_sim + ahead - 0.5)) / 1.0
        if t_sim + ahead + 0.5 > self.timeline[-1][0] or t_sim + ahead < 0.5:
            (t0, s0), (t1, s1) = self.timeline[-2:] if t_sim > 1.0 else self.timeline[:2]
            v = (s1 - s0) / max(t1 - t0, 1e-3)
        behind = self._s0 + profile_speed(self.timeline, t_sim) - self.driven(loc) if t_sim <= self.timeline[-1][0] else 0.0
        return max(0.0, v + max(-self.CATCH_UP_MAX, min(self.CATCH_UP_MAX, self.CATCH_UP * behind)))

    @staticmethod
    def beside(others, loc, yaw, side):
        """Whether another vehicle is right beside this one, on the side (> 0: right) to which it wants to steer."""
        fx, fy = math.cos(yaw), math.sin(yaw)
        for o in others:
            p = o.get_location()
            ahead, right = (p.x - loc.x) * fx + (p.y - loc.y) * fy, (p.y - loc.y) * fx - (p.x - loc.x) * fy
            if abs(ahead) < 5.2 and abs(right) < 3.0 and right * side > 0.0 and abs(p.z - loc.z) < 2.5:
                return True
        return False

    def control(self, others, dt, now_abs, t_sim=0.0):
        import carla
        loc, yaw = self.v.get_location(), math.radians(self.v.get_transform().rotation.yaw)
        # After a crash cut throttle immediately and apply strong ABS emergency braking (~7.5 m/s^2)
        # with yaw-spin & lateral-skid stabilization so crashed vehicles stop cleanly near the impact
        # site instead of careening 30+ m across lanes into downstream traffic.
        drove_on = self.timeline and self.profile and t_sim <= self.profile[-1][0]      # how fast it was after the crash is known as well
        if self.crash_time is not None and now_abs >= self.crash_time and not drove_on:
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
        if self.crash_time is not None and now_abs >= self.crash_time and self.beside(others, loc, yaw, steer_t):
            steer_t = 0.0                                   # back to its way once it is past the one it touched
        self.str += max(-2.0 * dt, min(2.0 * dt, steer_t - self.str))     # steering rate limit (2 / s)

        # target speed: planned speed (or the measured speed profile at this time), limited by curvature, stop at the route end
        if self.profile:
            self.speed = profile_speed(self.profile, t_sim) / 3.6
        if self.timeline:
            self.speed = self.timeline_speed(loc, t_sim)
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
                half, reach = 1.0 if o.type_id.startswith("walker") else 2.4, 1.8
                if half == 2.4 and hasattr(o, "get_transform") and self.speed_of(o) < 1.0:     # one that stands across the lane is wider than its middle
                    turn = math.radians(o.get_transform().rotation.yaw) - yaw
                    reach += 2.4 * abs(math.sin(turn)) + 0.95 * abs(math.cos(turn)) - 0.95
                    half = 2.4 * abs(math.cos(turn)) + 0.95 * abs(math.sin(turn))
                if 0.0 < ahead < 60.0 and abs(lateral) < reach:
                    gap = ahead - half - 2.4
                    if best is None or gap < best[0]:
                        best = (gap, self.speed_along(o, fx, fy))
            if best is not None and self.timeline and self.profile and t_sim <= self.profile[-1][0]:
                # It was measured to drive this close to the other one: it only brakes when it would run into it.
                gap, v_lead = best
                closing = max(spd - v_lead, 0.0)                # (the brakes need about 0.3 s)
                a_req = closing ** 2 / (2 * max(gap - 0.8 - 0.35 * closing, 0.1))
                if a_req > 2.5:
                    target, dec = min(target, max(v_lead - 1.0, 0.0)), max(dec, min(self.DEC_EMERGENCY, a_req * 1.3))
            elif best is not None:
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
                    v_lead = self.speed_along(o, fx, fy)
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
