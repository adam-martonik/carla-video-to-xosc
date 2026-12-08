"""Integration of RoadFrame + CutInController + RouteFollower steering with a stub 'carla' module and a kinematic bicycle.
It cannot replace a CARLA run, but it catches sign errors between the road frame (y north, d to the left) and CARLA (y south)."""
import math
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DT = 0.05


class Loc:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z

    def distance(self, o):
        return math.sqrt((self.x - o.x) ** 2 + (self.y - o.y) ** 2 + (self.z - o.z) ** 2)


class Vec:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def length(self):
        return math.hypot(self.x, self.y)


class Ctl:
    def __init__(self, throttle=0.0, steer=0.0, brake=0.0, hand_brake=False):
        self.throttle, self.steer, self.brake = throttle, steer, brake


class FakeCar:
    def __init__(self, x, y, yaw, v):
        self.x, self.y, self.yaw, self.v, self.ctl = x, y, yaw, v, Ctl()
        self.wheelbase = 2.8
        self.max_steer = math.radians(70.0)

    def get_location(self):
        return Loc(self.x, self.y)

    def get_transform(self):
        car = self
        return types.SimpleNamespace(rotation=types.SimpleNamespace(yaw=car.yaw))

    def get_velocity(self):
        return Vec(self.v * math.cos(math.radians(self.yaw)), self.v * math.sin(math.radians(self.yaw)))

    def get_physics_control(self):
        return types.SimpleNamespace(wheels=[types.SimpleNamespace(max_steer_angle=70.0)])

    def apply_control(self, c):
        self.ctl = c

    def step(self):
        a = 5.0 * self.ctl.throttle - 8.0 * self.ctl.brake - 0.1
        self.v = max(self.v + a * DT, 0.0)
        steer = self.ctl.steer * self.max_steer
        self.yaw += math.degrees(self.v / self.wheelbase * math.tan(steer) * DT)
        self.x += self.v * math.cos(math.radians(self.yaw)) * DT
        self.y += self.v * math.sin(math.radians(self.yaw)) * DT


class TestInterceptFollower(unittest.TestCase):
    def setUp(self):
        self._saved = sys.modules.get("carla")
        sys.modules["carla"] = types.SimpleNamespace(Location=Loc, VehicleControl=Ctl)

    def tearDown(self):
        if self._saved is None:
            sys.modules.pop("carla", None)
        else:
            sys.modules["carla"] = self._saved

    def test_cutter_steers_into_the_ego_lane_and_stops_steering_after_contact(self):
        from agents import motion_runner
        from agents.stages.stage10_simulation.stage10_intercept import CutInConfig, CutInController
        from agents.stages.stage06_map.stage06_road_frame import RoadFrame, lane_offset

        frame = RoadFrame.straight(300.0)
        d_src, d_dst = lane_offset(2, 1), lane_offset(2, 0)            # net d: left lane -1.75, ego lane -5.25
        ego = FakeCar(15.0, -d_dst, 0.0, 17.4)                         # CARLA y = -net y
        cutter = FakeCar(16.0, -d_src, 0.0, 17.4)
        route = []
        s = 16.0
        while s < 298.0:
            x, y = frame.to_xy(s, d_src)
            route.append(motion_runner._RoutePoint(Loc(x, -y)))
            s += 2.0
        cfg = CutInConfig(lane_src_d=d_src, lane_dst_d=d_dst, t_event_s=7.0)
        fol = motion_runner.InterceptFollower(cutter, route, 62.8, ego, frame, CutInController(cfg))
        t, t_touch, y_at_touch, ys = 0.0, None, None, []
        while t < 12.0:
            cutter.apply_control(fol.control([], DT, t, t))
            ego.step_const = None
            ego.x += ego.v * DT
            cutter.step()
            t += DT
            ys.append(cutter.y)
            if t_touch is None and abs(cutter.y - ego.y) < 2.0 and abs(cutter.x - ego.x) < 4.5:
                t_touch, y_at_touch = t, cutter.y
                fol.crash_time = t
        self.assertIsNotNone(t_touch, "the cutter never reached the ego car")
        self.assertTrue(5.6 <= t_touch <= 8.6, t_touch)
        # moving toward the ego lane means a growing CARLA y (net d goes from -1.75 to -5.25)
        self.assertGreater(y_at_touch, d_src * -1 + 0.5)
        # after contact the cutter does not keep pushing toward the ego lane
        self.assertLess(max(ys[int((t_touch + 1.5) / DT):]) - y_at_touch, 1.0)

    def test_overtake_cut_in_with_cruise_speed_ms(self):
        from agents import motion_runner
        from agents.stages.stage10_simulation.stage10_intercept import CutInConfig, CutInController
        from agents.stages.stage06_map.stage06_road_frame import RoadFrame, lane_offset

        frame = RoadFrame.straight(400.0)
        d_src, d_dst = lane_offset(2, 1), lane_offset(2, 0)
        v_ego, v_c = 17.4, 7.0
        s0_c = 15.0 + (v_ego - v_c) * 8.0 + 1.0
        ego = FakeCar(15.0, -d_dst, 0.0, v_ego)
        cutter = FakeCar(s0_c, -d_src, 0.0, v_c)
        route = [motion_runner._RoutePoint(Loc(x, -y))
                 for s in range(int(s0_c), 390, 2)
                 for x, y in [frame.to_xy(float(s), d_src)]]
        cfg = CutInConfig(lane_src_d=d_src, lane_dst_d=d_dst, t_event_s=8.0, cruise_speed_ms=v_c)
        fol = motion_runner.InterceptFollower(cutter, route, v_c * 3.6, ego, frame, CutInController(cfg))
        t, t_touch, y_at_touch, ys = 0.0, None, None, []
        while t < 12.0:
            cutter.apply_control(fol.control([], DT, t, t))
            ego.x += ego.v * DT
            cutter.step()
            t += DT
            ys.append(cutter.y)
            if t_touch is None and abs(cutter.y - ego.y) < 2.0 and abs(cutter.x - ego.x) < 4.5:
                t_touch, y_at_touch = t, cutter.y
                fol.crash_time = t
        self.assertIsNotNone(t_touch, "overtake cutter never reached the ego car")
        self.assertTrue(6.5 <= t_touch <= 9.5, t_touch)
        self.assertLess(max(ys[int((t_touch + 1.5) / DT):]) - y_at_touch, 1.0)

    def test_overtake_cut_in_decelerating_ego_contacts_in_window(self):
        from agents import motion_runner
        from agents.stages.stage10_simulation.stage10_intercept import CutInConfig, CutInController
        from agents.stages.stage06_map.stage06_road_frame import RoadFrame, lane_offset

        frame = RoadFrame.straight(500.0)
        d_src, d_dst = lane_offset(2, 1), lane_offset(2, 0)
        v_c = 5.0
        s0_c = 15.0 + (17.4 - v_c) * 8.0 + 1.0
        ego = FakeCar(15.0, -d_dst, 0.0, 21.0)
        cutter = FakeCar(s0_c, -d_src, 0.0, v_c)
        route = [motion_runner._RoutePoint(Loc(x, -y))
                 for s in range(int(s0_c), 490, 2)
                 for x, y in [frame.to_xy(float(s), d_src)]]
        cfg = CutInConfig(lane_src_d=d_src, lane_dst_d=d_dst, t_event_s=8.0, lead_s=2.0, cruise_speed_ms=v_c)
        fol = motion_runner.InterceptFollower(cutter, route, v_c * 3.6, ego, frame, CutInController(cfg))
        t, t_touch = 0.0, None
        while t < 12.0:
            ego.v = max(14.5, 21.0 - 0.8 * t)
            cutter.apply_control(fol.control([], DT, t, t))
            ego.x += ego.v * DT
            cutter.step()
            t += DT
            if t_touch is None and abs(cutter.y - ego.y) < 2.0 and abs(cutter.x - ego.x) < 4.5:
                t_touch = t
                fol.crash_time = t
        self.assertIsNotNone(t_touch, "overtake cutter missed decelerating ego")
        self.assertTrue(6.5 <= t_touch <= 9.5, t_touch)

    def test_side_strike_follower_strikes_ego_left_side_with_front_right(self):
        from agents import motion_runner
        from agents.stages.stage02_crash_analysis import stage02_contact_analysis as contact_analysis
        from agents.stages.stage10_simulation.stage10_intercept import CutInConfig, CutInController
        from agents.stages.stage06_map.stage06_road_frame import RoadFrame, lane_offset

        frame = RoadFrame.straight(500.0)
        d_src, d_dst = lane_offset(5, 2), lane_offset(5, 0)
        v_c = 6.5
        t_ev = 9.5
        s0_c = 15.0 + 161.0 - 1.2 - v_c * t_ev
        ego = FakeCar(15.0, -d_dst, 0.0, 19.6)
        cutter = FakeCar(s0_c, -d_src, 0.0, v_c)
        route = [motion_runner._RoutePoint(Loc(x, -y))
                 for s in range(int(s0_c), 490, 2)
                 for x, y in [frame.to_xy(float(s), d_src)]]
        cfg = CutInConfig(lane_src_d=d_src, lane_dst_d=d_dst, t_event_s=t_ev, lead_s=2.5,
                          max_lateral_speed_ms=3.2, cruise_speed_ms=v_c, long_offset_m=-1.2, side_strike=True)
        fol = motion_runner.InterceptFollower(cutter, route, v_c * 3.6, ego, frame, CutInController(cfg))
        t, t_touch, snap = 0.0, None, None
        while t < 13.0:
            ego.v = max(14.3, 19.6 - 0.56 * t)
            cutter.apply_control(fol.control([], DT, t, t))
            ego.x += ego.v * DT
            cutter.step()
            t += DT
            if t_touch is None and abs(cutter.y - ego.y) < 2.2 and abs(cutter.x - ego.x) < 4.5:
                t_touch = t
                fol.crash_time = t
                snap = (cutter.x - ego.x, cutter.y - ego.y, cutter.yaw)
        self.assertIsNotNone(t_touch, "side-strike cutter never contacted decelerating ego")
        self.assertTrue(8.0 <= t_touch <= 11.0, t_touch)
        dx, dy, cyaw = snap
        # Cutter is beside/behind ego's center (not ahead of ego getting clipped in the rear) and angled right into ego
        self.assertLessEqual(dx, 0.4, snap)
        self.assertGreaterEqual(dx, -2.8, snap)
        self.assertGreater(cyaw, 3.0, snap)
        rel_v1 = motion_runner.rel_in_frame(dx, dy, 0.0)
        rel_v2 = motion_runner.rel_in_frame(-dx, -dy, cyaw)
        z_v1 = contact_analysis.contact_zone([0.0, 1000.0, 0.0], 0.0, rel_v1)
        z_v2 = contact_analysis.contact_zone([0.0, -1000.0, 0.0], cyaw, rel_v2)
        self.assertTrue(contact_analysis.zones_compatible(z_v1, "left_side"), (z_v1, snap))
        self.assertTrue(contact_analysis.zones_compatible(z_v2, "front_right"), (z_v2, snap))
        self.assertNotEqual(z_v2, "rear_right", (z_v2, snap))


if __name__ == "__main__":
    unittest.main()
