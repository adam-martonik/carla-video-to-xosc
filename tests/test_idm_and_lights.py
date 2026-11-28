"""Regression tests for IDM closed-loop background physics and dynamic vehicle brake/turn light sync."""
import sys
import types
import unittest
from unittest import mock

from agents import motion_runner


class TestIDMAndLights(unittest.TestCase):
    def test_idm_background_follower_brakes_for_slow_lead_and_hazard_stop(self):
        fake_carla = types.SimpleNamespace(
            VehicleControl=lambda **kw: types.SimpleNamespace(**kw),
            TrafficLightState=types.SimpleNamespace(Red=0, Yellow=1, Green=2),
        )
        route = [motion_runner._RoutePoint(types.SimpleNamespace(x=2.0 * k, y=0.0, z=0.0)) for k in range(60)]
        me = types.SimpleNamespace(
            get_location=lambda: types.SimpleNamespace(x=20.0, y=0.0, z=0.2),
            get_transform=lambda: types.SimpleNamespace(rotation=types.SimpleNamespace(yaw=0.0)),
            get_velocity=lambda: types.SimpleNamespace(x=14.0, y=0.0, z=0.0, length=lambda: 14.0),
        )
        lead_stopped = types.SimpleNamespace(
            get_location=lambda: types.SimpleNamespace(x=34.0, y=0.0, z=0.2),
            get_velocity=lambda: types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
        )
        fol = motion_runner.IDMBackgroundFollower(me, route, speed_kmh=50.0)
        # Open road: positive IDM acceleration
        self.assertGreater(fol.idm_accel(8.0, 14.0), 0.5)
        # Closing fast on a stopped car 9 m ahead: strong negative IDM acceleration
        self.assertLess(fol.idm_accel(14.0, 14.0, gap=9.0, dv=14.0), -3.0)
        with mock.patch.dict(sys.modules, {"carla": fake_carla}):
            ctl_free = fol.control([], dt=0.05, now_abs=1.0, t_sim=1.0)
            self.assertEqual(ctl_free.brake, 0.0)
            ctl_blocked = fol.control([lead_stopped], dt=0.05, now_abs=1.05, t_sim=1.05)
            self.assertGreater(ctl_blocked.brake, 0.1)
            fol.hazard_stop = True
            ctl_haz = fol.control([], dt=0.05, now_abs=1.10, t_sim=1.10)
            self.assertGreater(ctl_haz.brake, 0.1)

    def test_dynamic_vehicle_light_state_and_sun_direction_weather(self):
        # Decelerating car -> brake light ON; cut-in car before merge -> right blinker ON
        brk, blnk = motion_runner.compute_dynamic_light_state(
            {"intercept": {"t_event_s": 8.0, "lead_s": 2.0, "lane_src_d": -8.75, "lane_dst_d": -15.75}},
            speed_ms=10.0, prev_speed_ms=10.2, dt=0.05, t_sim=6.5, brake_cmd=0.0, steer_cmd=0.0,
        )
        self.assertTrue(brk)       # accel = -4 m/s^2 -> brake light ON
        self.assertEqual(blnk, "right")

        # Detected signal metadata turns brake & left blinker ON
        brk2, blnk2 = motion_runner.compute_dynamic_light_state(
            {"signals": {"brake_at_s": 2.0, "turn_signal": "left"}},
            speed_ms=8.0, prev_speed_ms=8.0, dt=0.05, t_sim=2.5,
        )
        self.assertTrue(brk2)
        self.assertEqual(blnk2, "left")

        # Sun direction adjusts CARLA sun altitude/azimuth cleanly
        w_high = motion_runner.weather_for({"time_of_day": "day", "weather": "clear", "sun_direction": "high_noon"})
        w_low = motion_runner.weather_for({"time_of_day": "day", "weather": "clear", "sun_direction": "front_low"})
        self.assertGreater(w_high["sun_altitude_angle"], w_low["sun_altitude_angle"] + 30.0)


if __name__ == "__main__":
    unittest.main()
