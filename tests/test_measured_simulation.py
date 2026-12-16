"""Stage 5: vehicles stay on their measured paths, and nothing is shifted until a crash happens."""
import json
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.stages.stage5_simulation import contacts, scenario_check
from agents.stages.stage5_simulation.barriers import driven_through, gore_barrier_specs
from agents.stages.stage5_simulation.contact_analysis import contact_zone
from agents.stages.stage5_simulation.followers import RouteFollower


class Vec:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z

    def length(self):
        return math.sqrt(self.x ** 2 + self.y ** 2 + self.z ** 2)


FAKE = types.SimpleNamespace(Vector3D=Vec, Location=Vec, VehicleControl=lambda **k: NS(**k))


class Car:
    """Follows the pedals like a car and its route exactly."""
    type_id, is_alive = "vehicle.car", True

    def __init__(self, at, speed):
        self.at, self.s, self.v = at, 0.0, speed
        self.control = NS(throttle=0.0, brake=0.0)

    def get_location(self):
        return Vec(*self.at(self.s))

    def get_transform(self):
        a, b = self.at(self.s), self.at(self.s + 0.5)
        return NS(rotation=NS(yaw=math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))))

    def get_velocity(self):
        return Vec(self.v)

    def step(self, dt):
        acc = max(self.control.throttle - 0.0145 * self.v, -0.1) / 0.3 - 6.5 * self.control.brake
        self.v = max(0.0, self.v + acc * dt)
        self.s += self.v * dt


class TestTimeline(unittest.TestCase):
    def drive(self, timeline, at, speed, seconds):
        car = Car(at, speed)
        r_of = lambda x, y: 200.0 * math.atan2(x, 200.0 - y)
        route = [NS(transform=NS(location=Vec(*at(2.0 * i)))) for i in range(300)]
        f = RouteFollower(car, route, speed * 3.6)
        f.timeline, f.timeline_frame = timeline, NS(to_sd=lambda x, y: (r_of(x, -y), 0.0))
        worst = 0.0
        with mock.patch.dict(sys.modules, {"carla": FAKE}):
            for k in range(int(seconds / 0.05)):
                t = 0.05 * k
                worst = max(worst, abs(car.s - 25.0 * t)) if timeline else worst
                car.control = f.control([], 0.05, t, t)
                car.step(0.05)
        return car, worst

    def test_the_ego_car_is_where_it_was_measured_at_every_time(self):
        r = 200.0                                                   # 25 m/s in this curve is more than comfortable, but it was driven
        at = lambda s: (r * math.sin(s / r), r * (1.0 - math.cos(s / r)))
        tl = [[0.5 * i, 12.5 * i] for i in range(40)]
        _, worst = self.drive(tl, at, 25.0, 12.0)
        self.assertLess(worst, 1.0)
        slow, _ = self.drive(None, at, 25.0, 12.0)
        self.assertGreater(25.0 * 12.0 - slow.s, 2.0)


class TestMovedCars(unittest.TestCase):
    """A car that is moved along its path without physics has no speed in CARLA."""
    def follow(self, speed, seen=False, at=23.0, yaw=0.0, side=0.0, mine=25.0):
        me = Car(lambda s: (s, 0.0), mine)
        f = RouteFollower(me, [NS(transform=NS(location=Vec(2.0 * i, 0.0))) for i in range(300)], 90.0, avoid=True)
        f.speed = mine
        ahead = Car(lambda s: (s + at, side), 0.0)
        ahead.id, f.moved = 7, {7: speed}
        if yaw:
            ahead.get_transform = lambda: NS(rotation=NS(yaw=yaw))
        if seen:
            f.timeline, f.timeline_frame = [[0.5 * i, 0.5 * mine * i] for i in range(40)], NS(to_sd=lambda x, y: (x, 0.0))
            f.profile = [[0.0, 3.6 * mine], [19.0, 3.6 * mine]]
        with mock.patch.dict(sys.modules, {"carla": FAKE}):
            for k in range(100):
                me.control = f.control([ahead], 0.05, 0.05 * k, 0.05 * k)
                me.step(0.05)
                ahead.s += speed * 0.05
        return me, ahead

    def test_no_braking_for_a_car_that_drives_away(self):
        me, _ = self.follow(26.0)
        self.assertGreater(me.s, 25.0 * 5.0 - 3.0)

    def test_it_stays_as_close_as_it_was_measured(self):
        me, _ = self.follow(24.5, seen=True, at=9.0)                # no safe distance, but it was driven
        self.assertAlmostEqual(me.s, 125.0, delta=1.0)
        me, ahead = self.follow(12.0, seen=True)                    # here it would run into the other one
        self.assertLess(me.s, ahead.s + 23.0 - 4.8)

    def test_a_car_that_stands_across_is_as_wide_as_it_is(self):
        me, _ = self.follow(0.0, at=14.0, yaw=40.0, side=2.4, mine=5.0)
        self.assertLess(me.s, 14.0 - 4.8)
        me, _ = self.follow(0.0, at=14.0, side=2.4, mine=5.0)       # in the next lane
        self.assertGreater(me.s, 20.0)

    def test_after_a_hit_the_ego_car_drives_on_when_it_did(self):
        me = Car(lambda s: (s, 0.0), 15.0)
        f = RouteFollower(me, [NS(transform=NS(location=Vec(2.0 * i, 0.0))) for i in range(300)], 54.0)
        f.crash_time, f.timeline, f.timeline_frame = 1.0, [[0.5 * i, 7.5 * i] for i in range(40)], NS(to_sd=lambda x, y: (x, 0.0))
        with mock.patch.dict(sys.modules, {"carla": FAKE}):
            f.profile = [[0.0, 54.0], [19.0, 54.0]]
            self.assertLess(f.control([], 0.05, 3.0, 3.0).brake, 0.1)
            f.profile = [[0.0, 54.0], [2.0, 54.0]]                  # not seen any more: it brakes
            self.assertGreater(f.control([], 0.05, 3.0, 3.0).brake, 0.8)

    def test_after_a_hit_it_does_not_steer_into_the_car_beside_it(self):
        def steer(side, hit=1.0):
            me = Car(lambda s: (s, 1.5), 15.0)                      # pushed 1.5 m to the right of its way
            f = RouteFollower(me, [NS(transform=NS(location=Vec(2.0 * i, 0.0))) for i in range(300)], 54.0)
            f.crash_time, f.timeline, f.timeline_frame = hit, [[0.5 * i, 7.5 * i] for i in range(40)], NS(to_sd=lambda x, y: (x, 0.0))
            f.profile = [[0.0, 54.0], [19.0, 54.0]]
            with mock.patch.dict(sys.modules, {"carla": FAKE}):
                return f.control([Car(lambda s: (s - 1.5, 1.5 + side), 10.0)], 0.05, 3.0, 3.0).steer
        self.assertEqual(steer(-2.1), 0.0)
        self.assertLess(steer(2.1), 0.0)                            # on the other side: back to its way
        self.assertLess(steer(-6.0), 0.0)                           # far enough away
        self.assertLess(steer(-2.1, hit=None), 0.0)                 # before the crash it drives as it was measured

    def test_braking_for_a_car_that_is_slow(self):
        me, ahead = self.follow(12.0)
        self.assertLess(me.s, ahead.s + 23.0 - 4.8)


class TestContactZone(unittest.TestCase):
    def test_a_side_hit_found_by_the_boxes_is_not_reported_as_a_front_hit(self):
        size = (2.4, 1.0)
        n = contacts.contact_normal((0.0, 0.0), 0.0, size, (0.3, 1.9), 5.0, size)
        self.assertGreater(abs(n[1]), 0.9)
        self.assertEqual(contact_zone([250 * n[0], 250 * n[1], 0.0], 0.0, (0.3, 1.9)), "right_side")
        n = contacts.contact_normal((0.0, 0.0), 0.0, size, (4.7, 0.2), 0.0, size)
        self.assertEqual(contact_zone([250 * n[0], 250 * n[1], 0.0], 0.0, (4.7, 0.2)), "front")


class TestBarriers(unittest.TestCase):
    def test_no_barrier_stands_where_a_vehicle_was_measured(self):
        track = [[0.2 * i, 4.0 * i, -8.0 - 0.1 * i, 0.0, 20.0] for i in range(40)]       # crosses the line y = -10 at x = 80
        self.assertTrue(driven_through([track], 80.0, -10.0, 0.0, 2.0))
        self.assertFalse(driven_through([track], 20.0, -10.0, 0.0, 2.0))
        self.assertFalse(driven_through([track], 155.0, -10.0, 0.0, 2.0))
        self.assertFalse(driven_through([], 80.0, -10.0, 0.0, 2.0))


class TestNoSearch(unittest.TestCase):
    def test_a_vehicle_on_its_measured_path_is_not_shifted_into_a_crash(self):
        plan = {"ego": "v1", "expect": {"type": "collision", "actors": ["v1", "v2"], "time_s": 5.0, "window_s": 1.5, "contact": "any"},
                "agents": {"v1": {"mode": "drive"}, "v2": {"mode": "drive", "kinematic_track": [[0.0, 0, 0, 0, 5.0], [9.0, 45, 0, 0, 5.0]]}}}
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "s_motion.json"), "w", encoding="utf-8") as f:
                json.dump(plan, f)
            out = scenario_check.search(tmp, "s", lambda load_map: {"events": []}, log=lambda m: None)
            with open(os.path.join(tmp, "s_motion.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f), plan)
        self.assertEqual((out["status"], out["iterations"]), ("best_effort", 1))


class TestRoadside(unittest.TestCase):
    EXPECT = {"type": "collision", "with": "roadside", "actors": ["v2"], "time_s": 8.0, "window_s": 1.5}

    def check(self, *events):
        return scenario_check.evaluate(self.EXPECT, {"events": list(events), "actors_spawned": ["v1", "v2", "v3"]})

    def test_the_vehicle_hits_the_barrier(self):
        self.assertTrue(self.check({"t_sim": 8.3, "actor": "v2", "other": "static.prop.barrier"})[0])

    def test_another_crash_is_not_the_one_that_was_seen(self):
        hit = {"t_sim": 8.3, "actor": "v2", "other": "static.prop.barrier"}
        for events in ([], [{**hit, "t_sim": 3.0}], [{**hit, "actor": "v3"}], [hit, {"t_sim": 9.0, "actor": "v2", "other": "vehicle.car", "other_actor": "v1"}]):
            ok, detail = self.check(*events)
            self.assertFalse(ok, events)
            self.assertTrue(detail["reasons"])

    def test_the_barrier_between_two_roads_stands_beside_the_ramp(self):
        line = lambda i, d: {"id": i, "line": [[0.0, d, 0.0], [300.0, d, 0.0]], "width_m": 3.0}
        away = {"id": "b", "line": [[100.0, -1.5, 0.0], [200.0, 8.5, 0.0], [300.0, 8.5, 0.0]], "width_m": 3.0}
        plan = {"centerline": [[0.0, 0.0], [300.0, 0.0]], "lane_width_m": 3.0, "lanes": 2, "one_way": True, "edge_left": "barrier", "edge_right": "barrier",
                "sections": [{"s0": 0.0, "s1": 100.0, "n": 2, "m": 0}, {"s0": 100.0, "s1": 300.0, "n": 1, "m": 1, "branch": {"side": "left"}}],
                "lane_lines": [line("a", -4.5), away]}
        self.assertIsNone(gore_barrier_specs(plan, 50.0))
        self.assertIsNone(gore_barrier_specs(plan, 110.0))      # the two roads are still side by side
        self.assertAlmostEqual(gore_barrier_specs(plan, 250.0)[0], -3.0 + 0.7)


class TestHandover(unittest.TestCase):
    def body(self):
        log = {}
        return log, NS(is_alive=True, set_simulate_physics=lambda v: None, get_location=lambda: Vec(0, 0), apply_control=lambda c: None,
                       set_target_velocity=lambda v: log.update(v=v), set_target_angular_velocity=lambda v: None, get_velocity=lambda: Vec())

    def test_a_reversing_car_keeps_going_backwards(self):
        log, car = self.body()
        contacts.release_kinematic_to_physics(car, (0.0, 0.0, 0.0, -3.0), carla_mod=FAKE)
        self.assertAlmostEqual(log["v"].x, -3.0)

    def test_the_push_of_a_car_that_was_moved_without_physics(self):
        log, car = self.body()
        _, hitter = self.body()
        contacts.release_kinematic_to_physics(car, (0.0, 0.0, 0.0, 0.0), hitter_actor=hitter, carla_mod=FAKE, hitter_vel=(10.0, 0.0))
        self.assertGreater(log["v"].x, 4.0)

    def test_cars_that_graze_each_other_do_not_spin(self):
        log, car = self.body()
        car.set_target_angular_velocity = lambda v: log.update(w=v.z)
        _, hitter = self.body()
        hitter.get_location = lambda: Vec(0.0, 2.1)
        contacts.release_kinematic_to_physics(car, (0.0, 0.0, 0.0, 25.0), hitter_actor=hitter, carla_mod=FAKE, hitter_vel=(25.5, -0.5))
        self.assertLess(abs(log.get("w", 0.0)), 10.0)
        self.assertGreater(log["v"].x, 24.0)
        contacts.release_kinematic_to_physics(car, (0.0, 0.0, 0.0, 0.0), hitter_actor=hitter, carla_mod=FAKE, hitter_vel=(15.0, 0.0))
        self.assertGreater(abs(log["w"]), 60.0)

    def test_after_a_hit_it_goes_on_as_it_was_measured(self):
        def drive(track, yaw=0.0, speed=25.0):
            car = NS(get_location=lambda: Vec(0.0, 0.0), get_velocity=lambda: Vec(speed), get_transform=lambda: NS(rotation=NS(yaw=yaw)))
            return contacts.back_on_track(car, track, 0.0, FAKE)
        on = lambda v, d=0.0: [[0.0, 0.0, d, 0.0, v], [2.0, 2.0 * v, d, 0.0, v]]
        self.assertEqual(drive(on(25.0)).brake, 0.0)
        self.assertGreater(drive(on(10.0)).brake, 0.5)              # it was seen to brake
        self.assertGreater(drive(on(25.0, -2.0)).steer, 0.0)        # y points the other way in CARLA: to the right
        self.assertIsNone(drive(on(25.0), yaw=90.0))                # it has spun

    def test_height_beside_the_road(self):
        hit = lambda z, label: NS(location=NS(z=z), label=label)
        world = NS(cast_ray=lambda a, b: [hit(2.5, "Car"), hit(0.4, "Terrain"), hit(0.1, "Roads")])
        self.assertEqual(contacts.ground_height(world, 0, 0, 1.0, FAKE), 0.4)
        self.assertEqual(contacts.ground_height(NS(cast_ray=lambda a, b: []), 0, 0, 1.0, FAKE), 1.0)


if __name__ == "__main__":
    unittest.main()
