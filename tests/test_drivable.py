"""Vehicles on measured paths move like vehicles: no jumps in speed, no turning on the spot, no sliding sideways."""
import math
import random
import unittest

from agents.stages.stage4_imprint.drivable import drive
from agents.stages.stage4_imprint.lane_net import Way
from agents.stages.stage4_imprint.measured import _joined, without_false_start
from agents.stages.stage5_simulation.contacts import SteeredWheels, sample_kinematic_track, wheel_angles
from tests.test_measured_paths import CRASH, Scene, cutter

AXLE = 1.44                                                     # from the middle of a car to its rear axle


def track(fn, t_end=10.0, face=None, dt=0.2):
    """Kinematic track of points fn(t), facing the way it moves."""
    rows = []
    for i in range(int(round(t_end / dt)) + 1):
        t = round(dt * i, 2)
        (x0, y0), (x1, y1) = fn(t), fn(t + dt)
        h = face if face is not None else math.degrees(math.atan2(y1 - y0, x1 - x0)) if math.dist((x0, y0), (x1, y1)) > 0.05 else rows[-1][3] if rows else 0.0
        rows.append([t, x0, y0, h, math.dist((x0, y0), (x1, y1)) / dt])
    return rows


def motion(rows, dt=0.05):
    """(largest sideways speed of the rear axle, largest change of speed, largest yaw rate) as simulated."""
    n = int(round(rows[-1][0] / dt))
    p = [sample_kinematic_track(rows, dt * i) for i in range(n + 1)]
    rear = [(x - AXLE * math.cos(math.radians(h)), y - AXLE * math.sin(math.radians(h)), math.radians(h)) for x, y, h, _ in p]
    side = [abs(-(b[0] - a[0]) * math.sin(0.5 * (a[2] + b[2])) + (b[1] - a[1]) * math.cos(0.5 * (a[2] + b[2]))) / dt for a, b in zip(rear, rear[1:])]
    v = [math.dist(a[:2], b[:2]) / dt for a, b in zip(p, p[1:])]
    return max(side), max(abs(b - a) / dt for a, b in zip(v, v[1:])), max(abs((b[2] - a[2] + 180.0) % 360.0 - 180.0) / dt for a, b in zip(p, p[1:]))


def off(a, b, t0=0.0, t1=1e9):
    return max(math.dist(p[1:3], q[1:3]) for p, q in zip(a, b) if t0 <= p[0] <= t1)


class TestDrive(unittest.TestCase):
    def test_noise_in_the_measurement_is_not_driven(self):
        rnd = random.Random(1)
        noise = [(rnd.gauss(0.0, 0.25), rnd.gauss(0.0, 0.12)) for _ in range(60)]
        raw = track(lambda t: (10.0 * t + noise[int(round(t / 0.2))][0], noise[int(round(t / 0.2))][1]), face=0.0)
        rows = drive(raw, "car")
        side, acc, yaw = motion(rows)
        self.assertLess(side, 0.1)
        self.assertLess(acc, 4.0)
        self.assertLess(yaw, 8.0)
        self.assertLess(off(rows, [[0.2 * i, 2.0 * i, 0.0] for i in range(len(rows))]), 0.5)

    def test_a_slow_car_does_not_turn_on_the_spot(self):
        def way(t):                                             # 1 m/s, then across: the measured points make a sharp corner
            return (t, 0.0) if t < 4.0 else (4.0, 1.5 * (t - 4.0))
        rows = drive(track(way), "car")
        side, _, _ = motion(rows)
        self.assertLess(side, 0.12)
        self.assertLess(off(rows, track(way)), 1.2)
        self.assertGreater(rows[-1][3], 70.0)                   # and it does go across in the end
        for a, b in zip(rows, rows[1:]):                        # turning circle
            self.assertLessEqual(abs(math.radians(b[3] - a[3])), 0.26 * max(math.dist(a[1:3], b[1:3]), 0.02) + 0.01)

    def test_exact_where_it_matters(self):
        rnd = random.Random(2)
        noise = [rnd.gauss(0.0, 0.3) for _ in range(60)]
        raw = track(lambda t: (8.0 * t + noise[int(round(t / 0.2))], 0.0), face=0.0)
        raw = [r if abs(r[0] - 6.0) > 0.5 else [r[0], 8.0 * r[0], 0.0, 0.0, 8.0] for r in raw]
        rows = drive(raw, "car", exact=(5.5, 6.5))
        self.assertLess(off(rows, raw, 5.5, 6.5), 0.12)

    def test_a_standing_car_stands(self):
        def way(t):
            return (8.0 * t - 0.8 * t * t, 0.0) if t < 5.0 else (20.0, 0.0)
        rows = drive(track(way, face=0.0), "car")
        rest = [r for r in rows if r[0] >= 6.0]
        self.assertTrue(all(r[1:] == rest[0][1:] and r[4] == 0.0 for r in rest))
        self.assertAlmostEqual(rest[0][1], 20.0, delta=0.4)
        parked = track(lambda t: (3.0, 4.0), face=30.0)
        self.assertEqual(drive(parked, "car"), parked)

    def test_a_car_that_reverses_keeps_facing_the_same_way(self):
        raw = track(lambda t: (30.0 - 2.0 * t, 0.0), face=0.0)
        raw = [r[:4] + [-2.0] for r in raw]
        rows = drive(raw, "car")
        self.assertTrue(all(abs(r[3]) < 5.0 and r[4] < -1.0 for r in rows[1:-1]), rows)
        self.assertLess(off(rows, raw), 0.3)

    def test_a_curve_is_driven(self):
        raw = track(lambda t: (20.0 * math.sin(0.4 * t), 20.0 * (1.0 - math.cos(0.4 * t))))
        rows = drive(raw, "car")
        self.assertLess(off(rows, raw), 0.4)
        self.assertLess(motion(rows)[0], 0.12)


    def test_after_a_hit_it_goes_as_it_was_measured(self):
        raw = track(lambda t: (8.0 * t, 0.0) if t < 5.0 else (40.0, 3.0 * (t - 5.0)), face=0.0)     # pushed sideways
        rows = drive(raw, "car", exact=(3.5, 5.4), hit_s=5.0)
        self.assertLess(off(rows, raw, 0.0, 4.8), 0.3)
        self.assertLess(off(rows, raw, 6.4), 0.01)
        self.assertTrue(all(abs(r[3]) < 8.0 for r in rows))     # it does not steer to where it was pushed


class TestScenes(unittest.TestCase):
    def test_the_crash_stays_and_the_car_drives(self):
        rnd = random.Random(3)
        way = [[round(0.4 * i, 1), 8.0 + 4.0 * i + rnd.gauss(0.0, 0.3), 3.5 - (3.4 * max(0.0, min((0.4 * i - 4.0) / 2.0, 1.0))) + rnd.gauss(0.0, 0.1)]
               for i in range(16)]
        way = [[t, s - 0.35 * max(t - 3.0, 0.0) ** 2, d] for t, s, d in way]
        sc = Scene(actor=cutter(way), event=CRASH)
        rows = sc.track("c1")
        self.assertEqual(sc.plan["expect"]["type"], "collision")
        self.assertEqual(sc.conflicts(), [])
        before = [r for r in rows if r[0] <= sc.plan["expect"]["time_s"] - 0.4]
        side, acc, _ = motion(before)
        self.assertLess(side, 0.15)
        self.assertLess(acc, 8.0)
        self.assertLess(sc.off("c1", [p for p in way if p[0] <= 6.0]), 2.5)

    def test_a_false_start_is_dropped(self):
        seen = [(1.5, 62.4, 9.1), (2.0, 66.6, 7.9), (2.5, 68.1, 6.9), (3.0, 67.6, 6.0), (3.5, 65.3, 5.1), (4.0, 61.9, 4.6), (4.5, 58.4, 4.9), (4.8, 55.8, 5.1)]
        self.assertEqual(without_false_start(seen), seen[2:])
        turns = [(0.5 * i, 12.0 * math.sin(0.25 * i), 12.0 * (1.0 - math.cos(0.25 * i))) for i in range(14)]        # round a roundabout
        self.assertEqual(without_false_start(turns), turns)


    def test_who_comes_later_stops_behind_who_stands_at_the_end(self):
        """Both were last seen going the same way; nobody saw how they went on, and the road ends."""
        seen = lambda t0, s0: [[round(t0 + 0.5 * i, 1), s0 - 4.0 * i, 5.0] for i in range(5)]
        cars = [{"id": i, "type": "car", "kind": "oncoming", "speed_kmh": 28.8, "path_error_m": 0.3, "path": p}
                for i, p in (("r1", seen(0.0, 30.0)), ("r2", seen(1.5, 36.0)))]
        sc = Scene(cars, speed=0.0, one_way=False, lanes=1)
        self.assertEqual(sc.conflicts(), [])
        for c in cars:
            self.assertIn(c["id"], sc.plan["idmap"], sc.plan["notes"])
            self.assertLess(sc.off(c["id"], c["path"]), 0.5, sc.plan["notes"])

    def test_two_lanes_meet_the_seen_path_without_a_jump(self):
        way = Way([(0.0, 0.0), (50.0, 0.0)], ["a"])
        s, d, rest = _joined(way, 20.0, 0.4, 17.7, 1.0)         # the lane begins at 20, the car was seen before that
        self.assertAlmostEqual(s, 17.7)
        self.assertAlmostEqual(d, 1.0)
        self.assertLess(math.hypot(*rest), 1e-6)


class TestWheels(unittest.TestCase):
    class Actor:
        def __init__(self):
            self.pitch, self.steer, self.on = [], [], None
            wheel = type("W", (), {"wheel_radius": 35.0})
            self.get_physics_control = lambda: type("P", (), {"wheels": [wheel] * 4})
            self.bounding_box = type("B", (), {"extent": type("E", (), {"x": 2.4})})
            self.set_wheel_animation_override = lambda on: setattr(self, "on", on)
            self.set_wheel_pitch_angle = lambda w, a: self.pitch.append(a)
            self.set_wheel_steer_direction = lambda w, a: self.steer.append(a)

    CARLA = type("C", (), {"VehicleWheelLocation": type("L", (), {"FL_Wheel": 0, "FR_Wheel": 1, "BL_Wheel": 2, "BR_Wheel": 3})})

    def test_they_roll_as_far_as_the_car_goes_and_steer(self):
        actor = self.Actor()
        wheels = SteeredWheels(actor, self.CARLA)
        left = [[0.2 * i, 20.0 * math.sin(0.1 * i), 20.0 * (1 - math.cos(0.1 * i)), math.degrees(0.1 * i), 10.0] for i in range(20)]
        wheels.update(left, 1.0, 0.05)
        self.assertAlmostEqual(actor.pitch[-1], -math.degrees(0.5 / 0.35), delta=2.0)
        for i in range(21, 40):
            wheels.update(left, 0.05 * i, 0.05)
        self.assertAlmostEqual(actor.steer[-1], -math.degrees(math.atan(2.88 / 20.0)), delta=1.0)
        wheels.release()
        self.assertIs(actor.on, False)


class TestSampling(unittest.TestCase):
    def test_between_the_points_speed_and_direction_do_not_jump(self):
        rows = [[0.2 * i, 0.5 * 4.0 * (0.2 * i) ** 2, 0.0, 0.0, 0.8 * i] for i in range(20)]        # 4 m/s^2
        self.assertLess(motion(rows)[1], 6.0)

    def test_a_standing_car_does_not_creep_between_the_points(self):
        rows = [[0.0, 0.0, 0.0, 0.0, 5.0], [0.2, 1.0, 0.0, 0.0, 0.0], [0.4, 1.0, 0.0, 0.0, 0.0], [0.6, 1.0, 0.0, 0.0, 0.0]]
        self.assertEqual({sample_kinematic_track(rows, t)[0] for t in (0.2, 0.25, 0.3, 0.35, 0.4, 0.5)}, {1.0})

    def test_front_wheels_point_into_the_curve(self):
        left = [[0.2 * i, 20.0 * math.sin(0.1 * i), 20.0 * (1 - math.cos(0.1 * i)), math.degrees(0.1 * i), 10.0] for i in range(20)]
        steer = wheel_angles(left, 2.0, 2.9)
        self.assertAlmostEqual(steer, -math.degrees(math.atan(2.9 / 20.0)), delta=1.0)           # CARLA: right is positive
        self.assertAlmostEqual(wheel_angles([[0.0, 0, 0, 0, 5.0], [2.0, 10, 0, 0, 5.0]], 1.0, 2.9), 0.0)
        self.assertIsNone(wheel_angles([[0.0, 0, 0, 0, 0.0], [2.0, 0, 0, 0, 0.0]], 1.0, 2.9))    # standing: as they are


if __name__ == "__main__":
    unittest.main()
