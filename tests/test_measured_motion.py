"""Stage 1: the measured motion of vehicles that do something odd is kept as it was measured."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.stages.stage1_perception import measured_motion as mm
from agents.stages.stage1_perception import scene_spec as spec1
from agents.stages.stage1_perception.actor_interpretation import apply_replay
from agents.stages.stage2_corner_case import scene_spec as spec2


def track(tid, s_of_t, d_of_t, t0=0.0, t1=6.0, ego_v=10.0, **kw):
    t = np.round(np.arange(t0, t1 + 1e-6, 0.1), 2)
    s, d = np.array([s_of_t(x) for x in t], dtype=float), np.array([d_of_t(x) for x in t], dtype=float)
    v = np.hypot(np.gradient(s, t), np.gradient(d, t))
    return {"id": tid, "type": "car", "color": None, "kind": "same", "t": list(t), "s": list(s), "d": list(d), "z": list(s - ego_v * t),
            "v": list(v), "first_t": t0, "last_t": t1, "n_obs": len(t), "elev_ratio": None,
            "frames": [{"t": float(a), "s": float(b), "d": float(c), "Z": float(b - ego_v * a), "clipped": False} for a, b, c in zip(t, s, d)], **kw}


def scene_spec(one_way=True, event=None, actors=()):
    return spec1.normalize({
        "road": {"lanes_per_direction": 3, "one_way": one_way}, "ego": {"speed_kmh": 36.0, "lane": "right", "behavior": "cruise"},
        "actors": list(actors), "event": event or {"type": "none"}, "duration_s": 10.0})[0]


class TestReversing(unittest.TestCase):
    def test_a_car_that_faces_away_and_comes_closer_reverses(self):
        tr = track(1, lambda t: 40.0 - 2.5 * t, lambda t: 0.0, ego_v=0.0, orientation_yaw_deg=0.0)
        (t0, t1), = mm.reversing_spans(tr)
        self.assertLess(t0, 0.6)
        self.assertGreater(t1, 5.4)

    def test_forwards_then_back_without_turning_round(self):
        tr = track(2, lambda t: 20.0 + 5.0 * min(t, 3.0) - 2.0 * max(t - 4.0, 0.0), lambda t: 3.5, t1=8.0, ego_v=0.0)
        (t0, t1), = mm.reversing_spans(tr)
        self.assertAlmostEqual(t0, 4.0, delta=0.6)
        self.assertGreater(t1, 7.4)

    def test_normal_traffic_does_not_reverse(self):
        for tr in (track(3, lambda t: 20.0 + 12.0 * t, lambda t: 0.0, orientation_yaw_deg=0.0),
                   track(4, lambda t: 90.0 - 12.0 * t, lambda t: 7.0, orientation_yaw_deg=180.0),
                   track(5, lambda t: 30.0, lambda t: 20.0 - 6.0 * t, orientation_yaw_deg=-90.0)):
            self.assertEqual(mm.reversing_spans(tr), [])

    def test_a_standing_car_that_creeps_with_the_error_of_the_ego_speed_does_not_reverse(self):
        tr = track(6, lambda t: 60.0 - 0.9 * t, lambda t: -3.0, ego_v=12.0, orientation_yaw_deg=0.0)
        self.assertEqual(mm.reversing_spans(tr), [])

    def test_a_wrong_label_does_not_make_fast_traffic_reverse(self):
        tr = track(7, lambda t: 20.0 + 18.0 * t, lambda t: 3.5, orientation_yaw_deg=180.0)
        self.assertEqual(mm.reversing_spans(tr), [])

    def test_an_oncoming_car_with_a_wrong_label_does_not_reverse(self):
        tr = track(8, lambda t: 50.0 - 5.0 * t, lambda t: 5.0, ego_v=0.0, orientation_yaw_deg=0.0)
        self.assertEqual(mm.reversing_spans(tr, ego_side=lambda d: d < 1.75), [])

    def test_a_car_that_is_pushed_after_the_crash_does_not_reverse(self):
        tr = track(9, lambda t: 20.0 + 5.0 * min(t, 3.0) - 2.0 * max(t - 4.0, 0.0), lambda t: 3.5, t1=8.0, ego_v=0.0)
        self.assertEqual(mm.reversing_spans(tr, until=3.8), [])


class TestReplayItems(unittest.TestCase):
    def replay(self, *tracks, **kw):
        spec = scene_spec(**kw)
        apply_replay(spec, {"tracks": list(tracks), "lane_samples": []}, None, log_fn=lambda m: None)
        return {r["id"]: r for r in spec2.normalize(spec1.normalize(spec)[0])[0]["replay"]}

    def test_a_reversing_car_is_handed_on_as_one(self):
        r = self.replay(track(1, lambda t: 40.0 - 2.5 * t, lambda t: 0.0, ego_v=0.0, orientation_yaw_deg=0.0, kind="oncoming"))["r1"]
        self.assertEqual(r["kind"], "same")                      # it is in a lane of the ego direction and faces that way
        self.assertEqual(len(r["reversing"]), 1)
        self.assertLess(r["path"][-1][1], r["path"][0][1] - 10.0)

    def test_a_wrong_way_driver_is_not_turned_into_a_parked_car(self):
        r = self.replay(track(1, lambda t: 120.0 - 12.0 * t, lambda t: 3.5, orientation_yaw_deg=180.0, kind="oncoming"))["r1"]
        self.assertEqual(r["kind"], "oncoming")
        self.assertTrue(r["wrong_way"])

    def test_a_standing_car_on_a_one_way_road_stays_parked(self):
        r = self.replay(track(1, lambda t: 60.0 - 0.9 * t, lambda t: 3.5, ego_v=12.0, orientation_yaw_deg=0.0, kind="oncoming"))["r1"]
        self.assertEqual(r["kind"], "parked")

    def test_the_error_of_the_path_is_handed_on(self):
        r = self.replay(track(1, lambda t: 20.0 + 12.0 * t, lambda t: 0.0))["r1"]
        self.assertLess(r["path_error_m"], 0.3)


class TestCrashVehiclePath(unittest.TestCase):
    def test_lane_changes_of_the_ego_car_are_taken_out_of_the_detections_too(self):
        from agents.stages.stage1_perception.road_interpretation import apply_paint
        tr = track(1, lambda t: 10.0 + 10.0 * t, lambda t: 0.0)
        offset = {"s": [0.0, 20.0, 60.0, 100.0], "e": [0.0, 0.0, -3.5, -3.5]}
        apply_paint(scene_spec(), {"paint": {"lane_changes": [{"s": 40.0, "lanes": -1}], "offset": offset}, "tracks": [tr]})
        self.assertAlmostEqual(tr["d"][-1], -3.5, delta=0.05)
        self.assertLess(mm.track_error(tr), 0.05)

    def test_the_measured_path_of_the_crash_vehicle_reaches_the_case(self):
        tr = track(7, lambda t: 5.0 + 12.0 * t, lambda t: 7.0 - 1.1 * t)
        spec = scene_spec(event={"type": "collision", "actor_id": "c1", "time_s": 6.0},
                          actors=[{"id": "c1", "type": "car", "relation": "ahead", "lane": "left", "speed_kmh": 40.0, "distance_m": 8.0,
                                   "behavior": "driving", "track_id": 7}])
        apply_replay(spec, {"tracks": [tr], "lane_samples": []}, 6.0, log_fn=lambda m: None)
        for norm in (spec1.normalize, spec2.normalize):
            spec = norm(spec)[0]
        m = spec["actors"][0]["measured"]
        self.assertEqual(spec["replay"], [])                     # and it is not there a second time
        self.assertAlmostEqual(m["path"][0][1], 5.0, delta=0.3)
        self.assertAlmostEqual(m["path"][-1][2], 0.4, delta=0.3)
        self.assertIsNotNone(m["path_error_m"])

    def test_both_vehicles_of_a_crash_between_others(self):
        a = track(3, lambda t: 30.0, lambda t: 12.0 - 2.5 * t, ego_v=0.0, kind="crossing")
        b = track(4, lambda t: -20.0 + 9.0 * t, lambda t: -3.5, ego_v=0.0)
        base = {"type": "car", "lane": "right", "speed_kmh": 30.0, "distance_m": 10.0, "behavior": "driving"}
        spec = scene_spec(one_way=False, event={"type": "collision", "actor_id": "c1", "actor2_id": "c2", "time_s": 5.5},
                          actors=[{**base, "id": "c1", "relation": "cross_left", "track_id": 3}, {**base, "id": "c2", "relation": "behind", "track_id": 4}])
        apply_replay(spec, {"tracks": [a, b], "lane_samples": []}, 5.5, log_fn=lambda m: None)
        for x, d1 in zip(spec["actors"], (-3.0, -3.5)):
            self.assertAlmostEqual(x["measured"]["path"][-1][2], d1, delta=0.4)

    def test_parts_of_one_vehicle_become_one_path(self):
        f = lambda t: 5.0 + 12.0 * t
        rows, err = mm.measured_path([track(1, f, lambda t: 7.0, t1=2.0), track(2, f, lambda t: 7.0, t0=3.0, t1=5.0)], 0.0)
        gap = [r for r in rows if 2.1 < r[0] < 2.9]
        self.assertGreaterEqual(len(gap), 3)
        self.assertTrue(all(abs(r[1] - f(r[0])) < 0.5 for r in gap))


if __name__ == "__main__":
    unittest.main()
