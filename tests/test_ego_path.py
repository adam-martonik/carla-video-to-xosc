"""Stage 1: the roundabout that shows in the path the ego car drove."""
import math
import unittest

from agents.stages.stage1_perception import ego_path, hud_ocr
from agents.stages.stage1_perception.road_layout import ring_feature


def drive(parts, v=6.0):
    """Path of a car at v m/s: [(metres, degrees to the left on the way)]."""
    heads, t, h = [], 0.0, 0.0
    for length, turn in parts:
        n = max(int(length / v / 0.1), 1)
        for _ in range(n):
            heads.append((t, h, True))
            t, h = t + 0.1, h + turn / n
    return ego_path.drive(heads, lambda q: v)


def rows(path, **at):
    """Answers every 0.5 s: a junction until the car has driven 60 m, and a road on the right where the path length is near `road`."""
    out = []
    for t, s, *_ in path[::5]:
        out.append({"t": t, "junction": 0.9 if s < 60.0 else 0.1, "leaves_right": 0.9 if abs(s - at.get("road", -99.0)) < 2.0 else 0.1,
                    "leaves_left": 0.1})
    return out


ARC = lambda r, deg: (math.radians(abs(deg)) * r, deg)
LEFT = [(60.0, 0.0), ARC(12.0, -50.0), ARC(17.0, 190.0), ARC(12.0, -40.0), (40.0, 0.0)]


class Ring(unittest.TestCase):
    def test_size_exit_and_the_road_passed(self):
        path = drive(LEFT)
        road = 60.0 + math.radians(50.0) * 12.0 + math.radians(50.0 + 5.0) * 17.0      # the car heads 5 deg left of its approach there
        got = ego_path.roundabout(path, rows(path, road=road))
        self.assertAlmostEqual(got["radius_m"], 17.0, delta=1.5)
        self.assertAlmostEqual(got["exit_deg"], 100.0, delta=5.0)
        self.assertEqual(len(got["passed"]), 1)
        self.assertAlmostEqual(got["passed"][0][0], -85.0, delta=12.0)
        self.assertFalse(got["clockwise"])
        self.assertGreater(got["exit_offset_m"], 5.0)

    def test_a_road_that_runs_along_the_ring_passes_its_middle(self):
        path = drive([(80.0, 0.0), ARC(17.0, 110.0), (40.0, 0.0)])
        got = ego_path.roundabout(path, rows(path))
        self.assertAlmostEqual(got["offset_m"], 17.0, delta=1.5)
        self.assertAlmostEqual(got["exit_offset_m"], 17.0, delta=1.5)

    def test_the_other_way_round_is_left_hand_traffic(self):
        path = drive([(a, -b) for a, b in LEFT])
        self.assertTrue(ego_path.roundabout(path, rows(path))["clockwise"])

    def test_turns_and_bends_are_no_roundabout(self):
        for parts in ([(60.0, 0.0), ARC(10.0, 90.0), (40.0, 0.0)], [(60.0, 0.0), ARC(120.0, 90.0), (40.0, 0.0)], [(150.0, 0.0)]):
            path = drive(parts)
            self.assertIsNone(ego_path.roundabout(path, rows(path)), parts)

    def test_without_roads_that_meet_it_is_a_bend(self):
        path = drive(LEFT)
        self.assertIsNone(ego_path.roundabout(path, [{**r, "junction": 0.2} for r in rows(path)]))

    def test_what_is_built(self):
        ring = {"radius_m": 17.4, "exit_deg": 113.0, "offset_m": 15.8, "exit_offset_m": 17.5, "passed": [(-64.0, 21.0)]}
        f = ring_feature(ring, 1, 90.0)
        self.assertEqual(([a["angle_deg"] for a in f["arms"]], f["ego_exit_deg"], f["through"]), ([-64.0, 113.0], 113.0, False))
        f = ring_feature({**ring, "exit_deg": 5.0}, 1, 90.0)
        self.assertEqual(([a["angle_deg"] for a in f["arms"]], "ego_exit_deg" in f, f["through"]), ([-64.0], False, True))

    def test_a_car_seen_from_inside_the_ring_is_placed_on_the_line_of_the_approach(self):
        path = drive(LEFT)
        ring = ego_path.roundabout(path, rows(path))
        self.assertEqual([round(v) for v in ego_path.in_approach_frame(path, ring, 5.0, 10.0, 2.0)], [40, 2])
        last = path[-1]
        s, d = ego_path.in_approach_frame(path, ring, last[0], 0.0, 0.0)
        self.assertAlmostEqual(s, last[2], delta=1.5)
        self.assertAlmostEqual(d, last[3], delta=1.5)


class PrintedSpeed(unittest.TestCase):
    def test_one_digit_behind_the_position(self):
        for text, mph in (("34.00318-81.303690MPH", 0), ("34.00318-81.303705MPH", 5), ("34.00318-81.3037014MPH", 14)):
            self.assertAlmostEqual(hud_ocr.parse_hud_speed(text)[0], mph * 1.609, places=2)


if __name__ == "__main__":
    unittest.main()
