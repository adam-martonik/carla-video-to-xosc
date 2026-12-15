"""Stage 1: lane changes and splits from painted lines, bridges and divided roads from the answers of the decision model."""
import unittest

import numpy as np

from agents.stages.stage1_perception import paint_map as pm
from agents.stages.stage1_perception import road_interpretation as ri
from agents.stages.stage1_perception import road_layout as rl

W = 3.5


def draw(lines, length=260.0):
    """A map from [(d(s), dashed, s0, s1)], with the noise of a real one."""
    rng = np.random.default_rng(1)
    p = np.clip(rng.normal(0.0, 0.03, (int(length / pm.DS), int(2 * pm.HALF_M / pm.DD) + 1)), 0.0, 1.0)
    for d, dashed, s0, s1 in lines:
        for i in range(p.shape[0]):
            s = i * pm.DS
            j = int(round((d(s) + pm.HALF_M) / pm.DD))
            if s0 <= s <= s1 and 2 <= j < p.shape[1] - 2 and not (dashed and s % 12.0 > 4.0):
                p[i, j - 1:j + 2] = 0.7
    return p, 0.0


def ease(s, at, over=50.0):
    return float(np.clip((s - at) / over + 0.5, 0.0, 1.0))


def road(shift=lambda s: 0.0, lanes=(1, 1), **nose):
    """Lines of a road with lanes[0] lanes left and lanes[1] right of the ego car's, which is `shift` to the left of where it began."""
    out = [(lambda s, q=q: (lanes[0] + 0.5 - q) * W - shift(s), 0 < q < sum(lanes) + 1, 0.0, 260.0) for q in range(sum(lanes) + 2)]
    return out


class Lines(unittest.TestCase):
    def test_keeping_the_lane(self):
        r = pm.read(draw(road()))
        self.assertEqual((r["lane_changes"], r["split"], r["offset"]["e"]), ([], None, []))
        self.assertAlmostEqual(r["lane_w"], W, delta=0.15)

    def test_swaying_in_the_lane_is_no_lane_change(self):
        self.assertEqual(pm.read(draw(road(lambda s: 0.6 * np.sin(s / 20.0))))["lane_changes"], [])

    def test_lane_changes_to_both_sides(self):
        for sign in (1, -1):
            r = pm.read(draw(road(lambda s: sign * W * ease(s, 120.0))))
            self.assertEqual([c["lanes"] for c in r["lane_changes"]], [sign])
            self.assertAlmostEqual(r["lane_changes"][0]["s"], 120.0, delta=6.0)
            self.assertAlmostEqual(r["offset"]["e"][-1], sign * W, delta=0.3)

    def test_a_split(self):
        # three lanes; the right one leaves behind 100 m, the ego car in the middle goes straight on
        apart = lambda s: 8.0 * max(s - 100.0, 0.0) / 100.0
        lines = [(lambda s: 1.5 * W, False, 0, 260), (lambda s: 0.5 * W, True, 0, 260), (lambda s: -0.5 * W, False, 0, 200),
                 (lambda s: -0.5 * W - apart(s), False, 108, 200), (lambda s: -1.5 * W - apart(s), False, 0, 180)]
        r = pm.read(draw(lines))
        self.assertIsNotNone(r["split"])
        self.assertEqual((r["split"]["ego_side"], r["split"]["lanes_left"], r["split"]["lanes_right"]), ("left", 2, 1))
        self.assertAlmostEqual(r["split"]["s"], 112.0, delta=12.0)

    def test_an_added_lane_is_no_split(self):
        wider = lambda s: W * float(np.clip((s - 100.0) / 50.0, 0.0, 1.0))
        lines = road()[:-1] + [(lambda s: -1.5 * W, True, 100, 260), (lambda s: -1.5 * W - wider(s), False, 0, 260)]
        self.assertIsNone(pm.read(draw(lines))["split"])

    def test_no_map_without_a_usable_camera(self):
        class Cam:
            w, vx = 960, 948.0
        vo = {"t": list(np.arange(0, 10, 0.1)), "yaw_rate": [0.0] * 100, "confidence": 1.0, "moving_frac": 1.0}
        self.assertIsNone(pm.build("none.mp4", Cam, [(0.0, 20.0), (10.0, 20.0)], 0.0, 10.0, 0.0, 400, vo))
        self.assertIsNone(pm.read(None))


class Applied(unittest.TestCase):
    def test_the_road_is_not_bent_by_lane_changes(self):
        paint = pm.read(draw(road(lambda s: -W * ease(s, 120.0), lanes=(0, 2))))
        spec = {"road": {"centerline": [[float(x), -W * ease(x, 120.0)] for x in range(0, 260, 2)], "lanes_per_direction": 3}, "ego": {"lane_index": 0}}
        scene = {"paint": paint, "tracks": [{"s": [20.0, 200.0], "d": [0.0, W], "t": [0.0, 1.0]}]}
        ri.apply_paint(spec, scene)
        y = [p[1] for p in spec["road"]["centerline"]]
        self.assertLess(max(y) - min(y), 0.5)
        self.assertEqual([c["lanes"] for c in spec["ego"]["lane_changes"]], [-1])
        self.assertAlmostEqual(scene["tracks"][0]["d"][0], 0.0, delta=0.2)      # a car that stayed in the first lane still does
        self.assertAlmostEqual(scene["tracks"][0]["d"][1], 0.0, delta=0.4)

    def test_the_curve_of_the_road_stays(self):
        a = np.linspace(0.0, 1.0, 150)                                          # 300 m with a radius of 300 m
        line = np.c_[300.0 * np.sin(a), 300.0 * (np.cos(a) - 1.0)]
        self.assertLess(np.max(np.hypot(*(ri._steady(line) - line).T)), 2.5)
        wiggle = line + np.c_[np.zeros(150), 0.4 * np.sin(np.arange(150) / 3.0)]
        h = np.unwrap(np.arctan2(*np.diff(ri._steady(wiggle), axis=0).T[::-1]))
        self.assertTrue(np.all(np.diff(h) < 1e-3))                              # it bends one way only

    def test_nothing_found_changes_nothing(self):
        spec = {"road": {"centerline": [[0.0, 0.0], [50.0, 0.0]], "lane_profile": ["as it was"]}, "ego": {"lane_index": 1}}
        before = repr(spec)
        ri.apply_paint(spec, {"paint": pm.read(draw(road())), "tracks": []})
        ri.apply_paint(spec, {"paint": None})
        self.assertEqual(repr(spec), before)


def row(t, **v):
    base = {k: 0.05 for k in list(rl.QUESTIONS) + list(rl.DETAILS)}
    return {"t": t, **base, **v}


class Bridges(unittest.TestCase):
    def test_two_bridges_in_one_stretch(self):
        rows = [row(1.0, bridge_above=0.95, under=0.8, over_us=0.9), row(3.0, bridge_above=0.95, over_us=0.8, over_left=0.4, over_right=0.4)]
        rows[0]["passed_under"] = 2.2
        rows += [row(t, bridge_above=0.95, under=0.6, over_us=0.55, over_left=0.85, over_right=0.4) for t in (5.0, 7.0, 9.0, 11.0)] + [row(13.0), row(15.0)]
        found, unknown = rl.features(rl.decide(rows)[0], 2, lambda t: 10.0 * t)
        self.assertEqual([(f["kind"], f["at_m"], f.get("crosses")) for f in found], [("crossing_road", 22.0, None), ("crossing_road", 98.0, "left")])
        self.assertEqual(unknown, [])

    def test_answers_from_before_these_questions(self):
        rows = [{"t": t, **{k: (0.95 if k == "bridge_above" and t < 6 else 0.05) for k in rl.QUESTIONS}} for t in range(0, 12, 2)]
        found, _ = rl.features(rl.decide(rows)[0], 2, lambda t: 10.0 * t)
        self.assertEqual([(f["at_m"], "crosses" in f) for f in found], [(28.0, False)])

    def test_divided(self):
        self.assertTrue(rl.divided([row(0, median_wall=0.75), row(1, median_wall=0.9)]))
        self.assertFalse(rl.divided([row(0, median_wall=0.9), row(1), row(2, median_wall=0.9)]))
        self.assertFalse(rl.divided(None))


if __name__ == "__main__":
    unittest.main()
