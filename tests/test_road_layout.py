"""Stage 1: which roads join, leave or cross the ego road, from the answers of the local models and the paths of other cars."""
import json
import unittest
from pathlib import Path

from agents.stages.stage1_perception import road_layout, scene_spec

ANSWERS = json.loads((Path(__file__).parent / "fixtures" / "road_layout_answers.json").read_text(encoding="utf-8"))


def row(t, **yes):
    return {"t": float(t), **{k: 0.05 for k in road_layout.QUESTIONS}, **yes}


def drive(n, span=(), **yes):
    return [row(t, **(yes if t in span else {})) for t in range(n)]


def track(kind, pts):
    return {"kind": kind, "t": [0.2 * i for i in range(len(pts))], "s": [p[0] for p in pts], "d": [p[1] for p in pts]}


class Decide(unittest.TestCase):
    def test_answers_for_the_real_videos(self):
        seen = {v: [p["key"] for p in road_layout.decide(ANSWERS[v])[0]] for v in ANSWERS}
        self.assertEqual(seen, {"real1": [], "real2": [], "real3": ["junction"], "real4": [], "real5": ["bridge_above"],
                                "roundabout": ["roundabout"], "ten_lanes": []})

    def test_the_sign_gantry_is_asked_again_and_not_built(self):
        rows = ANSWERS["real1"]
        _, unclear = road_layout.decide(rows)
        self.assertIn("bridge_above", [k for _, k in unclear])
        rows, n = road_layout.settle(rows, unclear, lambda t: {k: False for k in road_layout.QUESTIONS})
        self.assertGreater(n, 0)
        places, unclear = road_layout.decide(rows)
        self.assertEqual(places, [])
        self.assertNotIn("bridge_above", [k for _, k in unclear])

    def test_a_single_frame_is_not_enough(self):
        self.assertEqual(road_layout.decide(drive(10, (4,), junction=0.7))[0], [])

    def test_unclear_answers_stay_unclear_without_the_chat_model(self):
        rows = drive(10, range(3, 7), junction=0.45)
        places, unclear = road_layout.decide(rows)
        self.assertEqual((places, [k for _, k in unclear]), ([], ["junction"]))
        self.assertEqual(road_layout.settle(rows, unclear, lambda t: {}), (rows, 0))

    def test_the_chat_model_settles_what_is_unclear(self):
        rows = drive(10, range(3, 7), junction=0.45, left=0.5)
        _, unclear = road_layout.decide(rows)
        rows, _ = road_layout.settle(rows, unclear, lambda t: {"junction": True, "left": True, "right": False, "ends": False})
        places, _ = road_layout.decide(rows)
        self.assertEqual([(p["key"], p["right"]) for p in places], [("junction", False)])


    def test_a_side_road_seen_once_counts(self):
        rows = drive(12, range(3, 8), junction=0.8, left=0.6, right=0.6)
        rows[6]["right"] = 0.7
        _, unclear = road_layout.decide(rows)
        self.assertEqual(sorted(k for _, k in unclear), ["left", "right"])
        t_left = dict((k, t) for t, k in unclear)["left"]
        right_once = lambda t: {"junction": True, "left": False, "right": t == t_left}
        place = road_layout.decide(road_layout.settle(rows, unclear, right_once)[0])[0][0]
        self.assertEqual((place["left"], place["right"]), (None, True))         # left: the models disagree

    def test_a_ramp_needs_two_moments(self):
        rows = drive(12, range(3, 8), leaves_right=0.8)
        _, unclear = road_layout.decide(rows)
        yes = {"leaves_right": True}
        once = road_layout.settle(rows, unclear, lambda t: yes if t == unclear[0][0] else {"leaves_right": False})[0]
        both = road_layout.settle(rows, unclear, lambda t: yes)[0]
        self.assertEqual(road_layout.decide(once)[0], [])
        self.assertEqual([p["key"] for p in road_layout.decide(both)[0]], ["leaves_right"])
        street = road_layout.settle(rows, unclear, lambda t: {"leaves_right": True, "junction": True})[0]
        places, left = road_layout.decide(street)
        self.assertEqual((places, [k for _, k in left]), ([], ["leaves_right"]))        # a side street is no exit


class Features(unittest.TestCase):
    def features(self, rows, **kw):
        places, _ = road_layout.decide(rows)
        return road_layout.features(places, 2, lambda t: 10.0 * t, **kw)

    def test_t_junction(self):
        f, unknown = self.features(drive(10, range(3, 7), junction=0.8, right=0.9))
        self.assertEqual([(x["kind"], x["through"], [a["angle_deg"] for a in x["arms"]]) for x in f], [("junction", True, [-90.0])])
        self.assertAlmostEqual(f[0]["at_m"], 10.0 * 7 + road_layout.OUT_OF_VIEW_M, delta=10.1)
        self.assertEqual(unknown, [])

    def test_a_junction_without_known_side_roads_is_listed_and_not_built(self):
        f, unknown = self.features(drive(10, range(3, 7), junction=0.8, left=0.5, right=0.5))
        self.assertEqual(f, [])
        self.assertEqual(len(unknown), 3)

    def test_the_junction_of_the_event_has_no_distance(self):
        rows = drive(10, range(3, 10), junction=0.8, left=0.9, right=0.9)
        self.assertIsNone(self.features(rows, t_event=7.0, event_crosses=True)[0][0]["at_m"])
        self.assertIsNotNone(self.features(rows, t_event=7.0, event_crosses=False)[0][0]["at_m"])

    def test_a_crossing_car_shows_the_roads_and_their_angle(self):
        skewed = track("crossing", [(40.0 + 0.6 * d, d) for d in range(24, -22, -3)])
        f, _ = self.features(drive(10, range(3, 7), junction=0.8), tracks=[skewed])
        arms = {a["angle_deg"] > 0: a for a in f[0]["arms"]}
        self.assertAlmostEqual(arms[True]["angle_deg"], 59.0, delta=3.0)
        self.assertAlmostEqual(arms[False]["angle_deg"], -121.0, delta=3.0)
        self.assertEqual(arms[True]["evidence"], "measured")

    def test_a_car_that_changes_lanes_is_no_side_road(self):
        self.assertEqual(road_layout.arms_from_tracks([track("same", [(5.0 * i, 0.5 * i) for i in range(8)])]), [])

    def test_what_is_found_is_a_valid_scene_description(self):
        rows = drive(20, range(2, 6), bridge_above=0.95)
        for i in range(10, 15):
            rows[i].update(roundabout=0.8, left=0.9, right=0.9)
        f, _ = self.features(rows)
        spec, _ = scene_spec.normalize({"road": {"features": f}})
        self.assertEqual([x["kind"] for x in spec["road"]["features"]], ["crossing_road", "roundabout"])
        self.assertFalse(scene_spec.at_junction(spec["road"]))


class Assumed(unittest.TestCase):
    def test_sizes_that_nothing_tells_are_named(self):
        rows = drive(10, range(3, 7), junction=0.8, left=0.9, right=0.9)
        tr = track("crossing", [(40.0 + 0.6 * d, d) for d in range(24, -3, -3)])            # one car from the left
        f, _ = road_layout.features(road_layout.decide(rows)[0], 2, lambda t: 10.0 * t, tracks=[tr])
        self.assertEqual({a["angle_deg"] > 0: a["assumed"] for a in f[0]["arms"]}, {True: ["lanes"], False: ["angle_deg", "lanes"]})
        said = road_layout.guesses(f)
        self.assertEqual(len(said), 2)
        self.assertIn("angle", said[1])
        road = scene_spec.normalize({"road": {"features": f}})[0]["road"]
        self.assertEqual(road["features"][0]["arms"][1]["assumed"], ["angle_deg", "lanes"])

    def test_a_bridge_takes_what_was_measured(self):
        p = {"key": "bridge_above", "t0": 1.0, "t1": 3.0, "to_end": False, "passed": 3.0}
        f, _ = road_layout.features([p], 2, lambda t: 10.0 * t)
        self.assertEqual((f[0]["at_m"], f[0]["angle_deg"], f[0]["assumed"]), (30.0, 90.0, ["at_m", "angle_deg", "height_m", "lanes"]))
        f, _ = road_layout.features([{**p, "view": {"t_under": 3.8, "angle_deg": 70.0, "height_m": None}}], 2, lambda t: 10.0 * t)
        self.assertEqual((f[0]["at_m"], f[0]["angle_deg"], f[0]["assumed"]), (38.0, 70.0, ["height_m", "lanes"]))

    def test_the_road_behind_the_wall_needs_a_wall_and_cars(self):
        wall, cars = {"median_wall": 0.9}, {"oncoming_behind": 0.9}
        self.assertIsNone(road_layout.opposite([row(t, **cars) for t in range(4)], 3))
        self.assertIsNone(road_layout.opposite([row(t, **wall) for t in range(4)], 3))
        once = [row(0, **wall, **cars)] + [row(t, **wall) for t in range(1, 4)]
        came, beside = ([{"kind": "oncoming", "d": [d, d, d]}] for d in (12.0, 3.5))
        self.assertEqual([bool(road_layout.opposite(once, 3, tr)) for tr in ((), came, beside)], [False, True, False])
        self.assertTrue(road_layout.divided([row(t, median_wall=v) for t, v in enumerate((0.66, 0.9, 0.64, 0.78))]))
        got = road_layout.opposite([row(t, **wall, **cars) for t in range(4)], 3)
        self.assertEqual((got["lanes"], got["assumed"]), (3, ["lanes", "gap_m"]))
        self.assertEqual(scene_spec.normalize({"road": {"one_way": True, "opposite": got}})[0]["road"]["opposite"], got)
        self.assertNotIn("opposite", scene_spec.normalize({"road": {"one_way": False, "opposite": got}})[0]["road"])


class LaneCount(unittest.TestCase):
    def check(self, counts, vx=480.0, says="C", **more):
        from agents.stages.stage1_perception.road_interpretation import doubt_lane_count
        prof = [{"d0": None, "d1": None, "n": n, "m": 0} for n in counts] if len(counts) > 1 else None
        spec = {"road": {"lanes_per_direction": counts[-1], "lane_profile": prof}, "ego": {"lane": "right"}}
        probs = {k: 0.02 for k in "ABCDEF"}
        probs[says] = 0.9
        doubt_lane_count(spec, {"camera": {"w": 960, "f": 600.0, "vx": vx}, **more}, {"lanes": "ABCDEF".index(says) + 1, "lane_probs": probs}, {"left_lane": 2, "right_lane": 2})
        return spec["road"]["lanes_per_direction"], spec["ego"].get("lane_index"), len(spec["road"].get("unknown") or [])

    def test_an_even_count_that_fits_the_frames_is_kept(self):
        self.assertEqual(self.check([5, 4, 3]), (3, None, 0))

    def test_a_count_that_goes_up_and_down_gives_way_to_the_frames(self):
        self.assertEqual(self.check([5, 3, 6, 3]), (3, 1, 1))

    def test_a_count_in_doubt_is_judged_by_its_largest_value(self):
        self.assertEqual(self.check([3, 4, 6], vx=948.0, says="B"), (2, 1, 1))

    def test_a_camera_that_looks_to_the_side(self):
        self.assertEqual(self.check([6], vx=900.0), (3, 1, 1))
        self.assertEqual(self.check([3], vx=900.0), (3, None, 1))               # both say the same: kept, the doubt is noted

    def test_a_disagreement_alone_is_noted_and_changes_nothing(self):
        self.assertEqual(self.check([6]), (6, None, 1))

    def test_lanes_counted_on_the_painted_lines_are_not_doubted(self):
        self.assertEqual(self.check([6], vx=900.0, paint={"split": {"s": 10.0}}), (6, None, 0))


class WideRoad(unittest.TestCase):
    def test_more_than_six_lanes(self):
        from unittest import mock
        from agents.stages.stage1_perception import road_probes
        for answer, lanes in (({"A": 0.2, "C": 0.7}, 8), ({"G": 1.0}, 12), (None, 6)):
            with mock.patch.object(road_probes, "_avg_choice", return_value=answer):
                self.assertEqual(road_probes.wide_road_lanes("v", [1.0]), lanes)


class Description(unittest.TestCase):
    def test_older_descriptions_are_converted(self):
        for old in ({"type": "crossroad"}, {"type": "T-junction"}, {"junction": True}):
            spec, _ = scene_spec.normalize({"road": {**old, "lanes_per_direction": 3, "traffic_signals": True}})
            self.assertTrue(scene_spec.at_junction(spec["road"]), old)
            self.assertNotIn("type", spec["road"])
        self.assertEqual(scene_spec.normalize({"road": {"type": "straight"}})[0]["road"]["features"], [])

    def test_both_copies_agree(self):
        from agents.stages.stage2_corner_case import scene_spec as two
        road = {"lanes_per_direction": 9, "features": [{"kind": "roundabout", "at_m": 50, "arms": [{"angle_deg": 80}]}, {"kind": "nonsense"},
                                                       {"kind": "exit", "side": "left"}, {"kind": "crossing_road", "height_m": 1.0}]}
        a, b = scene_spec.normalize({"road": road})[0], two.normalize({"road": road})[0]
        self.assertEqual(a, b)
        self.assertEqual([f["kind"] for f in a["road"]["features"]], ["roundabout", "exit"])
        self.assertEqual(a["road"]["lanes_per_direction"], 9)


if __name__ == "__main__":
    unittest.main()
