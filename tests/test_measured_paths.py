"""Stage 4: crash vehicles and other cars drive where they were measured, also when that is not how one drives on a road."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents import scene_builder
from agents.stages.stage1_perception import scene_spec
from agents.stages.stage4_imprint.deconflict import check_plan_conflicts, pose_functions
from agents.stages.stage4_imprint.kinematics import arrival_times
from agents.stages.stage4_imprint.map_road import MapRoad
from agents.stages.stage4_imprint.measured import follow, hit_zones, inside_walls, to_xy, without_backing, zones_fit


def path(s, d, t0, t1, step=0.4):
    n = int(round((t1 - t0) / step))
    return [[round(t0 + step * i, 2), s(t0 + step * i), d(t0 + step * i)] for i in range(n + 1)]


class Scene:
    """A built scene and where everything is in it."""

    def __init__(self, replay=(), actor=None, event=None, speed=36.0, one_way=True, lane="right", lanes=3, road=None):
        spec, err = scene_spec.normalize({
            "road": road or {"lanes_per_direction": lanes, "one_way": one_way}, "ego": {"lane": lane, "speed_kmh": speed, "behavior": "cruise"},
            "actors": [actor] if actor else [], "event": event or {"type": "none"}, "replay": list(replay), "duration_s": 10.0})
        assert spec, err
        self.spec = spec
        with tempfile.TemporaryDirectory() as tmp:
            self.plan = scene_builder.build(spec, tmp, "m")
            self.map = json.loads((Path(tmp) / "m_map.json").read_text(encoding="utf-8"))
            objects = eval((Path(tmp) / "m_scene_obj.txt").read_text(encoding="utf-8").splitlines()[0])
        self.road = MapRoad(self.map)
        self.agents = {k: {"type": v["type"], "x": v["location"][0], "y": -v["location"][1], "heading": -v["rotation"][1]} for k, v in objects.items()}
        self.pose = pose_functions(self.agents, self.plan["agents"], self.road, self.plan["duration_s"] + 2.0)
        self.s_ego = self.road.frame.to_sd(self.agents["v1"]["x"], self.agents["v1"]["y"])[0]

    def off(self, rid, p):
        """Largest distance between the plan of a vehicle and its measured path."""
        f = self.pose[self.plan["idmap"][rid]]
        return max(math.dist(f(t)[:2], (x, y)) for t, x, y in to_xy(self.road, self.map["ego_lane"], self.s_ego, p))

    def track(self, rid):
        return self.plan["agents"][self.plan["idmap"][rid]]["kinematic_track"]

    def conflicts(self):
        return check_plan_conflicts(self.agents, self.plan["agents"], expect=self.plan["expect"], road=self.road, duration_s=self.plan["duration_s"])


def cutter(p, error=0.5):
    return {"id": "c1", "type": "car", "relation": "beside", "lane": "left", "speed_kmh": 36.0, "distance_m": 5.0, "behavior": "cutting_in",
            "measured": {"speed_kmh": 36.0, "overtake": False, "path": p, "path_error_m": error}}


CRASH = {"type": "collision", "actor_id": "c1", "time_s": 6.0}


class TestStanding(unittest.TestCase):
    def test_a_car_that_waits_stands(self):
        pts = [[float(i), 0.0] for i in range(60)]              # 5 m/s, standing from 4 to 10 s, then 5 m/s
        t = arrival_times(pts, [[0.0, 18.0], [3.0, 18.0], [4.0, 0.0], [10.0, 0.0], [11.0, 18.0], [30.0, 18.0]], 59)
        at = lambda q: max(i for i, v in enumerate(t) if v <= q)
        self.assertLessEqual(at(10.0) - at(5.0), 1)
        self.assertAlmostEqual(at(15.0) - at(11.5), 17, delta=2)


class TestBarriers(unittest.TestCase):
    ROAD = {"lanes_per_direction": 3, "one_way": True, "edge_right": "barrier", "edge_left": "barrier"}

    def beside(self, d, error):
        sc = Scene(road=self.ROAD)
        s = sc.s_ego + 20.0
        edge = sc.road.right_edge_d(s)
        line = [(0.5 * i,) + tuple(sc.road.frame.to_xy(s + 5.0 * i, edge - d)) for i in range(5)]
        out = inside_walls(sc.road, line, "car", error)
        return [edge - sc.road.frame.to_sd(x, y)[1] for _, x, y in out]

    def test_a_car_does_not_stand_in_the_barrier_because_of_the_error_of_its_measurement(self):
        for d in self.beside(2.9, 0.8):
            self.assertAlmostEqual(d, 3.0 - 0.95 - 0.2, delta=0.1)
        self.assertAlmostEqual(self.beside(1.0, 0.8)[0], 1.0, places=3)

    def test_a_car_that_was_clearly_beyond_the_barrier_stays_there(self):
        for d in self.beside(7.0, 0.8):
            self.assertAlmostEqual(d, 7.0, places=3)


class TestCrashVehicles(unittest.TestCase):
    def test_contact_happens_where_the_measured_path_meets_the_ego_car(self):
        p = path(lambda t: 10.0 * t + 4.0, lambda t: 3.5 - 3.0 * max(t - 4.8, 0.0) / 1.2, 1.0, 6.0)
        sc = Scene(actor=cutter(p), event=CRASH)
        self.assertLess(sc.off("c1", p), 0.3)
        self.assertEqual(sc.plan["expect"]["type"], "collision")
        self.assertAlmostEqual(sc.plan["expect"]["time_s"], 5.7, delta=0.6)
        self.assertNotIn("incomplete", sc.plan)

    def test_paths_that_stay_apart_are_not_bent_into_a_crash(self):
        p = path(lambda t: 10.0 * t + 25.0, lambda t: 3.5, 0.0, 6.0)
        sc = Scene(actor=cutter(p), event=CRASH)
        self.assertLess(sc.off("c1", p), 0.3)
        self.assertEqual(sc.plan["expect"]["type"], "none")
        self.assertIn("no contact is made up", sc.plan["incomplete"][0])

    def test_the_touch_is_at_the_moment_at_which_it_was_seen(self):
        # it crosses behind the ego car, measured 0.2 m too close (a touch on paper at 3.9 s), and draws level on its other side from 5 s on
        part = lambda t, a, b: min(max((t - a) / (b - a), 0.0), 1.0)
        p = path(lambda t: 10.0 * t - 4.6 * (1.0 - part(t, 5.0, 6.0)), lambda t: 3.5 - 5.6 * part(t, 3.4, 5.0) + 0.3 * part(t, 5.2, 6.2), 0.0, 8.0, 0.2)
        sc = Scene(actor=cutter(p, error=0.7), event=CRASH, lane="middle")
        self.assertEqual(sc.plan["expect"]["type"], "collision")
        self.assertGreaterEqual(sc.plan["expect"]["time_s"], 5.0)
        self.assertLess(sc.off("c1", p), 1.0)

    def test_a_vehicle_that_came_into_the_picture_from_the_side_was_not_in_front_before(self):
        # first seen beside the ego car, a little slower than it: at that speed it would have driven in front of the camera all the time
        p = path(lambda t: 10.0 * t + 4.0 - 1.5 * (t - 4.0), lambda t: 3.5 - 3.0 * max(t - 4.8, 0.0) / 1.2, 4.0, 6.0, 0.2)
        sc = Scene(actor=cutter(p), event=CRASH)
        x, y, _ = sc.pose[sc.plan["idmap"]["c1"]](0.0)
        self.assertLess(sc.road.frame.to_sd(x, y)[0] - sc.s_ego, 5.0)
        self.assertLess(sc.off("c1", p), 0.6)

    def test_a_gap_within_the_error_of_the_measurement_is_closed(self):
        p = path(lambda t: 10.0 * t + 1.0, lambda t: 3.5 - 1.0 * min(t / 6.0, 1.0), 0.0, 6.0)
        sc = Scene(actor=cutter(p, error=0.6), event=CRASH)
        self.assertEqual(sc.plan["expect"]["type"], "collision")
        self.assertLess(sc.off("c1", p), 1.8)

    def test_the_part_that_was_hit_decides_within_the_error_of_the_measurement(self):
        p = path(lambda t: 10.0 * t + 4.6, lambda t: 3.5 - 3.5 * max(t - 4.0, 0.0) / 2.0, 0.0, 6.0)
        event = {**CRASH, "contact_parts": {"ego": "left_side", "c1": "right_side"}}
        sc = Scene(actor=cutter(p, error=0.8), event=event)
        self.assertEqual(sc.plan["expect"]["type"], "collision")
        t, c1 = sc.plan["expect"]["time_s"], sc.plan["idmap"]["c1"]
        self.assertTrue(zones_fit(hit_zones(sc.pose["v1"](t), "car", sc.pose[c1](t), "car"), ("left_side", "right_side")))
        self.assertLess(sc.off("c1", p), 2.2)

    def test_a_path_of_unknown_quality_is_not_followed(self):
        a = cutter(path(lambda t: 10.0 * t + 25.0, lambda t: 3.5, 0.0, 6.0))
        del a["measured"]["path_error_m"]
        sc = Scene(actor=a, event=CRASH)
        self.assertEqual(sc.plan["expect"]["type"], "collision")
        self.assertNotIn("kinematic_track", sc.plan["agents"][sc.plan["idmap"]["c1"]])

    def test_the_ego_car_is_where_the_others_were_measured_from(self):
        sc = Scene(actor=cutter(path(lambda t: 10.0 * t + 25.0, lambda t: 3.5, 0.0, 6.0)), event=CRASH)
        x, y, _ = sc.pose["v1"](5.0)
        self.assertAlmostEqual(sc.road.frame.to_sd(x, y)[0] - sc.s_ego, 50.0, delta=0.3)


def third_party(standing_at=None, after=None):
    """The ego car stands; a car crosses in front of it, is hit by one that comes along the right lane, and a car stands ahead."""
    cross = path(lambda t: 6.3, lambda t: 6.0 - 1.6 * t, 0.0, 6.4)
    actors = [{"id": "c1", "type": "car", "relation": "cross_left", "lane": "same", "distance_m": 6.3, "speed_kmh": 6.0, "behavior": "crossing",
               "measured": {"speed_kmh": 6.0, "overtake": False, "path": cross, "path_error_m": 0.3}},
              {"id": "c2", "type": "car", "relation": "behind", "lane": "right", "distance_m": 10.0, "speed_kmh": 50.0, "behavior": "driving"}]
    if after:
        actors[1]["measured"] = {"speed_kmh": 50.0, "overtake": False, "path": after, "path_error_m": 0.4}
    if standing_at:
        actors.append({"id": "b1", "type": "car", "relation": "ahead", "lane": "same", "distance_m": standing_at, "speed_kmh": 0.0,
                       "behavior": "stopped", "track_id": 5})
    spec, err = scene_spec.normalize({
        "road": {"lanes_per_direction": 2, "one_way": False}, "ego": {"lane": "left", "speed_kmh": 0.0, "behavior": "stopped"}, "actors": actors,
        "event": {"type": "collision", "actor_id": "c1", "actor2_id": "c2", "time_s": 6.0}, "replay": [], "duration_s": 11.0})
    assert spec, err
    with tempfile.TemporaryDirectory() as tmp:
        plan = scene_builder.build(spec, tmp, "m")
        road = MapRoad(json.loads((Path(tmp) / "m_map.json").read_text(encoding="utf-8")))
        ob = eval((Path(tmp) / "m_scene_obj.txt").read_text(encoding="utf-8").splitlines()[0])
    s_of = lambda v: road.frame.to_sd(ob[v]["location"][0], -ob[v]["location"][1])[0]
    return plan, road, {k: s_of(v) - s_of("v1") for k, v in plan["idmap"].items() if v in ob}, s_of("v1")


class TestStandingAndUnseen(unittest.TestCase):
    def test_a_car_that_stands_ahead_stands_where_it_was_seen(self):
        self.assertAlmostEqual(third_party(standing_at=10.5)[2]["b1"], 10.5, delta=0.6)

    def test_it_does_not_stand_in_the_way_of_the_crossing_car(self):
        at = third_party(standing_at=7.0)[2]["b1"]
        self.assertGreater(at, 6.3 + 0.9 + 2.2)
        self.assertLess(at, 11.5)

    def test_a_car_seen_standing_at_the_crash_had_braked(self):
        fast = third_party()[0]
        rest = third_party(after=path(lambda t: 3.0, lambda t: -3.5, 6.4, 10.4))
        speed = lambda plan: next(r[4] for r in plan["agents"][plan["idmap"]["c2"]]["kinematic_track"] if r[0] >= plan["expect"]["time_s"])
        self.assertGreater(speed(fast), 12.0)
        self.assertLess(speed(rest[0]), 7.0)
        rows = rest[0]["agents"][rest[0]["idmap"]["c2"]]["kinematic_track"]
        self.assertAlmostEqual(rest[1].frame.to_sd(*rows[-1][1:3])[0] - rest[3], 3.0, delta=2.5)
        self.assertGreater(max(r[4] for r in rows), 13.0)


class TestRoadside(unittest.TestCase):
    """A vehicle that hits a barrier, with nobody else involved."""
    ROAD = {"lanes_per_direction": 2, "one_way": True, "edge_right": "barrier", "edge_left": "barrier"}
    EVENT = {"type": "collision", "with": "roadside", "actor_id": "c1", "time_s": 6.0}

    def scene(self, reach, error=0.5, event=EVENT, **kw):
        """The vehicle goes from the ego car's lane (the right one) `reach` m to the right between 4 and 6 s."""
        p = path(lambda t: 10.0 * t + 25.0, lambda t: -reach * min(max(t - 4.0, 0.0) / 2.0, 1.0), 0.0, 7.0)
        a = cutter(p, error)
        a.update(relation="ahead", lane="same", distance_m=25.0, behavior="driving", **kw)
        return Scene(actor=a, event=event, lanes=2, road=self.ROAD), p

    def test_it_hits_the_barrier_that_its_path_leads_to(self):
        sc, p = self.scene(4.1)                                 # the barrier is 1.75 + 3.0 + 0.3 m from the middle of the lane
        ex = sc.plan["expect"]
        self.assertEqual((ex["type"], ex["with"], ex["actors"]), ("collision", "roadside", [sc.plan["idmap"]["c1"]]))
        self.assertAlmostEqual(ex["time_s"], 6.0, delta=0.6)
        self.assertLess(sc.off("c1", p), 0.6)
        self.assertNotIn("incomplete", sc.plan)

    def test_it_is_not_bent_into_the_barrier(self):
        sc, p = self.scene(0.5)
        self.assertEqual(sc.plan["expect"]["type"], "none")
        self.assertIn("no contact is made up", sc.plan["incomplete"][0])
        self.assertLess(sc.off("c1", p), 0.5)

    def test_without_a_path_no_crash_is_made_up(self):
        a = cutter([])
        a.update(relation="ahead", lane="same", behavior="driving", measured={"speed_kmh": 36.0})
        sc = Scene(actor=a, event=self.EVENT, lanes=2, road=self.ROAD)
        self.assertEqual(sc.plan["expect"]["type"], "none")
        self.assertIn("no contact is made up", sc.plan["incomplete"][0])

    def test_the_ego_car_is_not_the_other_one(self):
        sc, _ = self.scene(4.1)
        self.assertNotIn("v1", sc.plan["expect"]["actors"])


class TestOddMotion(unittest.TestCase):
    def replay(self, rid, p, kind="same", **kw):
        return {"id": rid, "type": "car", "kind": kind, "path": p, "speed": [], "path_error_m": 0.4, **kw}

    def test_a_car_that_leaves_the_road_drives_over_the_grass(self):
        p = path(lambda t: 30.0 + 9.0 * t, lambda t: -1.7 * max(t - 1.0, 0.0), 0.0, 6.0)      # right edge of the road is at -1.75
        sc = Scene([self.replay("r1", p)])
        self.assertLess(sc.off("r1", p), 0.5)
        x, y, _ = sc.pose[sc.plan["idmap"]["r1"]](6.0)
        self.assertGreater(abs(sc.road.frame.to_sd(x, y)[1]), 3 * 3.5 + 5.0)
        self.assertLess(abs(sc.track("r1")[-1][4]), 0.5)                                       # and it stops there

    def test_a_car_that_creeps_does_not_turn_round(self):
        # it stops, seems to go 3.5 m back while it stands (and 0.3 m aside), and drives on
        s = [0, 5, 10, 14, 17, 18.5, 18.2, 17.2, 16, 15, 15.2, 17, 20, 25, 30]
        txy = [(0.5 * i, float(v), 0.1 * min(max(i - 5, 0), 3)) for i, v in enumerate(s)]
        out = without_backing(txy)
        self.assertTrue(all(b[1] - a[1] > -0.1 for a, b in zip(out, out[1:])))
        self.assertLess(max(math.dist(a[1:], b[1:]) for a, b in zip(txy, out)), 2.5)
        sc = Scene()
        x0, y0 = sc.road.frame.to_xy(sc.s_ego, 0.0)
        rows = follow(sc.road, [(t, x0 + x, y0 + y) for t, x, y in txy], 7.0)
        self.assertTrue(all(abs(r[3]) < 30.0 for r in rows))

    def test_a_turn_round_stays_one(self):
        turn = [(0.5 * i, 8.0 * math.sin(0.3 * i), 8.0 - 8.0 * math.cos(0.3 * i)) for i in range(12)]
        self.assertEqual(without_backing(turn), turn)
        there_and_back = [(0.5 * i, 20.0 - abs(20.0 - 4.0 * i), 0.4 * i) for i in range(11)]
        self.assertEqual(without_backing(there_and_back), there_and_back)

    def test_a_car_last_seen_beside_the_lanes_of_a_junction_does_not_stop_there(self):
        sc = Scene(road={"lanes_per_direction": 1, "one_way": False, "junction": {"type": "crossroad", "distance_m": 45.0}})
        j = next(y for y in (sc.road.net.lanes[a]["line"][-1] for a in sc.road.net.frames if sc.road.net.G.out_degree(a) > 1))
        s, edge = sc.road.frame.to_sd(*j[:2])[0] - 12.0, sc.road.right_edge_d(sc.s_ego + 10.0)
        txy = [(0.5 * i,) + tuple(sc.road.frame.to_xy(s + 4.0 * i, edge - 4.0)) for i in range(5)]
        for joins, still in ((True, False), (False, True)):
            rows = follow(sc.road, txy, 10.0, joins=joins)
            self.assertEqual(abs(rows[-1][4]) < 0.5, still)
        rows = follow(sc.road, txy, 10.0, joins=True)
        self.assertGreater(sc.road.frame.to_sd(*rows[-1][1:3])[1], edge)            # back on the road
        self.assertLess(max(math.dist(a[1:3], b[1:3]) for a, b in zip(rows, rows[1:])), 2.5)

    def test_a_path_that_was_seen_badly_from_far_away_stays_on_the_road(self):
        p = path(lambda t: 60.0 + 10.0 * t, lambda t: -1.0 * max(t - 1.0, 0.0), 0.0, 6.0)
        sc = Scene([self.replay("r1", p, path_error_m=2.8)])
        for t in (0.0, 3.0, 6.0):
            x, y, _ = sc.pose[sc.plan["idmap"]["r1"]](t)
            s, d = sc.road.frame.to_sd(x, y)
            self.assertGreater(d, sc.road.right_edge_d(s) + 0.5)

    def test_a_colour_is_one_the_simulator_takes(self):
        sc = Scene([self.replay("r1", path(lambda t: 30.0 + 9.0 * t, lambda t: 3.5, 0.0, 6.0), color="silver")])
        self.assertRegex(sc.plan["agents"][sc.plan["idmap"]["r1"]]["color"], r"^\d+,\d+,\d+$")

    def test_a_reversing_car_faces_forwards_and_goes_backwards(self):
        p = path(lambda t: 60.0 - 2.5 * t, lambda t: 3.5, 0.0, 6.0)
        sc = Scene([self.replay("r1", p, reversing=[[0.0, 6.0]])], speed=10.0)
        self.assertLess(sc.off("r1", p), 0.5)
        rows = [r for r in sc.track("r1") if 1.0 < r[0] < 5.5]
        ahead = sc.road.lane_heading(sc.s_ego + 50.0)
        self.assertTrue(all(abs((r[3] - ahead + 180.0) % 360.0 - 180.0) < 10.0 for r in rows), rows)
        self.assertTrue(all(abs(r[4] + 2.5) < 0.3 for r in rows), rows)

    def test_two_lanes_in_one_go(self):
        p = path(lambda t: 25.0 + 12.0 * t, lambda t: 7.0 * min(max(t - 1.0, 0.0) / 3.0, 1.0), 0.0, 6.0)
        sc = Scene([self.replay("r1", p)])
        self.assertLess(sc.off("r1", p), 2.0)

    def test_unseen_stretches_do_not_run_into_others(self):
        a = self.replay("r1", path(lambda t: 20.0 + 10.0 * t, lambda t: 3.5, 0.0, 3.0))
        b = self.replay("r2", path(lambda t: 20.0 + 8.0 * t, lambda t: 3.5, 4.0, 8.0))         # straight back it would start inside the first one
        sc = Scene([a, b])
        self.assertEqual(sc.conflicts(), [])
        for r in (a, b):
            self.assertLess(sc.off(r["id"], r["path"]), 1.5)

    def test_everyone_is_there_from_the_start_to_the_end(self):
        sc = Scene([self.replay("r1", path(lambda t: 24.0 + 10.0 * t, lambda t: 3.5, 3.0, 6.0))])
        rows = sc.track("r1")
        self.assertEqual(rows[0][0], 0.0)
        self.assertGreaterEqual(rows[-1][0], sc.plan["duration_s"] + 2.9)
        self.assertLess(max(math.dist(a[1:3], b[1:3]) for a, b in zip(rows, rows[1:])), 3.0)

    def test_a_car_on_a_road_nobody_saw_is_left_out_and_reported(self):
        sc = Scene([self.replay("r1", path(lambda t: 24.0 + 10.0 * t, lambda t: -30.0, 0.0, 6.0))])
        self.assertNotIn("r1", sc.plan["idmap"])
        self.assertTrue(any(n.startswith("r1:") for n in sc.plan["notes"]))


if __name__ == "__main__":
    unittest.main()
