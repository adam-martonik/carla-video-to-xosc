"""Cars that wait on a side road stand there, although their measured distance changes while the ego car comes closer."""
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agents.stages.stage1_perception import scene_spec
from agents.stages.stage1_perception.measured_motion import sightings_if_standing
from agents.stages.stage4_imprint.waiting import _choose_lane, _roll_out
from test_measured_paths import Scene

EGO_V = 10.0


def seen(place, t0=0.0, t1=3.0, scale=lambda t: 1.0, tid=1, vtype="car"):
    """The track of a vehicle: place(t) -> (s, d) is where it is, scale(t) how wrong its distance is measured."""
    frames = []
    for i in range(int(round((t1 - t0) / 0.1)) + 1):
        t = t0 + 0.1 * i
        s, d = place(t)
        z, x = (s - EGO_V * t) * scale(t), -d * scale(t)
        frames.append({"t": t, "Z": z, "X": x, "s": EGO_V * t + z, "d": -x})
    return {"id": tid, "type": vtype, "frames": frames}


def replayed(tr, kind="same"):
    f = tr["frames"]
    r = {"id": "r%d" % tr["id"], "type": tr["type"], "kind": kind, "path_error_m": 0.5, "speed": [],
         "path": [[round(q["t"], 2), q["s"], q["d"]] for q in f[::4]]}
    sights = sightings_if_standing(tr)
    if sights:
        r["may_stand"] = sights
    return r


CREEPS = lambda t: 0.75 + 0.06 * t              # the distance is too short, and less so the nearer it is


class TestSightings(unittest.TestCase):
    def test_a_standing_car_is_explained_by_one_place(self):
        tr = seen(lambda t: (55.0, -14.0), scale=CREEPS)
        f = tr["frames"]
        self.assertGreater(math.hypot(f[-1]["s"] - f[0]["s"], f[-1]["d"] - f[0]["d"]), 4.0)         # measured, it drives
        q = sightings_if_standing(tr)
        self.assertEqual(len(q[0]), 4)
        self.assertAlmostEqual(q[0][1], 0.0, places=2)                                              # s of the camera

    def test_one_that_drives_is_not(self):
        self.assertIsNone(sightings_if_standing(seen(lambda t: (45.0, 25.0 - 9.0 * t))))            # crosses
        self.assertIsNone(sightings_if_standing(seen(lambda t: (20.0 + 10.0 * t, 0.0), t1=5.0)))    # ahead, as fast as the ego car
        self.assertIsNone(sightings_if_standing(seen(lambda t: (60.0, 5.0), t1=0.1)))               # too short to tell

    def test_both_copies_of_the_format_hand_it_on(self):
        from agents.stages.stage2_corner_case import scene_spec as second
        r = replayed(seen(lambda t: (55.0, -14.0), scale=CREEPS))
        for m in (scene_spec, second):
            spec, err = m.normalize({"road": {}, "ego": {}, "replay": [r]})
            self.assertEqual(spec["replay"][0]["may_stand"], r["may_stand"], err)


class TestPlaces(unittest.TestCase):
    def scene(self, *replay):
        road = {"features": [dict(scene_spec.four_way(2), at_m=45.0)], "lanes_per_direction": 2, "one_way": False}
        return Scene(replay, road=road, speed=36.0, one_way=False)

    def lane_in(self):
        """(s, d) of a place 8 m in front of the junction on the road from the right, measured like a vehicle."""
        sc = self.scene()
        arm = next(a for a in sc.road.crossings()[0]["arms"] if a["angle_deg"] < 0.0)
        f = sc.road.net.frames[arm["in"][-1]]

        def at(u):
            s, d = sc.road.frame.to_sd(*f.to_xy(f.length - u))
            d0 = sc.road.frame.to_sd(sc.agents["v1"]["x"], sc.agents["v1"]["y"])[1]
            return s - sc.s_ego, d - d0
        return at, f.heading(f.length)

    def test_a_row_of_waiting_cars(self):
        at, heading = self.lane_in()
        cars = [seen(lambda t, u=u: at(u), scale=CREEPS, tid=i + 1) for i, u in enumerate((4.0, 11.0, 18.0))]
        again = seen(lambda t: at(11.0), t0=3.2, t1=4.0, scale=CREEPS, tid=9)                       # the second one, lost and found
        sc = self.scene(*[replayed(c) for c in cars + [again]])
        got = []
        for i, u in enumerate((4.0, 11.0, 18.0)):
            vid = sc.plan["idmap"]["r%d" % (i + 1)]
            a = sc.agents[vid]
            self.assertEqual(sc.plan["agents"][vid]["mode"], "static")
            self.assertAlmostEqual((a["heading"] - heading + 180.0) % 360.0 - 180.0, 0.0, delta=1.0)        # facing the junction
            s, d = sc.road.frame.to_sd(a["x"], a["y"])
            self.assertLess(math.dist((s - sc.s_ego, d), (at(u)[0], at(u)[1] + sc.road.frame.to_sd(sc.agents["v1"]["x"], sc.agents["v1"]["y"])[1])), 4.5)
            got.append(d)
        self.assertEqual(got, sorted(got, reverse=True))                                            # in the order in which they were seen
        self.assertNotIn("r9", sc.plan["idmap"])                                                    # no second copy of it
        self.assertEqual(sc.conflicts(), [])

    def test_a_car_that_comes_along_the_side_road_drives(self):
        at, _ = self.lane_in()
        tr = seen(lambda t: at(34.0 - 9.0 * t))
        r = replayed(tr, "crossing")
        r["may_stand"] = r.get("may_stand") or [[q["t"], q["s"] - q["Z"], q["s"], q["d"]] for q in tr["frames"][::4]]
        sc = self.scene(r)
        vid = sc.plan["idmap"].get("r1")
        self.assertTrue(vid is None or sc.plan["agents"][vid]["mode"] == "drive")
        self.assertFalse([n for n in sc.plan["notes"] if "waits" in n])

    def test_the_lane_with_more_room_beside_the_crash_when_the_distances_cannot_decide(self):
        sc = self.scene()
        lanes = next(a for a in sc.road.crossings()[0]["arms"] if a["angle_deg"] < 0.0)["in"]
        ends = {k: sc.road.net.frames[k].to_xy(sc.road.net.frames[k].length - 5.0) for k in lanes}
        a, b = lanes[0], lanes[1]
        row = lambda fa, fb: [({}, {a: (5.0, fa), b: (5.0, fb)})]
        for hit, free in ((a, b), (b, a)):
            poses = [ends[hit] + (0.0,)]
            self.assertEqual(_choose_lane(sc.road, row(0.10, 0.14), poses), free)
            self.assertEqual(_choose_lane(sc.road, row(0.14, 0.10), poses), free)
            self.assertEqual(_choose_lane(sc.road, row(0.10, 0.50), poses), a)                      # the distances decide
        self.assertEqual(_choose_lane(sc.road, row(0.14, 0.10), []), b)                             # no crash: the better fit

    def test_the_row_leaves_room_for_a_crash_vehicle_that_rolls_out(self):
        rows = [[0.2 * i, 2.0 * i, 0.0, 0.0, 10.0] for i in range(30)]
        ctx = SimpleNamespace(expect={"type": "collision", "time_s": 2.0, "actors": ["v1", "v2"]}, agents={"v1": {"type": "car"}, "v2": {"type": "suv"}},
                              plan_agents={"v1": {}, "v2": {"kinematic_track": rows}})
        got = _roll_out(ctx)
        self.assertAlmostEqual(got[0][0], 18.0, delta=2.1)                                          # from the impact ...
        self.assertAlmostEqual(got[-1][0] - got[0][0], 14.3, delta=2.0)                             # ... until it stands
        ctx.expect = {"type": "none", "actors": ["v1"]}
        self.assertEqual(_roll_out(ctx), [])

    def test_nobody_waits_where_no_side_road_was_seen(self):
        r = replayed(seen(lambda t: (55.0, -14.0), scale=CREEPS))
        sc = Scene([r], one_way=True)
        self.assertFalse([n for n in sc.plan["notes"] if "waits" in n])


if __name__ == "__main__":
    unittest.main()
