"""Any road: every kind of road and mixes of them are built, driven on, and never changed to suit the crash."""
import ast
import copy
import json
import math
import os
import tempfile
import unittest
from pathlib import Path

from agents.stages.stage2_corner_case.run import analyse_case
from agents.stages.stage3_map.run import build_map
from agents.stages.stage4_imprint.deconflict import _sample_actor_poses
from agents.stages.stage4_imprint.map_road import MapRoad
from agents.stages.stage4_imprint.run import imprint

ID = "s"


def arm(angle, lanes=1, away=1):
    return {"angle_deg": angle, "lanes": lanes, "lanes_opposite": away}


def junction(at, arms, through=True, signals=False):
    return {"kind": "junction", "at_m": at, "arms": arms, "through": through, "signals": signals}


def roundabout(at, arms, through=True, radius=18, lanes=1):
    return {"kind": "roundabout", "at_m": at, "arms": arms, "through": through, "radius_m": radius, "lanes": lanes}


def ramp(kind, at, side="right", rise=0.0):
    return {"kind": kind, "at_m": at, "side": side, "lanes": 1, "length_m": 80.0, "rise_m": rise}


def crossing(at, height, angle=90, **more):
    return {"kind": "crossing_road", "at_m": at, "angle_deg": angle, "height_m": height, "lanes": 2, "lanes_opposite": 2, **more}


CURVE = [[150 * math.sin(i / 60), 150 - 150 * math.cos(i / 60)] for i in range(130)]
ROADS = {
    "t_right": ({"lanes_per_direction": 2}, [junction(60, [arm(-90)])], "cruise"),
    "t_end": ({"lanes_per_direction": 1}, [junction(60, [arm(90), arm(-90)], through=False)], "turn_left"),
    "y_skew": ({"lanes_per_direction": 1}, [junction(70, [arm(40)])], "cruise"),
    "x_skew_asym": ({"lanes_per_direction": 3}, [junction(60, [arm(70, 1, 2), arm(-110, 2, 1)], signals=True)], "cruise"),
    "five_way": ({"lanes_per_direction": 1}, [junction(60, [arm(90), arm(-90), arm(-45)])], "cruise"),
    "roundabout": ({"lanes_per_direction": 1}, [roundabout(70, [arm(90), arm(-90)])], "cruise"),
    "roundabout_2_lanes_left": ({"lanes_per_direction": 2}, [roundabout(70, [arm(90), arm(-90)], radius=22, lanes=2)], "turn_left"),
    "on_ramp": ({"lanes_per_direction": 3, "one_way": True}, [ramp("on_ramp", 60)], "cruise"),
    "on_ramp_and_exit": ({"lanes_per_direction": 3, "one_way": True}, [ramp("on_ramp", 60), ramp("exit", 200, rise=6.0)], "cruise"),
    "overpass": ({"lanes_per_direction": 4}, [crossing(80, 6.0)], "cruise"),
    "ego_on_bridge": ({"lanes_per_direction": 2}, [crossing(80, -6.0, 70)], "cruise"),
    "roundabout_under_flyover": ({"lanes_per_direction": 1}, [roundabout(80, [arm(90), arm(-90)]), crossing(80, 7.0, 20)], "cruise"),
    "ten_lanes": ({"lanes_per_direction": 10, "one_way": True}, [], "cruise"),
    "two_junctions_on_a_curve": ({"lanes_per_direction": 1, "centerline": CURVE},
                                 [junction(60, [arm(90)]), junction(130, [arm(-90), arm(90)], signals=True)], "cruise"),
    # data/5.mp4 written down by hand: under a bridge, then the ego car takes a ramp that climbs beside a second bridge
    "ramp_beside_bridge": ({"lanes_per_direction": 5, "one_way": True, "elevation_profile": [[0, 0], [190, 0], [330, 6], [500, 8]],
                            "lane_profile": [{"d0": None, "d1": 185.0, "n": 5, "m": 0},
                                             {"d0": 185.0, "d1": None, "n": 2, "m": 3, "branch": {"side": "left", "rise_m": -7.0}}]},
                           [crossing(60, 6.0), crossing(330, 1.0 + 4.0, crosses="left")], "cruise"),
    "two_way_split": ({"lanes_per_direction": 4, "lane_profile": [{"d0": None, "d1": 100.0, "n": 4, "m": 0},
                                                                   {"d0": 100.0, "d1": None, "n": 2, "m": 2, "branch": {"side": "left", "rise_m": 0.0}}]},
                      [crossing(60, 6.0)], "cruise"),
    "distance_unknown": ({"lanes_per_direction": 2}, [junction(None, [arm(90), arm(-90)])], "cruise"),
}


def actor(aid, relation, behavior="driving", lane="same", distance=20.0, speed=30.0, kind="car"):
    return {"id": aid, "type": kind, "relation": relation, "lane": lane, "distance_m": distance, "behavior": behavior, "speed_kmh": speed,
            "color": None}


CRASHES = {
    "none": ([], None, None),
    "from_left": ([actor("c1", "cross_left", "crossing")], "c1", None),
    "from_right": ([actor("c1", "cross_right", "crossing")], "c1", None),
    "oncoming_turns_left": ([actor("c1", "oncoming", "turning_left", speed=20.0)], "c1", None),
    "cut_in": ([actor("c1", "beside", "cutting_in", "left", 5.0, 45.0)], "c1", None),
    "rear_end": ([actor("c1", "ahead", "braking", "same", 25.0, 30.0)], "c1", None),
    "two_others_crossing": ([actor("c1", "cross_left", "crossing"), actor("c2", "behind", lane="right", distance=10.0, speed=40.0)], "c1", "c2"),
    "two_others_rear_end": ([actor("c1", "ahead", "driving", distance=15.0, speed=50.0), actor("c2", "ahead", "stopped", distance=45.0, speed=0.0)], "c1", "c2"),
    "two_others_side_by_side": ([actor("c1", "ahead", "driving", "left", speed=40.0), actor("c2", "ahead", "driving", "right", speed=40.0)], "c1", "c2"),
}


def spec_for(road, crash="none", replay=()):
    base, features, behavior = ROADS[road]
    actors, a1, a2 = copy.deepcopy(CRASHES[crash])
    return {"road": {"traffic_signals": False, "one_way": False, "edge_right": "open", "edge_left": "open",
                     "centerline": None, "lane_profile": None, **copy.deepcopy(base), "features": copy.deepcopy(features)},
            "ego": {"type": "car", "lane": "right", "lane_index": None, "speed_kmh": 36.0, "behavior": behavior, "color": None, "speed_profile": None},
            "actors": actors, "replay": list(replay), "traffic": {},
            "event": {"type": "collision" if a1 else "none", "actor_id": a1, "actor2_id": a2, "time_s": 6.0, "description": ""}}


def build(spec, out):
    Path(out, ID + "_spec.json").write_text(json.dumps(spec), encoding="utf-8")
    analyse_case(out, ID)
    road_map = build_map(out, ID)
    plan = imprint(out, ID)
    objects = ast.literal_eval(Path(out, ID + "_scene_obj.txt").read_text().split("\n{}")[0])
    agents = {k: {"type": o["type"], "x": o["location"][0], "y": -o["location"][1], "heading": -o["rotation"][1]} for k, o in objects.items()}
    return road_map, plan, agents


def net_body(out):
    return Path(out, ID + ".net.xml").read_text(encoding="utf-8").split("-->")[-1]


class EveryRoad(unittest.TestCase):
    def test_lanes_connect_and_the_ego_way_is_continuous(self):
        for name in ROADS:
            with self.subTest(road=name), tempfile.TemporaryDirectory() as out:
                road_map, plan, agents = build(spec_for(name), out)
                road = MapRoad(road_map)
                features = ROADS[name][1]
                crossings = [f for f in features if f["kind"] in ("junction", "roundabout")]
                if crossings:
                    self.assertTrue(road.crossings())
                for jn in road.crossings():
                    for a in jn["arms"]:
                        for lane in a["in"]:
                            self.assertTrue(road.net.G.out_degree(lane), "%s leads nowhere" % lane)
                for k in road.lanes_at(5.0):
                    way = road.lane_way(k)
                    step = max(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(way.pts, way.pts[1:])) if road.bent else 0.0
                    turn = max(abs((way.heading(s + 1.0) - way.heading(s) + 180) % 360 - 180) for s in range(1, int(way.length) - 2))
                    self.assertLess(turn, 45.0, "lane %d has a kink" % k)
                    self.assertLess(step, 160.0)
                self.assertNotIn("incomplete", plan)
                self.assertFalse([n for n in plan["notes"] if "left out" in n], plan["notes"])

    def test_vehicles_start_on_lanes_and_the_crash_happens_where_the_ways_meet(self):
        for name in ROADS:
            for crash in CRASHES:
                with self.subTest(road=name, crash=crash), tempfile.TemporaryDirectory() as out:
                    road_map, plan, agents = build(spec_for(name, crash), out)
                    road = MapRoad(road_map)
                    beside = any("comes from beside the road" in n for n in plan["notes"]) or not road.crossings()
                    for vid, a in agents.items():
                        if beside and crash in ("from_left", "from_right", "two_others_crossing", "oncoming_turns_left"):
                            continue
                        hit = road.net.nearest(a["x"], a["y"], a["heading"], 12.0)
                        self.assertIsNotNone(hit, vid)
                        self.assertLess(abs(hit[2]), 0.8, "%s starts %.1f m beside its lane" % (vid, hit[2]))
                    ex = plan["expect"]
                    if plan.get("incomplete"):
                        self.assertEqual(ex["type"], "none" if CRASHES[crash][2] else ex["type"])
                        continue
                    if ex["type"] != "collision" or crash in ("cut_in", "rear_end"):      # these two react to the live ego car
                        continue
                    grid = [round(0.1 * i, 2) for i in range(150)]
                    poses = _sample_actor_poses(agents, plan["agents"], road, grid)
                    a, b = (poses[v] for v in ex["actors"])
                    near = min((math.hypot(p[0] - q[0], p[1] - q[1]), t) for p, q, t in zip(a, b, grid) if abs(t - ex["time_s"]) <= 1.5)
                    self.assertLess(near[0], 5.2, "%s, they pass each other" % (ex,))

    def test_the_crash_never_changes_the_road(self):
        for name in ROADS:
            bodies = set()
            for crash in CRASHES:
                with tempfile.TemporaryDirectory() as out:
                    spec = spec_for(name, crash)
                    Path(out, ID + "_spec.json").write_text(json.dumps(spec), encoding="utf-8")
                    analyse_case(out, ID)
                    case = json.loads(Path(out, ID + "_case.json").read_text())
                    case["ego_start_s"] = 15.0              # the length of road behind the ego car may differ, the road may not
                    Path(out, ID + "_case.json").write_text(json.dumps(case), encoding="utf-8")
                    build_map(out, ID)
                    bodies.add(net_body(out))
            with self.subTest(road=name):
                self.assertEqual(len(bodies), 1)

    def test_a_ramp_taken_by_the_ego_car(self):
        with tempfile.TemporaryDirectory() as out:
            spec = spec_for("ramp_beside_bridge", "from_left")
            spec["ego"].update(speed_kmh=90.0, lane_index=0, lane_changes=[{"at_m": 70, "lanes": -1}, {"at_m": 110, "lanes": -1}, {"at_m": 160, "lanes": -1}])
            spec["event"]["time_s"] = 8.0
            road_map, plan, agents = build(spec, out)
            road = MapRoad(road_map)
            s0 = road.start_s
            self.assertAlmostEqual(road.frame.to_sd(agents["v1"]["x"], agents["v1"]["y"])[0], s0, delta=0.5)
            # it starts on the left-most lane and is on the left lane of the ramp after the split
            line = [road.frame.to_sd(x, y) for x, y in plan["agents"]["v1"]["polyline"]]
            d = lambda s: min(line, key=lambda p: abs(p[0] - s0 - s))[1]
            self.assertAlmostEqual(d(0), -0.5 * road.W, delta=0.2)
            self.assertAlmostEqual(d(250), -3.5 * road.W, delta=0.2)
            # the crash is where it was measured, 8 s in, behind the split
            self.assertEqual(plan["expect"]["time_s"], 8.0)
            self.assertAlmostEqual(road.frame.to_sd(agents["v2"]["x"], agents["v2"]["y"])[0], s0 + 200.0, delta=1.0)
            lanes = {}
            for ln in road_map["lanes"]:
                lanes.setdefault(ln["road"].lstrip("-"), []).append(ln)
            z = lambda r, s: min(((abs(road.frame.to_sd(*p[:2])[0] - s0 - s), p[2]) for ln in lanes[r] for p in ln["line"]))[1]
            self.assertGreater(z("main2", 360), 5.0)                # the ramp climbs, the highway stays where it is
            for s in (200, 250, 330, 360):
                self.assertLess(z("branch", s), 0.2)
            for r in ("main1", "main2", "branch"):                  # level around the split: see _height in stage 3
                for ln in lanes[r]:
                    near = [p[2] for p in ln["line"] if abs(road.frame.to_sd(*p[:2])[0] - s0 - 185.0) < 11.0]
                    self.assertLess(max(near) - min(near), 0.03, r)
            over, beside = (set(), set())
            for name, hits in (("over1", over), ("j1_arm1", beside)):
                for ln in lanes[name]:
                    hits.update(1 if road.frame.to_sd(*p[:2])[1] > -3 * road.W else -1 for p in ln["line"])
            self.assertEqual((over, beside), ({1, -1}, {1}))         # the second bridge crosses only the highway ...
            ramp = z("main2", 330)
            self.assertTrue(all(abs(p[2] - ramp) < 0.5 for ln in lanes["j1_arm1"] for p in ln["line"]))     # ... and leads to the ramp
            ends = [c["to"].rsplit("_", 1)[0] for ln in lanes["j1_arm1"] for c in ln["next"]]
            self.assertIn("main3", ends)

    def test_a_bridge_at_another_height_than_the_ego_road_does_not_meet_it(self):
        for height, z_want in ((10.0, 10.4), (5.0, None)):
            spec = spec_for("ramp_beside_bridge")
            spec["road"]["features"][1].update(height_m=height, angle_deg=120)
            with tempfile.TemporaryDirectory() as out:
                road_map, _, _ = build(spec, out)
            ids = {ln["road"].lstrip("-") for ln in road_map["lanes"]}
            self.assertEqual("over2" in ids, z_want is not None)
            if z_want is not None:                                  # its height counts from the highway, which stays level while the ramp climbs
                zs = [p[2] for ln in road_map["lanes"] if ln["road"].lstrip("-") == "over2" for p in ln["line"]]
                self.assertAlmostEqual(sum(zs) / len(zs), z_want, delta=0.6)

    def test_a_ramp_that_reaches_the_height_behind_the_bridge_meets_it_there(self):
        spec = spec_for("ramp_beside_bridge")
        spec["road"]["features"][1].update(at_m=255.0, height_m=7.0, angle_deg=95, reach_m=55.0)
        spec["road"]["elevation_profile"] = [[0, 0], [185, 0], [272.5, 7], [420, 7]]
        with tempfile.TemporaryDirectory() as out:
            road_map, _, _ = build(spec, out)
        road = MapRoad(road_map)
        lanes = {}
        for ln in road_map["lanes"]:
            lanes.setdefault(ln["road"].lstrip("-"), []).append(ln)
        self.assertIn("j1_arm1", lanes)
        self.assertTrue(any("j1_arm1" in n["to"] for ln in lanes["main2"] for n in ln["next"]))
        sd = [road.frame.to_sd(*p[:2]) + (p[2],) for ln in lanes["j1_arm1"] for p in ln["line"]]
        z0 = max(p[2] for ln in lanes["main1"] for p in ln["line"])
        self.assertTrue(all(abs(z - z0 - 7.0) < 0.5 for _, _, z in sd))
        (span,) = road_map["road_plan"]["open_spans"]
        away = [road.frame.to_sd(x, y)[1] for x, y, _ in span["line"]]
        self.assertEqual(span["road"], "j1_arm1")
        self.assertTrue(5.0 < min(away) < 15.0 and 50.0 < max(away) < 60.0, (min(away), max(away)))
        far = [s - road.start_s for s, d, _ in sd if d > 150.0]     # the bridge itself stands where it was measured
        self.assertAlmostEqual(sum(far) / len(far), 255.0, delta=25.0)
        ramp = max(lanes["main2"][0]["line"], key=lambda p: p[2])
        steep = [(b[2] - a[2]) / max(math.dist(a[:2], b[:2]), 0.1) for a, b in zip(lanes["main2"][0]["line"], lanes["main2"][0]["line"][1:]) if math.dist(a[:2], b[:2]) > 2.0]
        self.assertLess(max(steep), 0.11)
        self.assertGreater(ramp[2] - z0, 6.0)

    def test_a_bridge_behind_the_event_is_no_junction_of_the_case(self):
        spec = spec_for("ramp_beside_bridge")
        with tempfile.TemporaryDirectory() as out:
            road_map, plan, _ = build(spec, out)
        j = [j for j in road_map["junctions"] if j["id"] == "j1"]
        self.assertEqual([x["crossing"] for x in j], [False])

    def test_the_oncoming_lanes_stay_with_the_left_road(self):
        with tempfile.TemporaryDirectory() as out:
            road_map, _, _ = build(spec_for("two_way_split"), out)
            roads = {ln["road"] for ln in road_map["lanes"]}
            self.assertIn("-branch", roads)
            self.assertNotIn("-main2", roads)
            self.assertIsNotNone(MapRoad(road_map).split)

    def test_the_road_behind_the_wall_stays_beside_the_road_on_the_left(self):
        for name, others in (("ten_lanes", ["main1"]), ("ramp_beside_bridge", ["main1", "branch"])):
            spec = spec_for(name)
            spec["road"]["opposite"] = {"lanes": 3, "gap_m": 7.0}
            with tempfile.TemporaryDirectory() as out:
                road_map, _, _ = build(spec, out)
            road = MapRoad(road_map)
            behind = [ln for ln in road_map["lanes"] if ln["road"] == "behind"]
            self.assertEqual(len(behind), 3, name)
            self.assertFalse(any(ln["next"] for ln in behind))
            near = [ln for ln in road_map["lanes"] if ln["road"] in others]
            from shapely.geometry import LineString
            gap = min(LineString([p[:2] for p in a["line"]]).distance(LineString([p[:2] for p in b["line"]])) for a in behind for b in near)
            self.assertAlmostEqual(gap, 7.0 + road.W, delta=0.6, msg=name)
            (x0, y0), (x1, y1) = behind[0]["line"][0][:2], behind[0]["line"][-1][:2]
            (u0, v0), (u1, v1) = near[0]["line"][0][:2], near[0]["line"][-1][:2]
            self.assertLess((x1 - x0) * (u1 - u0) + (y1 - y0) * (v1 - v0), 0.0)            # it leads the other way

    def test_an_oncoming_car_drives_on_the_road_behind_the_wall(self):
        for name in ("ten_lanes", "ramp_beside_bridge"):
            seen = [{"id": "r1", "type": "car", "kind": "oncoming", "path": [[0.2 * i, 70.0 - 2.0 * i, 12.0] for i in range(8)], "speed_kmh": 36.0},
                    {"id": "r2", "type": "car", "kind": "crossing", "path": [[0.0, 99.0, 10.2], [0.3, 102.0, 13.6]], "speed_kmh": 58.0}]
            spec = spec_for(name, replay=seen)
            spec["ego"]["lane_index"] = 0
            spec["road"]["opposite"] = {"lanes": 3, "gap_m": 7.0}
            with tempfile.TemporaryDirectory() as out:
                road_map, plan, agents = build(spec, out)
            vid = next((v for v, p in plan["agents"].items() if p.get("replay") == "r1"), None)
            self.assertIsNotNone(vid, (name, plan["notes"]))
            self.assertNotIn("r2", [p.get("replay") for p in plan["agents"].values()])             # not left standing on a lane
            net = MapRoad(road_map).net
            lane = net.nearest(agents[vid]["x"], agents[vid]["y"], agents[vid]["heading"], 1.0)
            self.assertEqual(next(ln["road"] for ln in road_map["lanes"] if ln["id"] == lane[0]), "behind")

    def test_the_ego_car_drives_in_its_lane_also_without_a_lane_profile(self):
        for index, lane in ((0, 2), (1, 1), (2, 0), (None, 0)):                 # counted from the left; on the map from the right
            spec = spec_for("ten_lanes")
            spec["road"]["lanes_per_direction"], spec["ego"]["lane_index"] = 3, index
            with tempfile.TemporaryDirectory() as out:
                self.assertEqual(build(spec, out)[0]["ego_lane"], lane)

    def test_a_roundabout_without_a_road_straight_on(self):
        for profile in (None, [{"d0": None, "d1": 30.0, "n": 1, "m": 1}, {"d0": 30.0, "d1": None, "n": 2, "m": 0}]):
            spec = spec_for("roundabout")
            spec["road"].update(lanes_per_direction=2 if profile else 1, lane_profile=profile)
            spec["road"]["features"] = [{**roundabout(90, [arm(-64), arm(113)], through=False, radius=15.6), "ego_exit_deg": 113.0}]
            spec["ego"]["speed_kmh"], spec["duration_s"] = 22.0, 31.0
            with tempfile.TemporaryDirectory() as out:
                _, plan, _ = build(spec, out)
            line = plan["agents"]["v1"]["polyline"]
            turned = lambda a, b: math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
            self.assertAlmostEqual((turned(*line[-9:-7]) - turned(*line[:2])) % 360.0, 113.0, delta=3.0)
            self.assertGreater(plan["duration_s"], 30.0)

    def test_a_car_seen_for_long_waits_where_it_waited(self):
        wait = [[float(t), 20.0 + 5.0 * min(t, 5) + 5.0 * max(t - 12, 0), 0.0] for t in range(20)]
        spec = spec_for("roundabout", replay=[{"id": "r1", "type": "car", "kind": "same", "path": wait, "speed": []}])
        spec["road"]["features"][0]["at_m"], spec["duration_s"], spec["ego"]["speed_kmh"] = 120, 25.0, 5.0
        with tempfile.TemporaryDirectory() as out:
            _, plan, _ = build(spec, out)
        track = next(p["kinematic_track"] for p in plan["agents"].values() if p.get("replay") == "r1")
        at = {round(q[0], 1): q for q in track}
        self.assertLess(math.hypot(at[7.0][1] - at[10.0][1], at[7.0][2] - at[10.0][2]), 1.5)

    def test_roads_that_meet_the_ring_beside_its_middle(self):
        driven = {}
        for off in (0.0, 14.0):
            spec = spec_for("roundabout")
            ring = roundabout(90, [arm(-64), {**arm(113), "offset_m": off}], through=False, radius=15.6)
            spec["road"]["features"] = [{**ring, "ego_exit_deg": 113.0, "offset_m": off}]
            spec["ego"]["speed_kmh"], spec["duration_s"] = 22.0, 31.0
            with tempfile.TemporaryDirectory() as out:
                road_map, plan, _ = build(spec, out)
            line = plan["agents"]["v1"]["polyline"]
            near = [(x, y) for x, y in line]
            heads = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(near, near[1:])]
            driven[off] = math.degrees(sum(max(math.remainder(b - a, 2 * math.pi), 0.0) for a, b in zip(heads, heads[1:])))
            self.assertEqual(sum(1 for ln in road_map["lanes"] if ln["ring"]), 3)
        self.assertGreater(driven[0.0], 220.0)                  # all the way round the middle
        self.assertLess(driven[14.0], 180.0)                    # along the side of it

    def test_the_car_in_front_stays_in_front_without_a_crash(self):
        close = [[float(t), 4.0 + 5.8 * t, 0.0] for t in range(12)]             # measured too close, and a little too slow
        spec = spec_for("roundabout", replay=[{"id": "r1", "type": "car", "kind": "same", "path": close, "speed": []}])
        spec["ego"]["speed_kmh"], spec["duration_s"] = 22.0, 20.0
        with tempfile.TemporaryDirectory() as out:
            _, plan, _ = build(spec, out)
        self.assertIn("r1", [p.get("replay") for p in plan["agents"].values()], plan["notes"])

    def test_a_long_wait_does_not_hide_where_a_car_goes(self):
        from agents.stages.stage4_imprint import replay_net
        class Straight:
            def along(self, x, y): return x
            def xy(self, s): return s, 0.0
            frame = property(lambda self: type("F", (), {"to_sd": staticmethod(lambda x, y: (x, y))}))
        turn = [(20.0 + i, 2.0 * i) for i in range(10)]
        self.assertAlmostEqual(replay_net._fit(Straight(), [(20.0, 0.0)] * 200 + turn)[0], replay_net._fit(Straight(), turn)[0], places=3)

    def test_a_car_that_goes_round_the_ring_is_not_sent_out_at_the_first_exit(self):
        # it waits, then drives along the ring to the far side, which lies beyond the end of the ego car's road
        seen = [[float(t), 60.0, 0.0] for t in range(12)] + [[12.0, 75.0, 0.0], [13.0, 84.0, 2.0], [14.0, 95.0, 6.0], [15.0, 104.0, 14.0], [16.0, 105.0, 24.0], [17.0, 102.0, 32.0]]
        spec = spec_for("roundabout", replay=[{"id": "r1", "type": "car", "kind": "turning", "path": seen, "speed": []}])
        ring = roundabout(90, [arm(-64), {**arm(113), "offset_m": 14.0}], through=False, radius=15.6)
        spec["road"]["features"] = [{**ring, "ego_exit_deg": 113.0, "offset_m": 14.0}]
        spec["ego"]["speed_kmh"], spec["duration_s"] = 5.0, 25.0
        with tempfile.TemporaryDirectory() as out:
            _, plan, _ = build(spec, out)
        got = next((p for p in plan["agents"].values() if p.get("replay") == "r1"), {})
        self.assertIn("kinematic_track", got, plan["notes"])
        track = got["kinematic_track"]
        self.assertAlmostEqual((track[-1][3] - track[0][3] + 180.0) % 360.0 - 180.0, 113.0, delta=12.0)

    def test_the_ego_car_can_keep_its_speed_round_the_ring(self):
        spec = spec_for("roundabout")
        ring = roundabout(90, [arm(-64), {**arm(113), "offset_m": 15.8}], through=False, radius=15.6)
        spec["road"]["features"] = [{**ring, "ego_exit_deg": 113.0, "offset_m": 14.1}]
        spec["ego"]["speed_kmh"], spec["duration_s"] = 22.0, 31.0
        with tempfile.TemporaryDirectory() as out:
            _, plan, _ = build(spec, out)
        line = plan["agents"]["v1"]["polyline"]
        for a, b, c in zip(line, line[1:], line[2:]):
            turn = abs(math.remainder(math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(b[1] - a[1], b[0] - a[0]), 2 * math.pi))
            self.assertLess(turn / max(math.dist(a, b), 0.5), 1.0 / 11.0)

    def test_a_car_seen_to_drive_where_no_road_is_does_not_stand_on_one(self):
        away = [[float(t), 20.0 + 5.0 * t, 5.0 + 6.0 * t] for t in range(8)]
        spec = spec_for("roundabout", replay=[{"id": "r1", "type": "car", "kind": "same", "path": away, "speed": []}])
        with tempfile.TemporaryDirectory() as out:
            _, plan, _ = build(spec, out)
        self.assertNotIn("r1", [p.get("replay") for p in plan["agents"].values()])

    def test_a_measured_speed_is_driven_as_measured_when_nothing_happens(self):
        for crash, avoid in (("none", False), ("near_miss", True)):
            spec = spec_for("roundabout")
            spec["ego"]["speed_profile"] = [[0.0, 40.0], [10.0, 20.0]]
            spec["event"]["type"] = crash
            with tempfile.TemporaryDirectory() as out:
                _, plan, _ = build(spec, out)
            self.assertEqual(plan["agents"]["v1"]["avoid"], avoid, crash)

    def test_roads_at_different_heights_do_not_meet(self):
        with tempfile.TemporaryDirectory() as out:
            road_map, _, _ = build(spec_for("roundabout_under_flyover"), out)
            road = MapRoad(road_map)
            over = [ln for ln in road_map["lanes"] if ln["road"].lstrip("-").startswith("over")]
            self.assertTrue(over and all(p[2] > 5.0 for ln in over for p in ln["line"]))
            from agents.stages.stage4_imprint.lane_net import meet
            self.assertIsNone(meet(road.lane_way(0), road.net.way(over[0]["id"])))

    def test_measured_cars_follow_the_roads_they_were_seen_on(self):
        straight = [[0.2 * i, 20.0 + 2.4 * i, 0.0] for i in range(20)]
        from_left = [[0.2 * i, 58.2, 40.0 - 1.4 * i] for i in range(25)]
        seen = [{"id": "r1", "type": "car", "kind": "same", "path": straight}, {"id": "r2", "type": "car", "kind": "crossing", "path": from_left}]
        with tempfile.TemporaryDirectory() as out:
            road_map, plan, agents = build(spec_for("x_skew_asym", replay=seen), out)
            road = MapRoad(road_map)
            self.assertIn("r1", plan["idmap"])
            for rid in ("r1", "r2"):
                if rid in plan["idmap"]:
                    for row in plan["agents"][plan["idmap"][rid]].get("kinematic_track") or []:
                        hit = road.net.nearest(row[1], row[2], None, 25.0)
                        self.assertIsNotNone(hit)


class ForeignMap(unittest.TestCase):
    def test_a_net_from_elsewhere_is_used_as_it_is(self):
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as out:
            build(spec_for("x_skew_asym"), src)
            spec = spec_for("t_right", "from_left")
            spec["road"]["features"] = []
            Path(out, ID + "_spec.json").write_text(json.dumps(spec), encoding="utf-8")
            analyse_case(out, ID)
            road_map = build_map(out, ID, source=os.path.join(src, ID + ".net.xml"))
            plan = imprint(out, ID)
            self.assertNotIn("incomplete", plan)
            self.assertTrue(MapRoad(road_map).crossings())
            self.assertEqual(plan["expect"]["type"], "collision")

    def test_a_network_written_out_in_the_spec(self):
        spec = spec_for("t_right")
        spec["road"]["features"] = []
        spec["road"]["graph"] = {
            "nodes": [{"id": "a", "x": 0, "y": 0}, {"id": "m", "x": 120, "y": 0}, {"id": "b", "x": 260, "y": 30}, {"id": "c", "x": 130, "y": -90}],
            "roads": [{"id": "in", "from": "a", "to": "m", "lanes": 2, "lanes_opposite": 1}, {"id": "out", "from": "m", "to": "b", "lanes": 2, "lanes_opposite": 1},
                      {"id": "side", "from": "c", "to": "m", "lanes": 1, "lanes_opposite": 1}], "ego_road": "in"}
        with tempfile.TemporaryDirectory() as out:
            road_map, _, _ = build(spec, out)
            self.assertEqual(road_map["axis"]["roads"], ["in", "out"])
            self.assertEqual(len(MapRoad(road_map).crossings()), 1)


if __name__ == "__main__":
    unittest.main()
