"""Regression tests enforcing SCENARIO_RULES.md (Rules 1-4) and fixing Videos 1, 2, and 3."""
import ast
import math
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents import local_pipeline, scene_builder
from agents.stages.stage04_actor_interpretation import stage04_camera_geom as camera_geom
from agents.stages.stage04_actor_interpretation import stage04_depth_geom as depth_geom
from agents.stages.stage10_simulation import stage10_map_builder as map_builder
from agents.stages.stage03_road_interpretation import road_curve
from agents.stages.stage11_check_export import scenario_check
from agents.stages.stage04_actor_interpretation import stage04_scene_spec as scene_spec
from agents.stages.stage10_simulation import stage10_scenery_builder as scenery_builder
from agents.stages.stage04_actor_interpretation import stage04_vehicle_tracks as vehicle_tracks
from agents.stages.stage04_actor_interpretation import visual_odometry
from agents.stages.stage06_map.stage06_road_frame import RoadFrame, lane_offset


def _base_spec(lanes=3, one_way=False, ego_lane="right", ego_speed=60.0, actors=(), event=None):
    spec, _ = scene_spec.normalize({
        "road": {"type": "straight", "lanes_per_direction": lanes, "one_way": one_way},
        "ego": {"lane": ego_lane, "speed_kmh": ego_speed, "behavior": "cruise"},
        "actors": list(actors),
        "event": event or {"type": "none"},
    })
    return spec


class TestScenarioRulesRegressions(unittest.TestCase):
    def test_video1_multilane_overtaking_and_lane_change_no_obb_overlap(self):
        # Video 1 regression: multiple cars overtaking and attempting lane changes into occupied lanes
        # must NEVER intersect (Rule 2), and all must spawn at t = 0.0 (Rule 1).
        spec = _base_spec(lanes=4, one_way=True, ego_lane="right", ego_speed=54.0)
        spec["road"]["centerline"] = [[0.0, 0.0], [500.0, 0.0]]
        spec["replay"] = [
            # Slow car in lane 1 (d=+3.5)
            {"id": "r5", "type": "car", "color": "white", "kind": "same",
             "path": [[0.0, 45.0, 3.5], [3.0, 69.0, 3.5], [6.0, 93.0, 3.5]],
             "speed": [[0.0, 28.8], [6.0, 28.8]]},
            # Faster car behind in lane 1 trying to overtake and change left into lane 2
            {"id": "r6", "type": "suv", "color": "black", "kind": "same",
             "path": [[0.0, 25.0, 3.5], [2.5, 65.0, 3.5], [5.0, 105.0, 7.0], [7.0, 137.0, 7.0]],
             "speed": [[0.0, 57.6], [7.0, 57.6]]},
            # Car already occupying lane 2 (d=+7.0) right beside r6 when r6 tries to merge left
            {"id": "r7", "type": "car", "color": "silver", "kind": "same",
             "path": [[0.0, 40.0, 7.0], [3.0, 76.0, 7.0], [6.0, 112.0, 7.0]],
             "speed": [[0.0, 43.2], [6.0, 43.2]]},
            # Another fast car behind in lane 2
            {"id": "r11", "type": "car", "color": "blue", "kind": "same",
             "path": [[2.0, 50.0, 7.0], [5.0, 110.0, 7.0], [8.0, 170.0, 7.0]],
             "speed": [[2.0, 72.0], [8.0, 72.0]]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            plan = scene_builder.build(spec, tmp, "v1_deconf")
            with open(os.path.join(tmp, "v1_deconf_scene_obj.txt"), encoding="utf-8") as f:
                objs = ast.literal_eval(f.readline())
        # Rule 1: Zero spawn_at_s across all agents, all kinematic tracks start at t = 0.0 and span duration_s
        for aid, pa in plan["agents"].items():
            self.assertEqual(pa.get("spawn_at_s", 0.0), 0.0, f"{aid} has forbidden spawn_at_s")
            kt = pa.get("kinematic_track")
            if kt:
                self.assertAlmostEqual(kt[0][0], 0.0, places=2)
                self.assertGreaterEqual(kt[-1][0], plan["duration_s"])
        # Rule 2: Zero unintended OBB intersections
        road = scene_builder.Road("straight", 4, plan["road"]["centerline"], True)
        agents_xy = {
            aid: {"type": o["type"], "x": o["location"][0], "y": -o["location"][1], "heading": -o["rotation"][1]}
            for aid, o in objs.items()
        }
        conflicts = scene_builder.check_plan_conflicts(
            agents_xy, plan["agents"], expect=plan["expect"], road=road, duration_s=plan["duration_s"]
        )
        self.assertEqual(conflicts, [], f"Found unintended OBB overlaps: {conflicts}")

    def test_video1_climbing_branch_back_extrapolates_onto_parent_lane_at_t0(self):
        # Video 1 regression (r43): SUV first observed at t=3.87 s past the fork on the climbing left branch
        # must back-extrapolate onto its parent lane before s_b at t=0.0 instead of spawning mid-simulation.
        spec = _base_spec(lanes=3, one_way=True, ego_lane="right", ego_speed=60.0)
        spec["road"]["lane_profile"] = [
            {"d0": None, "d1": 70.0, "n": 5, "m": 0},
            {"d0": 70.0, "d1": None, "n": 3, "m": 2, "branch": {"side": "left", "rise_m": 6.0}},
        ]
        spec["ego"]["lane_index"] = 4
        # At s_ego0=15, s_b=85. At t=3.9, s_rel=120 -> s_road=135 (50 m past fork -> f_div = 5.0 m left).
        # Parent lane j=1 has d = -1.5*3.5 = -5.25 -> at s_road=135, d_branch = -5.25 + 5.0 = -0.25.
        # Ego is in k=0 (j=4), d_ego = -4.5*3.5 = -15.75 -> d_rel = -0.25 - (-15.75) = +15.5.
        spec["replay"] = [
            {"id": "r43", "type": "suv", "color": "black", "kind": "same",
             "path": [[3.9, 120.0, 15.5], [4.9, 138.0, 16.9], [5.9, 156.0, 18.2]],
             "speed": [[3.9, 64.8], [5.9, 64.8]]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            plan = scene_builder.build(spec, tmp, "v1_branch")
        self.assertIn("r43", plan["idmap"])
        vid = plan["idmap"]["r43"]
        pa = plan["agents"][vid]
        self.assertEqual(pa.get("spawn_at_s", 0.0), 0.0)
        kt = pa["kinematic_track"]
        self.assertAlmostEqual(kt[0][0], 0.0, places=2)
        # At t=0 (before s_b=85), r43 starts on its parent lane (d ~ -5.25 -> y_sumo ~ -5.25), NOT off-road!
        fr = RoadFrame(plan["road"]["centerline"])
        s0, d0 = fr.to_sd(kt[0][1], kt[0][2])
        self.assertLess(s0, 85.0)
        self.assertAlmostEqual(d0, -5.25, delta=2.0)

    def test_video1_c1_track_id_always_excluded_even_when_converging_cutin_matches_other_id(self):
        # Video 1 regression: converging_cutin_track matched track 38 while c1 had grounded track_id=60.
        # Both 38 and 60 must be excluded from replay so c1 is never duplicated.
        spec = _base_spec(
            lanes=3, one_way=True, ego_lane="right", ego_speed=60.0,
            actors=[{"id": "c1", "type": "car", "relation": "beside", "lane": "left", "behavior": "cutting_in", "color": "white"}],
            event={"type": "collision", "actor_id": "c1", "time_s": 8.6},
        )
        spec["actors"][0]["track_id"] = 60
        t_cut = [7.6 + 0.1 * i for i in range(11)]
        tr38 = {"id": 38, "raw_ids": [38], "type": "car", "color": "white", "kind": "same", "t": t_cut,
                "s": [110 + 10.0 * 0.1 * i for i in range(11)], "z": [10.0 - 0.5 * i for i in range(11)],
                "d": [4.5 - 0.35 * i for i in range(11)], "v": [10.0] * 11, "first_t": 7.6, "last_t": 8.6}
        tr60 = {"id": 60, "raw_ids": [60], "type": "car", "color": "white", "kind": "same", "t": [8.1, 8.3, 8.5],
                "s": [115.0, 117.0, 119.0], "z": [7.0, 6.0, 5.0], "d": [2.2, 1.5, 0.8], "v": [10.0] * 3,
                "first_t": 8.1, "last_t": 8.5}
        tr77 = {"id": 77, "raw_ids": [77], "type": "suv", "color": "red", "kind": "same", "t": [2.0, 3.0, 4.0],
                "s": [50.0, 65.0, 80.0], "z": [30.0, 30.0, 30.0], "d": [7.0, 7.0, 7.0], "v": [15.0] * 3,
                "first_t": 2.0, "last_t": 4.0}
        scene = {"tracks": [tr38, tr60, tr77], "speeds": [[0.0, 16.0], [12.0, 16.0]],
                 "speed_source": "overlay", "t_v0": 0.6, "t_hi": 11.0, "lane_samples": []}
        skip = local_pipeline.apply_replay(spec, scene, 8.6, log_fn=lambda m: None)
        self.assertIn(38, skip)
        self.assertIn(60, skip)
        self.assertEqual([r["id"] for r in spec["replay"]], ["r77"])

    def test_video2_longitudinal_turning_reclassified_and_spawns_at_t0(self):
        # Video 2 regression (r55): oncoming car mislabeled 'turning' with |ds|=38.4 m, |dd|=7.2 m, ts[0]=4.93
        # must be reclassified as lane-following oncoming and spawn at t = 0.0 (zero spawn_at_s, zero city).
        spec = _base_spec(lanes=2, one_way=False, ego_lane="left", ego_speed=0.0)
        spec["ego"]["behavior"] = "stopped"
        spec["road"]["centerline"] = [[0.0, 0.0], [350.0, 0.0]]
        spec["replay"] = [
            {"id": "r55", "type": "car", "color": "silver", "kind": "turning",
             "path": [[4.93, 45.68, 10.22], [6.0, 32.0, 7.0], [7.0, 19.0, 4.5], [8.0, 7.26, 3.02]],
             "speed": [[4.93, 44.0], [8.0, 44.0]]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            plan = scene_builder.build(spec, tmp, "v2_r55")
        self.assertIn("r55", plan["idmap"])
        vid = plan["idmap"]["r55"]
        self.assertEqual(plan["agents"][vid].get("spawn_at_s", 0.0), 0.0)
        self.assertAlmostEqual(plan["agents"][vid]["kinematic_track"][0][0], 0.0, places=2)
        self.assertEqual(scenery_builder.plan_scenery_placements(plan["road"]), [])

    def test_video2_split_id_switches_never_shares_raw_id_across_tracks(self):
        # Video 2 regression (T44/T55 sharing raw_id 83): when split_id_switches splits a raw ID,
        # the resulting track segments must never share the same raw_id across two distinct output tracks.
        cam = camera_geom.Camera(960, 540, 800, 480, 260, 1.35)
        obs = []
        # Segment 1: foreground car at X=-2, Z=12 -> 10 (large box height)
        for i in range(6):
            u, v = cam.pixel_from_ground(-2.0, 12.0 - 0.3 * i)
            obs.append({"t": 1.0 + 0.1 * i, "box": [u - 60, v - 95, u + 60, v], "cls": 2, "conf": 0.9, "color": "white"})
        # Abrupt ID-switch at frame 6: jumps laterally +3.5 m, deeper +8 m, much smaller box height
        for i in range(6):
            u, v = cam.pixel_from_ground(-5.5, 22.0 + 0.5 * i)
            obs.append({"t": 1.6 + 0.1 * i, "box": [u - 25, v - 40, u + 25, v], "cls": 2, "conf": 0.9, "color": "black"})
        tracks = vehicle_tracks.to_road_tracks({83: obs}, cam, lambda t: 0.0, min_obs=3, stitch=True)
        self.assertEqual(len(tracks), 2)
        raw_sets = [set(tr["raw_ids"]) for tr in tracks]
        self.assertEqual(raw_sets[0] & raw_sets[1], set(), f"Shared raw_ids across split tracks: {raw_sets}")

    def test_video3_crossroad_false_occluder_filtering_and_no_left_lane_duplication(self):
        # Video 3 regression: uncalibrated oncoming (T53) and crossing (T36) tracks must NOT survive as stopped
        # left-lane occluders, while real stopped left-lane occluder (T4) must not be duplicated into replay.
        spec, _ = scene_spec.normalize({
            "road": {"type": "crossroad", "lanes_per_direction": 3},
            "ego": {"lane": "right", "speed_kmh": 34.0, "behavior": "cruise"},
            "actors": [
                {"id": "c1", "type": "suv", "relation": "cross_left", "lane": "same", "distance_m": 6.0, "speed_kmh": 35.0, "behavior": "crossing"},
                {"id": "b1", "type": "car", "relation": "ahead", "lane": "left", "distance_m": 14.0, "speed_kmh": 0.0, "behavior": "stopped"},
                {"id": "b2", "type": "car", "relation": "ahead", "lane": "left", "distance_m": 18.0, "speed_kmh": 0.0, "behavior": "stopped"},
                {"id": "b3", "type": "car", "relation": "ahead", "lane": "left", "distance_m": 22.0, "speed_kmh": 0.0, "behavior": "stopped"},
            ],
            "event": {"type": "collision", "actor_id": "c1", "time_s": 3.6},
        })
        spec["actors"][1].update({"occluder": True, "track_id": 4})    # true stopped left-lane car
        spec["actors"][2].update({"occluder": True, "track_id": 53})   # FALSE: oncoming at 45 km/h
        spec["actors"][3].update({"occluder": True, "track_id": 36})   # FALSE: crossing at d=14 m
        tracks = [
            {"id": 4, "raw_ids": [4], "type": "suv", "color": "black", "kind": "parked",
             "t": [0.0, 1.0, 2.0], "s": [14.0, 14.1, 14.0], "z": [14.0, 12.0, 10.0], "d": [3.5, 3.5, 3.5],
             "v": [0.0, 0.0, 0.0], "first_t": 0.0, "last_t": 2.0},
            {"id": 53, "raw_ids": [53], "type": "car", "color": "white", "kind": "oncoming",
             "t": [0.0, 1.0, 2.0], "s": [60.0, 47.0, 34.0], "z": [60.0, 40.0, 20.0], "d": [7.5, 7.5, 7.5],
             "v": [-13.0, -13.0, -13.0], "first_t": 0.0, "last_t": 2.0},
            {"id": 36, "raw_ids": [36], "type": "van", "color": "silver", "kind": "crossing",
             "t": [0.5, 1.5, 2.5], "s": [38.0, 38.0, 38.0], "z": [35.0, 28.0, 21.0], "d": [16.0, 14.0, 12.0],
             "v": [2.0, 2.0, 2.0], "first_t": 0.5, "last_t": 2.5},
        ]
        local_pipeline.apply_replay(spec, {"tracks": tracks, "lane_samples": [], "t_v0": 0.0}, 3.6, log_fn=lambda m: None)
        b_ids = [a["id"] for a in spec["actors"] if a["id"].startswith("b")]
        self.assertEqual(b_ids, ["b1"], f"False occluders should be rejected: {b_ids}")
        rep_ids = [r["id"] for r in spec["replay"]]
        self.assertNotIn("r4", rep_ids, "Left-lane occluder T4 must not be duplicated into replay")
        self.assertIn("r53", rep_ids)

    def test_video3_crossroad_perpendicular_deconfliction_and_zero_spawn_at_s(self):
        # Crossroad replay with two perpendicular cars aiming at the same junction square + a late entrant:
        # must spawn all cars at t=0.0 and resolve perpendicular intersection conflict to 0 OBB overlaps.
        spec, _ = scene_spec.normalize({
            "road": {"type": "crossroad", "lanes_per_direction": 2, "traffic_signals": True},
            "ego": {"lane": "right", "speed_kmh": 0.0, "behavior": "stopped"},
            "actors": [],
            "replay": [
                # Northbound car driving through junction (ego_y0 = 100 - 11 - 2 = 87, s=0 -> y=87)
                {"id": "r_nb", "type": "car", "color": "white", "kind": "same",
                 "path": [[0.0, -25.0, 3.5], [2.0, -5.0, 3.5], [4.0, 15.0, 3.5], [6.0, 35.0, 3.5]],
                 "speed": [[0.0, 36.0], [6.0, 36.0]]},
                # Eastbound car arriving at exact same junction spot at t=3.5 s (late entrant ts[0]=1.5)
                {"id": "r_eb", "type": "suv", "color": "black", "kind": "crossing",
                 "path": [[1.5, 11.25, 22.0], [2.5, 11.25, 12.0], [3.5, 11.25, 2.0], [4.5, 11.25, -8.0]],
                 "speed": [[1.5, 36.0], [4.5, 36.0]]},
            ],
            "event": {"type": "none"},
        })
        with tempfile.TemporaryDirectory() as tmp:
            plan = scene_builder.build(spec, tmp, "v3_cr")
            with open(os.path.join(tmp, "v3_cr_scene_obj.txt"), encoding="utf-8") as f:
                objs = ast.literal_eval(f.readline())
        for aid, pa in plan["agents"].items():
            self.assertEqual(pa.get("spawn_at_s", 0.0), 0.0)
            kt = pa.get("kinematic_track")
            if kt:
                self.assertAlmostEqual(kt[0][0], 0.0, places=2)
                self.assertGreaterEqual(kt[-1][0], plan["duration_s"])
        road = scene_builder.Road("crossroad", 2)
        agents_xy = {
            aid: {"type": o["type"], "x": o["location"][0], "y": -o["location"][1], "heading": -o["rotation"][1]}
            for aid, o in objs.items()
        }
        conflicts = scene_builder.check_plan_conflicts(
            agents_xy, plan["agents"], expect=plan["expect"], road=road, duration_s=plan["duration_s"]
        )
        self.assertEqual(conflicts, [], f"Crossroad perpendicular conflict survived: {conflicts}")

    def test_deduplicate_tracks_overlapping_spatial_and_behind_camera_lane_change(self):
        # 1) Temporally overlapping spatial duplicates (Video 3 T22/T26 & T44/T61) -> keep richer, absorb raw_ids
        t22 = {"id": 22, "raw_ids": [22], "type": "car", "color": "white", "kind": "parked",
               "t": [0.0, 1.0, 2.0, 3.0], "s": [29.5] * 4, "z": [29.5] * 4, "d": [-22.0] * 4, "v": [0.0] * 4,
               "first_t": 0.0, "last_t": 3.0, "n_obs": 18, "frames": []}
        t26 = {"id": 26, "raw_ids": [26], "type": "car", "color": "white", "kind": "parked",
               "t": [0.5, 1.5, 2.5], "s": [30.1] * 3, "z": [30.1] * 3, "d": [-21.5] * 3, "v": [0.0] * 3,
               "first_t": 0.5, "last_t": 2.5, "n_obs": 9, "frames": []}
        dedup1 = vehicle_tracks.deduplicate_tracks([t22, t26])
        self.assertEqual([t["id"] for t in dedup1], [22])
        self.assertEqual(dedup1[0]["raw_ids"], [22, 26])

        # 2) Behind-camera exit + lane change + re-entry under new ID -> merged into ONE vehicle (Rule 3)
        feat_same = np.array([0.8, 0.5, 0.2, 0.1], dtype=np.float32)
        feat_same /= np.linalg.norm(feat_same)
        feat_diff = np.array([0.1, 0.2, 0.9, 0.3], dtype=np.float32)
        feat_diff /= np.linalg.norm(feat_diff)
        tr_exit = {
            "id": 10, "raw_ids": [10], "type": "suv", "color": "silver", "kind": "same",
            "t": [0.0, 1.0, 2.0], "s": [15.0, 27.0, 39.0], "z": [12.0, 8.0, 5.0],
            "d": [3.5, 3.4, 3.2], "v": [12.0] * 3, "v_s": [12.0] * 3, "v_d": [-0.15] * 3, "heading": [0.0] * 3,
            "first_t": 0.0, "last_t": 2.0, "n_obs": 15, "_feat": feat_same,
            "frames": [{"t": 2.0, "box": [5.0, 280.0, 210.0, 530.0], "Z": 5.0, "clipped": True}],
        }
        # Same SUV changes lane behind camera from d=3.2 to d=-0.3 and re-emerges 1.5 s later at s=57.5
        tr_reenter = {
            "id": 31, "raw_ids": [31], "type": "suv", "color": "silver", "kind": "same",
            "t": [3.5, 4.5, 5.5], "s": [57.5, 70.0, 82.5], "z": [6.0, 10.0, 14.0],
            "d": [-0.3, -0.2, 0.0], "v": [12.5] * 3, "v_s": [12.5] * 3, "v_d": [0.15] * 3, "heading": [0.0] * 3,
            "first_t": 3.5, "last_t": 5.5, "n_obs": 15, "_feat": feat_same,
            "frames": [{"t": 3.5, "box": [350.0, 260.0, 560.0, 530.0], "Z": 6.0, "clipped": True}],
        }
        # Distinct red sedan with different appearance must NOT be merged
        tr_other = {
            "id": 40, "raw_ids": [40], "type": "car", "color": "red", "kind": "same",
            "t": [3.6, 4.6, 5.6], "s": [58.0, 70.0, 82.0], "z": [6.5, 10.5, 14.5],
            "d": [-3.5, -3.5, -3.5], "v": [12.0] * 3, "v_s": [12.0] * 3, "v_d": [0.0] * 3, "heading": [0.0] * 3,
            "first_t": 3.6, "last_t": 5.6, "n_obs": 12, "_feat": feat_diff,
            "frames": [{"t": 3.6, "box": [700.0, 260.0, 955.0, 530.0], "Z": 6.5, "clipped": True}],
        }
        dedup2 = vehicle_tracks.deduplicate_tracks([tr_exit, tr_reenter, tr_other])
        self.assertEqual([t["id"] for t in dedup2], [10, 40])
        self.assertEqual(dedup2[0]["raw_ids"], [10, 31])
        self.assertAlmostEqual(dedup2[0]["last_t"], 5.5)

    def test_map_builder_elevation_multi_piece_westbound_and_fork_composition(self):
        # Multi-piece split XODR: eastbound_before (0..80), eastbound_after (84..200),
        # branch (84..200 with existing +6 m ramp rise), westbound (reversed 0..200).
        xodr_xml = """<?xml version="1.0" encoding="utf-8"?>
<OpenDRIVE>
  <road name="eastbound_before" length="80.0" id="1" junction="-1">
    <planView><geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="80.0"><line/></geometry></planView>
    <lanes><laneSection s="0.0"><center><lane id="0" type="none"/></center></laneSection></lanes>
  </road>
  <road name="eastbound_after" length="116.0" id="2" junction="-1">
    <planView><geometry s="0.0" x="84.0" y="0.0" hdg="0.0" length="116.0"><line/></geometry></planView>
    <lanes><laneSection s="0.0"><center><lane id="0" type="none"/></center></laneSection></lanes>
  </road>
  <road name="branch" length="116.0" id="3" junction="-1">
    <planView><geometry s="0.0" x="84.0" y="0.0" hdg="0.0" length="116.0"><line/></geometry></planView>
    <elevationProfile>
      <elevation s="0.0" a="0.0" b="0.05" c="0.0" d="0.0"/>
    </elevationProfile>
    <lanes><laneSection s="0.0"><center><lane id="0" type="none"/></center></laneSection></lanes>
  </road>
  <road name="westbound" length="200.0" id="4" junction="-1">
    <planView><geometry s="0.0" x="200.0" y="0.0" hdg="3.14159" length="200.0"><line/></geometry></planView>
    <lanes><laneSection s="0.0"><center><lane id="0" type="none"/></center></laneSection></lanes>
  </road>
</OpenDRIVE>"""
        # Linear 3% uphill grade: z(s) = 0.03 * s -> z(0)=0, z(100)=3.0, z(200)=6.0
        elev_samples = [[0.0, 0.0], [100.0, 3.0], [200.0, 6.0]]
        plan_road = {"fork": {"s_b": 80.0}, "centerline": [[0.0, 0.0], [200.0, 0.0]]}
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "split.xodr")
            with open(p, "w", encoding="utf-8") as f:
                f.write(xodr_xml)
            n = map_builder.apply_elevation_profile(p, elev_samples, plan_road=plan_road)
            self.assertEqual(n, 4)
            root = ET.parse(p).getroot()
            by_name = {r.get("name"): r for r in root.findall("road")}
            # eastbound_after starts at world s = 84.0 -> z = 0.03 * 84 = 2.52 m
            ea_z0 = float(by_name["eastbound_after"].findall("./elevationProfile/elevation")[0].get("a"))
            self.assertAlmostEqual(ea_z0, 2.52, delta=0.05)
            # westbound starts at world s = 200.0 -> z = 6.0 m and descends back to 0.0 m at sl=200
            wb_els = by_name["westbound"].findall("./elevationProfile/elevation")
            self.assertAlmostEqual(float(wb_els[0].get("a")), 6.0, delta=0.05)
            # branch composes (+) existing ramp rise (0.05 * 116 = 5.8 m) with uphill grade (6.0 m) -> ~11.8 m at end!
            br_end = map_builder._eval_existing_elevation(by_name["branch"], 116.0)
            self.assertAlmostEqual(br_end, 6.0 + 0.05 * 116.0, delta=0.15)

    def test_depth_grade_estimation_vo_promotion_and_exit_clothoid(self):
        cam = camera_geom.Camera(320, 180, 260.0, 160.0, 80.0, 1.35)
        yy = np.arange(180, dtype=np.float32)[:, None]
        # 1) Flat road: Z(v) = f * H / (v - vy) -> grade ~ 0 -> hint='flat' (deadband)
        v_rel = np.maximum(yy - cam.vy, 1.0)
        z_flat = np.broadcast_to((cam.f * cam.H / v_rel).astype(np.float32), (180, 320))
        res_flat = depth_geom.estimate_road_grade_from_depths([(0.0, z_flat), (1.0, z_flat)], cam, y_bottom=155)
        self.assertEqual(res_flat["hint"], "flat")
        self.assertAlmostEqual(res_flat["grade"], 0.0, delta=1e-4)

        # 2) 4.5% uphill road: z_road(Z) = 0.045 * Z -> (v - vy)/f = (H - 0.045 * Z) / Z -> Z = f * H / ((v - vy) + 0.045 * f)
        grade_true = 0.045
        z_up = np.broadcast_to((cam.f * cam.H / np.maximum(v_rel + grade_true * cam.f, 1.0)).astype(np.float32), (180, 320))
        res_up = depth_geom.estimate_road_grade_from_depths([(0.0, z_up), (1.0, z_up)], cam, y_bottom=155)
        self.assertEqual(res_up["hint"], "uphill")
        self.assertAlmostEqual(res_up["grade"], grade_true, delta=0.008)

        # 3) visual_odometry promotes depth_grade (float or dict) even when VLM said flat
        vo_stub = {"t": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "pitch_rate": [0.0] * 6}
        ep = visual_odometry.elevation_profile_from_vo(vo_stub, [15.0] * 6, road_grade_hint="flat", depth_grade=res_up)
        self.assertTrue(ep and ep[-1][1] > 1.5, f"Expected climbing elevation profile from depth_grade, got {ep}")

        # 4) road_curve smooth exit ramp avoids abrupt curvature step to 0
        c_res = road_curve.centerline_from_yaw([0.0, 1.0, 2.0, 3.0, 4.0], [0.05] * 5, [15.0] * 5, length_m=200.0)
        pts = c_res["points"]
        self.assertGreater(len(pts), 20)
        # Curvature should stay continuous near the end of observed yaw (s=60 m)
        hs = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(pts, pts[1:])]
        dhs = [abs(((b - a + math.pi) % (2.0 * math.pi)) - math.pi) for a, b in zip(hs, hs[1:])]
        self.assertLess(max(dhs), 0.12)

    def test_scenario_check_rejects_unintended_third_party_collision_and_overlap(self):
        exp = {"type": "collision", "actors": ["v1", "v2"], "time_s": 7.0, "contact": "any", "window_s": 1.5}
        # Expected collision happens, BUT v5 and v6 also collide -> MUST FAIL (Rule 2)
        res_bad_coll = {
            "events": [
                {"t_sim": 7.1, "actor": "v1", "other_actor": "v2", "other": "vehicle.a", "impulse_vec": [0, 800, 0], "ego_yaw": 0, "rel": [0, 2]},
                {"t_sim": 3.0, "actor": "v5", "other_actor": "v6", "other": "vehicle.b", "impulse_vec": [500, 0, 0], "ego_yaw": 0, "rel": [2, 0]},
            ],
            "min_pair_dist_m": {"v1-v2": 1.0, "v5-v6": 1.2},
        }
        ok1, det1 = scenario_check.evaluate(exp, res_bad_coll)
        self.assertFalse(ok1)
        self.assertTrue(any("v5" in r and "v6" in r for r in det1["reasons"]), det1)

        # Expected collision happens, NO collision event for v5-v6, BUT kinematic overlap min_pair_dist_m < 2.0 m -> MUST FAIL
        res_bad_ov = {
            "events": [
                {"t_sim": 7.1, "actor": "v1", "other_actor": "v2", "other": "vehicle.a", "impulse_vec": [0, 800, 0], "ego_yaw": 0, "rel": [0, 2]},
            ],
            "min_pair_dist_m": {"v1-v2": 1.0, "v5-v6": 0.25},
        }
        ok2, det2 = scenario_check.evaluate(exp, res_bad_ov)
        self.assertFalse(ok2)
        self.assertTrue(any("overlap" in r for r in det2["reasons"]), det2)

    def test_synthetic_traffic_suppressed_when_replay_present(self):
        spec = _base_spec(lanes=2, one_way=False, ego_lane="right", ego_speed=50.0)
        spec["traffic"] = {"ego_lane_ahead": 2, "left_lane": 2, "right_lane": 0, "oncoming": 2}
        spec["replay"] = [
            {"id": "r1", "type": "car", "color": "blue", "kind": "same",
             "path": [[0.0, 35.0, 3.5], [3.0, 75.0, 3.5]], "speed": [[0.0, 48.0], [3.0, 48.0]]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            plan = scene_builder.build(spec, tmp, "no_syn")
        # Only v1 (ego) and v2 (r1) — zero synthetic traffic actors t1..t6!
        self.assertEqual(sorted(plan["agents"].keys()), ["v1", "v2"])

    def test_pick_crash_candidates_valley_never_suppresses_global_peak(self):
        # Video 1 regression: valley at t=9.0 (score 0.130) between peaks at t=8.0 (0.286) and t=10.0 (0.329)
        # must NEVER outscore and suppress the global maximum peak at t=10.0.
        from agents.stages.stage01_video_analysis import stage01_road_probes as road_probes
        scores = [
            {"t": 6.0, "score": 0.082},
            {"t": 7.0, "score": 0.136},
            {"t": 8.0, "score": 0.286},
            {"t": 9.0, "score": 0.130},   # valley
            {"t": 10.0, "score": 0.329},  # true global impact peak
            {"t": 11.0, "score": 0.168},
            {"t": 12.0, "score": 0.071},
        ]
        cands = road_probes.pick_crash_candidates(scores, k=2, min_gap_s=1.2)
        self.assertEqual(cands[0], 10.0, f"Global peak 10.0 was suppressed: {cands}")
        self.assertNotIn(9.0, cands)

    def test_split_id_switch_not_remerged_by_stitch_tracklets_even_same_white_color(self):
        # Video 1 regression: white Kia SUV (raw 60) exiting left frame border (bh~220 px, Z~7 m) followed
        # 0.07 s later by a white sedan emerging behind it (bh~115 px, Z~10 m) MUST stay split (never re-merged
        # by stitch_tracklets or deduplicate_tracks even when both vehicles are white).
        cam = camera_geom.Camera(960, 528, 630.0, 480.0, 228.5, 1.185)
        feat_white = np.array([0.9, 0.3, 0.2, 0.1], dtype=np.float32)
        feat_white /= np.linalg.norm(feat_white)
        obs = []
        # Segment 0: foreground white SUV exiting left border (t=8.40..8.80)
        for k in range(7):
            t = 8.40 + 0.067 * k
            x2 = 260.0 - 16.0 * k
            obs.append({"t": t, "box": [0.0, 166.0 + 1.5 * k, x2, 395.0 - 0.8 * k],
                        "cls": 2, "conf": 0.9, "color": "white", "feat": feat_white})
        # Segment 1: white sedan emerging behind it at half pixel height and cutting inward (t=8.87..9.87)
        for k in range(15):
            t = 8.87 + 0.07 * k
            x2 = 116.0 + 4.0 * k
            y1 = 217.0 + 5.0 * k
            y2 = 330.0 + 6.5 * k
            obs.append({"t": t, "box": [0.0, y1, x2, y2],
                        "cls": 2, "conf": 0.9, "color": "white", "feat": feat_white})
        tracks = vehicle_tracks.to_road_tracks({60: obs}, cam, lambda t: 16.0 * t, min_obs=4, stitch=True)
        self.assertEqual(len(tracks), 2, f"Expected split white SUV & white sedan to stay 2 separate tracks, got {len(tracks)}")
        # Emerging white sedan track must converge inward toward ego and flag side_strike=True
        res = vehicle_tracks.converging_cutin_track(tracks, 9.8, side="left", color="white")
        self.assertIsNotNone(res)
        self.assertTrue(res["side_strike"])

    def test_side_strike_long_offset_and_ready_strike_guard(self):
        # Video 1 regression: side_strike cut-in must target behind ego's center (long_offset_m <= -1.0) and
        # hold outside ego's lane while ahead of ego so c1's front-right hits POV's left side (not POV hitting c1).
        from agents.stages.stage10_simulation.stage10_intercept import CutInConfig, CutInController
        spec = _base_spec(
            lanes=3, one_way=True, ego_lane="right", ego_speed=60.0,
            actors=[{"id": "c1", "type": "car", "relation": "beside", "lane": "left", "behavior": "cutting_in", "color": "white"}],
            event={"type": "collision", "actor_id": "c1", "time_s": 8.0},
        )
        spec["actors"][0]["measured"] = {"speed_kmh": 30.0, "overtake": True, "lane_offset": 2, "side_strike": True}
        with tempfile.TemporaryDirectory() as tmp:
            plan = scene_builder.build(spec, tmp, "ss_off")
        ic = plan["agents"][plan["idmap"]["c1"]]["intercept"]
        self.assertLessEqual(ic["long_offset_m"], -1.0)
        self.assertEqual(ic["lane_src_d"], lane_offset(3, 2))
        self.assertEqual(ic["lane_dst_d"], lane_offset(3, 0))

        # Controller holds d_guard when ahead of ego (gap_s = +1.0) and dives inward when beside/behind (gap_s = -1.2)
        cfg = CutInConfig(lane_src_d=lane_offset(3, 2), lane_dst_d=lane_offset(3, 0), t_event_s=8.0, lead_s=2.5,
                          max_lateral_speed_ms=3.2, cruise_speed_ms=8.0, long_offset_m=-1.2, side_strike=True)
        ctl = CutInController(cfg)
        ctl._d = lane_offset(3, 0) + 2.55
        ctl._t_prev = 7.4
        d_ahead, _ = ctl.update(7.5, ego=(120.0, lane_offset(3, 0), 16.0), me=(121.0, lane_offset(3, 0) + 2.55, 16.0), touched=False)
        self.assertAlmostEqual(d_ahead, lane_offset(3, 0) + 2.55, places=2)
        d_behind, _ = ctl.update(7.6, ego=(121.6, lane_offset(3, 0), 16.0), me=(120.4, lane_offset(3, 0) + 2.55, 16.0), touched=False)
        self.assertLess(d_behind, lane_offset(3, 0) + 2.50)

    def test_scenario1_smooth_headway_no_straddling_and_freeway_parked_dropped(self):
        # 1) Gipps anticipatory headway avoids violent >10 m/s^2 braking slams and never straddles a lane divider
        ts = [round(0.2 * k, 2) for k in range(41)]
        tracks = [
            {"id": "lead", "type": "car", "back": False, "ts": ts,
             "ss": [60.0 + 6.0 * t for t in ts], "ds": [-5.25] * len(ts)},
            {"id": "follower", "type": "suv", "back": False, "ts": ts,
             "ss": [40.0 + 18.0 * t for t in ts], "ds": [-5.25] * len(ts)},
            # Lane-changer wants to move from -8.75 -> -5.25 while blocked by lead/follower beside it
            {"id": "changer", "type": "car", "back": False, "ts": ts,
             "ss": [59.0 + 6.0 * t for t in ts],
             "ds": [-8.75 if t < 1.0 else (-8.75 + 3.5 * min(1.0, (t - 1.0) / 1.5)) for t in ts]},
        ]
        scene_builder.enforce_replay_headway(tracks, gap_margin=3.5)
        f_ss = tracks[1]["ss"]
        f_vs = [(f_ss[i + 1] - f_ss[i]) / 0.2 for i in range(len(f_ss) - 1)]
        f_as = [abs(f_vs[i + 1] - f_vs[i]) / 0.2 for i in range(len(f_vs) - 1)]
        self.assertLess(max(f_as), 10.5, f"Expected smooth Gipps braking, got max_a={max(f_as):.1f}")
        # Changer must NOT freeze straddling the divider (stay at -8.75 while -5.25 is occupied beside it)
        c_ds = tracks[2]["ds"]
        self.assertTrue(all(abs(d - (-8.75)) < 0.05 for d in c_ds), f"Changer straddled divider: {c_ds[:15]}")

        # 2) Late 'parked' detection inside a live one-way freeway lane is dropped, and diverging-branch car stays smooth
        spec = _base_spec(lanes=3, one_way=True, ego_lane="right", ego_speed=65.0)
        spec["road"]["lane_profile"] = [
            {"d0": None, "d1": 70.0, "n": 4, "m": 0},
            {"d0": 70.0, "d1": None, "n": 3, "m": 1, "branch": {"side": "left", "rise_m": 6.0}},
        ]
        spec["replay"] = [
            {"id": "r_park_mid", "type": "car", "color": "black", "kind": "parked",
             "path": [[8.5, 195.0, 3.5], [9.5, 196.0, 3.5]], "speed": [[8.5, 3.0], [9.5, 3.0]]},
            {"id": "r_ramp", "type": "suv", "color": "white", "kind": "same",
             "path": [[3.5, 105.0, 15.0], [4.0, 117.0, 17.5], [4.5, 129.0, 20.0], [5.0, 141.0, 22.0]],
             "speed": [[3.5, 86.0], [4.0, 86.0], [4.5, 86.0], [5.0, 86.0]]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            plan = scene_builder.build(spec, tmp, "s1_fix")
        # Late freeway 'parked' car is preserved as slow-moving traffic (never a static brick wall!)
        self.assertIn("r_park_mid", plan["idmap"])
        p_mid = plan["agents"][plan["idmap"]["r_park_mid"]]
        self.assertEqual(p_mid["mode"], "drive")
        self.assertGreaterEqual(min(r[4] for r in p_mid["kinematic_track"]), 3.0)
        self.assertIn("r_ramp", plan["idmap"])
        kt = plan["agents"][plan["idmap"]["r_ramp"]]["kinematic_track"]
        dhs = [abs(((kt[i + 1][3] - kt[i][3] + 180.0) % 360.0) - 180.0) for i in range(len(kt) - 1)]
        self.assertLess(max(dhs), 5.0, f"Ramp car had heading jerk: max_dh={max(dhs):.1f}")

    def test_motion_runner_obb_contact_detection_and_immediate_post_crash_braking(self):
        import types
        from unittest import mock
        from agents import motion_runner

        def _fake_actor(x, y, yaw, ex=2.35, ey=0.95):
            return types.SimpleNamespace(
                is_alive=True,
                get_location=lambda: types.SimpleNamespace(x=x, y=y, z=0.2),
                get_transform=lambda: types.SimpleNamespace(rotation=types.SimpleNamespace(yaw=yaw)),
                bounding_box=types.SimpleNamespace(extent=types.SimpleNamespace(x=ex, y=ey, z=0.7)),
            )

        # Parallel adjacent-lane cars (3.5 m lateral separation) -> NO contact
        a_ego = _fake_actor(157.0, 15.75, 0.0)
        b_adj = _fake_actor(157.0, 12.25, 0.0)
        self.assertFalse(motion_runner.detect_obb_contact(a_ego, b_adj, margin=0.06))
        # Glancing rear-left / front-right PIT corner contact -> DETECTED immediately
        b_pit = _fake_actor(154.0, 13.7, 25.0)
        self.assertTrue(motion_runner.detect_obb_contact(a_ego, b_pit, margin=0.06))

        # Post-crash ABS braking damps sideways skid & yaw spin and stops cleanly within ~2.2 s
        vel = [14.0, -3.5, 0.0]   # ego pushed sideways (-y in CARLA = left) after PIT tap
        ang = [0.0, 0.0, -40.0]
        fake_carla = types.SimpleNamespace(
            Vector3D=lambda x, y, z: types.SimpleNamespace(x=x, y=y, z=z),
            VehicleControl=lambda **kw: types.SimpleNamespace(**kw),
        )
        def _set_v(v):
            vel[0], vel[1], vel[2] = v.x, v.y, v.z
        def _set_av(v):
            ang[0], ang[1], ang[2] = v.x, v.y, v.z
        fake_v = types.SimpleNamespace(
            get_location=lambda: types.SimpleNamespace(x=160.0, y=15.75, z=0.2),
            get_transform=lambda: types.SimpleNamespace(rotation=types.SimpleNamespace(yaw=-12.0)),
            get_velocity=lambda: types.SimpleNamespace(x=vel[0], y=vel[1], z=vel[2], length=lambda: math.hypot(vel[0], vel[1])),
            set_target_velocity=_set_v,
            get_angular_velocity=lambda: types.SimpleNamespace(x=ang[0], y=ang[1], z=ang[2]),
            set_target_angular_velocity=_set_av,
        )
        rf = RoadFrame([[0.0, 0.0], [300.0, 0.0]])
        rp = [motion_runner._RoutePoint(types.SimpleNamespace(x=150.0 + 2.0 * k, y=15.75, z=0.0)) for k in range(30)]
        fol = motion_runner.RouteFollower(fake_v, rp, 60.0, road_frame=rf)
        fol.crash_time = 7.40
        with mock.patch.dict(sys.modules, {"carla": fake_carla}):
            for k in range(45):  # 2.25 s at 20 Hz
                t_now = 7.40 + 0.05 * k
                ctrl = fol.control([], 0.05, now_abs=t_now, t_sim=t_now)
                self.assertEqual(ctrl.throttle, 0.0)
        self.assertLess(math.hypot(vel[0], vel[1]), 0.1, f"Crashed car kept moving: vel={vel}")
        self.assertLess(abs(ang[2]), 1.0, f"Yaw spin was not damped: ang={ang}")

    def test_scenario1_keeps_non_crash_split_suv_and_rescues_corridor_cars(self):
        # 1) When conv matches [77, 84] (white sedan), distinct foreground white SUV T60 (ended 1.4 s earlier)
        #    must NOT be excluded from replay even if c1.track_id was 60.
        spec = _base_spec(
            lanes=3, one_way=True, ego_lane="right", ego_speed=60.0,
            actors=[{"id": "c1", "type": "car", "relation": "beside", "lane": "left", "behavior": "cutting_in",
                     "color": "235,235,235", "track_id": 60}],
            event={"type": "collision", "actor_id": "c1", "time_s": 10.0},
        )
        scene = {
            "t_v0": 2.0, "t_hi": 10.2, "speeds": [[0.0, 16.0], [10.5, 16.0]], "speed_source": "overlay",
            "tracks": [
                {"id": 60, "raw_ids": [60], "type": "suv", "color": "white", "kind": "same",
                 "first_t": 4.8, "last_t": 8.8, "t": [4.8, 6.8, 8.8], "s": [130.0, 146.0, 162.0],
                 "z": [38.0, 22.0, 6.0], "d": [3.1, 3.1, 3.1], "v": [8.0, 8.0, 8.0]},
                {"id": 77, "raw_ids": [77], "type": "car", "color": "white", "kind": "same",
                 "first_t": 7.6, "last_t": 8.4, "t": [7.6, 8.4], "s": [158.0, 162.0],
                 "z": [18.0, 14.0], "d": [7.0, 6.8], "v": [5.0, 5.0]},
                {"id": 84, "raw_ids": [84], "type": "car", "color": "white", "kind": "same",
                 "first_t": 8.87, "last_t": 10.07, "t": [8.87, 9.47, 10.07], "s": [166.0, 173.0, 181.0],
                 "z": [9.0, 5.0, 1.5], "d": [5.8, 3.5, 1.0], "v": [12.0, 12.0, 12.0]},
            ],
        }
        skipped = local_pipeline.apply_replay(spec, scene, 10.0)
        self.assertNotIn(60, skipped, "Distinct T60 white SUV was falsely excluded as crash vehicle!")
        self.assertTrue(any(r["id"] == "r60" for r in spec["replay"]))

        # 2) Multi-lane freeway replay cars that graze v2's cut-in corridor are rescued via longitudinal shift instead of deleted
        spec2 = _base_spec(
            lanes=4, one_way=True, ego_lane="right", ego_speed=60.0,
            actors=[{"id": "c1", "type": "car", "relation": "beside", "lane": "left", "behavior": "cutting_in",
                     "color": "235,235,235"}],
            event={"type": "collision", "actor_id": "c1", "time_s": 8.0},
        )
        spec2["actors"][0]["measured"] = {"speed_kmh": 43.0, "overtake": True, "lane_offset": 2, "side_strike": True}
        spec2["replay"] = [
            # Drives in left lane right near v2's approach corridor (would previously be deleted!)
            {"id": "r_left_grazed", "type": "suv", "color": "white", "kind": "same",
             "path": [[0.0, 65.0, 7.0], [3.0, 86.0, 7.0], [6.0, 107.0, 7.0]],
             "speed": [[0.0, 25.2], [3.0, 25.2], [6.0, 25.2]]},
            # Drives in middle lane right through v2's cut-in crossing window (would previously be deleted!)
            {"id": "r_mid_grazed", "type": "suv", "color": "blue", "kind": "same",
             "path": [[2.0, 95.0, 3.5], [6.0, 125.0, 3.5], [8.0, 140.0, 3.5]],
             "speed": [[2.0, 27.0], [6.0, 27.0], [8.0, 27.0]]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            plan2 = scene_builder.build(spec2, tmp, "s1_rescue")
        self.assertIn("r_left_grazed", plan2["idmap"], f"Left-lane car was deleted instead of rescued: {plan2['notes']}")
        self.assertIn("r_mid_grazed", plan2["idmap"], f"Middle-lane car was deleted instead of rescued: {plan2['notes']}")

    def test_scenario2_oncoming_car_drives_straight_and_steady(self):
        # Video 2 r55 regression: approaching oncoming car with noisy far-field lateral drift (10.2->3.0),
        # near-zero edge speed (3.9->36.7->0.7 km/h), and near-field exit s-reversal (5.46->7.26) must drive
        # straight and steady in a single oncoming lane with zero S-curve swerve or stop-and-creep.
        spec = _base_spec(lanes=2, one_way=False, ego_lane="left", ego_speed=0.0)
        spec["ego"]["behavior"] = "stopped"
        spec["replay"] = [
            {"id": "r55", "type": "car", "color": "black", "kind": "turning",
             "path": [
                 [4.93, 45.68, 10.22], [5.93, 44.74, 9.32], [6.93, 40.69, 7.12],
                 [7.93, 32.74, 4.47], [8.93, 22.13, 3.22], [9.93, 12.55, 3.88],
                 [10.93, 6.91, 4.54], [11.93, 5.46, 3.99], [12.93, 7.26, 3.02],
             ],
             "speed": [
                 [4.93, 3.9], [5.93, 12.0], [6.93, 21.0], [7.93, 30.0], [8.93, 36.7],
                 [9.93, 34.3], [10.93, 22.6], [11.93, 8.2], [12.93, 0.7],
             ]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            plan = scene_builder.build(spec, tmp, "s2_onc")
        self.assertIn("r55", plan["idmap"])
        kt = plan["agents"][plan["idmap"]["r55"]]["kinematic_track"]
        ys = [p[2] for p in kt]
        vs = [p[4] for p in kt]
        dhs = [abs(((kt[i + 1][3] - kt[i][3] + 180.0) % 360.0) - 180.0) for i in range(len(kt) - 1)]
        accs = [abs(vs[i + 1] - vs[i]) / max(kt[i + 1][0] - kt[i][0], 1e-3) for i in range(len(vs) - 1)]
        self.assertLess(max(ys) - min(ys), 0.1, f"Oncoming car swerved laterally: y=[{min(ys):.2f}..{max(ys):.2f}]")
        self.assertLess(max(dhs), 1.0)
        self.assertGreaterEqual(min(vs), 4.0)
        self.assertLess(max(accs), 2.0)

    def test_scenario3_crossroad_left_queue_preserves_distinct_cars_and_packs_tightly(self):
        # 1) deduplicate_tracks must NOT merge two simultaneous bumper-to-bumper queue cars with disjoint 2D boxes
        t1_frames = [{"t": 0.1 * k, "box": [40.0, 520.0, 180.0, 620.0], "Z": 10.5} for k in range(10)]
        t3_frames = [{"t": 0.1 * k, "box": [210.0, 510.0, 310.0, 590.0], "Z": 13.4} for k in range(12)]
        tr1 = {"id": 1, "raw_ids": [1], "type": "car", "color": "gray", "kind": "same",
               "first_t": 0.0, "last_t": 0.9, "n_obs": 10,
               "t": [0.1 * k for k in range(10)], "s": [10.5] * 10, "z": [10.5] * 10, "d": [5.2] * 10,
               "v": [0.5] * 10, "frames": t1_frames}
        tr3 = {"id": 3, "raw_ids": [3], "type": "car", "color": "black", "kind": "same",
               "first_t": 0.0, "last_t": 1.1, "n_obs": 12,
               "t": [0.1 * k for k in range(12)], "s": [13.4] * 12, "z": [13.4] * 12, "d": [5.1] * 12,
               "v": [0.5] * 12, "frames": t3_frames}
        deduped = vehicle_tracks.deduplicate_tracks([tr1, tr3], frame_w=960, frame_h=816)
        self.assertEqual(len(deduped), 2, "Distinct simultaneous left-lane queue cars were falsely merged!")

        # 2) apply_replay keeps T7, T3, b5 AND promotes T4 red SUV & T1 gray car without uncalibrated distance swallowing
        spec = {
            "road": {"type": "crossroad", "lanes_per_direction": 2, "one_way": False, "traffic_signals": True},
            "ego": {"type": "car", "lane": "right", "speed_kmh": 30.0, "behavior": "cruise"},
            "actors": [
                {"id": "c1", "type": "suv", "relation": "cross_left", "lane": "same", "distance_m": 6.0,
                 "speed_kmh": 38.0, "behavior": "crossing", "track_id": 61},
                {"id": "b1", "type": "pickup", "relation": "ahead", "lane": "left", "distance_m": 24.0,
                 "speed_kmh": 0.0, "behavior": "stopped", "color": "40,60,160", "occluder": True, "track_id": 7},
                {"id": "b2", "type": "car", "relation": "ahead", "lane": "left", "distance_m": 15.0,
                 "speed_kmh": 0.0, "behavior": "stopped", "color": "40,60,160", "occluder": True, "track_id": 3},
                {"id": "b5", "type": "car", "relation": "ahead", "lane": "left", "distance_m": 6.0,
                 "speed_kmh": 0.0, "behavior": "stopped", "color": "40,60,160", "occluder": True, "track_id": 5},
            ],
            "event": {"type": "collision", "actor_id": "c1", "time_s": 3.6},
            "traffic": {"ego_lane_ahead": 0, "left_lane": 0, "right_lane": 0, "oncoming": 0},
        }
        scene = {
            "t_v0": 0.0, "t_hi": 4.8, "speeds": [[0.0, 8.33], [4.8, 8.33]], "speed_source": "crossroad",
            "tracks": [
                {"id": 7, "raw_ids": [7], "type": "pickup", "color": "gray", "kind": "same",
                 "first_t": 0.0, "last_t": 2.7, "t": [0.0, 1.0, 2.7], "s": [28.2, 29.0, 30.0],
                 "z": [28.2, 20.0, 8.0], "d": [4.9, 4.9, 4.9], "v": [1.2, 1.2, 1.2]},
                {"id": 4, "raw_ids": [4], "type": "suv", "color": "red", "kind": "same",
                 "first_t": 0.0, "last_t": 2.2, "t": [0.0, 1.0, 2.2], "s": [22.5, 23.0, 24.0],
                 "z": [22.5, 14.5, 5.5], "d": [4.8, 4.8, 4.8], "v": [1.0, 1.0, 1.0]},
                {"id": 3, "raw_ids": [3], "type": "car", "color": "black", "kind": "same",
                 "first_t": 0.0, "last_t": 1.5, "t": [0.0, 1.5], "s": [14.4, 16.0],
                 "z": [14.4, 4.0], "d": [5.1, 5.1], "v": [1.5, 1.5]},
                {"id": 1, "raw_ids": [1], "type": "suv", "color": "silver", "kind": "same",
                 "first_t": 0.0, "last_t": 1.0, "t": [0.0, 1.0], "s": [11.4, 12.0],
                 "z": [11.4, 3.0], "d": [6.95, 6.95], "v": [3.7, 3.7]},
                {"id": 61, "raw_ids": [61], "type": "suv", "color": "silver", "kind": "crossing",
                 "first_t": 2.8, "last_t": 4.0, "t": [2.8, 3.6, 4.0], "s": [42.0, 42.0, 42.0],
                 "z": [18.8, 12.0, 9.0], "d": [9.0, 1.0, -3.0], "v": [12.0, 12.0, 12.0]},
            ],
        }
        local_pipeline.apply_replay(spec, scene, 3.6)
        b_actors = [a for a in spec["actors"] if a["id"].startswith("b")]
        self.assertEqual(len(b_actors), 5, f"Expected all 5 left-lane queue cars, got {[a['id'] for a in b_actors]}")
        # b1 color synced to calibrated gray (not stale uncalibrated blue 40,60,160)
        b1_a = next(a for a in b_actors if a["track_id"] == 7)
        self.assertNotEqual(b1_a["color"], "40,60,160")
        spec_n, _ = scene_spec.normalize(spec)
        with tempfile.TemporaryDirectory() as tmp:
            plan = scene_builder.build(spec_n, tmp, "s3_q")
            with open(os.path.join(tmp, "s3_q_scene_obj.txt"), encoding="utf-8") as f:
                objs = ast.literal_eval(f.readline())
        left_ys = sorted(-objs[plan["idmap"][a["id"]]]["location"][1] for a in b_actors)
        self.assertEqual(len(left_ys), 5)
        gaps = [b - a for a, b in zip(left_ys, left_ys[1:])]
        self.assertTrue(all(5.8 <= g <= 7.2 for g in gaps), f"Expected tight bumper-to-bumper gaps, got {gaps}")


if __name__ == "__main__":
    unittest.main()
