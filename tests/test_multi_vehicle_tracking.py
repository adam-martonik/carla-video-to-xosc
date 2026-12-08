"""Unit and regression tests for full multi-vehicle dashcam tracking:
- Ego-hood rejection without dropping looming crash cars
- Close-range hood-clipped scale-anchored 3D projection continuation
- 3D kinematic + appearance tracklet stitching across brief occlusions (Video 1 [63, 65] regression)
- Turning/crossing motion classification (Video 2 r11 'parked' regression)
- Free-path turning/crossing replay and dynamic spawn_at_s fallback in scene_builder
- Crossroad full-vehicle replay in scene_builder
- Unified dashcam_tracks.json manifest and dashcam_tracked.mp4 visual overlay renderer
"""
import ast
import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents import scene_builder
from agents.stages.stage04_actor_interpretation import stage04_camera_geom as camera_geom
from agents.stages.stage04_actor_interpretation import stage04_scene_spec as scene_spec
from agents.stages.stage04_actor_interpretation import track_visualizer
from agents.stages.stage04_actor_interpretation import stage04_vehicle_tracks as vehicle_tracks

CAM = camera_geom.Camera(960, 540, 480.0, 480.0, 230.0, 1.3)


class TestMultiVehicleTracking(unittest.TestCase):
    def test_filter_ego_hood_tracks_removes_hood_and_keeps_looming_crash_car(self):
        hood = [{"t": round(0.1 * i, 2), "box": [40.0, 440.0, 920.0, 535.0], "cls": 2, "conf": 0.85} for i in range(30)]
        loom = [
            {"t": 3.4, "box": [250.0, 220.0, 420.0, 310.0], "cls": 2, "conf": 0.9},
            {"t": 3.6, "box": [180.0, 200.0, 560.0, 380.0], "cls": 2, "conf": 0.9},
            {"t": 3.8, "box": [60.0, 180.0, 820.0, 510.0], "cls": 2, "conf": 0.9},
        ]
        clean = vehicle_tracks.filter_ego_hood_tracks({1: hood, 9: loom}, 960, 540)
        self.assertNotIn(1, clean)
        self.assertIn(9, clean)

    def test_scale_anchored_projection_continues_through_hood_clipped_close_range(self):
        # Vehicle approaching from 22 m -> 6 m; final 2 frames touch y_bottom=440 (hood)
        y_bottom = 440.0
        obs = []
        for idx, z_m in enumerate((22.0, 18.0, 14.0, 10.0)):
            u, v = CAM.pixel_from_ground(-3.5, z_m)
            bh = CAM.f * 1.55 / z_m
            bw = CAM.f * 1.90 / z_m
            obs.append({"t": round(0.2 * idx, 2), "box": [u - 0.5 * bw, v - bh, u + 0.5 * bw, v], "cls": 2, "conf": 0.9})
        # Close hood-clipped observations directly in front of ego (X = -1.2 m, inside center band) where y2 hits y_bottom
        for idx, z_m in enumerate((6.5, 4.8), start=4):
            u, _ = CAM.pixel_from_ground(-1.2, z_m)
            bh = CAM.f * 1.55 / z_m
            bw = CAM.f * 1.90 / z_m
            obs.append({"t": round(0.2 * idx, 2), "box": [u - 0.5 * bw, y_bottom - bh, u + 0.5 * bw, y_bottom], "cls": 2, "conf": 0.9})
        pts, _, phys_h, phys_w = vehicle_tracks.project_track_observations(
            obs, CAM, "car", y_bottom=y_bottom, s_ego=lambda t: 10.0 * t,
        )
        # All 6 frames kept (final 2 via scale-anchored fallback instead of dropped!)
        self.assertEqual(len(pts), 6)
        self.assertAlmostEqual(phys_h, 1.55, delta=0.12)
        self.assertAlmostEqual(phys_w, 1.90, delta=0.15)
        self.assertFalse(pts[0]["clipped"])
        self.assertTrue(pts[-1]["clipped"])
        self.assertGreater(pts[-1]["meas_std"], pts[0]["meas_std"])
        self.assertLess(pts[-1]["Z"], pts[3]["Z"])

    def test_stitch_tracklets_merges_occluded_cutin_and_keeps_adjacent_lanes_separate(self):
        # Reproduce Video 1 cut-in split: track 63 (t=7.8..8.3) + track 65 (t=9.0..9.6) with same appearance
        feat_a = [0.8] + [0.05] * 23
        feat_other = [0.05] * 12 + [0.8] + [0.05] * 11

        def _mk(tid, ts, s0, vs, d0, vd, vtype="car", feat=None):
            pts = [{"t": t, "s": s0 + vs * (t - ts[0]), "d": d0 + vd * (t - ts[0]),
                    "X": -(d0 + vd * (t - ts[0])), "Z": 12.0, "meas_std": 0.6, "clipped": False,
                    "box": [200, 200, 300, 280], "conf": 0.9} for t in ts]
            obs = [{"t": t, "box": [200, 200, 300, 280], "cls": 2 if vtype == "car" else 7, "conf": 0.9, "feat": feat} for t in ts]
            return {"id": tid, "raw_ids": [tid], "vtype": vtype, "obs": obs, "pts": pts, "feat": feat}

        t63 = _mk(63, [7.8, 7.9, 8.0, 8.1, 8.2, 8.3], s0=100.0, vs=12.0, d0=7.0, vd=-1.5, feat=feat_a)
        # 0.7 s occlusion gap -> expected at s = 100 + 12*1.2 = 114.4, d = 7.0 - 1.5*1.2 = 5.2
        t65 = _mk(65, [9.0, 9.1, 9.2, 9.3, 9.4, 9.5], s0=114.5, vs=12.0, d0=5.1, vd=-1.5, feat=feat_a)
        # Distinct adjacent-lane car at d = 0.0 (same time range as t65, different lane & appearance)
        t70 = _mk(70, [9.0, 9.1, 9.2, 9.3, 9.4, 9.5], s0=115.0, vs=14.0, d0=0.0, vd=0.0, feat=feat_other)
        # Incompatible class (motorcycle) near t65 must NOT merge with truck
        t80 = _mk(80, [7.8, 7.9, 8.0, 8.1, 8.2, 8.3], s0=200.0, vs=10.0, d0=3.5, vd=0.0, vtype="truck", feat=feat_a)
        t81 = _mk(81, [9.0, 9.1, 9.2, 9.3, 9.4, 9.5], s0=212.0, vs=10.0, d0=3.5, vd=0.0, vtype="motorcycle", feat=feat_a)

        stitched = vehicle_tracks.stitch_tracklets([t63, t65, t70, t80, t81])
        by_id = {tr["id"]: tr for tr in stitched}
        self.assertIn(63, by_id)
        self.assertNotIn(65, by_id)
        self.assertEqual(by_id[63]["raw_ids"], [63, 65])
        self.assertEqual(len(by_id[63]["pts"]), 12)
        # Adjacent lane car & incompatible truck/motorcycle stay separate
        self.assertIn(70, by_id)
        self.assertIn(80, by_id)
        self.assertIn(81, by_id)

        # Regression: slower lane-1 car (#35, vs=5.8, d=3.9) must NOT stitch onto a faster lane-2 cut-in SUV
        # (#90, vs=12.6, d=5.7->4.6) 1.1 s later even if both are white (different lane + impossible dv_s jump).
        t35 = _mk(35, [7.3, 7.4, 7.5, 7.6, 7.7, 7.8], s0=154.5, vs=5.8, d0=3.78, vd=0.3, feat=feat_a)
        t90 = _mk(90, [8.9, 9.0, 9.1, 9.2, 9.3, 9.4], s0=167.0, vs=12.6, d0=5.67, vd=-1.2, feat=feat_a)
        stitched_sep = vehicle_tracks.stitch_tracklets([t35, t90])
        self.assertEqual(sorted(tr["id"] for tr in stitched_sep), [35, 90])

    def test_split_id_switches_separates_border_exiting_car_from_emerging_cutin_suv(self):
        # Regression for Video 1 track #43: foreground passing SUV exits left edge (x1=0) right in front of
        # an emerging cutting-in white SUV 2 lanes left (d jumps 4.40 -> 5.67, Z jumps 6.97 -> 8.52, bh drops 215 -> 147).
        pts_swapped = [
            {"t": 8.5, "s": 160.2, "d": 3.89, "X": -3.87, "Z": 7.47, "meas_std": 0.45, "clipped": False, "box": [12.3, 181.4, 294.7, 375.8], "conf": 0.9},
            {"t": 8.6, "s": 161.1, "d": 3.87, "X": -3.86, "Z": 6.99, "meas_std": 0.45, "clipped": False, "box": [0.0, 169.3, 265.2, 391.0], "conf": 0.9},
            {"t": 8.7, "s": 162.5, "d": 4.07, "X": -4.04, "Z": 6.94, "meas_std": 0.45, "clipped": False, "box": [0.0, 160.3, 226.5, 392.8], "conf": 0.9},
            {"t": 8.8, "s": 164.0, "d": 4.40, "X": -4.37, "Z": 6.97, "meas_std": 0.45, "clipped": False, "box": [0.0, 177.1, 170.5, 391.7], "conf": 0.9},
            # ID-switch onto background cutting-in SUV at t=8.9
            {"t": 8.9, "s": 167.0, "d": 5.67, "X": -5.61, "Z": 8.52, "meas_std": 0.45, "clipped": False, "box": [0.0, 203.8, 130.3, 350.4], "conf": 0.9},
            {"t": 9.0, "s": 169.2, "d": 6.34, "X": -6.27, "Z": 9.31, "meas_std": 0.45, "clipped": False, "box": [0.0, 216.1, 111.7, 336.6], "conf": 0.9},
            {"t": 9.2, "s": 171.5, "d": 6.14, "X": -6.04, "Z": 8.80, "meas_std": 0.45, "clipped": False, "box": [0.0, 231.7, 95.5, 345.2], "conf": 0.9},
            {"t": 9.5, "s": 174.2, "d": 4.98, "X": -4.87, "Z": 7.13, "meas_std": 0.45, "clipped": False, "box": [0.0, 255.2, 99.4, 386.5], "conf": 0.9},
            {"t": 9.7, "s": 176.6, "d": 4.58, "X": -4.49, "Z": 6.75, "meas_std": 0.45, "clipped": False, "box": [0.0, 271.2, 120.8, 400.2], "conf": 0.9},
        ]
        obs_swapped = [{"t": p["t"], "box": p["box"], "cls": 2, "conf": p["conf"]} for p in pts_swapped]
        segs = vehicle_tracks.split_id_switches(obs_swapped, pts_swapped, frame_w=960.0)
        self.assertEqual(len(segs), 2)
        self.assertAlmostEqual(segs[0][1][-1]["t"], 8.8, places=2)
        self.assertAlmostEqual(segs[1][1][0]["t"], 8.9, places=2)
        # Post-split Car B segment clearly moves inward (6.34 -> 4.58)
        self.assertGreater(max(p["d"] for p in segs[1][1]) - segs[1][1][-1]["d"], 1.5)

        # Normal fast lane change must NOT be split
        pts_smooth = [
            {"t": round(1.0 + 0.1 * i, 2), "s": 20.0 + 1.5 * i, "d": 3.5 - 0.35 * i,
             "X": -(3.5 - 0.35 * i), "Z": 12.0 - 0.4 * i, "meas_std": 0.45, "clipped": False,
             "box": [220.0 + 15.0 * i, 200.0, 340.0 + 15.0 * i, 290.0 + 4.0 * i], "conf": 0.9}
            for i in range(8)
        ]
        obs_smooth = [{"t": p["t"], "box": p["box"], "cls": 2, "conf": 0.9} for p in pts_smooth]
        self.assertEqual(len(vehicle_tracks.split_id_switches(obs_smooth, pts_smooth, frame_w=960.0)), 1)

    def test_classify_detects_turning_vehicle_instead_of_parked_regression(self):
        # Regression for d3_fast_2 r11: drives forward then turns sharply right across 13 m laterally
        t = [round(0.5 * i, 2) for i in range(16)]
        s = [28.0, 30.5, 33.0, 35.5, 37.5, 39.0, 39.8, 40.2, 40.5, 40.8, 41.0, 41.0, 40.6, 40.0, 39.4, 38.8]
        d = [15.5, 16.8, 18.2, 19.5, 20.4, 21.0, 21.2, 20.6, 18.0, 14.5, 10.5, 7.0, 4.5, 3.2, 2.5, 2.2]
        self.assertEqual(vehicle_tracks.classify(t, s, d, None), "turning")

    def test_scene_builder_replays_free_path_turning_and_spawns_mid_clip_entrants(self):
        spec, _ = scene_spec.normalize({
            "road": {"type": "straight", "lanes_per_direction": 2, "one_way": False},
            "ego": {"lane": "right", "speed_kmh": 50.0, "behavior": "cruise"},
            "actors": [],
            "replay": [
                # Turning vehicle ahead of ego and r_mid (s=155..158 m): keeps true turning heading and spawns at t=0.0
                {
                    "id": "r_turn", "type": "van", "color": "white", "kind": "turning",
                    "path": [[2.0, 155.0, 7.0], [3.0, 156.0, 4.0], [4.0, 157.0, 0.5], [5.0, 158.0, -3.0]],
                    "speed": [[2.0, 12.0], [5.0, 12.0]],
                },
                # Mid-clip same-direction entrant: must back-extrapolate to a valid on-road t=0.0 start (no spawn_at_s)
                {
                    "id": "r_mid", "type": "pickup", "color": "blue", "kind": "same",
                    "path": [[3.0, 65.0, 3.5], [4.0, 88.0, 3.5], [5.0, 111.0, 3.5]],
                    "speed": [[3.0, 82.8], [5.0, 82.8]],
                },
            ],
            "event": {"type": "none"},
        })
        with tempfile.TemporaryDirectory() as tmp:
            plan = scene_builder.build(spec, tmp, "free_turn")
            with open(os.path.join(tmp, "free_turn_scene_obj.txt"), encoding="utf-8") as f:
                objs = ast.literal_eval(f.readline())
        self.assertIn("r_turn", plan["idmap"])
        vid_t = plan["idmap"]["r_turn"]
        self.assertEqual(objs[vid_t]["type"], "van")
        kt_t = plan["agents"][vid_t]["kinematic_track"]
        # Rule 1: Every vehicle spawns at t = 0.0 (no mid-sim spawn_at_s pop-in) with continuous full-scenario track
        self.assertEqual(plan["agents"][vid_t].get("spawn_at_s", 0.0), 0.0)
        self.assertAlmostEqual(kt_t[0][0], 0.0, places=2)
        # Crossing heading during the turn window (t ~ 3.0 s) must point across the road (> 40 deg), NOT clamped to ±18 deg!
        mid_rows = [row for row in kt_t if 2.4 <= row[0] <= 4.4]
        self.assertTrue(any(abs(row[3]) > 40.0 for row in mid_rows))
        self.assertIn("r_mid", plan["idmap"])
        vid_m = plan["idmap"]["r_mid"]
        self.assertEqual(objs[vid_m]["type"], "pickup")
        self.assertEqual(plan["agents"][vid_m].get("spawn_at_s", 0.0), 0.0)
        self.assertAlmostEqual(plan["agents"][vid_m]["kinematic_track"][0][0], 0.0, places=2)

    def test_crossroad_replay_places_tracked_vehicles_with_fine_types_and_respects_crash_corridor(self):
        spec, _ = scene_spec.normalize({
            "road": {"type": "crossroad", "lanes_per_direction": 2, "traffic_signals": True},
            "ego": {"lane": "right", "speed_kmh": 36.0, "behavior": "cruise"},
            "actors": [
                {"id": "c1", "type": "van", "relation": "cross_left", "lane": "same",
                 "distance_m": 6.0, "speed_kmh": 30.0, "behavior": "crossing", "color": "silver"},
            ],
            "replay": [
                # Stopped left-lane queue SUV
                {"id": "r10", "type": "suv", "color": "black", "kind": "parked",
                 "path": [[0.0, 18.0, 3.5], [2.0, 18.1, 3.5]], "speed": [[0.0, 0.0], [2.0, 0.0]]},
                # Stopped cross-street bus waiting on right arm
                {"id": "r11", "type": "bus", "color": "yellow", "kind": "parked",
                 "path": [[0.0, 42.0, -18.0], [2.0, 42.0, -18.0]], "speed": [[0.0, 0.0], [2.0, 0.0]]},
                # Moving oncoming pickup on southbound arm
                {"id": "r12", "type": "pickup", "color": "red", "kind": "oncoming",
                 "path": [[0.0, 78.0, 7.0], [2.0, 62.0, 7.0]], "speed": [[0.0, 28.8], [2.0, 28.8]]},
                # Car parked directly in ego's path at s=20, d=0 -> must be filtered by crash corridor!
                {"id": "r_block", "type": "car", "color": "gray", "kind": "parked",
                 "path": [[0.0, 20.0, 0.0], [2.0, 20.0, 0.0]], "speed": [[0.0, 0.0], [2.0, 0.0]]},
            ],
            "event": {"type": "collision", "actor_id": "c1", "time_s": 3.6},
        })
        with tempfile.TemporaryDirectory() as tmp:
            plan = scene_builder.build(spec, tmp, "cr_replay")
            with open(os.path.join(tmp, "cr_replay_scene_obj.txt"), encoding="utf-8") as f:
                objs = ast.literal_eval(f.readline())
        self.assertIn("r10", plan["idmap"])
        self.assertIn("r11", plan["idmap"])
        self.assertIn("r12", plan["idmap"])
        self.assertNotIn("r_block", plan["idmap"])
        self.assertEqual(objs[plan["idmap"]["r10"]]["type"], "suv")
        self.assertEqual(objs[plan["idmap"]["r11"]]["type"], "bus")
        self.assertEqual(objs[plan["idmap"]["r12"]]["type"], "pickup")
        self.assertIn("kinematic_track", plan["agents"][plan["idmap"]["r12"]])

    def test_one_way_highway_never_promotes_cutin_to_crossing_and_preserves_crossroad_occluders(self):
        from agents import local_pipeline
        from agents.stages.stage02_crash_analysis import stage02_vehicle_tracker as vehicle_tracker
        # Regression 1 (Video 1): on a one-way straight highway, a car moving left-to-right with wide AR
        # must stay 'merging_from_left' (never 'crossing_from_left').
        obs_cut = [
            {"t": 6.0, "box": [120, 210, 280, 295], "label": "white suv", "type": "suv", "color": "white", "X": -4.5, "Z": 14.0, "ar": 1.88},
            {"t": 6.8, "box": [240, 200, 420, 295], "label": "white suv", "type": "suv", "color": "white", "X": -1.5, "Z": 10.0, "ar": 1.89},
        ]
        tr_cut = vehicle_tracker._summarize_track(23, obs_cut)
        res = vehicle_tracker.analyze_tracks(
            [tr_cut], 960, 7.2,
            roads={"lanes": 3, "intersection": 0.11},
            ego_motion={"ego_stopped": False, "camera_steady": False},
            edges={"one_way": True, "edge_right": "barrier", "edge_left": "shoulder"},
            ego_speed_kmh=66.0,
        )
        self.assertEqual(res["first_vehicle"]["approach"], "merging_from_left")

        # Regression 2 (Video 3): crossroad apply_replay preserves occluder b-actors with synced fine types
        # while replaying non-occluder tracks without duplicating the occluder IDs.
        spec, _ = scene_spec.normalize({
            "road": {"type": "crossroad", "lanes_per_direction": 3},
            "ego": {"lane": "right", "speed_kmh": 34.0, "behavior": "cruise"},
            "actors": [
                {"id": "c1", "type": "suv", "relation": "cross_left", "lane": "same", "distance_m": 6.0, "speed_kmh": 38.0, "behavior": "crossing"},
                {"id": "b1", "type": "car", "relation": "ahead", "lane": "left", "distance_m": 15.0, "speed_kmh": 0.0, "behavior": "stopped"},
            ],
            "event": {"type": "collision", "actor_id": "c1", "time_s": 3.6},
        })
        spec["actors"][1]["occluder"] = True
        spec["actors"][1]["track_id"] = 7
        tracks = [
            {"id": 7, "raw_ids": [7], "type": "pickup", "type_confidence": 0.80, "color": "blue", "kind": "same",
             "t": [0.0, 1.0, 2.0], "s": [15.0, 18.0, 21.0], "z": [15.0, 10.0, 5.0], "d": [3.5, 3.5, 3.5], "v": [3.0, 3.0, 3.0],
             "first_t": 0.0, "last_t": 2.0},
            {"id": 16, "raw_ids": [16], "type": "van", "type_confidence": 0.82, "color": "black", "kind": "parked",
             "t": [0.4, 1.4, 2.4], "s": [40.0, 40.0, 40.0], "z": [35.0, 25.0, 15.0], "d": [-14.0, -14.0, -14.0], "v": [0.0, 0.0, 0.0],
             "first_t": 0.4, "last_t": 2.4},
        ]
        local_pipeline._sync_actor_types_from_tracks(spec, tracks)
        local_pipeline.apply_replay(spec, {"tracks": tracks, "lane_samples": [], "t_v0": 0.0}, 3.6, log_fn=lambda m: None)
        b1 = next(a for a in spec["actors"] if a["id"] == "b1")
        self.assertEqual(b1["type"], "pickup")
        self.assertEqual([r["id"] for r in spec["replay"]], ["r16"])
        self.assertEqual(spec["replay"][0]["type"], "van")

    def test_tracks_manifest_and_visual_renderer_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            vid_in = os.path.join(tmp, "in.mp4")
            vid_out = os.path.join(tmp, "dashcam_tracked.mp4")
            w = cv2.VideoWriter(vid_in, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))
            for k in range(12):
                fr = np.full((360, 640, 3), 80 + k * 4, dtype=np.uint8)
                w.write(fr)
            w.release()
            tracks = [{
                "id": 7, "raw_ids": [7, 12], "type": "suv", "type_confidence": 0.91,
                "type_probs": {"suv": 0.91, "car": 0.06}, "color": "white", "orientation": "rear",
                "kind": "same", "first_t": 0.0, "last_t": 1.0, "n_obs": 6,
                "phys_height_m": 1.78, "phys_width_m": 1.98,
                "t": [0.0, 0.5, 1.0], "s": [15.0, 22.0, 29.0], "z": [15.0, 14.0, 13.0],
                "d": [3.5, 3.4, 3.3], "v": [14.0, 14.0, 14.0], "heading": [0.0, 0.0, 0.0],
                "frames": [
                    {"t": 0.0, "box": [220, 180, 310, 250], "conf": 0.92, "X": -3.5, "Z": 15.0, "s": 15.0, "d": 3.5, "clipped": False},
                    {"t": 0.5, "box": [225, 178, 320, 255], "conf": 0.94, "X": -3.4, "Z": 14.0, "s": 22.0, "d": 3.4, "clipped": False},
                    {"t": 1.0, "box": [230, 175, 330, 260], "conf": 0.95, "X": -3.3, "Z": 13.0, "s": 29.0, "d": 3.3, "clipped": False},
                ],
            }]
            manifest = vehicle_tracks.build_tracks_manifest(
                tracks, video=vid_in, cam=camera_geom.Camera(640, 360, 400, 320, 160, 1.3),
                ego_type="car", roles={7: "replay"}, duration_s=1.2,
            )
            self.assertEqual(manifest["summary"]["total_tracks"], 1)
            self.assertEqual(manifest["summary"]["by_type"], {"suv": 1})
            out = track_visualizer.render_tracked_video(vid_in, manifest, vid_out, t0=0.0, t1=1.2, width=640)
            self.assertTrue(os.path.exists(out))
            self.assertGreater(os.path.getsize(out), 1000)

    def test_barrier_style_resolution_uses_real_meshes_and_never_spawns_wooden_sawhorses(self):
        from agents import motion_runner
        from unittest import mock
        import types

        # Style resolution per side and AS_BARRIER_STYLE env override
        rp = {"edge_right": "barrier", "edge_left": "barrier", "barrier_right": "jersey", "barrier_left": "guardrail", "one_way": True}
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AS_BARRIER_STYLE", None)
            self.assertEqual(motion_runner.resolve_barrier_style(rp, "right"), "jersey")
            self.assertEqual(motion_runner.resolve_barrier_style(rp, "left"), "guardrail")
            self.assertEqual(motion_runner.resolve_barrier_style({"edge_right": "shoulder"}, "right"), "none")
        with mock.patch.dict(os.environ, {"AS_BARRIER_STYLE": "none"}):
            self.assertEqual(motion_runner.resolve_barrier_style(rp, "right"), "none")

        # Fake blueprint supporting mesh_path -> verify jersey/guardrail mesh set, auto-yaw from Y-long bbox, and skip on none
        class _FakeBP:
            def __init__(self, allow_mesh=True):
                self.allow_mesh = allow_mesh
                self.attrs = {}
            def has_attribute(self, k):
                return (k == "mesh_path" and self.allow_mesh) or k == "role_name"
            def set_attribute(self, k, v):
                self.attrs[k] = v

        class _FakeLib:
            def __init__(self, bp):
                self.bp = bp
            def filter(self, pat):
                return [self.bp]

        class _FakeActor:
            def __init__(self, aid, ext=(0.35, 2.0, 0.55)):
                self.id = aid
                self.bounding_box = types.SimpleNamespace(
                    extent=types.SimpleNamespace(x=ext[0], y=ext[1], z=ext[2]),
                    location=types.SimpleNamespace(x=0.0, y=0.0, z=0.55),
                )
            def destroy(self):
                pass

        spawned_transforms = []
        class _FakeWorld:
            def __init__(self):
                self.nid = 100
            def try_spawn_actor(self, bp, tf):
                self.nid += 1
                if tf.location.z < 100.0:
                    spawned_transforms.append((bp.attrs.get("mesh_path"), tf.rotation.yaw))
                return _FakeActor(self.nid)

        fake_carla = types.SimpleNamespace(
            Location=lambda x=0, y=0, z=0: types.SimpleNamespace(x=x, y=y, z=z),
            Rotation=lambda pitch=0, yaw=0, roll=0: types.SimpleNamespace(pitch=pitch, yaw=yaw, roll=roll),
            Transform=lambda loc, rot: types.SimpleNamespace(location=loc, rotation=rot),
        )
        road_pl = {
            "centerline": [[0.0, 0.0], [20.0, 0.0]], "lanes": 2, "one_way": True,
            "edge_right": "barrier", "edge_left": "shoulder", "barrier_right": "guardrail", "shoulder_m": 3.0,
        }
        with mock.patch.dict(sys.modules, {"carla": fake_carla}):
            # Without mesh_path support -> spawns ZERO barriers (never wooden SM_StreetBarrier!)
            ids_no = []
            p0, f0 = motion_runner.spawn_barriers(_FakeWorld(), _FakeLib(_FakeBP(allow_mesh=False)), road_pl, ids_no)
            self.assertEqual((p0, f0, len(ids_no)), (0, 0, 0))
            # With mesh_path support -> spawns SM_Guardrail rotated +90 deg for Y-long extent
            ids_ok = []
            bp_ok = _FakeBP(allow_mesh=True)
            p1, f1 = motion_runner.spawn_barriers(_FakeWorld(), _FakeLib(bp_ok), road_pl, ids_ok)
            self.assertGreater(p1, 0)
            self.assertEqual(f1, 0)
            self.assertTrue(all("SM_Guardrail" in mp for mp, _ in spawned_transforms))
            self.assertTrue(all(abs(yw - 90.0) < 1e-3 for _, yw in spawned_transforms))
            self.assertEqual(bp_ok.attrs.get("role_name"), "road_barrier")

    def test_video1_fork_branch_vehicles_stay_on_branch_asphalt_not_grass_gore(self):
        # Regression: 22 m/s branch vehicle must not lag 5 m off the diverging left branch into the grass gore.
        spec, _ = scene_spec.normalize({
            "road": {
                "type": "straight", "lanes_per_direction": 4, "one_way": True,
                "lane_profile": [
                    {"d0": None, "d1": 67.0, "n": 5, "m": 0},
                    {"d0": 67.0, "d1": None, "n": 4, "m": 1, "branch": {"side": "left", "rise_m": 6.0}},
                ],
            },
            "ego": {"lane": "right", "lane_index": 4, "speed_kmh": 67.0, "behavior": "cruise"},
            "actors": [],
            "replay": [{
                "id": "r25", "type": "suv", "color": "white", "kind": "same",
                "path": [[0.0, 20.0, 14.0], [2.0, 64.0, 14.0], [4.0, 108.0, 17.5], [6.0, 152.0, 22.0], [8.0, 196.0, 24.0]],
                "speed": [[0.0, 79.2], [8.0, 79.2]],
            }],
            "event": {"type": "none"},
        })
        with tempfile.TemporaryDirectory() as tmp:
            plan = scene_builder.build(spec, tmp, "fork_branch_test")
        vid = plan["idmap"]["r25"]
        kt = plan["agents"][vid]["kinematic_track"]
        fork = plan["road"]["fork"]
        s_b = fork["s_b"]
        from agents.stages.stage06_map.stage06_road_frame import RoadFrame
        rf = RoadFrame(plan["road"]["centerline"])
        for row in kt:
            sx, dy = rf.to_sd(row[1], row[2])
            if sx > s_b + 5.0:
                f_d = fork["diverge_d_m"] * scene_builder._smooth((sx - s_b) / fork["diverge_len_m"])
                br_centre = -0.5 * scene_builder.W + f_d
                # Must stay directly on the branch lane asphalt (within 0.6 m of branch centre, never in grass gore!)
                self.assertLess(abs(dy - br_centre), 0.6, f"Vehicle drifted off branch at s={sx:.1f}: d={dy:.2f} vs br={br_centre:.2f}")

    def test_straight_road_rejects_offroad_parking_lot_cars_and_ltap_timing_plus_gap_front_car(self):
        from agents import local_pipeline
        from agents.stages.stage11_check_export import scenario_check
        from agents.stages.stage02_crash_analysis import stage02_vehicle_tracker as vehicle_tracker
        # 1) Off-road parking lot cars (Video 2 r12/r32/r34 at d=+12..22 m) must NOT spawn in the grass
        spec, _ = scene_spec.normalize({
            "road": {"type": "straight", "lanes_per_direction": 2, "one_way": False},
            "ego": {"lane": "left", "speed_kmh": 0.0, "behavior": "stopped"},
            "actors": [
                {"id": "c1", "type": "car", "relation": "cross_left", "lane": "same", "distance_m": 6.5,
                 "speed_kmh": 20.0, "behavior": "turning_left", "color": "brown"},
                {"id": "c2", "type": "van", "relation": "behind", "lane": "right", "distance_m": 7.0,
                 "speed_kmh": 50.0, "behavior": "driving", "color": "brown"},
                {"id": "b1", "type": "car", "relation": "ahead", "lane": "same", "distance_m": 9.7,
                 "speed_kmh": 0.0, "behavior": "stopped", "color": "white"},
            ],
            "replay": [
                {"id": "r34", "type": "suv", "color": "black", "kind": "turning",
                 "path": [[2.0, 20.4, 21.3], [4.0, 17.0, 16.0], [6.0, 13.8, 11.5]],
                 "speed": [[2.0, 10.0], [6.0, 10.0]]},
                {"id": "r32", "type": "car", "color": "white", "kind": "crossing",
                 "path": [[2.0, 19.0, 16.6], [4.0, 19.0, 13.5], [6.0, 19.1, 10.3]],
                 "speed": [[2.0, 6.0], [6.0, 6.0]]},
            ],
            "event": {"type": "collision", "actor_id": "c1", "actor2_id": "c2", "time_s": 14.2},
        })
        with tempfile.TemporaryDirectory() as tmp:
            plan = scene_builder.build(spec, tmp, "v2_ltap_gap")
            obj_txt = open(os.path.join(tmp, "v2_ltap_gap_scene_obj.txt")).read().splitlines()[0]
            objs = ast.literal_eval(obj_txt)
        # Off-road parking lot cars rejected!
        self.assertNotIn("r34", plan["idmap"])
        self.assertNotIn("r32", plan["idmap"])
        # Stopped white front car (b1) preserved ahead of crossing point so c1 threads between ego (v1) and front car!
        self.assertIn("b1", plan["idmap"])
        vid_front = plan["idmap"]["b1"]
        self.assertGreater(objs[vid_front]["location"][0], objs["v1"]["location"][0] + 12.0)
        self.assertEqual(plan["agents"][vid_front]["mode"], "static")
        # Curve-aware LTAP arrival time gives c2 realistic approach time (> 4.2 s, not naive 3.5 s!)
        self.assertGreater(plan["expect"]["time_s"], 4.2)

        # 2) Stopped front car with brief crossing occlusion jitter stays stationary=True and is preserved by apply_replay
        obs_lead = [
            {"t": 6.0, "box": [380, 260, 520, 380], "type": "car", "color": "white", "X": 0.1, "Z": 8.0, "ar": 1.16},
            {"t": 13.5, "box": [410, 260, 520, 380], "type": "car", "color": "white", "X": 1.4, "Z": 7.4, "ar": 0.92},
            {"t": 16.0, "box": [380, 260, 520, 380], "type": "car", "color": "white", "X": 0.0, "Z": 7.8, "ar": 1.16},
        ]
        s_lead = vehicle_tracker._summarize_track(9, obs_lead)
        self.assertTrue(s_lead["stationary"])

        # Nested duplicate box on c1 (e.g. Video 2 tr40 inside tr14) must NOT beat the real right-lane striker c2
        tr_c1 = vehicle_tracker._summarize_track(14, [
            {"t": 12.0, "box": [120, 260, 320, 420], "type": "car", "color": "brown", "X": -3.5, "Z": 8.0, "ar": 1.25},
            {"t": 14.2, "box": [260, 250, 920, 520], "type": "car", "color": "brown", "X": 1.5, "Z": 3.5, "ar": 2.44},
            {"t": 14.8, "box": [240, 260, 920, 520], "type": "car", "color": "brown", "X": 1.8, "Z": 3.5, "ar": 2.61},
        ])
        tr_dup = vehicle_tracker._summarize_track(40, [
            {"t": 14.2, "box": [450, 280, 740, 440], "type": "car", "color": "brown", "X": 1.1, "Z": 4.5, "ar": 1.81},
            {"t": 14.8, "box": [460, 280, 740, 440], "type": "car", "color": "brown", "X": 1.2, "Z": 4.6, "ar": 1.75},
        ])
        tr_van = vehicle_tracker._summarize_track(46, [
            {"t": 14.8, "box": [780, 220, 955, 450], "type": "van", "color": "brown", "X": 4.8, "Z": 5.0, "ar": 0.76},
            {"t": 15.2, "box": [760, 215, 955, 445], "type": "van", "color": "brown", "X": 4.9, "Z": 8.5, "ar": 0.85},
        ])
        res_v2 = vehicle_tracker.analyze_tracks(
            [tr_c1, tr_dup, tr_van], 960, 14.2,
            roads={"lanes": 2, "intersection": 0.25},
            ego_motion={"ego_stopped": True, "camera_steady": True},
            edges={"one_way": False},
        )
        self.assertFalse(res_v2["ego_involved"])
        self.assertEqual(res_v2["second_vehicle"]["track_id"], 46)
        self.assertEqual(res_v2["second_vehicle"]["approach"], "right_lane_straight")

        spec_rep, _ = scene_spec.normalize({
            "road": {"type": "straight", "lanes_per_direction": 2, "one_way": False},
            "ego": {"lane": "left", "speed_kmh": 0.0, "behavior": "stopped"},
            "actors": [
                {"id": "c1", "type": "car", "relation": "cross_left", "lane": "same", "distance_m": 6.2,
                 "speed_kmh": 20.0, "behavior": "turning_left", "color": "brown"},
                {"id": "c2", "type": "van", "relation": "behind", "lane": "right", "distance_m": 6.7,
                 "speed_kmh": 50.0, "behavior": "driving", "color": "brown"},
                {"id": "b1", "type": "car", "relation": "ahead", "lane": "same", "distance_m": 9.7,
                 "speed_kmh": 0.0, "behavior": "stopped", "color": "white"},
            ],
            "event": {"type": "collision", "actor_id": "c1", "actor2_id": "c2", "time_s": 14.2},
        })
        spec_rep["actors"][0]["track_id"] = 14
        spec_rep["actors"][1]["track_id"] = 39
        spec_rep["actors"][2]["track_id"] = 9
        tracks_v2 = [
            {"id": 9, "raw_ids": [9], "type": "car", "color": "white", "kind": "parked",
             "t": [6.0, 14.2, 16.0], "s": [7.9, 7.5, 7.2], "z": [7.9, 7.5, 7.2], "d": [0.1, -0.5, 0.0], "v": [0.0, 0.0, 0.0],
             "first_t": 6.0, "last_t": 16.0},
            {"id": 14, "raw_ids": [14], "type": "car", "color": "brown", "kind": "turning",
             "t": [10.0, 14.2, 16.0], "s": [10.0, 7.0, 6.0], "z": [10.0, 7.0, 6.0], "d": [5.0, -1.0, -4.0], "v": [5.0, 5.0, 5.0],
             "first_t": 10.0, "last_t": 16.0},
            {"id": 39, "raw_ids": [39], "type": "van", "color": "brown", "kind": "same",
             "t": [14.8, 16.0], "s": [6.0, 20.0], "z": [6.0, 20.0], "d": [-3.5, -3.5], "v": [13.0, 13.0],
             "first_t": 14.8, "last_t": 16.0},
        ]
        skip_ids = local_pipeline.apply_replay(spec_rep, {"tracks": tracks_v2, "lane_samples": [], "t_v0": 6.0}, 14.2, log_fn=lambda m: None)
        self.assertEqual(skip_ids, [14, 39])
        self.assertTrue(any(a["id"] == "b1" and a["behavior"] == "stopped" for a in spec_rep["actors"]))

        # 3) Adaptive timing feedback in scenario_check corrects a 2.5 s early arrival with start_delay_s
        with tempfile.TemporaryDirectory() as tmp:
            import json
            traj = {
                "dt": 0.05,
                "actors": {
                    "v2": {"samples": [[0.5 * i, 80.5, -2.0 + 0.7 * i, 0.0, 90.0, 4.0] for i in range(15)]},   # reaches (80.5, 5.0) at t=5.0 s
                    "v3": {"samples": [[0.5 * i, 45.5 + 7.0 * i, 5.0, 0.0, 0.0, 14.0] for i in range(15)]},   # reaches (80.5, 5.0) at t=2.5 s
                },
            }
            with open(os.path.join(tmp, "sc_trajectories.json"), "w") as f:
                json.dump(traj, f)
            plan_ck = {"agents": {"v2": {"mode": "drive", "speed_kmh": 20.0}, "v3": {"mode": "drive", "speed_kmh": 50.0}}}
            adapt = scenario_check._adaptive_timing_variant(tmp, "sc", plan_ck, {"type": "collision", "actors": ["v2", "v3"]})
            self.assertIsNotNone(adapt)
            self.assertAlmostEqual(adapt["start_delay_s"], 2.5, delta=0.2)

    def test_video2_rejects_post_crash_random_spawn_and_recovers_real_onroad_traffic(self):
        from agents import local_pipeline
        # 1) apply_replay drops post-crash tracks across all collision scenarios, preserves real moving oncoming
        # cars (r44), and fixes far-field perspective-drift 'turning' tracks (r28) back to lane-following 'same'.
        spec, _ = scene_spec.normalize({
            "road": {"type": "straight", "lanes_per_direction": 2, "one_way": False},
            "ego": {"lane": "left", "speed_kmh": 0.0, "behavior": "stopped"},
            "actors": [
                {"id": "c1", "type": "car", "relation": "cross_left", "lane": "same", "distance_m": 6.5,
                 "speed_kmh": 20.0, "behavior": "turning_left", "color": "brown"},
                {"id": "c2", "type": "van", "relation": "behind", "lane": "right", "distance_m": 7.0,
                 "speed_kmh": 50.0, "behavior": "driving", "color": "brown"},
                {"id": "b1", "type": "car", "relation": "ahead", "lane": "same", "distance_m": 9.7,
                 "speed_kmh": 0.0, "behavior": "stopped", "color": "white"},
            ],
            "event": {"type": "collision", "actor_id": "c1", "actor2_id": "c2", "time_s": 14.2},
        })
        spec["actors"][0]["track_id"] = 14
        spec["actors"][1]["track_id"] = 46
        spec["actors"][2]["track_id"] = 9
        t_v0 = 6.2
        tracks = [
            {"id": 9, "raw_ids": [9], "type": "car", "color": "white", "kind": "parked",
             "t": [6.2, 14.2], "s": [7.9, 6.6], "z": [7.9, 6.6], "d": [0.1, 0.1], "v": [0.0, 0.0], "first_t": 6.2, "last_t": 14.2},
            {"id": 14, "raw_ids": [14], "type": "car", "color": "brown", "kind": "turning",
             "t": [6.2, 14.2], "s": [10.7, 2.9], "z": [10.7, 2.9], "d": [6.1, -2.5], "v": [2.0, 2.0], "first_t": 6.2, "last_t": 14.2},
            {"id": 46, "raw_ids": [46], "type": "van", "color": "brown", "kind": "same",
             "t": [14.2, 15.0], "s": [6.0, 12.0], "z": [6.0, 12.0], "d": [-6.0, -6.0], "v": [13.0, 13.0], "first_t": 14.2, "last_t": 15.0},
            # Real straight right-lane car mislabeled 'turning' by far-field drift
            {"id": 28, "raw_ids": [28], "type": "suv", "color": "black", "kind": "turning",
             "t": [7.8, 9.8, 11.8, 13.8, 15.3], "s": [4.4, 16.0, 28.0, 40.0, 51.4], "z": [4.4, 16.0, 28.0, 40.0, 51.4],
             "d": [-4.8, -4.4, -4.1, -12.0, -24.0], "v": [6.6, 6.6, 6.6, 6.6, 6.6], "first_t": 7.8, "last_t": 15.3},
            # Real far-field oncoming car approaching from 54.5 m -> 6.0 m
            {"id": 44, "raw_ids": [44], "type": "car", "color": "black", "kind": "oncoming",
             "t": [13.8, 15.0, 16.5, 18.0, 19.3], "s": [54.5, 42.0, 28.0, 15.0, 6.0], "z": [54.5, 42.0, 28.0, 15.0, 6.0],
             "d": [-3.8, -3.6, -1.5, 2.4, 3.2], "v": [-10.0, -10.0, -10.0, -10.0, -10.0], "first_t": 13.8, "last_t": 19.3},
            # Late post-crash spawn track (t_first = 14.8 > 14.2 + 0.3) -> must be dropped
            {"id": 51, "raw_ids": [51], "type": "car", "color": "white", "kind": "crossing",
             "t": [14.8, 16.0], "s": [18.0, 18.2], "z": [18.0, 18.2], "d": [2.0, 4.0], "v": [2.0, 2.0], "first_t": 14.8, "last_t": 16.0},
            # Late mid-road free-path jitter track (sim t = 6.7 s) -> must be rejected by scene_builder
            {"id": 37, "raw_ids": [37], "type": "car", "color": "white", "kind": "crossing",
             "t": [12.9, 14.5], "s": [19.0, 19.1], "z": [19.0, 19.1], "d": [17.1, 7.4], "v": [2.9, 2.9], "first_t": 12.9, "last_t": 14.5},
        ]
        local_pipeline.apply_replay(spec, {"tracks": tracks, "lane_samples": [], "t_v0": t_v0}, 14.2, log_fn=lambda m: None)
        by_id = {r["id"]: r for r in spec["replay"]}
        self.assertNotIn("r51", by_id)
        self.assertEqual(by_id["r28"]["kind"], "same")
        self.assertEqual(by_id["r44"]["kind"], "oncoming")
        spec, _ = scene_spec.normalize(spec)
        with tempfile.TemporaryDirectory() as tmp:
            plan = scene_builder.build(spec, tmp, "v2_recovery")
        self.assertNotIn("r37", plan["idmap"])
        self.assertIn("r28", plan["idmap"])
        self.assertIn("r44", plan["idmap"])

    def test_kinematic_collision_handover_ignores_adjacent_lane_and_releases_on_impact(self):
        import types
        from agents import motion_runner

        def _fake_actor(x, y, yaw, vx=0.0, vy=0.0):
            state = {"sim_phys": False, "vel": None, "ang": None, "ctrl": None}
            act = types.SimpleNamespace(
                is_alive=True,
                get_location=lambda: types.SimpleNamespace(x=x, y=y, z=0.2),
                get_transform=lambda: types.SimpleNamespace(rotation=types.SimpleNamespace(yaw=yaw)),
                get_velocity=lambda: types.SimpleNamespace(x=vx, y=vy, z=0.0),
                set_simulate_physics=lambda flag: state.__setitem__("sim_phys", flag),
                set_target_velocity=lambda v: state.__setitem__("vel", (v.x, v.y, v.z)),
                set_target_angular_velocity=lambda w: state.__setitem__("ang", (w.x, w.y, w.z)),
                apply_control=lambda c: state.__setitem__("ctrl", c),
                _state=state,
            )
            return act

        fake_carla = types.SimpleNamespace(
            Vector3D=lambda x, y, z: types.SimpleNamespace(x=x, y=y, z=z),
            VehicleControl=lambda **kw: types.SimpleNamespace(**kw),
        )
        # Adjacent-lane passing vehicle (3.5 m across, parallel heading 0 deg) must NOT trigger handover
        kin_car = _fake_actor(50.0, 0.0, yaw=0.0)
        adj_car = _fake_actor(49.0, 3.5, yaw=0.0, vx=18.0, vy=0.0)
        self.assertFalse(motion_runner.imminent_kinematic_contact(adj_car, kin_car, kin_speed_ms=10.0))

        # Perpendicular T-bone vehicle closing on the side of the kinematic car MUST trigger pre-contact handover
        tbone_car = _fake_actor(50.0, -4.0, yaw=90.0, vx=0.0, vy=12.0)
        self.assertTrue(motion_runner.imminent_kinematic_contact(tbone_car, kin_car, kin_speed_ms=0.0))

        # release_kinematic_to_physics turns on physics, releases handbrake, and transfers impact momentum + yaw spin
        ok = motion_runner.release_kinematic_to_physics(
            kin_car, (50.0, 0.0, 0.0, 2.0), hitter_actor=tbone_car, carla_mod=fake_carla,
        )
        self.assertTrue(ok)
        self.assertTrue(kin_car._state["sim_phys"])
        self.assertFalse(kin_car._state["ctrl"].hand_brake)
        self.assertGreater(kin_car._state["vel"][1], 5.0)

    def test_crossroad_oriented_footprint_preserves_lead_suv_and_rejects_late_ghost_spawn(self):
        # Video 3 regression: lead SUV directly ahead of ego (r2) must NOT be dropped by adjacent left-lane occluders,
        # and an off-arm track that only enters via blind post-track extrapolation after the crash must be rejected.
        spec, _ = scene_spec.normalize({
            "road": {"type": "crossroad", "lanes_per_direction": 2, "one_way": False},
            "ego": {"lane": "right", "speed_kmh": 34.0, "behavior": "cruise"},
            "actors": [
                {"id": "c1", "type": "suv", "relation": "cross_left", "lane": "same", "distance_m": 32.0,
                 "speed_kmh": 38.0, "behavior": "crossing", "color": "silver"},
                {"id": "b1", "type": "car", "relation": "ahead", "lane": "left", "distance_m": 15.0,
                 "speed_kmh": 0.0, "behavior": "stopped", "occluder": True},
                {"id": "b2", "type": "car", "relation": "ahead", "lane": "left", "distance_m": 22.0,
                 "speed_kmh": 0.0, "behavior": "stopped", "occluder": True},
            ],
            "replay": [
                {"id": "r2", "type": "suv", "color": "blue", "kind": "same",
                 "path": [[0.0, 19.0, 0.0], [1.5, 36.0, 0.0], [3.5, 59.0, 0.0]],
                 "speed": [[0.0, 41.0], [3.5, 41.0]]},
                {"id": "r13", "type": "van", "color": "white", "kind": "oncoming",
                 "path": [[0.3, 57.5, -28.0], [2.4, 57.5, -31.0]],
                 "speed": [[0.3, 6.0], [2.4, 6.0]]},
            ],
            "event": {"type": "collision", "actor_id": "c1", "time_s": 3.3},
        })
        with tempfile.TemporaryDirectory() as tmp:
            plan = scene_builder.build(spec, tmp, "v3_oriented_fp")
        self.assertIn("r2", plan["idmap"])
        self.assertNotIn("r13", plan["idmap"])

    def test_crossroad_replay_snaps_to_lanes_and_clips_post_crash_shake(self):
        # Regression: noisy crossroad tracks (diagonal N/S drift, post-crash U-turn on oncoming truck,
        # and waiting cross-street cars with perpendicular jitter) must stay strictly lane-aligned, never weaving.
        spec, _ = scene_spec.normalize({
            "road": {"type": "crossroad", "lanes_per_direction": 3, "one_way": False},
            "ego": {"lane": "right", "speed_kmh": 34.0, "behavior": "cruise"},
            "actors": [
                {"id": "c1", "type": "suv", "relation": "cross_left", "lane": "same", "distance_m": 32.0,
                 "speed_kmh": 38.0, "behavior": "crossing", "color": "silver"},
            ],
            "replay": [
                # Oncoming truck on North arm that has a wild post-crash U-turn at t=3.6 s
                {"id": "r19", "type": "truck", "color": "white", "kind": "turning",
                 "path": [[0.7, 85.2, 8.6], [1.7, 68.0, 6.0], [2.7, 56.0, 7.0], [3.6, 65.0, 12.0]],
                 "speed": [[0.7, 45.0], [3.6, 30.0]]},
                # Waiting cross-street car on East arm with perpendicular depth jitter
                {"id": "r10", "type": "suv", "color": "white", "kind": "same",
                 "path": [[0.0, 45.1, -19.3], [1.5, 47.0, -19.5], [3.0, 48.0, -18.0]],
                 "speed": [[0.0, 8.0], [3.0, 8.0]]},
                # Northbound car with slight diagonal drift
                {"id": "r1", "type": "suv", "color": "silver", "kind": "same",
                 "path": [[0.0, 10.0, 6.0], [0.7, 14.2, 6.8]],
                 "speed": [[0.0, 22.0], [0.7, 22.0]]},
            ],
            "event": {"type": "collision", "actor_id": "c1", "time_s": 3.6},
        })
        with tempfile.TemporaryDirectory() as tmp:
            plan = scene_builder.build(spec, tmp, "v3_lane_snap")
        # r19 snaps cleanly to a straight southbound lane (-90 deg, constant x, strictly decreasing y)
        vid19 = plan["idmap"]["r19"]
        kt19 = plan["agents"][vid19]["kinematic_track"]
        self.assertTrue(all(abs(row[3] - (-90.0)) < 1e-3 for row in kt19))
        self.assertEqual(len({round(row[1], 2) for row in kt19}), 1)
        self.assertLess(kt19[-1][2], kt19[0][2])
        # r10 becomes a clean static car waiting on the East arm westbound lane (180 deg)
        vid10 = plan["idmap"]["r10"]
        self.assertEqual(plan["agents"][vid10]["mode"], "static")
        # r1 snaps strictly to a straight northbound lane (+90 deg, constant x)
        vid1 = plan["idmap"]["r1"]
        kt1 = plan["agents"][vid1]["kinematic_track"]
        self.assertTrue(all(abs(row[3] - 90.0) < 1e-3 for row in kt1))
        self.assertEqual(len({round(row[1], 2) for row in kt1}), 1)
        # Same-lane crossroad headway: fast oncoming car behind slower car in same lane must never ghost through it
        spec_hw, _ = scene_spec.normalize({
            "road": {"type": "crossroad", "lanes_per_direction": 3, "one_way": False},
            "ego": {"lane": "right", "speed_kmh": 34.0, "behavior": "cruise"},
            "actors": [
                {"id": "c1", "type": "suv", "relation": "cross_left", "lane": "same", "distance_m": 32.0,
                 "speed_kmh": 38.0, "behavior": "crossing"},
                {"id": "b1", "type": "car", "relation": "ahead", "lane": "left", "distance_m": 18.0,
                 "speed_kmh": 0.0, "behavior": "stopped", "occluder": True, "track_id": 3},
            ],
            "replay": [
                {"id": "r_lead", "type": "suv", "kind": "oncoming",
                 "path": [[0.0, 68.0, 10.5], [2.0, 58.0, 10.5]], "speed": [[0.0, 18.0], [2.0, 18.0]]},
                {"id": "r_fast", "type": "truck", "kind": "oncoming",
                 "path": [[0.0, 90.0, 10.5], [2.0, 64.0, 10.5]], "speed": [[0.0, 45.0], [2.0, 45.0]]},
            ],
            "event": {"type": "collision", "actor_id": "c1", "time_s": 3.6},
        })
        # normalize() preserves occluder & track_id metadata
        self.assertTrue(spec_hw["actors"][1].get("occluder"))
        self.assertEqual(spec_hw["actors"][1].get("track_id"), 3)
        with tempfile.TemporaryDirectory() as tmp:
            plan_hw = scene_builder.build(spec_hw, tmp, "v3_hw")
        kt_lead = {row[0]: row[2] for row in plan_hw["agents"][plan_hw["idmap"]["r_lead"]]["kinematic_track"]}
        kt_fast = {row[0]: row[2] for row in plan_hw["agents"][plan_hw["idmap"]["r_fast"]]["kinematic_track"]}
        for t_k, y_f in kt_fast.items():
            if t_k in kt_lead:
                self.assertGreaterEqual(y_f - kt_lead[t_k], 6.5)

    def test_post_crash_emergency_braking_cuts_throttle_and_damps_velocity(self):
        import types
        from unittest import mock
        from agents import motion_runner
        vel = [15.0, 0.0, 0.0]
        set_vels = []
        fake_carla = types.SimpleNamespace(
            Vector3D=lambda x, y, z: types.SimpleNamespace(x=x, y=y, z=z),
            VehicleControl=lambda **kw: types.SimpleNamespace(**kw),
        )
        fake_v = types.SimpleNamespace(
            get_location=lambda: types.SimpleNamespace(x=100.0, y=0.0, z=0.2),
            get_transform=lambda: types.SimpleNamespace(rotation=types.SimpleNamespace(yaw=0.0)),
            get_velocity=lambda: types.SimpleNamespace(x=vel[0], y=vel[1], z=vel[2], length=lambda: (vel[0]**2 + vel[1]**2) ** 0.5),
            set_target_velocity=lambda v: set_vels.append((v.x, v.y, v.z)),
        )
        rp = [motion_runner._RoutePoint(types.SimpleNamespace(x=100.0 + 2.0 * k, y=0.0, z=0.0)) for k in range(20)]
        fol = motion_runner.RouteFollower(fake_v, rp, 60.0)
        fol.crash_time = 8.0
        with mock.patch.dict(sys.modules, {"carla": fake_carla}):
            c_imm = fol.control([], 0.05, now_abs=8.05, t_sim=8.05)
            self.assertEqual(c_imm.throttle, 0.0)
            self.assertGreaterEqual(c_imm.brake, 0.7)
            c_abs = fol.control([], 0.05, now_abs=8.35, t_sim=8.35)
            self.assertEqual(c_abs.throttle, 0.0)
            self.assertEqual(c_abs.brake, 1.0)
            self.assertTrue(len(set_vels) >= 1 and set_vels[-1][0] < 15.0)


if __name__ == "__main__":
    unittest.main()
