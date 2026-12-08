"""Unit and regression tests for multi-modal fine-grained vehicle type, emergency subtype,
color, and ego-type classification (agents/vehicle_classifier.py & agents/vehicle_tracks.box_color)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.stages.stage04_actor_interpretation import stage04_camera_geom as camera_geom
from agents.stages.stage02_crash_analysis import stage02_vehicle_classifier as vehicle_classifier
from agents.stages.stage04_actor_interpretation import stage04_vehicle_tracks as vehicle_tracks


class TestVehicleClassifier(unittest.TestCase):
    def test_fuse_track_type_combines_vlm_yolo_and_3d_physical_height(self):
        # Ambiguous VLM split between car (0.44) and truck (0.42), COCO truck, calibrated 3D height 3.1 m -> truck/bus
        vlm = {"car": 0.44, "truck": 0.42, "bus": 0.10, "suv": 0.04}
        vt, conf, top3 = vehicle_classifier.fuse_track_type(
            vlm_type_probs=vlm, coco_counts={"truck": 8}, phys_height_m=3.10, phys_width_m=2.45,
        )
        self.assertEqual(vt, "truck")
        self.assertGreater(conf, 0.65)
        self.assertIn("truck", top3)

        # Offline (no VLM): COCO bus + 3.2 m height stays 'bus' (not collapsed into 'truck')
        vt_bus, conf_bus, _ = vehicle_classifier.fuse_track_type(
            vlm_type_probs=None, coco_counts={"bus": 6}, phys_height_m=3.20, phys_width_m=2.55,
        )
        self.assertEqual(vt_bus, "bus")
        self.assertGreater(conf_bus, 0.70)

        # Clear VLM pickup on COCO car (common in dashcams!) promotes to 'pickup'
        vt_pk, conf_pk, _ = vehicle_classifier.fuse_track_type(
            vlm_type_probs={"pickup": 0.86, "suv": 0.08, "car": 0.04, "truck": 0.02},
            coco_counts={"car": 10}, phys_height_m=1.85,
        )
        self.assertEqual(vt_pk, "pickup")
        self.assertGreater(conf_pk, 0.70)

    def test_emergency_subtype_gating_requires_high_confidence_and_body_compatibility(self):
        # Low-confidence ambulance score (0.50) must NOT promote a normal white van
        vt_low, _, _ = vehicle_classifier.fuse_track_type(
            vlm_type_probs={"van": 0.85, "suv": 0.10, "car": 0.05},
            coco_counts={"car": 6},
            emergency_probs={"none": 0.45, "ambulance": 0.50, "police": 0.03, "firetruck": 0.02},
        )
        self.assertEqual(vt_low, "van")

        # High-confidence ambulance (0.88) on a van promotes to 'ambulance'
        vt_hi, conf_hi, _ = vehicle_classifier.fuse_track_type(
            vlm_type_probs={"van": 0.85, "suv": 0.10, "car": 0.05},
            coco_counts={"car": 6},
            emergency_probs={"none": 0.08, "ambulance": 0.88, "police": 0.02, "firetruck": 0.02},
        )
        self.assertEqual(vt_hi, "ambulance")
        self.assertAlmostEqual(conf_hi, 0.88, places=2)

        # Incompatible body (firetruck on motorcycle) must be rejected
        vt_bad, _, _ = vehicle_classifier.fuse_track_type(
            vlm_type_probs={"motorcycle": 0.92, "bike": 0.05, "car": 0.03},
            coco_counts={"motorcycle": 5},
            emergency_probs={"none": 0.10, "firetruck": 0.85, "police": 0.03, "ambulance": 0.02},
        )
        self.assertEqual(vt_bad, "motorcycle")

    def test_select_best_frame_obs_prefers_unclipped_large_temporally_spaced_frames(self):
        frames = [
            {"t": 1.0, "box": [0.0, 200.0, 140.0, 320.0], "conf": 0.95, "clipped": False},   # left-edge clipped!
            {"t": 1.2, "box": [200.0, 220.0, 290.0, 290.0], "conf": 0.90, "clipped": False}, # clean medium
            {"t": 1.3, "box": [210.0, 215.0, 305.0, 290.0], "conf": 0.92, "clipped": False}, # clean larger (<0.3s from 1.2)
            {"t": 1.9, "box": [260.0, 210.0, 380.0, 300.0], "conf": 0.88, "clipped": False}, # clean largest, >=0.3s apart
            {"t": 2.5, "box": [400.0, 250.0, 415.0, 265.0], "conf": 0.50, "clipped": False}, # tiny (< MIN_CROP_W)
        ]
        picked = vehicle_classifier.select_best_frame_obs(frames, 960, 540, k=2, min_dt=0.30)
        self.assertEqual(len(picked), 2)
        self.assertEqual(picked[0]["t"], 1.9)
        self.assertEqual(picked[1]["t"], 1.3)

    def test_classify_all_tracks_classifies_every_vehicle_and_preserves_pedestrian(self):
        tracks = [
            {
                "id": 1, "type": "car", "color": "gray", "n_obs": 15, "z": [14.0, 12.0],
                "phys_height_m": 1.80, "coco_counts": {"car": 15},
                "frames": [{"t": 1.0, "box": [200, 200, 320, 300], "conf": 0.9}],
            },
            {
                "id": 2, "type": "car", "color": "brown", "n_obs": 12, "z": [18.0, 16.0],
                "phys_height_m": 2.20, "coco_counts": {"car": 12},
                "frames": [{"t": 2.0, "box": [400, 190, 510, 310], "conf": 0.88}],
            },
            {
                "id": 3, "type": "pedestrian", "color": None, "n_obs": 6, "z": [10.0, 10.0],
                "coco_counts": {"pedestrian": 6},
                "frames": [{"t": 2.5, "box": [550, 220, 580, 310], "conf": 0.85}],
            },
            {
                "id": 4, "type": "truck", "color": "white", "n_obs": 5, "z": [58.0, 56.0],
                "phys_height_m": 3.25, "coco_counts": {"bus": 5},
                "frames": [{"t": 3.0, "box": [450, 240, 470, 255], "conf": 0.60}],  # tiny -> skip VLM
            },
        ]
        crops = {
            1: [{"t": 1.0, "box": [200, 200, 320, 300], "conf": 0.9, "key": (1, 10000), "jpg": b"crop1"}],
            2: [{"t": 2.0, "box": [400, 190, 510, 310], "conf": 0.88, "key": (1, 11000), "jpg": b"crop2"}],
        }
        vlm_calls = []

        def fake_clf(jpg):
            vlm_calls.append(jpg)
            if jpg == b"crop1":
                return {
                    "vtype": {"suv": 0.88, "car": 0.08, "van": 0.04},
                    "emergency": {"none": 0.98, "police": 0.02},
                    "color": {"white": 0.91, "silver": 0.07, "gray": 0.02},
                    "view": {"oblique": 0.80, "rear": 0.20},
                }
            return {
                "vtype": {"van": 0.90, "suv": 0.06, "truck": 0.04},
                "emergency": {"none": 0.97, "ambulance": 0.03},
                "color": {"silver": 0.84, "white": 0.10, "gray": 0.06},
                "view": {"rear": 0.85, "oblique": 0.15},
            }

        vehicle_classifier.classify_all_tracks(tracks, crops_map=crops, use_vlm=True, crop_fn=fake_clf)
        self.assertEqual(len(vlm_calls), 2)  # track 3 is pedestrian, track 4 is too tiny
        self.assertEqual((tracks[0]["type"], tracks[0]["color"], tracks[0]["orientation"]), ("suv", "white", "oblique"))
        self.assertEqual((tracks[1]["type"], tracks[1]["color"], tracks[1]["orientation"]), ("van", "silver", "rear"))
        self.assertEqual(tracks[2]["type"], "pedestrian")
        self.assertEqual(tracks[3]["type"], "bus")

    def test_box_color_lower_panel_hsv_ignores_dark_windshield_regression(self):
        # Regression: white car whose upper 42% is dark rear glass previously read as 'gray'/'black'
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        # Box [40, 40, 160, 140] -> h=100, w=120
        img[40:82, 40:160] = (30, 30, 30)       # dark windshield in upper 42%
        img[82:125, 40:160] = (235, 235, 235)   # bright white lower body panel
        img[125:140, 40:160] = (20, 20, 20)     # dark undercarriage / wheels
        self.assertEqual(vehicle_tracks.box_color(img, [40, 40, 160, 140]), "white")

        # Vivid blue lower body panel with dark windshield
        img[82:125, 40:160] = (200, 70, 30)     # BGR blue
        self.assertEqual(vehicle_tracks.box_color(img, [40, 40, 160, 140]), "blue")

        # Vivid red lower body panel with dark windshield
        img[82:125, 40:160] = (35, 35, 200)     # BGR red
        self.assertEqual(vehicle_tracks.box_color(img, [40, 40, 160, 140]), "red")

    def test_estimate_ego_type_from_camera_height(self):
        self.assertEqual(vehicle_classifier.estimate_ego_type(camera_geom.Camera(960, 540, 500, 480, 230, 1.25)), "car")
        self.assertEqual(vehicle_classifier.estimate_ego_type(camera_geom.Camera(960, 540, 500, 480, 230, 1.65)), "suv")
        self.assertEqual(vehicle_classifier.estimate_ego_type(camera_geom.Camera(960, 540, 500, 480, 230, 2.00)), "van")
        self.assertEqual(vehicle_classifier.estimate_ego_type(camera_geom.Camera(960, 540, 500, 480, 230, 2.45)), "truck")

    def test_consistent_elev_ratio_and_branch_climbs_cancel_camera_height_bias(self):
        from agents import local_pipeline
        # Regression for Video 1: cam.H calibrated ~15% low scales all phys_height_m by ~0.85x.
        # Uniform class-height normalization puts flat sedans & SUVs around 0.85 and climbing pickup/SUV around 1.15
        # (relative climb 1.15 / 0.85 = 1.35x >= 1.25 -> climbs=True), whereas a flat branch (~0.86) stays False.
        tracks = [
            {"id": 1, "type": "pickup", "kind": "same", "d": [12.0, 18.0], "phys_height_m": 2.167,
             "n_obs": 20, "z": [25.0], "coco_counts": {"truck": 20}, "frames": []},
            {"id": 25, "type": "suv", "kind": "same", "d": [16.5, 21.7], "phys_height_m": 2.049,
             "n_obs": 10, "z": [28.0], "coco_counts": {"truck": 10}, "frames": []},
            {"id": 16, "type": "suv", "kind": "same", "d": [3.5, 3.6], "phys_height_m": 1.48, "elev_ratio": 0.987,
             "n_obs": 20, "z": [18.0], "coco_counts": {"car": 20}, "frames": []},
            {"id": 19, "type": "car", "kind": "same", "d": [5.0, 5.2], "phys_height_m": 1.24, "elev_ratio": 0.827,
             "n_obs": 20, "z": [20.0], "coco_counts": {"car": 20}, "frames": []},
            {"id": 23, "type": "suv", "kind": "same", "d": [5.5, 6.0], "phys_height_m": 1.51, "elev_ratio": 1.007,
             "n_obs": 20, "z": [20.0], "coco_counts": {"car": 20}, "frames": []},
            {"id": 33, "type": "car", "kind": "same", "d": [3.0, 3.2], "phys_height_m": 1.20, "elev_ratio": 0.800,
             "n_obs": 20, "z": [18.0], "coco_counts": {"car": 20}, "frames": []},
        ]
        # Offline classify_all_tracks preserves fine types (merge_vehicle_type) and normalizes elev_ratio uniformly
        vehicle_classifier.classify_all_tracks(tracks, use_vlm=False)
        # Track 16 (SUV with phys_height_m=1.48) normalized by SUV height (1.78), not sedan 1.50
        self.assertAlmostEqual(tracks[2]["elev_ratio"], round(1.48 / 1.78, 3), places=3)
        climbs, med, n = local_pipeline.branch_climbs(tracks, "left", 10.5, ids=[1, 25])
        self.assertTrue(climbs)
        self.assertEqual(n, 2)
        self.assertGreater(med, 1.14)

        # Flat branch under the same 0.85x cam.H bias must remain climbs=False
        flat_branch = [
            {"id": 101, "type": "car", "kind": "same", "d": [14.0, 18.0], "elev_ratio": 0.86},
            {"id": 102, "type": "suv", "kind": "same", "d": [16.0, 20.0], "elev_ratio": 0.88},
        ]
        climbs_flat, _, _ = local_pipeline.branch_climbs(flat_branch + tracks[2:], "left", 10.5, ids=[101, 102])
        self.assertFalse(climbs_flat)


if __name__ == "__main__":
    unittest.main()
