"""Regression tests for metric depth fusion, camera pitch/lens calibration, monocular VO, and vehicle signals."""
import unittest
import numpy as np

from agents.stages.stage04_actor_interpretation import stage04_camera_geom as camera_geom
from agents.stages.stage04_actor_interpretation import stage04_depth_geom as depth_geom
from agents.stages.stage04_actor_interpretation import stage04_vehicle_signals as vehicle_signals
from agents.stages.stage04_actor_interpretation import visual_odometry


class TestDepthAndVO(unittest.TestCase):
    def test_depth_mask_sampling_and_scale_fusion(self):
        # Synthetic 100x200 depth map: sky/background at 60 m, vehicle body at 14.0 m
        dm = np.full((100, 200), 60.0, dtype=np.float32)
        dm[45:85, 80:130] = 14.0
        poly = [[80, 45], [130, 45], [130, 85], [80, 85]]
        z_m, iqr = depth_geom.sample_box_depth(dm, [75, 40, 135, 88], mask_poly=poly)
        self.assertIsNotNone(z_m)
        self.assertAlmostEqual(z_m, 14.0, delta=0.5)
        self.assertLess(iqr, 1.0)

        # Scale calibration recovers linear depth scale factor cleanly
        scale = depth_geom.calibrate_depth_scale([(10.0, 12.0), (15.0, 18.0), (20.0, 24.0), (25.0, 30.0)])
        self.assertAlmostEqual(scale, 1.2, delta=0.02)

        # Inverse-variance fusion reduces uncertainty and trusts metric depth strongly when wheels are hood-clipped
        z_ok, std_ok = depth_geom.fuse_depth(20.0, 18.0, scale=1.05, z_depth_iqr=0.8, ground_clipped=False)
        self.assertTrue(18.5 <= z_ok <= 20.5)
        self.assertLess(std_ok, 1.5)
        z_clip, _ = depth_geom.fuse_depth(30.0, 16.0, scale=1.0, z_depth_iqr=0.5, ground_clipped=True)
        self.assertLess(abs(z_clip - 16.0), 2.5)

    def test_camera_radial_undistort_and_vy_pitch_stabilization(self):
        cam = camera_geom.Camera(960, 540, 500.0, 480.0, 240.0, 1.35, k1=-0.12)
        d = cam.to_dict()
        self.assertAlmostEqual(d["k1"], -0.12, places=4)
        cam2 = camera_geom.Camera.from_dict(d)
        self.assertAlmostEqual(cam2.k1, -0.12, places=4)
        # Barrel distortion pulls outer corner slightly inward toward principal point
        u_out, v_out = cam.undistort_pixel(900.0, 500.0)
        self.assertLess(u_out, 900.0)
        self.assertLess(v_out, 500.0)

        # vy_series cancels braking pitch shift bounded within safe limits
        vo = {"t": [0.0, 1.0, 2.0], "dvy_norm": [0.0, 0.03, -0.02]}
        vy_fn = camera_geom.vy_series([{"t": 0.0, "vp": [480.0, 240.0]}, {"t": 1.0, "vp": [480.0, 242.0]}], 240.0, vo=vo, frame_h=540)
        self.assertGreater(vy_fn(1.0), 245.0)
        self.assertLess(vy_fn(2.0), 240.0)

    def test_vo_elevation_profile_respects_flat_and_grade_hints(self):
        vo_dummy = {"t": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5], "pitch_rate": [0.01] * 6}
        # Flat hint stays strictly flat (empty elevation profile -> zero drift on urban streets)
        self.assertEqual(visual_odometry.elevation_profile_from_vo(vo_dummy, [15.0] * 6, road_grade_hint="flat"), [])
        # Uphill hint builds monotonic climbing elevation profile bounded by <= 7% grade
        ep = visual_odometry.elevation_profile_from_vo(vo_dummy, [15.0] * 6, road_grade_hint="uphill", total_len_m=200.0)
        self.assertGreaterEqual(len(ep), 5)
        self.assertGreater(ep[-1][1], ep[0][1] + 2.0)
        for a, b in zip(ep, ep[1:]):
            self.assertLessEqual(abs(b[1] - a[1]) / max(b[0] - a[0], 1.0), 0.085)

    def test_vehicle_taillight_brake_and_blinker_detection(self):
        # Synthetic 120x160 dark car frame with bright red brake lamps and oscillating left amber blinker
        obs = []
        for k in range(8):
            fr = np.full((120, 160, 3), 30, dtype=np.uint8)
            if k >= 4:
                # Symmetrical bright red taillights (BGR = (10, 10, 240))
                fr[52:68, 28:46] = (10, 10, 240)
                fr[52:68, 114:132] = (10, 10, 240)
            if k % 2 == 0:
                # Left amber turn signal (BGR = (10, 195, 250) -> HSV amber)
                fr[55:70, 16:34] = (10, 195, 250)
            lf = vehicle_signals.measure_taillight_features(fr, [10, 10, 150, 110])
            self.assertIsNotNone(lf)
            obs.append({"t": k * 0.2, "lights": list(lf)})
        sig = vehicle_signals.summarize_track_lights(obs)
        self.assertIsNotNone(sig["brake_at_s"])
        self.assertGreaterEqual(sig["brake_at_s"], 0.6)
        self.assertEqual(sig["turn_signal"], "left")
        self.assertEqual(vehicle_signals.orientation_rel_yaw_deg("rear_left"), 35.0)
        self.assertEqual(vehicle_signals.orientation_rel_yaw_deg("front"), 180.0)

    def test_clipped_dashcam_brake_lamp_detection(self):
        # Exposure-clipped dashcam brake lamp (high R=215, G=145, B=140 -> lower HSV saturation)
        fr = np.full((120, 160, 3), 40, dtype=np.uint8)
        fr[54:64, 24:38] = (140, 145, 215)
        fr[54:64, 122:136] = (140, 145, 215)
        lf = vehicle_signals.measure_taillight_features(fr, [10, 10, 150, 110])
        self.assertIsNotNone(lf)
        self.assertGreater(lf[0], 0.25)

    def test_stopped_lead_car_survives_occlusion_depth_spike(self):
        # Video 2 regression: stopped silver car ~10 m ahead of stopped ego has a brief depth spike
        # while the crossing car drives in front of it; apply_replay must STILL preserve it as b3!
        from agents import local_pipeline
        from agents.stages.stage04_actor_interpretation import stage04_scene_spec as scene_spec
        spec, _ = scene_spec.normalize({
            "road": {"type": "straight", "lanes_per_direction": 2, "one_way": False},
            "ego": {"type": "car", "behavior": "stopped", "speed_kmh": 0.0, "lane": "left"},
            "actors": [
                {"id": "c1", "type": "car", "relation": "cross_left", "lane": "same", "behavior": "turning_left", "distance_m": 6.2, "track_id": 13},
                {"id": "c2", "type": "van", "relation": "behind", "lane": "right", "behavior": "driving", "distance_m": 6.6, "track_id": 87},
                {"id": "b3", "type": "car", "relation": "ahead", "lane": "same", "behavior": "driving", "distance_m": 9.9, "speed_kmh": 50.0, "track_id": 20},
            ],
            "event": {"type": "collision", "time_s": 14.2, "actor_id": "c1", "actor2_id": "c2"},
        })
        # Track 20 sits around s=9.9 m with one brief occlusion dip to 6.4 m (max-min=3.8 m > 3.0 m)
        scene = {
            "tracks": [
                {"id": 20, "raw_ids": [20], "type": "car", "kind": "same", "color": "silver",
                 "first_t": 6.2, "last_t": 14.5,
                 "t": [6.5, 8.0, 9.5, 11.0, 12.5, 13.5, 14.2],
                 "s": [9.9, 10.0, 9.8, 10.1, 6.4, 9.8, 10.0],
                 "d": [0.1] * 7, "z": [9.9, 10.0, 9.8, 10.1, 6.4, 9.8, 10.0],
                 "v": [0.1, 0.1, -0.2, 0.2, -1.5, 1.2, 0.1]},
                {"id": 13, "raw_ids": [13], "type": "car", "kind": "turning", "first_t": 9.0, "last_t": 14.5,
                 "t": [10.0, 12.0, 14.2], "s": [6.0, 6.1, 6.2], "d": [6.0, 2.0, -3.5], "v": [4.0, 4.0, 4.0]},
                {"id": 87, "raw_ids": [87], "type": "van", "kind": "same", "first_t": 13.5, "last_t": 14.5,
                 "t": [13.5, 14.2], "s": [-4.0, 6.6], "d": [-3.5, -3.5], "v": [15.0, 15.0]},
            ],
            "lane_samples": [],
        }
        local_pipeline.apply_replay(spec, scene, t_crash=14.2, log_fn=lambda m: None)
        b3 = next((a for a in spec["actors"] if a["id"] == "b3"), None)
        self.assertIsNotNone(b3, "Stopped lead car b3 ahead of stopped ego was dropped!")
        self.assertEqual(b3["behavior"], "stopped")
        self.assertEqual(b3["speed_kmh"], 0.0)


if __name__ == "__main__":
    unittest.main()
