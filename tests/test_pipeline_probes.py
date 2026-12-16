import sys
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents import local_pipeline
from agents.stages.stage1_perception import road_probes
from agents.stages.stage1_perception import scene_spec


def frames(*a, **k):
    return [b"jpg"]


class TestCrashSearch(unittest.TestCase):
    def test_flat_scores_still_give_spread_out_candidates(self):
        scores = [{"t": 0.5 * (i + 1), "score": 0.1} for i in range(47)]
        c = road_probes.pick_crash_candidates(scores)
        self.assertTrue(1 <= len(c) <= 3)
        self.assertTrue(all(abs(a - b) >= 1.0 for i, a in enumerate(c) for b in c[i + 1:]))

    def test_strongest_peaks_are_picked(self):
        scores = [{"t": 0.5 * (i + 1), "score": 0.1} for i in range(47)]
        scores[13]["score"] = 0.9            # t = 7.0
        scores[23]["score"] = 0.7            # t = 12.0
        c = road_probes.pick_crash_candidates(scores)
        self.assertIn(7.0, c)
        self.assertIn(12.0, c)
        self.assertEqual(c[0], 7.0)

    def test_empty_scores_give_no_candidates(self):
        self.assertEqual(road_probes.pick_crash_candidates([]), [])

    def test_refine_finds_the_peak_between_grid_points(self):
        t, sc = road_probes.refine_crash_time([6.5, 7.0, 9.0], lambda x: 1.0 - abs(x - 7.05))
        self.assertAlmostEqual(t, 7.05, delta=0.15)

    def test_refine_with_equal_scores_keeps_the_first_candidate(self):
        t, sc = road_probes.refine_crash_time([6.5, 7.0], lambda x: 0.3)
        self.assertEqual(t, 6.5)
        self.assertEqual(sc, 0.3)


class TestProbes(unittest.TestCase):
    def setUp(self):
        for target, repl in (("grab_frames", frames),):
            p = mock.patch.object(road_probes.video_events, target, repl)
            p.start()
            self.addCleanup(p.stop)

    def _choice(self, probs):
        p = mock.patch.object(road_probes.llm_backend, "choice_probabilities", lambda prompt, images, letters: dict(probs))
        p.start()
        self.addCleanup(p.stop)

    def test_traffic_bins_use_the_expected_count(self):
        self._choice({"A": 0.0, "B": 0.0, "C": 0.0, "D": 1.0})
        t = road_probes.traffic_bins("v.mp4", 24.0, 7.0)
        self.assertEqual(t["left_lane"], 8)
        self.assertEqual(t["ego_lane_ahead"], 8)
        self.assertEqual(t["rel_speed_kmh"], 0.0)

    def test_traffic_bins_mixed_probabilities_round_to_one(self):
        self._choice({"A": 0.5, "B": 0.5, "C": 0.0, "D": 0.0})
        self.assertEqual(road_probes.traffic_bins("v.mp4", 24.0, 7.0)["left_lane"], 1)

    def test_traffic_bins_empty_road(self):
        self._choice({"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0})
        t = road_probes.traffic_bins("v.mp4", 24.0, None)
        self.assertEqual(sum(t[k] for k in ("ego_lane_ahead", "left_lane", "right_lane", "oncoming")), 0)

    def test_every_probe_returns_none_when_the_model_fails(self):
        def boom(*a, **k):
            raise RuntimeError("server down")
        with mock.patch.object(road_probes.llm_backend, "choice_probabilities", boom), \
                mock.patch.object(road_probes.llm_backend, "yes_probability", boom):
            self.assertIsNone(road_probes.traffic_bins("v.mp4", 24.0, 7.0))
            self.assertIsNone(road_probes.road_edges("v.mp4", 24.0))
            self.assertIsNone(road_probes.curve_direction("v.mp4", 24.0))

    def test_road_edges_barrier_on_the_right_and_two_way(self):
        seen_think = []

        def choice(prompt, images, letters, **kw):
            seen_think.append(kw.get("think"))
            if "RIGHT edge" in prompt:
                return {"A": 0.9, "B": 0.05, "C": 0.05}
            return {"A": 0.0, "B": 0.1, "C": 0.9, "D": 0.0}

        def yes(prompt, images, **kw):
            seen_think.append(kw.get("think"))
            return 0.9

        with mock.patch.object(road_probes.llm_backend, "choice_probabilities", choice), \
                mock.patch.object(road_probes.llm_backend, "yes_probability", yes):
            e = road_probes.road_edges("v.mp4", 24.0)
        self.assertEqual(e["edge_right"], "barrier")
        self.assertIs(e["one_way"], False)
        self.assertTrue(seen_think and all(t is False for t in seen_think))
        self.assertEqual(len(seen_think), 18)  # n=6 frames * 3 questions

    def test_road_edges_no_oncoming_traffic_means_one_way(self):
        with mock.patch.object(road_probes.llm_backend, "choice_probabilities", lambda p, i, l, **kw: {k: 1.0 / len(l) for k in l}), \
                mock.patch.object(road_probes.llm_backend, "yes_probability", lambda p, i, **kw: 0.05):
            e = road_probes.road_edges("v.mp4", 24.0)
        self.assertIs(e["one_way"], True)

    def test_curve_direction_maps_letters(self):
        self._choice({"A": 0.1, "B": 0.8, "C": 0.1})
        self.assertEqual(road_probes.curve_direction("v.mp4", 24.0), "right")
        self._choice({"A": 0.7, "B": 0.1, "C": 0.2})
        self.assertEqual(road_probes.curve_direction("v.mp4", 24.0), "left")
        self._choice({"A": 0.1, "B": 0.1, "C": 0.8})
        self.assertEqual(road_probes.curve_direction("v.mp4", 24.0), "straight")


class TestPipelineHelpers(unittest.TestCase):
    CRASH = {"collision": True, "ego_involved": True, "second_vehicle": None,
             "first_vehicle": {"type": "suv", "color": "black", "approach": "merging_from_left", "speed": "slow"}}

    def _spec(self, traffic):
        spec, _ = scene_spec.normalize({"actors": [{"id": "a1", "type": "car", "relation": "ahead", "lane": "left", "distance_m": 100,
                                                    "speed_kmh": 50, "behavior": "driving"}], "traffic": traffic})
        return spec

    def test_measured_traffic_replaces_the_models_ahead_actors(self):
        spec = local_pipeline.apply_crash(self._spec({"left_lane": 3}), dict(self.CRASH), 7.0)
        self.assertEqual([a["id"] for a in spec["actors"]], ["c1"])

    def test_without_measured_traffic_the_models_actors_are_kept(self):
        spec = local_pipeline.apply_crash(self._spec({}), dict(self.CRASH), 7.0)
        self.assertEqual([a["id"] for a in spec["actors"]], ["c1", "a1"])

    def test_speed_series_converts_overlay_speeds(self):
        caps = [{"t": 1.0, "speed_kmh": 36.0}, {"t": 2.0, "speed_kmh": None}, {"t": 3.0, "speed_kmh": 72.0}]
        s = local_pipeline.speed_series(caps, [1.0, 2.0, 3.0])
        self.assertAlmostEqual(s[0], 10.0, places=1)
        self.assertIsNotNone(s[1])
        self.assertAlmostEqual(s[2], 20.0, places=1)

    def test_speed_series_without_any_overlay_speed_is_unknown(self):
        self.assertEqual(local_pipeline.speed_series([{"t": 1.0, "speed_kmh": None}], [1.0, 2.0]), [None, None])

    def test_report_names_contact_direction_retries_and_failed_rules(self):
        spec = self._spec({})
        ready = {"status": "best_effort", "iterations": 4, "expect": {"type": "collision", "actors": ["v1", "v2"], "time_s": 7.0},
                 "history": [{"detail": {"reasons": ["no contact between v1 and v2"]}},
                             {"detail": {"reasons": ["direction: front contact, expected side"], "direction": "front", "contact_t_sim": 7.3}}]}
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, local_pipeline.SCENE_ID + "_motion.json"), "w", encoding="utf-8") as f:
                f.write('{"incomplete": ["the ways of c1 and c2 do not meet"]}')
            txt = local_pipeline.report(tmp, spec, ready)
        self.assertIn("best_effort after 4 run(s)", txt)
        self.assertIn("direction: front", txt)
        self.assertIn("failed rule: direction: front contact, expected side", txt)
        self.assertIn("incomplete: the ways of c1 and c2 do not meet", txt)

    def test_parse_caption_handles_prose_and_explicit_speeds(self):
        self.assertAlmostEqual(local_pipeline.parse_caption(1.0, "The road has two lanes. The speed is 54 MPH.")["speed_kmh"], 54 * 1.609, places=2)
        self.assertAlmostEqual(local_pipeline.parse_caption(1.0, "Car ahead. The speed is 50MPH.")["speed_kmh"], 50 * 1.609, places=2)
        self.assertAlmostEqual(local_pipeline.parse_caption(1.0, "Highway. speed: 80 km/h")["speed_kmh"], 80.0, places=2)
        self.assertAlmostEqual(local_pipeline.parse_caption(1.0, "Highway SPEED=45")["speed_kmh"], 45 * 1.609, places=2)
        self.assertIsNone(local_pipeline.parse_caption(1.0, "The road has 2 lanes ahead.")["speed_kmh"])

    def test_build_prompt2_forwards_t_focus(self):
        caps = [{"t": float(i), "text": "frame %d" % i} for i in range(100)]
        prompt = local_pipeline.build_prompt2(caps, 100.0, t_focus=33.0)
        self.assertIn("t=33.0s:", prompt)
        self.assertIn("t=32.0s:", prompt)
        self.assertIn("t=34.0s:", prompt)

    def test_reconcile_traffic_zeroes_impossible_lanes(self):
        spec = {"road": {"one_way": True}, "ego": {"lane": "right"},
                "traffic": {"ego_lane_ahead": 2, "left_lane": 1, "right_lane": 2, "oncoming": 3}}
        local_pipeline.reconcile_traffic(spec)
        self.assertEqual(spec["traffic"]["oncoming"], 0)
        self.assertEqual(spec["traffic"]["right_lane"], 0)
        self.assertEqual(spec["traffic"]["left_lane"], 1)

    def test_llm_backend_places_images_before_text(self):
        from agents.stages.stage1_perception import llm_backend
        content = llm_backend._build_content("question?", [b"img1", b"img2"])
        self.assertEqual([c["type"] for c in content], ["image_url", "image_url", "text"])
        self.assertEqual(content[-1]["text"], "question?")

    def test_traffic_bins_active_window_single_grab_per_frame_and_tail_bias(self):
        grabbed = []

        def fake_grab(video, times, width=512, **kw):
            grabbed.extend(times)
            return [b"jpg"]

        with mock.patch.object(road_probes.video_events, "grab_frames", fake_grab), \
                mock.patch.object(road_probes.llm_backend, "choice_probabilities",
                                  lambda p, i, l: {"A": 0.55, "B": 0.45, "C": 0.0, "D": 0.0}):
            t = road_probes.traffic_bins("v.mp4", 24.0, 6.5, n=6)
        self.assertEqual(t["left_lane"], 0)
        self.assertTrue(1 <= len(grabbed) <= 6)
        self.assertEqual(len(grabbed), len(set(grabbed)))
        self.assertTrue(all(x <= 8.5 for x in grabbed))

    def test_analyse_crash_window_weights_center_frames_higher(self):
        seen_think = []

        def fake_choice(prompt, images, letters, **kw):
            seen_think.append(kw.get("think"))
            if letters == "ABC":
                return {"A": 0.1, "B": 0.8, "C": 0.1}
            if letters == "ABCDEF":
                return {k: (1.0 if k == "A" else 0.0) for k in letters}
            return getattr(fake_choice, "seq").pop(0)

        # 4 frames with fps=3.0, span=1.2 -> [5.3, 5.68, 6.07, 6.45]; last 2 near t_peak outweigh first 2
        early = [
            {"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0, "E": 0.0},
            {"A": 0.1, "B": 0.9, "C": 0.0, "D": 0.0, "E": 0.0, "F": 0.0, "G": 0.0, "H": 0.0},
            {"A": 0.0, "B": 1.0, "C": 0.0, "D": 0.0, "E": 0.0, "F": 0.0, "G": 0.0, "H": 0.0},
        ]
        near_impact = [
            {"A": 0.0, "B": 1.0, "C": 0.0, "D": 0.0, "E": 0.0},
            {"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0, "E": 0.0, "F": 0.0, "G": 0.0, "H": 0.0},
            {"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0, "E": 0.0, "F": 0.0, "G": 0.0, "H": 0.0},
        ]
        fake_choice.seq = early + early + near_impact + near_impact
        with mock.patch("agents.stages.stage1_perception.video_events.grab_frames", lambda *a, **k: [b"jpg"]), \
                mock.patch("agents.stages.stage1_perception.video_events.lateral_entry_flow", return_value=(0.0, 0.0)), \
                mock.patch("agents.stages.stage1_perception.llm_backend.choice_probabilities", fake_choice):
            crash, err, _ = local_pipeline.analyse_crash_window("v.mp4", 6.5, 24.0, fps=3.0, span=1.2)
        self.assertIsNone(err)
        self.assertEqual(crash["first_vehicle"]["approach"], "merging_from_left")
        self.assertEqual(crash["first_vehicle"]["type"], "car")
        self.assertEqual(crash["first_vehicle"]["color"], "white")
        self.assertTrue(seen_think and all(not t for t in seen_think))

    def test_video_events_grab_frames_caches_and_crops_bottom(self):
        import cv2
        import numpy as np
        from agents.stages.stage1_perception import video_events
        video_events._VIDEO_META.clear()
        video_events._FRAME_CACHE.clear()
        with tempfile.TemporaryDirectory() as tmp:
            vp = str(Path(tmp) / "clip.avi")
            vw = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
            for _ in range(10):
                vw.write(np.full((120, 160, 3), 180, dtype=np.uint8))
            vw.release()
            full = video_events.grab_frames(vp, [0.2], width=80)
            cropped = video_events.grab_frames(vp, [0.2], width=80, crop_bottom=0.25)
            self.assertEqual(len(full), 1)
            self.assertEqual(len(cropped), 1)
            im_full = cv2.imdecode(np.frombuffer(full[0], np.uint8), cv2.IMREAD_COLOR)
            im_crop = cv2.imdecode(np.frombuffer(cropped[0], np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(im_full.shape[:2], (60, 80))
            self.assertEqual(im_crop.shape[:2], (45, 80))
            with mock.patch.object(cv2, "VideoCapture", side_effect=AssertionError("should use cache")):
                cached = video_events.grab_frames(vp, [0.2], width=80)
            self.assertEqual(cached, full)

    def test_refine_pre_crash_window_ignores_post_crash_stopped(self):
        spec, _ = scene_spec.normalize({"ego": {"behavior": "cruise", "speed_kmh": 0.0}})
        events = [{"t": 6.5, "type": "stopped", "until": 11.8, "score": 5.3},
                  {"t": 5.5, "type": "brake_to_stop", "score": 0.9}]
        out = local_pipeline.refine(spec, [{"text": "intersection ahead"}], events, 12.0, t_crash=4.2)
        self.assertEqual(out["ego"]["behavior"], "cruise")
        self.assertEqual(out["ego"]["speed_kmh"], 50.0)

        spec_stopped, _ = scene_spec.normalize({"ego": {"behavior": "cruise", "speed_kmh": 50.0}})
        pre_events = [{"t": 0.0, "type": "stopped", "until": 5.0, "score": 5.0}]
        out2 = local_pipeline.refine(spec_stopped, [{"text": "intersection ahead"}], pre_events, 12.0, t_crash=4.2)
        self.assertEqual(out2["ego"]["behavior"], "stopped")
        self.assertEqual(out2["ego"]["speed_kmh"], 0.0)

    def test_video_events_detects_v3_replay_and_moving_approach(self):
        import os
        from agents.stages.stage1_perception import video_events
        v3 = Path(__file__).resolve().parents[1] / "data" / "user_videos" / "v3" / "v3.mp4"
        if not os.path.exists(v3):
            self.skipTest("v3.mp4 not present")
        ev = video_events.analyze(str(v3))
        self.assertLess(ev["effective_duration_s"], 10.0)
        self.assertTrue(any(e["type"] == "replay" for e in ev["events"]))
        early_stopped = [e for e in ev["events"] if e["type"] == "stopped" and e["t"] < 3.5]
        self.assertEqual(early_stopped, [])

    def test_lateral_entry_flow_detects_v3_left_to_right(self):
        import os
        from agents.stages.stage1_perception import video_events
        v3 = Path(__file__).resolve().parents[1] / "data" / "user_videos" / "v3" / "v3.mp4"
        if not os.path.exists(v3):
            self.skipTest("v3.mp4 not present")
        l2r, r2l = video_events.lateral_entry_flow(str(v3), 4.55)
        self.assertGreater(l2r, 5.0)
        self.assertGreater(l2r, 1.5 * r2l)

    def test_analyse_crash_window_uses_lateral_flow_to_override_right_bias(self):
        def right_biased(prompt, images, letters, **kw):
            if "Where" in prompt or "where" in prompt:
                return {"A": 0.1, "B": 0.35, "C": 0.45, "D": 0.05, "E": 0.05}
            return {k: (1.0 if k == "B" else 0.0) for k in letters}

        with mock.patch("agents.stages.stage1_perception.video_events.grab_frames", lambda *a, **k: [b"jpg"]), \
                mock.patch("agents.stages.stage1_perception.video_events.lateral_entry_flow", return_value=(200.0, 20.0)), \
                mock.patch("agents.stages.stage1_perception.llm_backend.choice_probabilities", right_biased):
            crash, err, _ = local_pipeline.analyse_crash_window("v.mp4", 4.5, 10.0, roads={"intersection": 0.7})
        self.assertIsNone(err)
        self.assertEqual(crash["first_vehicle"]["approach"], "crossing_from_left")
        self.assertEqual(crash["probabilities"]["entry_flow"], {"left_to_right": 200.0, "right_to_left": 20.0})

    def test_apply_crash_sets_braking_lead_and_realistic_cutin_speeds(self):
        ahead_crash = {"collision": True, "ego_involved": True, "second_vehicle": None,
                       "first_vehicle": {"type": "car", "color": "white", "approach": "ahead", "speed": "slow"}}
        s1 = local_pipeline.apply_crash(self._spec({}), ahead_crash, 5.0, ego_speed=90.0)
        self.assertEqual(s1["actors"][0]["behavior"], "braking")
        self.assertEqual(s1["actors"][0]["speed_kmh"], 54.0)

        cut_crash = {"collision": True, "ego_involved": True, "second_vehicle": None,
                     "first_vehicle": {"type": "suv", "color": "white", "approach": "merging_from_left", "speed": "slow"}}
        s2 = local_pipeline.apply_crash(
            self._spec({"left_lane": 3, "right_lane": 2, "rel_speed_kmh": 0.0}),
            cut_crash, 7.0, ego_speed=80.0)
        self.assertEqual(s2["actors"][0]["speed_kmh"], 80.0)
        self.assertEqual(s2["traffic"]["right_lane"], 0)
        self.assertEqual(s2["traffic"]["rel_speed_kmh"], -15.0)

    def test_analyse_crash_window_resolves_split_lateral_vs_from_behind(self):
        def split_votes(prompt, images, letters, **kw):
            if "Where" in prompt or "where" in prompt:
                return {"A": 0.20, "B": 0.26, "C": 0.22, "D": 0.05, "E": 0.27}
            return {k: (1.0 if k == "B" else 0.0) for k in letters}

        with mock.patch("agents.stages.stage1_perception.video_events.grab_frames", lambda *a, **k: [b"jpg"]), \
                mock.patch("agents.stages.stage1_perception.video_events.lateral_entry_flow", return_value=(279.4, 130.6)), \
                mock.patch("agents.stages.stage1_perception.llm_backend.choice_probabilities", split_votes):
            crash, err, _ = local_pipeline.analyse_crash_window("v.mp4", 4.55, 10.0, roads={"intersection": 0.72})
        self.assertIsNone(err)
        self.assertEqual(crash["first_vehicle"]["approach"], "crossing_from_left")

    def test_ego_speed_near_ignores_sparse_hallucinated_hud_speeds(self):
        sparse_caps = [{"t": float(i), "text": "road", "speed_kmh": (27.0 if i < 3 else None)} for i in range(20)]
        self.assertIsNone(local_pipeline.ego_speed_near(sparse_caps, 1.0))

        dense_caps = [{"t": float(i), "text": "road", "speed_kmh": (51.0 if i < 12 else None)} for i in range(20)]
        self.assertEqual(local_pipeline.ego_speed_near(dense_caps, 1.0), 51.0)

    def test_refine_does_not_turn_low_probe_road_into_crossroad_from_caption_echo(self):
        spec, _ = scene_spec.normalize({"road": {"lanes_per_direction": 1}})
        caps = [{"t": 12.0 + 0.5 * i, "text": "it is an intersection with another road", "speed_kmh": None}
                for i in range(10)]
        roads = {"lanes": 1, "lane_probs": {"A": 0.6, "B": 0.3, "C": 0.1}, "intersection": 0.33}
        out = local_pipeline.refine(spec, caps, [], 20.0, roads=roads, t_crash=14.2)
        self.assertEqual(out["road"]["features"], [])
        self.assertFalse(out["road"]["traffic_signals"])

    def test_analyse_crash_window_maneuver_probe_detects_straight_road_crossing_and_color(self):
        calls = {"n": 0}

        def crossing_votes(prompt, images, letters, **kw):
            if letters == "ABC":
                idx = calls["n"]
                calls["n"] += 1
                return {"A": 0.75, "B": 0.20, "C": 0.05} if idx < 2 else {"A": 0.03, "B": 0.94, "C": 0.03}
            if letters == "ABCDE":
                return {"A": 0.10, "B": 0.25, "C": 0.45, "D": 0.05, "E": 0.15}
            if "colour" in prompt:
                idx = calls["n"] - 1
                return {"A": 0.05, "B": 0.90, "C": 0.05, "D": 0.0, "E": 0.0, "F": 0.0, "G": 0.0, "H": 0.0} if idx < 2 else \
                    {"A": 0.10, "B": 0.05, "C": 0.85, "D": 0.0, "E": 0.0, "F": 0.0, "G": 0.0, "H": 0.0}
            return {k: (1.0 if k == "A" else 0.0) for k in letters}

        with mock.patch("agents.stages.stage1_perception.video_events.grab_frames", lambda *a, **k: [b"jpg"]), \
                mock.patch("agents.stages.stage1_perception.video_events.lateral_entry_flow", return_value=(49.8, 6.9)), \
                mock.patch("agents.stages.stage1_perception.llm_backend.choice_probabilities", crossing_votes):
            crash, err, _ = local_pipeline.analyse_crash_window("v.mp4", 14.2, 29.0, roads={"intersection": 0.33}, fps=3.0, span=1.2)
        self.assertIsNone(err)
        self.assertEqual(crash["first_vehicle"]["approach"], "crossing_from_left")
        self.assertEqual(crash["first_vehicle"]["color"], "black")
        self.assertIn("maneuver", crash["probabilities"])
        spec, _ = scene_spec.normalize({"road": {}})
        local_pipeline.apply_crash(spec, crash, 14.2)
        self.assertEqual(spec["road"]["features"], [])

    def test_ego_motion_metrics_detects_stopped_ego_on_2_and_moving_on_v1_v3(self):
        import os
        from agents.stages.stage1_perception import video_events
        v2 = Path(__file__).resolve().parents[1] / "data" / "user_videos" / "2.mp4"
        v1 = Path(__file__).resolve().parents[1] / "data" / "user_videos" / "v1" / "v1.mp4"
        if not os.path.exists(v2) or not os.path.exists(v1):
            self.skipTest("user videos not present")
        m2 = video_events.ego_motion_metrics(str(v2), 14.2, 29.67)
        m1 = video_events.ego_motion_metrics(str(v1), 8.6, 24.0)
        self.assertTrue(m2["ego_stopped"], m2)
        self.assertTrue(m2["camera_steady"], m2)
        self.assertFalse(m1["ego_stopped"], m1)
        self.assertFalse(m1["camera_steady"], m1)

    def test_contact_parts_inferred_stored_on_event_and_reported(self):
        self.assertEqual(local_pipeline.infer_contact_parts("merging_from_left"), {"ego": "front_left", "c1": "right_side"})
        self.assertEqual(local_pipeline.infer_contact_parts("crossing_from_left", ego_involved=False),
                         {"c1": "right_side", "c2": "front"})
        spec = local_pipeline.apply_crash(self._spec({}), dict(self.CRASH), 7.0)
        self.assertEqual(spec["event"]["contact_parts"], {"ego": "front_left", "c1": "right_side"})
        ready = {"status": "ready", "iterations": 1, "expect": {"type": "collision", "actors": ["v1", "v2"]},
                 "history": [{"detail": {"direction": "side", "contact_t_sim": 7.1,
                                         "contact_parts": {"v1": "front_left", "v2": "right_side"}, "reasons": []}}]}
        with tempfile.TemporaryDirectory() as tmp:
            txt = local_pipeline.report(tmp, spec, ready)
        self.assertIn("expected contact parts: ego=front_left, c1=right_side", txt)
        self.assertIn("simulated contact parts: v1=front_left, v2=right_side", txt)

    def test_speed_at_start_and_backfill_unitless_speeds(self):
        c1 = local_pipeline.parse_caption(1.0, "SPEED=54MPH Two lanes ahead.")
        self.assertAlmostEqual(c1["speed_kmh"], 54 * 1.609, places=2)
        c2 = local_pipeline.parse_caption(2.0, "Two lanes ahead. The speed is 39")
        self.assertIsNone(c2["speed_kmh"])
        local_pipeline.backfill_caption_speeds([c1, c2])
        self.assertAlmostEqual(c2["speed_kmh"], 39 * 1.609, places=2)

    def test_reconcile_one_way_promotes_divided_highway_and_preserves_two_way(self):
        hw, _ = scene_spec.normalize({"road": {"one_way": False, "edge_right": "barrier"}})
        local_pipeline.reconcile_one_way(hw, yellow_left=0.02, tracks=[{"kind": "same"}] * 4)
        self.assertTrue(hw["road"]["one_way"])

        two_way, _ = scene_spec.normalize({"road": {"one_way": False, "edge_right": "shoulder"}})
        local_pipeline.reconcile_one_way(two_way, yellow_left=0.65, tracks=[{"kind": "same"}] * 4)
        self.assertFalse(two_way["road"]["one_way"])

    def test_reconcile_one_way_ignores_false_in_carriageway_or_post_crash_oncoming_tracks(self):
        # 4-lane highway (ego in rightmost lane): d=6.7m is inside the ego carriageway (left edge at 12.25m)
        # and post-crash tracks after t_ev=10.1s must not block one-way promotion.
        hw, _ = scene_spec.normalize({
            "road": {"one_way": False, "lanes_per_direction": 4, "edge_right": "barrier"},
            "ego": {"lane": "right", "behavior": "cruise", "speed_kmh": 75.0},
            "event": {"type": "collision", "actor_id": "c1", "time_s": 10.1},
        })
        hw["replay"] = [{"id": "r93", "type": "car", "color": "gray", "kind": "oncoming", "path": [[10.0, 180.0, 6.7]], "speed": [[10.0, 40.0]]}]
        false_tracks = [
            {"kind": "same", "d": [3.5, 3.5], "v": [15.0, 15.0], "first_t": 2.0},
            {"kind": "same", "d": [7.0, 7.0], "v": [16.0, 16.0], "first_t": 3.0},
            {"kind": "same", "d": [10.5, 10.5], "v": [18.0, 18.0], "first_t": 4.0},
            {"kind": "oncoming", "d": [6.7, 6.8], "v": [2.7, 2.7], "first_t": 5.0},    # slow & inside ego carriageway
            {"kind": "oncoming", "d": [6.7, 6.7], "v": [11.1, 11.1], "first_t": 12.6}, # inside ego carriageway & post-crash
            {"kind": "oncoming", "d": [-5.0, -5.0], "v": [14.0, 14.0], "first_t": 4.0}, # right frontage road
        ]
        local_pipeline.reconcile_one_way(hw, yellow_left=0.0, tracks=false_tracks)
        self.assertTrue(hw["road"]["one_way"])
        self.assertEqual(hw["replay"][0]["kind"], "parked")

        # Genuine fast opposite-carriageway oncoming track (2-lane undivided road, d=+7.0m > 5.25-1.0) keeps two-way
        two_way, _ = scene_spec.normalize({
            "road": {"one_way": False, "lanes_per_direction": 2, "edge_right": "barrier"},
            "ego": {"lane": "right", "behavior": "cruise", "speed_kmh": 60.0},
            "event": {"type": "collision", "actor_id": "c1", "time_s": 10.0},
        })
        real_onc = [{"kind": "same", "d": [3.5], "v": [14.0], "first_t": 2.0}] * 3 + [
            {"kind": "oncoming", "d": [7.2, 7.1], "v": [13.5, 14.0], "first_t": 4.0},
        ]
        local_pipeline.reconcile_one_way(two_way, yellow_left=0.0, tracks=real_onc)
        self.assertFalse(two_way["road"]["one_way"])

    def test_reconcile_one_way_flips_false_one_way_to_two_way_on_yellow_px_or_oncoming(self):
        # Video 2 case: road_edges misclassified two-way arterial with yellow centerline + oncoming tracks as one_way
        art, _ = scene_spec.normalize({"road": {"one_way": True, "lanes_per_direction": 2}})
        art["replay"] = [{"id": "r5", "type": "car", "color": "gray", "kind": "parked",
                          "path": [[0.0, 60.0, 7.0], [2.0, 40.0, 7.0]], "speed": [[0.0, 36.0], [2.0, 36.0]]}]
        tracks = [{"id": 5, "kind": "oncoming", "d": [7.0, 7.0], "v": [-10.0, -10.0], "first_t": 2.0}]
        local_pipeline.reconcile_one_way(art, yellow_left=0.0, tracks=tracks, yellow_px=0.21)
        self.assertFalse(art["road"]["one_way"])
        self.assertEqual(art["replay"][0]["kind"], "oncoming")

    def test_yellow_line_left_score_detects_yellow_over_white_and_occluded_frames(self):
        import cv2, numpy as np
        def enc(bgr):
            return cv2.imencode(".jpg", bgr)[1].tobytes()
        # Frame with bright yellow centerline on the left half of the lower road
        im_yel = np.full((360, 640, 3), (80, 80, 80), dtype=np.uint8)
        cv2.line(im_yel, (120, 330), (270, 175), (20, 210, 235), 8)
        ll_yel = np.zeros((360, 640), dtype=np.uint8)
        cv2.line(ll_yel, (120, 330), (270, 175), 255, 8)
        # Occluded frame (no visible lane lines in left half)
        im_occ = np.full((360, 640, 3), (60, 60, 60), dtype=np.uint8)
        ll_occ = np.zeros((360, 640), dtype=np.uint8)
        # Frame with white lane line on the left half
        im_wht = np.full((360, 640, 3), (80, 80, 80), dtype=np.uint8)
        cv2.line(im_wht, (120, 330), (270, 175), (240, 240, 240), 8)

        seq_masks = [(ll_yel, ll_yel)] + [(ll_occ, ll_occ)] * 5
        with mock.patch.object(road_probes.video_events, "grab_frames", return_value=[enc(im_yel)] + [enc(im_occ)] * 5), \
                mock.patch("agents.stages.stage1_perception.lane_lines.model_masks", side_effect=seq_masks):
            self.assertGreaterEqual(road_probes.yellow_line_left_score("v.mp4", 15.0, t_crash=14.0, n=6), 0.25)
        with mock.patch.object(road_probes.video_events, "grab_frames", return_value=[enc(im_wht)] * 4), \
                mock.patch("agents.stages.stage1_perception.lane_lines.model_masks", return_value=(ll_yel, ll_yel)):
            self.assertEqual(road_probes.yellow_line_left_score("v.mp4", 15.0, t_crash=10.0, n=4), 0.0)

    def test_apply_crash_preserves_uncovered_traffic_bins_with_partial_bg_tracked(self):
        # Crossroad where bg_tracked sees ego_lane_ahead + cross_right, but 0 left_lane cars: left_lane traffic must survive
        spec, _ = scene_spec.normalize({
            "road": {"features": [scene_spec.four_way(2)], "lanes_per_direction": 2},
            "ego": {"lane": "right", "speed_kmh": 50.0, "behavior": "cruise"},
            "traffic": {"ego_lane_ahead": 2, "left_lane": 5, "right_lane": 2, "oncoming": 1},
        })
        crash = {"collision": True, "ego_involved": True, "second_vehicle": None,
                 "first_vehicle": {"type": "suv", "color": "silver", "approach": "crossing_from_left", "speed": "slow"}}
        tracked = {"background_actors": [
            {"type": "car", "relation": "cross_right", "lane": "same", "distance_m": 12.0, "speed_kmh": 0.0, "behavior": "stopped"},
            {"type": "car", "relation": "ahead", "lane": "same", "distance_m": 18.0, "speed_kmh": 50.0, "behavior": "driving"},
        ]}
        out = local_pipeline.apply_crash(spec, crash, 4.55, tracked=tracked)
        self.assertEqual(out["traffic"]["ego_lane_ahead"], 0)
        self.assertEqual(out["traffic"]["right_lane"], 0)
        self.assertEqual(out["traffic"]["left_lane"], 5)
        self.assertEqual(out["traffic"]["oncoming"], 1)

    def _environment(self, answers):
        """estimate_environment() with one model answer per frame, each {question: {letter: probability}} or an exception."""
        grab = mock.Mock(return_value=[b"jpg"])
        decide = mock.Mock(side_effect=answers)
        with mock.patch.object(road_probes.video_events, "grab_frames", grab), mock.patch.object(road_probes.llm_backend, "decide", decide):
            self.logged = []
            return road_probes.estimate_environment("v.mp4", 12.0, log_fn=self.logged.append), grab, decide

    @staticmethod
    def _env_answer(tod, weather, surface, p=0.9):
        out = {}
        for q, pick in (("time_of_day", tod), ("weather", weather), ("road_surface", surface)):
            names = road_probes.ENVIRONMENT_KEYS[q]
            out[q] = {k: p if v == pick else (1.0 - p) / (len(names) - 1) for k, v in names.items()}
        return out

    def test_environment_asks_the_model_about_three_frames(self):
        env, grab, decide = self._environment([self._env_answer("day", "snow", "snow")] * 3)
        self.assertEqual(env, {"time_of_day": "day", "weather": "snow", "road_surface": "snow"})
        self.assertEqual([c.args[1] for c in grab.call_args_list], [[2.0], [6.0], [10.0]])
        self.assertEqual(decide.call_count, 3)
        self.assertEqual(self.logged, [])

    def test_environment_options_match_the_scene_description(self):
        for q, allowed in (("time_of_day", scene_spec.TIME_OF_DAY), ("weather", scene_spec.WEATHERS), ("road_surface", scene_spec.ROAD_SURFACES)):
            self.assertEqual(set(road_probes.ENVIRONMENT_QUESTIONS[q]["criteria"]), set(road_probes.ENVIRONMENT_KEYS[q]))
            self.assertLessEqual(set(road_probes.ENVIRONMENT_KEYS[q].values()), set(allowed))

    def test_environment_one_odd_frame_is_outvoted(self):
        day = self._env_answer("day", "rain", "wet")
        env, _, _ = self._environment([day, self._env_answer("dusk", "cloudy", "dry"), day])
        self.assertEqual(env, {"time_of_day": "day", "weather": "rain", "road_surface": "wet"})

    def test_environment_is_unknown_where_the_model_cannot_tell(self):
        ans = self._env_answer("day", "cloudy", "dry")
        ans["road_surface"] = {k: 1.0 / 3 for k in "ABC"}                # what decide() returns without a usable answer
        env, _, _ = self._environment([ans] * 3)
        self.assertEqual(env, {"time_of_day": "day", "weather": "cloudy", "road_surface": "unknown"})

    def test_environment_is_unknown_after_an_error_and_says_why(self):
        unknown = {"time_of_day": "unknown", "weather": "unknown", "road_surface": "unknown"}
        env, _, _ = self._environment([self._env_answer("day", "clear", "dry"), RuntimeError("server gone")])
        self.assertEqual(env, unknown)
        self.assertIn("server gone", self.logged[0])
        with mock.patch.object(road_probes.video_events, "grab_frames", return_value=[]):
            self.assertEqual(road_probes.estimate_environment("v.mp4", 12.0, log_fn=lambda m: None), unknown)

    def test_environment_is_unknown_when_the_model_does_not_start(self):
        from agents.stages.stage1_perception import llm_backend, video_analysis
        from agents.stages.stage1_perception.run import Phase1State
        st = Phase1State("v.mp4", "out")
        with mock.patch.object(llm_backend, "ensure_server", return_value=False):
            self.assertFalse(video_analysis.start_model(st))
        self.assertEqual(st.spec["environment"], {"time_of_day": "unknown", "weather": "unknown", "road_surface": "unknown"})

    def test_llm_backend_selective_thinking_payloads_and_parsers(self):
        from agents.stages.stage1_perception import llm_backend

        posted = []

        class _Resp:
            status_code = 200

            def __init__(self, payload):
                self._payload = payload

            def json(self):
                return self._payload

        def fake_post(url, json=None, timeout=None):
            posted.append(json)
            if json.get("logprobs"):
                tok = "B" if "Answer with the letter only" in json["messages"][0]["content"][-1]["text"] else "YES"
                return _Resp({"choices": [{"logprobs": {"content": [{"top_logprobs": [{"token": tok, "logprob": 0.0}]}]}}]})
            txt = json["messages"][0]["content"][-1]["text"]
            if "Answer with the letter only" in txt:
                return _Resp({"choices": [{"message": {"content": "A white sedan enters from left. Answer: C"}}]})
            if "YES or NO" in txt:
                return _Resp({"choices": [{"message": {"content": "<think>checking</think>\nYES"}}]})
            return _Resp({"choices": [{"message": {"content": '<think>reasoning</think>\n{"ok": true}'}}]})

        with mock.patch.object(llm_backend, "ensure_server", return_value=True), \
                mock.patch.object(llm_backend.requests, "post", side_effect=fake_post):
            # think=False chat keeps small max_tokens and disables thinking
            out0 = llm_backend.chat("hi", json_mode=False, max_tokens=120, think=False)
            self.assertEqual(out0, '{"ok": true}')
            self.assertEqual(posted[-1]["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(posted[-1]["max_tokens"], 120)

            # think=True chat raises max_tokens and enables thinking
            out1 = llm_backend.chat("hi", json_mode=True, max_tokens=200, think=True)
            self.assertEqual(out1, '{"ok": true}')
            self.assertEqual(posted[-1]["chat_template_kwargs"], {"enable_thinking": True})
            self.assertGreaterEqual(posted[-1]["max_tokens"], 1024)

            # yes_probability think=False uses logprobs + max_tokens=1
            p_fast = llm_backend.yes_probability("crash? Answer YES or NO.", [b"img"], think=False)
            self.assertAlmostEqual(p_fast, 1.0)
            self.assertTrue(posted[-1]["logprobs"])
            self.assertEqual(posted[-1]["max_tokens"], 1)
            self.assertEqual(posted[-1]["chat_template_kwargs"], {"enable_thinking": False})

            # yes_probability think=True uses content parsing + high max_tokens (no logprobs)
            p_think = llm_backend.yes_probability("crash? Answer YES or NO.", [b"img"], think=True)
            self.assertAlmostEqual(p_think, 1.0)
            self.assertNotIn("logprobs", posted[-1])
            self.assertGreaterEqual(posted[-1]["max_tokens"], 1024)
            self.assertEqual(posted[-1]["chat_template_kwargs"], {"enable_thinking": True})

            # choice_probabilities think=False uses logprobs
            c_fast = llm_backend.choice_probabilities("Q?", [b"img"], "ABCD", think=False)
            self.assertAlmostEqual(c_fast["B"], 1.0)
            self.assertTrue(posted[-1]["logprobs"])
            self.assertEqual(posted[-1]["chat_template_kwargs"], {"enable_thinking": False})

            # choice_probabilities think=True parses final letter from content without false match on leading "A white..."
            c_think = llm_backend.choice_probabilities("Q?", [b"img"], "ABCD", think=True)
            self.assertEqual(c_think, {"A": 0.0, "B": 0.0, "C": 1.0, "D": 0.0})
            self.assertNotIn("logprobs", posted[-1])
            self.assertGreaterEqual(posted[-1]["max_tokens"], 1024)
            self.assertEqual(posted[-1]["chat_template_kwargs"], {"enable_thinking": True})

            # ask_json forwards think=True and parses JSON cleanly
            obj, err = llm_backend.ask_json("produce json", think=True, max_tokens=900)
            self.assertIsNone(err)
            self.assertEqual(obj, {"ok": True})
            self.assertEqual(posted[-1]["chat_template_kwargs"], {"enable_thinking": True})

    def test_llm_backend_choice_and_yes_parsers_edge_cases(self):
        from agents.stages.stage1_perception import llm_backend
        self.assertEqual(llm_backend._parse_yes_no("NO."), 0.0)
        self.assertEqual(llm_backend._parse_yes_no("YES. There is no barrier on the right."), 1.0)
        self.assertEqual(llm_backend._parse_yes_no("Looking closely, the answer is NO"), 0.0)
        self.assertEqual(llm_backend._parse_yes_no("Based on the crossing vehicle, Answer: YES."), 1.0)
        self.assertEqual(llm_backend._parse_choice_letter("B)", "ABC"), {"A": 0.0, "B": 1.0, "C": 0.0})
        self.assertEqual(llm_backend._parse_choice_letter("**A**", "ABC"), {"A": 1.0, "B": 0.0, "C": 0.0})
        self.assertEqual(llm_backend._parse_choice_letter("A SUV enters from the right, so B.", "ABC"), {"A": 0.0, "B": 1.0, "C": 0.0})
        self.assertEqual(llm_backend._parse_choice_letter("unclear", "ABCD"), {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25})

    def test_llm_backend_ensure_server_flags(self):
        from agents.stages.stage1_perception import llm_backend
        captured = {}

        class _FakeProc:
            def poll(self):
                return None

        def fake_popen(cmd, **kw):
            captured["cmd"] = list(cmd)
            return _FakeProc()

        up_seq = iter([False, True])
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(llm_backend, "DIR", tmp), \
                    mock.patch.object(llm_backend, "_up", side_effect=lambda: next(up_seq)), \
                    mock.patch.object(llm_backend, "_detect_running_mode", return_value="chat"), \
                    mock.patch.object(llm_backend.os.path, "exists", return_value=True), \
                    mock.patch.object(llm_backend.subprocess, "Popen", side_effect=fake_popen):
                ok = llm_backend.ensure_server(timeout=5, mode="chat")
        self.assertTrue(ok)
        cmd = captured["cmd"]
        self.assertIn("--jinja", cmd)
        self.assertEqual(cmd[cmd.index("--reasoning-format") + 1], "auto")
        self.assertEqual(cmd[cmd.index("-c") + 1], str(llm_backend.CTX))
        self.assertEqual(llm_backend.CTX, 8192)
        self.assertEqual(cmd[cmd.index("--reasoning-budget") + 1], "512")
        self.assertEqual(cmd[cmd.index("-fa") + 1], "on")
        self.assertIn("Qwen3.5-9B", cmd[cmd.index("-m") + 1])
        self.assertIn("mmproj-Qwen3.5-9B-F16", cmd[cmd.index("--mmproj") + 1])

    def test_default_fps_and_caption_timeline_resolution(self):
        self.assertEqual(local_pipeline.default_fps(8.0), 4.0)
        self.assertEqual(local_pipeline.default_fps(10.0), 3.0)
        self.assertEqual(local_pipeline.default_fps(24.0), 3.0)
        seen = {}

        def fake_grab(video, times, width=640, **kw):
            seen["width"] = width
            return [b"jpg"]

        def fake_chat(prompt, images=None, **kw):
            seen["think"] = kw.get("think")
            return "SPEED=45MPH Two lanes ahead."

        with mock.patch("agents.stages.stage1_perception.video_events.grab_frames", fake_grab), \
                mock.patch("agents.stages.stage1_perception.llm_backend.chat", fake_chat):
            caps = local_pipeline.caption_timeline("v.mp4", 2.0, 2.0)
        self.assertEqual(len(caps), 4)
        self.assertEqual(seen["width"], 896)
        self.assertIs(seen["think"], False)

    def test_branch_and_fork_probes_use_thinking(self):
        seen_yes, seen_choice = [], []

        def fake_yes(prompt, images, **kw):
            seen_yes.append(kw.get("think"))
            return 1.0

        def fake_choice(prompt, images, letters, **kw):
            seen_choice.append(kw.get("think"))
            return {"A": 1.0, "B": 0.0, "C": 0.0}

        with mock.patch.object(road_probes.video_events, "grab_frames", frames), \
                mock.patch.object(road_probes.llm_backend, "yes_probability", fake_yes), \
                mock.patch.object(road_probes.llm_backend, "choice_probabilities", fake_choice):
            ps, pr = road_probes.branch_evidence("v.mp4", 5.0, "left", 15.0)
            fs = road_probes.fork_side("v.mp4", 5.0, 15.0)
        self.assertEqual((ps, pr), (1.0, 1.0))
        self.assertEqual(fs, {"left": 1.0, "right": 0.0, "none": 0.0})
        self.assertTrue(seen_yes and all(not t for t in seen_yes))
        self.assertTrue(seen_choice and all(not t for t in seen_choice))


if __name__ == "__main__":
    unittest.main()
