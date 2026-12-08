"""Regression and unit tests for the 4-specialist fast pipeline:
- RapidOCR HUD speedometer parsing (including GPS-glued digits)
- `/v1/systemone` batched decision backend + automatic Qwen3.5 `think=False` fallback
- Variable Frame Rate (VFR) schedule and hybrid physical + aftermath-jump crash localization
- Video 1 terrain recovery: gentle-slope elevated left branch, branch_climbs(ids), barrier invariant
- Video 3 occlusion recovery: crossroad backward occlusion tagging, residual traffic preservation, YOLO top-up
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents import local_pipeline, scene_builder
from agents.stages.stage04_actor_interpretation import stage04_camera_geom as camera_geom
from agents.stages.stage01_video_analysis import hud_ocr
from agents.stages.stage01_video_analysis import stage01_lane_lines as lane_lines
from agents.stages.stage01_video_analysis import stage01_llm_backend as llm_backend
from agents.stages.stage01_video_analysis import stage01_road_probes as road_probes
from agents.stages.stage04_actor_interpretation import stage04_scene_spec as scene_spec
from agents.stages.stage02_crash_analysis import stage02_vehicle_tracker as vehicle_tracker
from agents.stages.stage04_actor_interpretation import stage04_vehicle_tracks as vehicle_tracks
from agents.stages.stage01_video_analysis import stage01_video_events as video_events


class TestHudOcr(unittest.TestCase):
    def test_parse_hud_speed_standard_and_gps_glued(self):
        self.assertAlmostEqual(hud_ocr.parse_hud_speed("N39.53424 W119.74225 50MPH")[0], 50 * 1.609, places=2)
        self.assertEqual(hud_ocr.parse_hud_speed("N39.53424 W119.74225 50MPH")[1], "MPH")
        # Regression: RapidOCR sometimes glues the last GPS digit onto the speed ('...7422550MPH')
        kmh, unit = hud_ocr.parse_hud_speed("N39.53424 W119.7422550MPH")
        self.assertAlmostEqual(kmh, 50 * 1.609, places=2)
        self.assertEqual(unit, "MPH")
        kmh2, unit2 = hud_ocr.parse_hud_speed("W119.7417841MPH")
        self.assertAlmostEqual(kmh2, 41 * 1.609, places=2)
        self.assertEqual(unit2, "MPH")
        # KM/H and 0 MPH
        self.assertEqual(hud_ocr.parse_hud_speed("Speed: 64 KM/H"), (64.0, "KMH"))
        self.assertEqual(hud_ocr.parse_hud_speed("0MPH"), (0.0, "MPH"))
        # Reject impossible standalone speed or non-speed text
        self.assertEqual(hud_ocr.parse_hud_speed("550MPH"), (None, None))
        self.assertEqual(hud_ocr.parse_hud_speed("2026-11-26 14:14:14"), (None, None))

    def test_parse_hud_speed_normalizes_pixel_font_lookalikes_and_rejects_english_words(self):
        # Real RapidOCR outputs observed on 352p Nextbase HUD strips
        self.assertAlmostEqual(hud_ocr.parse_hud_speed("... SOMPH NEXTBASE")[0], 50 * 1.609, places=2)
        self.assertAlmostEqual(hud_ocr.parse_hud_speed("N39.53416 4IMPH NEXTBASE")[0], 41 * 1.609, places=2)
        self.assertAlmostEqual(hud_ocr.parse_hud_speed("W119.741223 3TMPH NEXTBASE")[0], 37 * 1.609, places=2)
        self.assertAlmostEqual(hud_ocr.parse_hud_speed("OTL'6TTM 3SMPH NEXTBASE")[0], 35 * 1.609, places=2)
        # Ordinary words separated by whitespace must NOT match
        self.assertEqual(hud_ocr.parse_hud_speed("go to MPH now"), (None, None))
        self.assertEqual(hud_ocr.parse_hud_speed("so MPH"), (None, None))


class TestSystemOneBackend(unittest.TestCase):
    def test_decide_batches_all_questions_into_one_systemone_call(self):
        posted = []

        class _Resp:
            status_code = 200

            def json(self):
                return {
                    "answers": {
                        "impact": {"type": "noul", "noul": 0.82},
                        "edge": {"type": "choice", "choice": "barrier",
                                 "probabilities": {"barrier": 0.9, "shoulder": 0.08, "open": 0.02}},
                    }
                }

        def fake_post(url, json=None, timeout=None):
            posted.append((url, json))
            return _Resp()

        qs = {
            "impact": {"type": "noul", "instructions": "Collision now?"},
            "edge": {"type": "choice", "instructions": "Right edge?",
                     "criteria": {"barrier": "wall", "shoulder": "curb", "open": "grass"}},
        }
        with mock.patch.object(llm_backend, "is_decision_mode", return_value=True), \
                mock.patch.object(llm_backend, "ensure_server", return_value=True), \
                mock.patch.object(llm_backend, "_server_mode", "decision"), \
                mock.patch.object(llm_backend.requests, "post", side_effect=fake_post):
            res = llm_backend.decide(qs, images=[b"fakejpg"], state="Dashcam")
        self.assertEqual(len(posted), 1)
        self.assertTrue(posted[0][0].endswith("/v1/systemone"))
        self.assertEqual(len(posted[0][1]["images"]), 1)
        self.assertAlmostEqual(res["impact"], 0.82)
        self.assertAlmostEqual(res["edge"]["barrier"], 0.9, places=3)

    def test_decide_falls_back_to_qwen_chat_logprobs_on_systemone_failure(self):
        chat_calls = []

        def fake_yes(prompt, images=None, timeout=300, think=False):
            chat_calls.append(("yes", think))
            return 0.77

        def fake_choice(prompt, images, letters, timeout=300, think=False):
            chat_calls.append(("choice", think, letters))
            return {"A": 0.85, "B": 0.15}

        qs = {
            "is_hw": {"type": "noul", "instructions": "Highway?"},
            "side": {"type": "choice", "instructions": "Side?", "criteria": {"left": "L", "right": "R"}},
        }
        with mock.patch.object(llm_backend, "is_decision_mode", return_value=True), \
                mock.patch.object(llm_backend, "ensure_server", return_value=True), \
                mock.patch.object(llm_backend, "_server_mode", "decision"), \
                mock.patch.object(llm_backend.requests, "post", side_effect=RuntimeError("500")), \
                mock.patch.object(llm_backend, "_yes_probability_chat", side_effect=fake_yes), \
                mock.patch.object(llm_backend, "_choice_probabilities_chat", side_effect=fake_choice):
            res = llm_backend.decide(qs, images=[b"jpg"])
        self.assertAlmostEqual(res["is_hw"], 0.77)
        self.assertAlmostEqual(res["side"]["left"], 0.85)
        self.assertTrue(all(c[1] is False for c in chat_calls))

    def test_ensure_server_decision_mode_sets_large_ubatch_and_cram_zero(self):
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
                    mock.patch.object(llm_backend, "_detect_running_mode", return_value="decision"), \
                    mock.patch.object(llm_backend, "_find_decision_files",
                                      return_value=(os.path.join(tmp, "vllm-d3-mini-Q8_0.gguf"),
                                                    os.path.join(tmp, "mmproj-vllm-d3-mini-BF16.gguf"))), \
                    mock.patch.object(llm_backend.os.path, "exists", return_value=True), \
                    mock.patch.object(llm_backend.subprocess, "Popen", side_effect=fake_popen):
                ok = llm_backend.ensure_server(timeout=5, mode="decision")
        self.assertTrue(ok)
        cmd = captured["cmd"]
        # Regression: vllm-d3 non-causal attention requires -ub >= image tokens and -cram 0
        self.assertEqual(cmd[cmd.index("-ub") + 1], str(llm_backend.DECISION_UBATCH))
        self.assertEqual(cmd[cmd.index("-b") + 1], str(llm_backend.DECISION_UBATCH))
        self.assertEqual(cmd[cmd.index("-cram") + 1], "0")
        self.assertNotIn("--reasoning-budget", cmd)


class TestVfrAndCrashLocator(unittest.TestCase):
    def test_vfr_schedule_densifies_around_crash_and_drops_post_crash_tail(self):
        ts = video_events.build_vfr_schedule(10.0, 24.0, hi_fps=8.0, mid_fps=4.0, lo_fps=2.0,
                                             hi_span=1.0, mid_span=3.0, pre_max=10.0, post_max=2.0)
        # No wasted frames beyond t_crash + 2.0 s (saves 12 s of Video 1!)
        self.assertLessEqual(max(ts), 12.01)
        # Dense (~8 fps -> >= 15 samples) within [9.0, 11.0]
        hi_pts = [t for t in ts if 9.0 <= t <= 11.0]
        self.assertGreaterEqual(len(hi_pts), 15)
        # Sparse (~2 fps -> ~14 samples) in [0.0, 7.0)
        lo_pts = [t for t in ts if 0.0 <= t < 7.0]
        self.assertTrue(10 <= len(lo_pts) <= 18)

    def test_physical_crash_proposals_detect_loom_and_third_party_overlap_and_ignore_hood(self):
        # 1) Permanent hood track + Video 3 crossing minivan looming to 80% width at t=4.0 s
        hood = [{"t": round(0.2 * i, 2), "box": [5.0, 290.0, 635.0, 355.0], "cls": 2, "conf": 0.9} for i in range(40)]
        minivan = [
            {"t": 3.0, "box": [120.0, 180.0, 210.0, 235.0], "cls": 2, "conf": 0.9},
            {"t": 3.4, "box": [150.0, 175.0, 310.0, 250.0], "cls": 2, "conf": 0.9},
            {"t": 3.8, "box": [80.0, 150.0, 480.0, 300.0], "cls": 2, "conf": 0.9},
            {"t": 4.0, "box": [20.0, 140.0, 560.0, 330.0], "cls": 2, "conf": 0.9},
        ]
        props = video_events.physical_crash_proposals({1: hood, 5: minivan}, 640, 360, 8.0)
        peak = max(props, key=lambda r: r["phys_score"])
        self.assertAlmostEqual(peak["t"], 4.0, delta=0.55)
        self.assertGreater(peak["loom"], 0.6)
        early = [r["phys_score"] for r in props if r["t"] <= 2.0]
        self.assertTrue(all(x < 0.05 for x in early))

        # 2) Video 2 third-party box convergence with ZERO camera impulse
        sedan = [
            {"t": 13.0, "box": [60.0, 150.0, 260.0, 250.0], "cls": 2, "conf": 0.9},
            {"t": 14.0, "box": [220.0, 150.0, 460.0, 255.0], "cls": 2, "conf": 0.9},
            {"t": 15.0, "box": [320.0, 150.0, 520.0, 255.0], "cls": 2, "conf": 0.9},
        ]
        van = [
            {"t": 14.75, "box": [540.0, 130.0, 635.0, 250.0], "cls": 2, "conf": 0.9},
            {"t": 15.0, "box": [505.0, 130.0, 635.0, 255.0], "cls": 2, "conf": 0.9},
        ]
        props2 = video_events.physical_crash_proposals({23: sedan, 74: van}, 640, 360, 18.0)
        peak2 = max(props2, key=lambda r: r["phys_score"])
        self.assertAlmostEqual(peak2["t"], 15.0, delta=0.55)
        self.assertGreater(peak2["pair_overlap"], 0.5)

    def test_fuse_crash_scores_uses_aftermath_jump_and_phys_to_beat_false_passing_peak(self):
        vlm = [
            {"t": 7.0, "cutin": 0.28, "contact": 0.06, "aftermath": 0.02, "score": 0.17},
            {"t": 8.0, "cutin": 0.30, "contact": 0.11, "aftermath": 0.03, "score": 0.20},  # passing car
            {"t": 9.0, "cutin": 0.12, "contact": 0.05, "aftermath": 0.02, "score": 0.08},
            {"t": 10.0, "cutin": 0.20, "contact": 0.10, "aftermath": 0.18, "score": 0.15},  # real crash!
            {"t": 11.0, "cutin": 0.14, "contact": 0.11, "aftermath": 0.25, "score": 0.12},
        ]
        phys = [{"t": 8.0, "phys_score": 0.0}, {"t": 10.0, "phys_score": 0.55}]
        fused = local_pipeline.fuse_crash_scores(vlm, phys)
        best = max(fused, key=lambda r: r["score"])
        self.assertEqual(best["t"], 10.0)

    def test_fuse_crash_scores_rejects_noisy_phys_peak_with_near_zero_visual_score(self):
        # Regression: in Video 1, phys=1.0 at t=6.0 and t=20.0 (with contact=0.01..0.07) previously beat the real
        # crash at t=11.0 (contact=0.211, cutin=0.246, aftermath_jump=0.242, phys=0.0).
        vlm = [
            {"t": 6.0, "cutin": 0.091, "contact": 0.076, "aftermath": 0.052, "score": 0.08},
            {"t": 10.0, "cutin": 0.183, "contact": 0.075, "aftermath": 0.077, "score": 0.13},
            {"t": 11.0, "cutin": 0.246, "contact": 0.211, "aftermath": 0.319, "score": 0.23},
            {"t": 20.0, "cutin": 0.023, "contact": 0.010, "aftermath": 0.016, "score": 0.02},
        ]
        phys = [{"t": 6.0, "phys_score": 1.0}, {"t": 11.0, "phys_score": 0.0}, {"t": 20.0, "phys_score": 1.0}]
        fused = local_pipeline.fuse_crash_scores(vlm, phys)
        best = max(fused, key=lambda r: r["score"])
        self.assertEqual(best["t"], 11.0)

    def test_physical_crash_proposals_ignores_parallel_highway_outward_drift_overlap(self):
        # Two parallel same-direction highway cars overlapping in 2D perspective while drifting apart/outward
        # (rel_sep * rel_vel >= 0) must NOT trigger a 3rd-party pair_overlap crash proposal.
        car_left = [
            {"t": 4.0, "box": [120.0, 170.0, 260.0, 245.0], "cls": 2, "conf": 0.9},
            {"t": 5.0, "box": [60.0, 165.0, 210.0, 245.0], "cls": 2, "conf": 0.9},
        ]
        car_mid = [
            {"t": 4.0, "box": [220.0, 170.0, 360.0, 245.0], "cls": 2, "conf": 0.9},
            {"t": 5.0, "box": [210.0, 165.0, 360.0, 245.0], "cls": 2, "conf": 0.9},
        ]
        props = video_events.physical_crash_proposals({1: car_left, 2: car_mid}, 640, 360, 8.0)
        self.assertTrue(all(r["pair_overlap"] == 0.0 for r in props))

    def test_decision_mode_yellow_left_calibration_and_yolo_lane_evidence(self):
        # 1) Decision-mode soft yellow_left=0.28 with yellow_px=0.0 must NOT flip divided one-way highway to two-way
        hw, _ = scene_spec.normalize({"road": {"type": "straight", "one_way": True, "edge_right": "barrier"}})
        with mock.patch.object(llm_backend, "is_decision_mode", return_value=True):
            local_pipeline.reconcile_one_way(hw, yellow_left=0.28, tracks=[{"kind": "same"}] * 4, yellow_px=0.0)
        self.assertTrue(hw["road"]["one_way"])
        # Real HSV yellow paint (yellow_px=0.19) STILL flips to two-way
        with mock.patch.object(llm_backend, "is_decision_mode", return_value=True):
            local_pipeline.reconcile_one_way(hw, yellow_left=0.28, tracks=[], yellow_px=0.19)
        self.assertFalse(hw["road"]["one_way"])

        # 2) vehicle_lane_evidence with raw_tracks / decision mode must NEVER call VLM _detect_with_image
        from agents.stages.stage03_road_interpretation import (
            stage03_lane_lines as s3_lane_lines,
            stage03_llm_backend as s3_llm_backend,
            stage03_vehicle_tracker as s3_vehicle_tracker,
        )
        with mock.patch.object(s3_lane_lines, "road_bottom", return_value=(400, 540)), \
                mock.patch.object(s3_lane_lines, "_video_crop", return_value=None), \
                mock.patch.object(s3_lane_lines, "_read", return_value=None), \
                mock.patch.object(s3_llm_backend, "is_decision_mode", return_value=True), \
                mock.patch.object(s3_vehicle_tracker, "_detect_with_image", side_effect=AssertionError("must not call VLM chat")):
            ev = local_pipeline.vehicle_lane_evidence("fake.mp4", 0.0, 2.0, [], raw_tracks={})
        self.assertEqual(ev, [])

    def test_analyse_crash_window_keeps_merging_on_highway_flat_maneuver_split(self):
        # Regression: flat {crossing:0.33, merging:0.32, oncoming:0.35} on a straight highway (intersection=0.18)
        # must keep merging_from_left instead of flipping to crossing_from_left.
        fake_ans = {
            "pos": {"A": 0.15, "B": 0.65, "C": 0.12, "D": 0.07, "E": 0.01},
            "vtype": {"A": 0.30, "B": 0.55, "C": 0.05, "D": 0.05, "E": 0.05, "F": 0.0, "G": 0.0, "H": 0.0},
            "color": {"A": 0.70, "B": 0.05, "C": 0.20, "D": 0.05, "E": 0.0, "F": 0.0, "G": 0.0, "H": 0.0},
            "maneuver": {"A": 0.33, "B": 0.32, "C": 0.35},
            "ego_part": {"A": 0.35, "B": 0.35, "C": 0.15, "D": 0.10, "E": 0.04, "F": 0.01},
            "other_part": {"A": 0.20, "B": 0.30, "C": 0.20, "D": 0.15, "E": 0.10, "F": 0.05},
        }
        from agents.stages.stage02_crash_analysis import (
            stage02_llm_backend as s2_llm_backend,
            stage02_video_events as s2_video_events,
        )
        with mock.patch.object(s2_llm_backend, "can_batch_decisions", return_value=True), \
                mock.patch.object(s2_llm_backend, "decide", return_value=fake_ans), \
                mock.patch.object(s2_video_events, "grab_frames", return_value=[b"jpg"]), \
                mock.patch.object(s2_video_events, "lateral_entry_flow", return_value=(90.0, 5.0)):
            crash, err, _ = local_pipeline.analyse_crash_window(
                "v.mp4", 10.4, 24.0, roads={"lanes": 3, "intersection": 0.18},
            )
        self.assertIsNone(err)
        self.assertEqual(crash["first_vehicle"]["approach"], "merging_from_left")


class TestVideo1TerrainAndForkRegressions(unittest.TestCase):
    def test_gentle_elevated_left_ramp_detected_and_climbs_via_ids(self):
        # Mirrors Video 1 real tracks: Track 1 (slope ~0.076, d 9.8->16.8, elev 1.38) & Track 28 (slope ~0.22, d 16->21.3, elev 1.18)
        tr1 = {"id": 1, "kind": "same", "type": "car",
               "s": [31.0 + 3.0 * i for i in range(30)],
               "d": [9.8 + (7.0 / 29.0) * i for i in range(30)],
               "elev_ratio": 1.382, "t": [0.1 * i for i in range(30)]}
        tr28 = {"id": 28, "kind": "same", "type": "car",
                "s": [106.0 + 3.0 * i for i in range(8)],
                "d": [16.0 + (5.3 / 7.0) * i for i in range(8)],
                "elev_ratio": 1.178, "t": [4.2 + 0.1 * i for i in range(8)]}
        ego_road = [
            {"id": 24, "kind": "same", "type": "car", "s": [110.0 + i for i in range(10)], "d": [5.5] * 10, "elev_ratio": 1.02, "t": [4.0 + 0.1 * i for i in range(10)]},
            {"id": 25, "kind": "same", "type": "car", "s": [115.0 + i for i in range(10)], "d": [3.0] * 10, "elev_ratio": 0.94, "t": [4.1 + 0.1 * i for i in range(10)]},
            {"id": 31, "kind": "same", "type": "car", "s": [105.0 + i for i in range(10)], "d": [6.0] * 10, "elev_ratio": 0.88, "t": [4.3 + 0.1 * i for i in range(10)]},
        ]
        fork = local_pipeline.fork_from_tracks([tr1, tr28] + ego_road, 3.5)
        self.assertIsNotNone(fork)
        self.assertEqual(fork["side"], "left")
        self.assertEqual(sorted(fork["ids"]), [1, 28])
        # branch_climbs must include fork['ids'] and return climbs=True
        climbs, med, n = local_pipeline.branch_climbs([tr1, tr28] + ego_road, "left", 14.0, ids=fork["ids"])
        self.assertTrue(climbs)
        self.assertEqual(n, 2)
        self.assertGreaterEqual(med, 1.2)

    def test_tag_branches_never_flips_left_branch_onto_right_barrier(self):
        # Regression: in qwen35_1, fork_side returned R=0.75 and flipped a left highway split onto the right concrete barrier!
        prof = [{"d0": None, "d1": 110.0, "n": 4, "m": 0}, {"d0": 110.0, "d1": None, "n": 3, "m": 1}]
        note = local_pipeline.tag_branches(
            prof, 0.0, 15.0, "v.mp4", 20.0,
            probe=lambda v, t, sd, d: (0.8, 0.6) if sd == "left" else (0.9, 0.2),
            fork_side_probe=lambda v, t, d: {"left": 0.0, "right": 0.75, "none": 0.25},
            blocked_sides=("right",),
        )
        self.assertEqual(prof[1]["branch"], {"side": "left", "rise_m": 6.0})
        self.assertEqual(prof[1]["m"], 1)  # stays on the left, never moved to right
        self.assertIn("left", note)

    def test_camera_calibrate_filters_merged_two_lane_ratios(self):
        # Regression: 2-lane-merged ratios (4.5..5.5) must not crush camera height H down to 0.9 m
        rows = [{"vp": [468.0, 228.0], "ratio": r} for r in (4.5, 5.0, 5.4, 5.2, 2.75, 2.85, 2.80, 2.90)]
        cam, _ = camera_geom.calibrate(rows, (528, 960))
        self.assertGreater(cam.H, 1.15)
        self.assertLess(cam.H, 1.35)

    def test_branch_climbs_prefers_confirmed_fork_ids_and_apply_fork_keeps_occupied_lanes(self):
        # Regression: Video 1 branch cars (id=1, 21 at d=16..19m, elev=1.26, 1.24) must NOT be diluted by 5 flat
        # main-highway cars at d=5.5..7.5m (elev=0.80..1.08), and apply_fork must retain 3 occupied continuing lanes.
        tracks = [
            {"id": 1, "kind": "same", "s": [38.0, 55.0, 73.0], "d": [16.2, 16.7, 17.9], "elev_ratio": 1.263},
            {"id": 21, "kind": "same", "s": [55.0, 66.0, 78.0], "d": [16.8, 19.4, 22.1], "elev_ratio": 1.244},
            {"id": 17, "kind": "same", "s": [60.0, 78.0], "d": [6.3, 6.4], "elev_ratio": 1.078},
            {"id": 18, "kind": "same", "s": [64.0, 86.0], "d": [2.8, 3.0], "elev_ratio": 0.990},
            {"id": 24, "kind": "same", "s": [55.0, 65.0], "d": [6.3, 6.2], "elev_ratio": 0.865},
            {"id": 30, "kind": "same", "s": [78.0, 85.0], "d": [5.8, 6.0], "elev_ratio": 0.804},
            {"id": 56, "kind": "same", "s": [108.0, 112.0], "d": [7.5, 7.6], "elev_ratio": 0.917},
        ]
        climbs, med, n = local_pipeline.branch_climbs(tracks, "left", beyond_m=5.25, ids=[1, 21])
        self.assertTrue(climbs)
        self.assertEqual(n, 2)
        self.assertGreaterEqual(med, 1.24)

        prof = [{"d0": None, "d1": 90.0, "n": 3, "m": 0}, {"d0": 90.0, "d1": None, "n": 2, "m": 1}]
        fork = {"side": "left", "s_split": 47.0, "ids": [1, 21]}
        note = local_pipeline.apply_fork(prof, fork, tracks, 3.5, ego_j=2)
        self.assertIn("climbs", note)
        self.assertEqual(prof[1]["branch"], {"side": "left", "rise_m": 6.0})
        self.assertEqual(prof[1]["n"], 3)  # 3 continuing lanes retained
        self.assertEqual(prof[0]["n"], 4)  # 4 lanes before split (3 staying + 1 climbing branch)


class TestVideo3OcclusionRegressions(unittest.TestCase):
    def _obs(self, t, box, x, z, vtype="car", color="white"):
        bw, bh = box[2] - box[0], box[3] - box[1]
        return {"t": float(t), "box": list(box), "label": f"{color} {vtype}", "type": vtype,
                "color": color, "X": float(x), "Z": float(z), "ar": round(bw / max(bh, 1.0), 2)}

    def test_crossroad_does_not_steal_left_queue_car_and_preserves_tight_occlusion_queue(self):
        # 4 queued cars stopped in the left lane during approach (t=0.5..1.4 s, Z = 6, 10.5, 14.5, 19.0)
        # + crossing silver minivan emerging at t=3.2..3.9 s
        frame_dets = [
            (0.5, [
                self._obs(0.5, [40, 260, 180, 340], -2.3, 6.0, "suv", "silver"),
                self._obs(0.5, [80, 240, 170, 300], -2.4, 10.5, "car", "red"),
                self._obs(0.5, [110, 230, 175, 280], -2.4, 14.5, "van", "white"),
                self._obs(0.5, [130, 220, 180, 265], -2.1, 19.0, "truck", "blue"),
            ]),
            (1.4, [
                self._obs(1.4, [42, 260, 182, 340], -2.3, 6.2, "suv", "silver"),
                self._obs(1.4, [82, 240, 172, 300], -2.4, 10.8, "car", "red"),
                self._obs(1.4, [112, 230, 177, 280], -2.4, 14.6, "van", "white"),
                self._obs(1.4, [132, 220, 182, 265], -2.1, 19.2, "truck", "blue"),
            ]),
            (3.2, [
                self._obs(3.2, [60, 220, 220, 300], -3.6, 12.0, "van", "silver"),
            ]),
            (3.9, [
                self._obs(3.9, [40, 180, 500, 350], -0.4, 4.2, "van", "silver"),
            ]),
        ]
        tracks = vehicle_tracker.build_tracks(frame_dets, 640)
        res = vehicle_tracker.analyze_tracks(
            tracks, 640, 4.0,
            roads={"lanes": 2, "intersection": 0.85},
            ego_motion={"ego_stopped": False, "camera_steady": False},
            edges={"one_way": False, "edge_right": "shoulder", "edge_left": "shoulder"},
            ego_speed_kmh=40.0,
        )
        # Crash vehicle must be the crossing silver van (NOT the queued left-lane SUV!)
        self.assertEqual(res["first_vehicle"]["type"], "van")
        self.assertEqual(res["first_vehicle"]["color"], "silver")
        self.assertEqual(res["first_vehicle"]["approach"], "crossing_from_left")
        # All 4 left-lane occlusion cars must be preserved despite 4.0 m spacing!
        left_occ = [a for a in res["background_actors"] if a["relation"] == "ahead" and a["lane"] == "left"]
        self.assertGreaterEqual(len(left_occ), 4)
        self.assertGreaterEqual(res["occluder_count"], 4)

    def test_apply_crash_preserves_residual_traffic_instead_of_zeroing_left_lane(self):
        spec, _ = scene_spec.normalize({
            "road": {"type": "crossroad", "lanes_per_direction": 2, "traffic_signals": True},
            "traffic": {"ego_lane_ahead": 0, "left_lane": 4, "right_lane": 0, "oncoming": 0, "rel_speed_kmh": 0.0},
            "ego": {"type": "car", "lane": "right", "speed_kmh": 40.0, "behavior": "cruise"},
            "actors": [],
            "event": {"type": "none"},
        })
        crash = {"collision": True, "ego_involved": True,
                 "first_vehicle": {"type": "van", "color": "silver", "approach": "crossing_from_left", "speed": "slow"},
                 "description": "crossing"}
        tracked = {
            "ego_involved": True,
            "ego_lane": "right",
            "background_actors": [
                {"relation": "ahead", "lane": "left", "distance_m": 14.5, "behavior": "stopped", "speed_kmh": 0.0, "type": "van", "color": "white"},
            ],
        }
        out = local_pipeline.apply_crash(spec, crash, 4.0, ego_speed=40.0, tracked=tracked)
        # 4 measured - 1 placed = 3 remaining queued left-lane cars (NOT 0!)
        self.assertEqual(out["traffic"]["left_lane"], 3)

    def test_crossroad_decision_mode_yellow_and_world_start_queue_projection(self):
        # Regression: in Video 3, soft yellow_left=0.25 with yellow_px=0.0 must NOT flip ego_lane to 'left',
        # and 4 stopped left-lane cars passed at different timestamps (t=0.0..2.1s, all med_Z ~ 8..12m) must
        # project back to distinct sim-start distances instead of collapsing onto one slot.
        frame_dets = [
            (0.0, [self._obs(0.0, [40, 260, 180, 340], -2.6, 8.0, "car", "black")]),
            (0.4, [self._obs(0.4, [40, 260, 180, 340], -2.6, 6.0, "car", "black")]),
            (0.7, [self._obs(0.7, [50, 250, 180, 330], -2.4, 9.0, "car", "gray")]),
            (1.1, [self._obs(1.1, [50, 250, 180, 330], -2.4, 6.5, "car", "gray")]),
            (1.4, [self._obs(1.4, [55, 245, 185, 325], -2.2, 10.0, "car", "maroon")]),
            (1.8, [self._obs(1.8, [55, 245, 185, 325], -2.2, 7.0, "car", "maroon")]),
            (2.1, [self._obs(2.1, [60, 240, 190, 320], -2.0, 10.5, "car", "brown")]),
            (2.5, [self._obs(2.5, [60, 240, 190, 320], -2.0, 7.5, "car", "brown")]),
            (3.4, [self._obs(3.4, [80, 210, 260, 290], -3.2, 10.0, "suv", "silver")]),
            (3.8, [self._obs(3.8, [30, 180, 520, 350], -0.3, 4.5, "suv", "silver")]),
        ]
        # Distinct tracks (force non-linked by using direct _summarize_track)
        tracks = [
            vehicle_tracker._summarize_track(1, [frame_dets[0][1][0], frame_dets[1][1][0]]),
            vehicle_tracker._summarize_track(2, [frame_dets[2][1][0], frame_dets[3][1][0]]),
            vehicle_tracker._summarize_track(3, [frame_dets[4][1][0], frame_dets[5][1][0]]),
            vehicle_tracker._summarize_track(4, [frame_dets[6][1][0], frame_dets[7][1][0]]),
            vehicle_tracker._summarize_track(5, [frame_dets[8][1][0], frame_dets[9][1][0]]),
        ]
        with mock.patch.object(llm_backend, "is_decision_mode", return_value=True):
            res = vehicle_tracker.analyze_tracks(
                tracks, 640, 3.8,
                roads={"lanes": 2, "intersection": 0.88},
                ego_motion={"ego_stopped": False, "camera_steady": False},
                edges={"one_way": False, "edge_right": "shoulder", "edge_left": "shoulder"},
                yellow_left=0.25, yellow_px=0.0, ego_speed_kmh=50.0,
            )
        self.assertEqual(res["ego_lane"], "right")
        left_occ = [a for a in res["background_actors"] if a["relation"] == "ahead" and a["lane"] == "left"]
        self.assertEqual(len(left_occ), 4)
        self.assertGreaterEqual(res["occluder_count"], 4)
        # World-start distances must be spread across the approach (max - min >= 20 m)
        ds = sorted(a["distance_m"] for a in left_occ)
        self.assertGreaterEqual(ds[-1] - ds[0], 20.0)


class TestQualitySpeedAndLtapFixes(unittest.TestCase):
    def test_apply_fork_propagates_occupied_3_lanes_across_trailing_occlusion_drop(self):
        # Regression: Video 1 had a trailing post-crash/occlusion section prof[2] (n=2) after prof[1] (n=3).
        tracks = [
            {"id": 1, "kind": "same", "s": [38.0, 55.0, 73.0], "d": [16.2, 16.7, 17.9], "elev_ratio": 1.263},
            {"id": 21, "kind": "same", "s": [55.0, 66.0, 78.0], "d": [16.8, 19.4, 22.1], "elev_ratio": 1.244},
            {"id": 17, "kind": "same", "s": [60.0, 78.0], "d": [6.3, 6.4], "elev_ratio": 1.078},
            {"id": 24, "kind": "same", "s": [55.0, 65.0], "d": [6.3, 6.2], "elev_ratio": 0.865},
            {"id": 30, "kind": "same", "s": [78.0, 85.0], "d": [5.8, 6.0], "elev_ratio": 0.804},
            {"id": 56, "kind": "same", "s": [108.0, 112.0], "d": [7.5, 7.6], "elev_ratio": 0.917},
        ]
        prof = [
            {"d0": None, "d1": 90.0, "n": 3, "m": 0},
            {"d0": 90.0, "d1": 126.0, "n": 2, "m": 1},
            {"d0": 126.0, "d1": None, "n": 2, "m": 1},
        ]
        fork = {"side": "left", "s_split": 47.0, "ids": [1, 21]}
        local_pipeline.apply_fork(prof, fork, tracks, 3.5, ego_j=2)
        local_pipeline._clamp_post_branch(prof)
        # Trailing section must stay 3 lanes and merge cleanly -> constant 3 lanes after the 4->3 split!
        self.assertEqual(len(prof), 2)
        self.assertEqual(prof[0]["n"], 4)
        self.assertEqual(prof[1]["n"], 3)
        self.assertEqual(prof[1]["branch"], {"side": "left", "rise_m": 6.0})

        # Also handle the 5->4->4->2 case where transition b temporarily had 4 lanes before a trailing drop to 2
        prof2 = [
            {"d0": None, "d1": 72.0, "n": 5, "m": 0},
            {"d0": 72.0, "d1": 99.0, "n": 4, "m": 1},
            {"d0": 99.0, "d1": 129.0, "n": 4, "m": 1},
            {"d0": 129.0, "d1": None, "n": 2, "m": 3},
        ]
        local_pipeline.apply_fork(prof2, fork, tracks, 3.5, ego_j=4)
        local_pipeline._clamp_post_branch(prof2)
        self.assertEqual(len(prof2), 2)
        self.assertEqual(prof2[0]["n"], 4)
        self.assertEqual(prof2[1]["n"], 3)
        self.assertEqual(prof2[1]["branch"], {"side": "left", "rise_m": 6.0})

    def test_converging_cutin_prefers_active_cutin_speed_and_replay_drops_post_crash_tracks(self):
        # Active cut-in track (v=11 m/s ~ 40 km/h) must not be dragged down by slower earlier track (v=7 m/s)
        prev = {"id": 56, "kind": "same", "color": "white", "t": [7.8, 7.9, 8.0, 8.1, 8.2],
                "d": [7.2, 7.3, 7.4, 7.5, 7.6], "z": [15.5, 14.5, 13.5, 12.5, 11.5], "v": [7.0] * 5,
                "first_t": 7.8, "last_t": 8.2}
        cur = {"id": 58, "kind": "same", "color": "white", "t": [9.0, 9.2, 9.4, 9.6, 9.8],
               "d": [6.5, 5.8, 5.0, 4.2, 3.4], "z": [10.0, 9.2, 8.4, 7.6, 6.8], "v": [11.2] * 5,
               "first_t": 9.0, "last_t": 9.8}
        res = vehicle_tracks.converging_cutin_track([prev, cur], 10.2, side="left", color="white")
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res["v_meas"], 11.2, places=1)

        # Post-crash track starting at t=12.1 (> t_crash + 0.8) must be excluded from replay
        spec, _ = scene_spec.normalize({
            "road": {"type": "straight", "lanes_per_direction": 3, "one_way": True},
            "ego": {"lane": "right", "speed_kmh": 60.0, "behavior": "cruise"},
            "actors": [{"id": "c1", "type": "suv", "relation": "beside", "lane": "left", "behavior": "cutting_in", "speed_kmh": 40.0}],
            "event": {"type": "collision", "actor_id": "c1", "time_s": 10.4},
        })
        post_tr = {"id": 74, "type": "car", "color": "gray", "kind": "same", "t": [12.1, 13.0],
                   "s": [199.0, 200.0], "z": [40.0, 25.0], "d": [6.5, 6.5], "v": [1.0, 1.0],
                   "first_t": 12.1, "last_t": 13.0}
        scene = {"tracks": [prev, cur, post_tr], "lane_samples": [], "t_v0": 2.4}
        local_pipeline.apply_replay(spec, scene, 10.4, log_fn=lambda m: None)
        rep_ids = {r["id"] for r in spec["replay"]}
        self.assertNotIn("r74", rep_ids)

    def test_multiframe_unclipped_crop_classifies_van_over_edge_clipped_first_frame(self):
        # Regression: in Video 2, c2 first appears edge-clipped at t=14.6 (x2=950/960 -> misread as car),
        # while t=15.0 & t=15.2 show the full unclipped van body (D=0.96).
        obs_c1 = [
            {"t": 13.0, "box": [180.0, 270.0, 500.0, 440.0], "label": "brown car", "type": "car", "color": "brown", "X": -2.5, "Z": 7.0, "ar": 1.88},
            {"t": 14.6, "box": [480.0, 274.0, 820.0, 440.0], "label": "brown car", "type": "car", "color": "brown", "X": 1.1, "Z": 6.5, "ar": 2.05},
        ]
        obs_c2 = [
            {"t": 14.6, "box": [836.0, 214.0, 958.0, 391.0], "label": "black car", "type": "car", "color": "black", "X": 3.7, "Z": 6.5, "ar": 0.69},
            {"t": 15.0, "box": [790.0, 208.0, 930.0, 404.0], "label": "black car", "type": "car", "color": "black", "X": 3.0, "Z": 6.0, "ar": 0.71},
            {"t": 15.2, "box": [775.0, 200.0, 938.0, 436.0], "label": "black car", "type": "car", "color": "black", "X": 2.6, "Z": 5.5, "ar": 0.69},
        ]
        tracks = [vehicle_tracker._summarize_track(1, obs_c1), vehicle_tracker._summarize_track(23, obs_c2)]

        def fake_probs(tr, obs):
            if tr["id"] == 23 and obs["t"] <= 14.7:
                return {"A": 0.60, "D": 0.25}, {"G": 0.90}
            if tr["id"] == 23:
                return {"A": 0.02, "D": 0.96}, {"G": 0.95}
            return {"A": 0.90, "D": 0.05}, {"G": 0.90}

        res = vehicle_tracker.analyze_tracks(
            tracks, 960, 14.2,
            roads={"lanes": 2, "intersection": 0.22},
            ego_motion={"ego_stopped": True, "camera_steady": True},
            edges={"one_way": False, "edge_right": "shoulder", "edge_left": "shoulder"},
            yellow_left=0.60, yellow_px=0.19,
            crop_probs_classifier=fake_probs, refine_c1=True,
        )
        self.assertFalse(res["ego_involved"])
        self.assertEqual(res["second_vehicle"]["type"], "van")
        self.assertEqual(res["second_vehicle"]["color"], "brown")
        self.assertTrue(res["first_vehicle"].get("from_oncoming"))

    def test_straight_road_third_party_ltap_starts_in_oncoming_lane_and_turns_left(self):
        # Video 2 LTAP: c1 starts driving normally westbound in the oncoming lane (heading 180 deg)
        # and curves smoothly left across both eastbound lanes into c2's right lane.
        spec, _ = scene_spec.normalize({
            "road": {"type": "straight", "lanes_per_direction": 2, "traffic_signals": False, "one_way": False},
            "ego": {"type": "car", "lane": "left", "speed_kmh": 0.0, "behavior": "stopped"},
            "actors": [
                {"id": "c1", "type": "car", "relation": "cross_left", "lane": "same", "distance_m": 7.0,
                 "speed_kmh": 20.0, "behavior": "turning_left", "color": "brown"},
                {"id": "c2", "type": "van", "relation": "behind", "lane": "right", "distance_m": 7.0,
                 "speed_kmh": 50.0, "behavior": "driving", "color": "brown"},
            ],
            "event": {"type": "collision", "actor_id": "c1", "actor2_id": "c2", "time_s": 14.2, "description": "ltap"},
        })
        with tempfile.TemporaryDirectory() as tmp:
            plan = scene_builder.build(spec, tmp, "ltap_test")
            obj_txt = open(os.path.join(tmp, "ltap_test_scene_obj.txt")).read().splitlines()[0]
            import ast
            objs = ast.literal_eval(obj_txt)
        v2 = objs["v2"]
        v1 = objs["v1"]
        # c1 spawns AHEAD of ego in the oncoming lane (+y in SUMO -> -y in CARLA obj) facing westbound (180 deg)
        self.assertGreater(v2["location"][0], v1["location"][0] + 20.0)
        self.assertAlmostEqual(-v2["location"][1], 1.75, places=1)
        self.assertAlmostEqual(abs(v2["rotation"][1]), 180.0, places=1)
        # Polyline starts straight westbound then curves across into the right eastbound lane (y < -5 m)
        poly = plan["agents"]["v2"]["polyline"]
        self.assertGreater(len(poly), 15)
        self.assertAlmostEqual(poly[0][1], 1.75, places=1)
        self.assertAlmostEqual(poly[4][1], 1.75, places=1)
        self.assertLess(poly[-1][1], -6.0)
        self.assertIn("speed_profile", plan["agents"]["v2"])
        self.assertGreater(plan["agents"]["v2"]["speed_profile"][0][1], plan["agents"]["v2"]["speed_profile"][-1][1])
        self.assertEqual(plan["expect"]["actors"], ["v2", "v3"])

    def test_vehicle_lane_evidence_ignore_left_blocks_oncoming_across_yellow_centerline(self):
        import numpy as np
        fake_frame = np.zeros((540, 960, 3), dtype=np.uint8)
        raw = {1: [{"t": 0.5, "box": [120.0, 260.0, 280.0, 380.0], "cls": 2, "conf": 0.9}]}
        from agents.stages.stage03_road_interpretation import stage03_lane_lines as s3_lane_lines
        with mock.patch.object(s3_lane_lines, "road_bottom", return_value=(420, 540)), \
                mock.patch.object(s3_lane_lines, "_video_crop", return_value=None), \
                mock.patch.object(s3_lane_lines, "_read", return_value=fake_frame), \
                mock.patch.object(s3_lane_lines, "on_ego_road", return_value=True), \
                mock.patch.object(s3_lane_lines, "vehicle_lane", return_value=("left", 1)):
            ev_with = local_pipeline.vehicle_lane_evidence("v.mp4", 0.0, 1.0, [], raw_tracks=raw, ignore_left=False)
            ev_ign = local_pipeline.vehicle_lane_evidence("v.mp4", 0.0, 1.0, [], raw_tracks=raw, ignore_left=True)
        self.assertEqual(ev_with[0]["left"], 1)
        self.assertEqual(ev_ign[0]["left"], 0)


if __name__ == "__main__":
    unittest.main()
