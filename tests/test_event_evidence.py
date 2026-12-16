"""Stage 1: what happened is decided from evidence, and a drive without an event stays one."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.stages.stage1_perception import event_evidence as ev
from agents.stages.stage1_perception import paint_map as pm
from agents.stages.stage1_perception.camera_geom import Camera, standing, vx_series, vy_series
from agents.stages.stage1_perception.measured_motion import ego_speed_from_standing
from agents.stages.stage1_perception.road_interpretation import lanes_seen_ahead
from agents.stages.stage1_perception.vehicle_tracks import body_offset, distance_from_size, mark_covered, middle_when_cut, pieces_of, project_track_observations, stitch_tracklets, touched_ego_track, without_reflections
from agents.stages.stage1_perception.vehicle_types import spec_for

H, W = 540, 960
F = ev.camera_geom.default_focal(W, ev.camera_geom.typical_hfov(W, H))


def says(norm, what, **direct):
    """An answer of the model. what: the letter it prefers."""
    return {"norm": norm, "what": {k: 0.8 if k == what else 0.05 for k in "ABCDE"}, "ego": 0.05, "two": 0.05, "obj": 0.05, **direct}


def car(x, z, t0=0.0, t1=10.0, vtype="car"):
    """Detections of a vehicle whose middle is x(t) to the right of the camera and z(t) ahead."""
    sp, out = spec_for(vtype), []
    for t in np.arange(t0, t1 + 1e-6, 0.1):
        h, w = F * sp["height_m"] / z(t), F * sp["width_m"] / z(t)
        u = 0.5 * W + F * x(t) / z(t)
        box = [u - 0.5 * w, 300.0 - h, u + 0.5 * w, 300.0]
        if box[2] > 0.0 and box[0] < W:
            out.append({"t": round(float(t), 2), "box": box, "cls": 2})
    return out


def around(t_event, then, otherwise=says(0.95, "A")):
    return lambda video, duration, t, span: then if abs(t - t_event) <= 1.0 else otherwise


AHEAD = car(lambda t: 0.5, lambda t: 25.0)
SWERVING = car(lambda t: -4.0 + 7.0 * min(max(t - 4.0, 0.0) / 1.5, 1.0), lambda t: 15.0)


class WhatHappened(unittest.TestCase):
    def recognise(self, raw, ask, t=5.0, **kw):
        return ev.recognise("none.mp4", 10.0, t, 1.0, raw, (H, W), ask_fn=ask, **kw)

    def test_a_normal_drive_has_no_event(self):
        near = car(lambda t: 2.5, lambda t: 5.0)
        e = self.recognise({1: AHEAD, 2: near, 3: SWERVING}, around(5.0, says(0.9, "A", ego=0.4)))
        self.assertEqual((e["type"], e["with"]), ("none", None))

    def test_a_vehicle_that_hits_the_barrier(self):
        e = self.recognise({1: AHEAD, 7: SWERVING}, around(5.0, says(0.2, "D", obj=0.8)))
        self.assertEqual((e["type"], e["with"], e["ids"]), ("collision", "roadside", [[7]]))
        self.assertAlmostEqual(e["time_s"], 5.0, delta=1.1)

    def test_two_other_vehicles(self):
        cut = car(lambda t: -4.0 + 4.0 * min(max(t - 3.5, 0.0) / 1.5, 1.0), lambda t: 17.0)
        e = self.recognise({1: car(lambda t: 1.0, lambda t: 20.0), 2: cut}, around(5.0, says(0.2, "C", two=0.8)))
        self.assertEqual((e["type"], e["with"]), ("collision", "vehicle"))
        self.assertEqual(e["ids"], [[2], [1]])                  # the one that left its course first

    def test_the_camera_car(self):
        e = self.recognise({1: AHEAD, 4: car(lambda t: 1.0, lambda t: max(14.0 - 2.0 * t, 3.0))}, around(5.0, says(0.1, "B", ego=0.9)))
        self.assertEqual((e["type"], e["with"], e["ids"]), ("collision", "ego", [[4]]))

    def test_what_the_detections_rule_out_did_not_happen(self):
        e = self.recognise({1: AHEAD}, around(5.0, says(0.1, "B", ego=0.9)))      # nobody came near the camera car
        self.assertEqual(e["type"], "none")
        self.assertTrue(e["unclear"])

    def test_the_moment_that_looks_less_like_normal_driving(self):
        e = self.recognise({1: AHEAD, 7: SWERVING}, around(5.0, says(0.2, "D", obj=0.8)), t=1.0, others=[5.0])
        self.assertEqual(e["with"], "roadside")

    def test_an_impact_outside_the_picture_needs_more_than_a_doubt(self):
        near = [(2.5, 4)]
        self.assertEqual(ev.conclude(says(0.70, "A"), [], near, [])["type"], "none")
        self.assertEqual(ev.conclude(says(0.40, "A"), [], near, [], contact=0.5)["with"], "ego")

    def test_no_answer_is_no_crash(self):
        self.assertEqual(self.recognise({1: SWERVING}, lambda *a: None)["type"], "none")

    def test_a_vehicle_that_was_lost_for_a_moment_is_the_same_one(self):
        raw = {1: car(lambda t: -4.0 + t, lambda t: 15.0, 0.0, 4.0), 2: car(lambda t: -4.0 + t, lambda t: 15.0, 5.0, 8.0), 3: AHEAD}
        self.assertEqual(ev.chain(ev.bodies(raw, (H, W)), 2), [1, 2])


class Positions(unittest.TestCase):
    def test_a_track_that_was_cut_still_belongs_to_its_vehicle(self):
        piece = lambda i, t0, t1, s0, d, **k: {"id": i, "raw_ids": [i], "t": [t0, t1], "s": [s0, s0 + 10.0 * (t1 - t0)], "d": [d, d], "v": [10.0, 10.0], **k}
        first, then = piece(7, 0.0, 2.0, 0.0, 3.0), piece(20, 2.3, 5.0, 23.0, 2.0, split_from=[7])
        other = piece(21, 2.3, 5.0, 60.0, -9.0, split_from=[7])      # the detector had changed to another vehicle
        self.assertEqual([p["id"] for p in pieces_of([then, first, other], [7])], [7, 20])
        self.assertEqual([p["id"] for p in pieces_of([then], [7])], [20])
        self.assertEqual(pieces_of([other], [8]), [])

    CAM = NS(w=W, h=H, f=F, vx=0.5 * W, vy=270.0, H=1.3)

    def test_which_vehicle_comes_onto_the_ego_car(self):
        tr = lambda i, x, z: {"id": i, "frames": [{"t": 0.1 * k, "X": x(0.1 * k), "Z": z(0.1 * k)} for k in range(51)]}
        passes = tr(1, lambda t: -4.5, lambda t: 20.0 - 3.0 * t)
        cuts = tr(2, lambda t: -4.5 + 0.5 * t, lambda t: 10.0 - t)
        r = touched_ego_track([passes, cuts], 5.5)
        self.assertEqual(r["track"]["id"], 2)
        self.assertIsNone(touched_ego_track([passes], 5.5))
        beside = tr(3, lambda t: -8.0 + 0.85 * t, lambda t: 3.5)                     # it is level with the ego car and still 3.8 m to the side
        self.assertEqual(touched_ego_track([passes, beside], 5.5)["track"]["id"], 3)
        self.assertIsNone(touched_ego_track([tr(4, lambda t: -3.8, lambda t: 3.5)], 5.5))

    def test_the_long_side_in_the_box_does_not_move_the_vehicle(self):
        z, x, half = 8.0, -3.5, 0.5 * spec_for("car")["width_m"]
        far = z + spec_for("car")["length_m"]
        box = [0.5 * W + F * (x - half) / z, 200.0, 0.5 * W + F * (x + half) / far, 330.0]
        self.assertAlmostEqual(body_offset(self.CAM, box, z, "car", False), x, delta=0.05)

    def test_a_vehicle_beside_the_camera_of_which_only_the_front_is_seen(self):
        half_l, half_w = 0.5 * spec_for("car")["length_m"], 0.5 * spec_for("car")["width_m"]
        for side in (-1.0, 1.0):
            for z in (12.0, 9.0, 7.0, 6.0, 5.0):                # the ego car draws level with it
                x = side * 3.8
                corners = [(x + a * half_w, z + b * half_l) for a in (-1, 1) for b in (-1, 1)]
                us = [0.5 * W + F * u / max(v, 0.5) for u, v in corners]
                edge = F * (3.8 - half_w) / (0.5 * W)           # where its side leaves the picture
                z_low = max(z - half_l, edge)
                box = [max(min(us), 0.0), 200.0, min(max(us), float(W)), 270.0 + F * 1.3 / z_low]
                if box[0] >= 4.0 and box[2] <= W - 4.0:
                    continue
                at = middle_when_cut(self.CAM, box, z_low, "car")
                self.assertAlmostEqual(at[0], x, delta=1.0)
                self.assertAlmostEqual(at[1], z, delta=0.1)
        self.assertIsNone(middle_when_cut(self.CAM, [100.0, 200.0, 300.0, 330.0], 10.0, "car"))

    def test_a_hidden_end_is_not_the_end_of_a_vehicle(self):
        raw = {1: [{"t": 1.0, "box": [0.0, 220.0, 100.0, 310.0]}], 2: [{"t": 1.0, "box": [95.0, 200.0, 300.0, 350.0]}],
               3: [{"t": 1.0, "box": [600.0, 220.0, 700.0, 300.0]}]}
        mark_covered(raw)
        self.assertEqual([raw[k][0]["covered"] for k in (1, 2, 3)], [True, False, False])

    def test_the_edge_of_the_picture_does_not_move_a_vehicle_away(self):
        cam = Camera(W, H, F, 0.5 * W, 270.0, 1.3)
        sp, obs = spec_for("car"), []
        for k in range(20):                                     # 8 m ahead, sliding out on the left; the horizon is 25 px off
            x = -4.0 - 0.4 * k
            h, w = F * sp["height_m"] / 8.0, F * sp["width_m"] / 8.0
            u, y = 0.5 * W + F * x / 8.0, 270.0 + F * 1.3 / 8.0 - 25.0
            box = [max(u - 0.5 * w, 0.0), y - h, u + 0.5 * w, y]
            if box[2] - box[0] > 20.0:
                obs.append({"t": 0.1 * k, "box": box, "cls": 2})
        self.assertLess(obs[-1]["box"][0], 1.0)
        pts = project_track_observations(obs, cam, "car", horizon_err=lambda t: 25.0)[0]
        for q in pts:
            self.assertLess(q["Z"], 13.0)

    def test_a_car_goes_on_from_where_it_was_just_seen(self):
        def seen(i, t0, t1, s, d):
            ts = np.arange(t0, t1 + 1e-6, 0.1)
            pts = [{"t": float(t), "s": s(t), "d": d, "Z": 10.0, "X": -d, "box": [100, 200, 200, 260]} for t in ts]
            return {"id": i, "raw_ids": [i], "vtype": "car", "pts": pts, "obs": [{"t": p["t"], "box": p["box"]} for p in pts], "feat": None}
        gone = seen(31, 2.6, 6.4, lambda t: 99.0 + 12.3 * (t - 6.4), 5.5)
        before = seen(75, 7.7, 8.3, lambda t: 128.4 + 4.0 * (t - 8.3), 5.3)
        after = seen(100, 8.9, 9.8, lambda t: 135.0 + 12.0 * (t - 8.9), 4.9)
        self.assertEqual(sorted(t["raw_ids"] for t in stitch_tracklets([gone, before, after])), [[31], [75, 100]])
        self.assertEqual([t["raw_ids"] for t in stitch_tracklets([gone, after])], [[31, 100]])      # nobody else was there

    def test_lights_on_the_bonnet_are_no_car(self):
        shine, ahead = {"t": 0.0, "box": [419, 476, 484, 507]}, {"t": 0.0, "box": [423, 379, 482, 425]}
        close = {"t": 0.0, "box": [400, 250, 600, 530]}
        self.assertEqual(without_reflections({1: [ahead], 2: [shine], 3: [shine, close]}, 470.0), {1: [ahead], 3: [close]})

    def test_ego_speed_from_a_wreck(self):
        height = 1.5
        obs = []
        for k in range(50):
            z = 30.0 - 4.0 * 0.1 * k
            h = F * height / z
            obs.append({"t": 0.1 * k, "box": [480.0 - 1.3 * h, 300.0 - h, 480.0 + 1.3 * h, 300.0]})
        v = ego_speed_from_standing(obs, F, height, W, 0.0)
        self.assertTrue(v)
        for _, q in v:
            self.assertAlmostEqual(q, 4.0, delta=0.4)
        self.assertEqual(ego_speed_from_standing(obs[:5], F, height, W, 0.0), [])

    def test_the_road_moves_in_the_picture_when_the_camera_turns(self):
        pan = lambda t: -300.0 * min(max(t - 4.0, 0.0) / 2.0, 1.0)
        rows = [{"t": float(t), "vp": (480.0 + pan(t), 270.0)} for t in (0, 1, 2, 3, 7, 8, 9)]
        self.assertAlmostEqual(vx_series(rows, 480.0, pan=pan, width=W)(5.0), 330.0, delta=2.0)

    def test_the_camera_of_a_standing_car_does_not_turn(self):
        stands = standing([(0.0, 8.0), (2.0, 2.0), (3.0, 0.0), (4.0, 0.0), (5.0, 0.0), (6.0, 0.0), (7.0, 3.0), (8.0, 0.0), (8.5, 5.0)])
        self.assertEqual(stands, [(3.0, 6.0)])
        # at a yield line the lines of the roundabout get into the picture
        rows = [{"t": 0.5 * k, "vp": (560.0 if 3.5 < 0.5 * k < 6.0 else 440.0, 270.0)} for k in range(17)]
        vx = vx_series(rows, 480.0, stands=stands)
        for t in (2.0, 3.0, 4.5, 5.9, 6.5):
            self.assertEqual(vx(t), 440.0)
        self.assertEqual(vx_series(rows, 480.0)(4.5), 560.0)
        # the same while the camera is turned a lot later on
        pan = lambda t: -400.0 * min(max(t - 6.0, 0.0), 1.0)
        turned = [dict(r, vp=(r["vp"][0] + pan(r["t"]), 270.0)) for r in rows]
        vx = vx_series(turned, 480.0, pan=pan, width=W, stands=stands)
        for t in (3.0, 4.5, 5.9):
            self.assertAlmostEqual(vx(t), 440.0, delta=1.0)

    def test_a_car_that_becomes_smaller_goes_away(self):
        def seen(heights, z):
            return [{"t": 0.1 * i, "X": 4.0, "Z": z(i), "s": 50.0 + z(i), "d": -4.0, "meas_std": 0.5, "box": [500.0, 400.0 - h, 500.0 + 1.1 * h, 400.0]}
                    for i, h in enumerate(heights)]
        away = [36.0 - 0.8 * i for i in range(28)]
        p = seen(away, lambda i: 20.0 - 0.3 * i)                # the row in which it stands says that it comes closer
        self.assertTrue(distance_from_size(p, self.CAM, "car"))
        self.assertTrue(all(b["Z"] > a["Z"] for a, b in zip(p, p[1:])))
        self.assertAlmostEqual(p[5]["s"] - p[5]["Z"], 50.0, delta=0.01)      # X and Z are rounded
        self.assertAlmostEqual(p[9]["X"] / p[9]["Z"], 4.0 / (20.0 - 2.7), delta=0.01)      # in the same direction as before
        q = seen(away, lambda i: 20.0 * 36.0 / away[i])
        self.assertFalse(distance_from_size(q, self.CAM, "car"))

    def test_the_horizon_of_a_standing_car_stays(self):
        rows = [{"t": 0.5 * k, "vp": (440.0, 290.0 if k >= 7 else 270.0)} for k in range(20)]
        self.assertEqual(vy_series(rows, 270.0, frame_h=540, stands=[(3.0, 9.5)])(6.0), 270.0)
        self.assertEqual(vy_series(rows, 270.0, frame_h=540, t_leaves=3.4)(6.0), 270.0)
        self.assertGreater(vy_series(rows, 270.0, frame_h=540)(6.0), 275.0)

    def test_one_good_window_before_the_stop_is_enough(self):
        rows = [{"t": 0.0, "vp": None}, {"t": 3.0, "vp": (444.0, 270.0)}] + [{"t": 5.0 + 0.5 * k, "vp": (650.0, 270.0)} for k in range(3)]
        self.assertEqual(vx_series(rows, 470.0, stands=[(3.0, 7.0)])(5.0), 444.0)
        self.assertEqual(vx_series(rows[2:], 470.0, stands=[(5.0, 7.0)])(6.0), 650.0)       # it stood from the start

    def test_after_it_left_its_road_the_lines_of_other_roads_do_not_count(self):
        rows = [{"t": 0.5 * k, "vp": (440.0 if k < 10 else 620.0, 270.0)} for k in range(20)]
        vx = vx_series(rows, 444.0, t_turn=5.0)
        self.assertEqual((vx(3.0), vx(4.9), vx(5.1), vx(8.0)), (440.0, 440.0, 444.0, 444.0))

    def test_lanes_are_counted_where_the_camera_looks_ahead(self):
        row = lambda vx, n: {"vp": (vx, 270.0), "probs": {str(k): 0.8 if k == n else 0.1 for k in (2, 3, 5)}, "lanes_left": 1.0}
        rows = [row(480.0, 2)] * 4 + [row(60.0, 5)] * 8
        side = NS(w=W, h=H, f=F, vx=60.0)
        self.assertEqual(lanes_seen_ahead(rows, side)["lanes"], 2)
        self.assertIsNone(lanes_seen_ahead(rows, self.CAM))     # the usual measurement is good enough
        self.assertIsNone(lanes_seen_ahead(rows[3:], side))

    def test_a_lane_change_crosses_a_line(self):
        from tests.test_paint_map import W as LANE, draw, ease, road
        self.assertEqual(pm.read(draw(road(lambda s: 0.5 * LANE * ease(s, 120.0))))["lane_changes"], [])


if __name__ == "__main__":
    unittest.main()
