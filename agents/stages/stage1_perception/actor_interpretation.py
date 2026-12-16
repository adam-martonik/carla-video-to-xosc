"""Actor interpretation -> spec: measured scenes, crash, ego speed, replay, refine and traffic reconciliation."""
import math
import os
import time

import numpy as np

from agents.stages.stage1_perception.scene_spec import at_junction, four_way
from agents.stages.stage1_perception.common import _cached, _save, log
from agents.stages.stage1_perception import paint_map, road_interpretation, road_layout
from agents.stages.stage1_perception.captions import _positive_mentions, ego_speed_near, overlay_speeds
from agents.stages.stage1_perception.crash_analysis import classify_scene_vehicles, infer_contact_parts
from agents.stages.stage1_perception.road_interpretation import _travel_fns, fork_from_tracks, lane_profile_from_map, sim_window


# approach -> (relation, lane, behaviour)
APPROACH = {"merging_from_left": ("beside", "left", "cutting_in"), "merging_from_right": ("beside", "right", "cutting_in"),
            "crossing_from_left": ("cross_left", "same", "crossing"), "crossing_from_right": ("cross_right", "same", "crossing"),
            "right_lane_straight": ("behind", "right", "driving"), "left_lane_straight": ("behind", "left", "driving"),
            "ahead_driving": ("ahead", "same", "driving"), "ahead_left": ("ahead", "left", "driving"), "ahead_right": ("ahead", "right", "driving"),
            "oncoming": ("oncoming", "same", "driving"), "ahead": ("ahead", "same", "braking"), "from_behind": ("behind", "same", "driving")}


def _approach(v, junction=False):
    a = str(v.get("approach", "")).lower().replace(" ", "_").replace("-", "_")
    if a in APPROACH:
        return APPROACH[a]
    if a in ("from_left", "left"):                 # ambiguous wording: merging on a plain road, crossing at an intersection
        return APPROACH["merging_from_left"] if not junction else APPROACH["crossing_from_left"]
    if a in ("from_right", "right"):
        return APPROACH["merging_from_right"] if not junction else APPROACH["crossing_from_right"]
    return APPROACH["merging_from_left"] if not junction else APPROACH["crossing_from_left"]


def apply_crash(spec, crash, t_crash, ego_speed=None, tracked=None):
    """Put the analysed crash into the scene description."""
    from agents.stages.stage1_perception.scene_spec import _pick, ACTOR_TYPES, color_rgb

    def mk(i, v):
        v = v if isinstance(v, dict) else {}
        rel, lane, beh = _approach(v, at_junction(spec["road"]))
        if v.get("from_oncoming") and rel == "cross_left" and not at_junction(spec["road"]) and not spec["road"].get("one_way"):
            beh = "turning_left"
        if v.get("speed_kmh") is not None:
            speed = float(v["speed_kmh"])
        else:
            speed = {"stopped": 0.0, "slow": 20.0, "fast": 50.0}.get(str(v.get("speed", "slow")).lower(), 25.0)
        if speed == 0.0 and beh in ("crossing", "cutting_in", "turning_left", "turning_right"):
            beh, speed = "driving", 20.0
        if speed == 0.0:
            beh = "stopped"
        typ = v.get("type")
        out_a = {"id": "c%d" % i, "type": _pick(typ, ACTOR_TYPES, "car"), "relation": rel, "lane": lane,
                 "distance_m": float(v.get("distance_m") or 15.0),
                 "speed_kmh": speed, "behavior": beh, "color": color_rgb(v.get("color"))}
        if v.get("type_confidence") is not None:
            out_a["type_confidence"] = round(float(v["type_confidence"]), 3)
        if v.get("track_id") is not None:
            out_a["track_id"] = int(v["track_id"])
        if v.get("track_ids"):
            out_a["track_ids"] = [int(x) for x in v["track_ids"]]
        return out_a

    second_v = crash.get("second_vehicle")
    roadside = crash.get("with") == "roadside"
    ego_inv = bool(crash.get("ego_involved", True)) and not isinstance(second_v, dict)   # two vehicles named = third-party crash
    collision = bool(crash.get("collision", True))
    first = mk(1, crash.get("first_vehicle"))
    actors = [first]
    event = {"type": "collision" if collision else "near_miss", "actor_id": "c1", "actor2_id": None, "with": "ego", "time_s": float(t_crash),
             "description": str(crash.get("description", ""))[:160]}
    if tracked and tracked.get("ego_involved") is False and isinstance(tracked.get("second_vehicle"), dict):
        v1 = dict(crash.get("first_vehicle") or {})
        v1.update({k: v for k, v in (tracked.get("first_vehicle") or {}).items() if v is not None})
        first = mk(1, v1)
        second = mk(2, tracked["second_vehicle"])
        actors = [first, second]
        ego_inv = False
        event["actor2_id"], event["with"] = "c2", "vehicle"
    elif roadside:
        event["with"], ego_inv = "roadside", False
    elif not ego_inv:
        second = mk(2, second_v if isinstance(second_v, dict) else {"type": "car", "approach": "crossing_from_right", "speed": "slow"})
        actors.append(second)
        event["actor2_id"], event["with"] = "c2", "vehicle"
    elif first["relation"] == "ahead":
        first["distance_m"] = float((crash.get("first_vehicle") or {}).get("distance_m") or 25.0)
    if tracked and tracked.get("ego_lane") in ("left", "right") and spec["road"]["lanes_per_direction"] >= 2:
        spec["ego"]["lane"] = tracked["ego_lane"]
    if first["relation"] == "beside" and ego_inv:       # the ego lane is the one the vehicle merges into; the road needs two lanes
        spec["ego"]["lane"] = "right" if first["lane"] == "left" else "left"
        spec["road"]["lanes_per_direction"] = max(2, spec["road"]["lanes_per_direction"])
    try:
        lanes = int(float(crash.get("lanes_in_ego_direction")))
        if 1 <= lanes <= 3:
            spec["road"]["lanes_per_direction"] = max(lanes, spec["road"]["lanes_per_direction"] if first["relation"] == "beside" else lanes)
    except (TypeError, ValueError):
        pass
    if ego_speed and spec["ego"]["behavior"] != "stopped":
        spec["ego"]["speed_kmh"] = float(ego_speed)
    if spec["ego"]["behavior"] == "stopped":
        spec["ego"]["speed_kmh"] = 0.0
    if first["behavior"] == "cutting_in" and spec["ego"]["speed_kmh"] > 20.0:
        first["speed_kmh"] = round(float(spec["ego"]["speed_kmh"]), 1)
    elif first["behavior"] == "braking" and spec["ego"]["speed_kmh"] > 20.0:
        first["speed_kmh"] = round(max(float(spec["ego"]["speed_kmh"]) * 0.6, 20.0), 1)
    reconcile_traffic(spec)
    # keep either the grounded tracked vehicles or the model-described actors, without colliding on top of crash actors
    bg_tracked = (tracked or {}).get("background_actors") or []
    if bg_tracked:
        keep = []
        for idx_b, ba in enumerate(bg_tracked, start=1):
            b_item = {"id": "b%d" % idx_b, "type": _pick(ba.get("type"), ACTOR_TYPES, "car"),
                      "relation": ba["relation"], "lane": ba.get("lane", "same"),
                      "distance_m": float(ba.get("distance_m", 20.0)), "speed_kmh": float(ba.get("speed_kmh", 0.0)),
                      "behavior": ba.get("behavior", "stopped"), "color": color_rgb(ba.get("color"))}
            if ba.get("occluder"):
                b_item["occluder"] = True
            if ba.get("track_id") is not None:
                b_item["track_id"] = int(ba["track_id"])
            if ba.get("type_confidence") is not None:
                b_item["type_confidence"] = round(float(ba["type_confidence"]), 3)
            keep.append(b_item)
    else:
        keep = [a for a in spec["actors"] if a["relation"] in ("ahead", "behind", "oncoming") and not a["id"].startswith("c")][:4]
        traffic = spec.get("traffic") or {}
        if sum(int(traffic.get(k, 0) or 0) for k in ("ego_lane_ahead", "left_lane", "right_lane", "oncoming")) > 0:
            keep = []                                    # the traffic measured per lane covers the other vehicles
    is_crossroad = at_junction(spec.get("road"))
    placed_counts = {"ego_lane_ahead": 0, "left_lane": 0, "right_lane": 0, "oncoming": 0}
    for a in keep:
        if bg_tracked:
            min_sep = 3.5 if (is_crossroad and a["behavior"] == "stopped" and a["lane"] in ("left", "right")) else 6.0
            if not any(a["relation"] == x["relation"] and a["lane"] == x["lane"] and abs(a["distance_m"] - x["distance_m"]) < min_sep for x in actors):
                actors.append(a)
                if a["relation"] == "oncoming":
                    placed_counts["oncoming"] += 1
                elif a["relation"] == "ahead":
                    k_bin = {"same": "ego_lane_ahead", "left": "left_lane", "right": "right_lane"}.get(a["lane"])
                    if k_bin:
                        placed_counts[k_bin] += 1
        elif all(not (a["relation"] == x["relation"] and a["lane"] == x["lane"] and a["relation"] != "beside") for x in actors if x["relation"] != "beside"):
            actors.append(a)
        elif a["relation"] == "ahead" and a["lane"] != first.get("lane"):
            actors.append(a)
    if bg_tracked and isinstance(spec.get("traffic"), dict):
        # Preserve residual adjacent-lane queue counts (left_lane / right_lane) so a 4-car occlusion queue is
        # not wiped to 0 when only 1 car was tracked; zero ego_lane_ahead / oncoming once grounded actors cover them.
        for k_tr, n_pl in placed_counts.items():
            if n_pl > 0:
                if k_tr in ("left_lane", "right_lane"):
                    spec["traffic"][k_tr] = max(0, int(spec["traffic"].get(k_tr, 0) or 0) - n_pl)
                else:
                    spec["traffic"][k_tr] = 0
    if collision and not roadside and not (tracked or {}).get("from_evidence"):      # else nothing shows which parts touched
        if not ego_inv:
            v1_app = (crash.get("first_vehicle") or {}).get("approach")
            if tracked and (tracked.get("first_vehicle") or {}).get("approach"):
                v1_app = tracked["first_vehicle"]["approach"]
            v2_app = second["behavior"] if isinstance(second, dict) else None
            parts = infer_contact_parts(v1_app, ego_involved=False, second_approach=v2_app)
        else:
            cp_raw = crash.get("contact_parts")
            parts = dict(cp_raw) if isinstance(cp_raw, dict) else infer_contact_parts((crash.get("first_vehicle") or {}).get("approach"))
        if parts:
            event["contact_parts"] = parts
    spec["actors"] = actors[:10] if bg_tracked else actors[:7]
    spec["event"] = event
    return reconcile_traffic(spec)


def _pan(video, lane_rows, cam, t0, t1, raw_tracks):
    """pan(t) (visual_odometry.camera_turn) when the road moves through the picture as it only does with a camera that is turned, else None."""
    from agents.stages.stage1_perception import camera_geom, visual_odometry
    pts = [(float(r["t"]), float(r["vp"][0])) for r in lane_rows if r.get("vp")]
    if not any(abs(a[1] - b[1]) > camera_geom.TURNS_SHARE * cam.w for a in pts for b in pts if 0.0 < b[0] - a[0] <= 1.1):
        return None
    boxes = [(o["t"], o["box"]) for obs in (raw_tracks or {}).values() for o in obs]
    return visual_odometry.camera_turn(video, t0, t1 + 1.0, cam.w, (cam.vy - 0.14 * cam.h, cam.vy + 0.12 * cam.h),
                                       lambda t: [b for q, b in boxes if abs(q - t) < 0.08])


def _speed_past_crash(spec, raw_tracks, cam, v0, t_lo, t_hi, size_types=None):
    """[(t, m/s)] of the ego car from a vehicle that crashed at the side of the road and stands there while the ego car drives up to it, or None."""
    from agents.stages.stage1_perception import event_evidence, measured_motion
    from agents.stages.stage1_perception.vehicle_types import spec_for
    ev = spec.get("event") or {}
    c1 = next((a for a in spec.get("actors") or [] if a.get("id") == ev.get("actor_id")), None)
    if ev.get("with") != "roadside" or not c1 or not raw_tracks:
        return None
    obs = [o for i in c1.get("track_ids") or [c1.get("track_id")] for o in raw_tracks.get(i) or []]
    if not obs:
        return None
    at = measured_motion.ego_speed_from_standing(obs, cam.f, spec_for(c1["type"])["height_m"], cam.w, float(ev["time_s"]) + 1.0)
    at = [(t, v) for t, v in at if t <= t_hi + 1.0]
    if not at or at[0][1] > v0:
        return None
    t_b = max(min(o["t"] for o in obs), float(ev["time_s"]) - 3.0, t_lo + 0.1)
    return [(t_lo, v0), (min(t_b, at[0][0] - 0.5), v0)] + at + ([(t_hi, at[-1][1])] if at[-1][0] < t_hi else [])


def measure_scene(spec, video, duration, caps, lane_rows=None, log_fn=log, raw_tracks=None, crops_map=None, t_turn=None, size_types=None, t_leaves=None):
    """Camera, ego travel, stitched vehicle tracks and the bird's-eye lane map of the simulated stretch (agents/camera_geom,
    vehicle_tracks, bev_lanes). Each subsystem degrades independently so a missing/offline YOLO still keeps camera
    calibration, overlay ego speed profile, and TwinLiteNet BEV lane mapping. t_turn: when the ego car leaves its road, e.g. into a
    roundabout; the lens is measured before that. t_leaves: from when on the picture shows the lines of the other road. Returns a JSON-able dict or None."""
    from agents.stages.stage1_perception import visual_odometry
    from agents.stages.stage1_perception import bev_lanes
    from agents.stages.stage1_perception import camera_geom
    from agents.stages.stage1_perception import depth_geom
    from agents.stages.stage1_perception import lane_lines
    from agents.stages.stage1_perception import vehicle_tracks
    t_v0, T = sim_window(spec)
    ev_m = spec.get("event") or {}
    ego_hit_moving = (ev_m.get("type") == "collision" and ev_m.get("with", "ego") == "ego" and not ev_m.get("actor2_id")
                      and spec["ego"].get("behavior") != "stopped")
    # Keep tracking up to +2.5 s past t_crash so converging_cutin_track sees the full impact window even if coarse
    # t_crash is slightly early, while capping BEV lane accumulation at +1.2 s so post-crash swerves don't distort lanes.
    post_pad = 2.5 if ego_hit_moving else 5.0
    t_lo, t_hi = max(t_v0 - 0.5, 0.0), min(max(duration - 0.1, 0.0), t_v0 + T + post_pad)
    t_bev_hi = min(t_hi, t_v0 + T + 1.2) if ego_hit_moving else t_hi
    vo = None
    depth_used = False
    depth_grade = None
    try:
        if lane_rows is None:
            lane_rows = lane_lines.lane_timeline(video, t_lo, t_hi)
        y_b, h = lane_lines.road_bottom(video)
        if y_b is None or h is None:
            raise RuntimeError("video could not be read for road_bottom")
        # Calibrate camera height & horizon on pre-crash windows so post-crash swerves/shoulder stops don't distort H.
        t_pre_cap = t_v0 + T + 0.5 if t_turn is None else min(t_v0 + T + 0.5, t_turn)
        pre_rows = [r for r in lane_rows if float(r.get("t", 0.0)) <= t_pre_cap]
        cam_rows = pre_rows if sum(1 for r in pre_rows if r.get("vp")) >= 3 else lane_rows
        cam, cnote = camera_geom.calibrate(cam_rows, (h, lane_lines.WIDTH))
        cam.k1 = camera_geom.estimate_radial_k1(cam_rows, (h, lane_lines.WIDTH))
        try:
            vo = visual_odometry.estimate_ego_vo(video, t_lo, t_hi, fov_deg=camera_geom.typical_hfov(cam.w, cam.h), cam_height_m=cam.H, vy_frac=cam.vy / max(float(h), 1.0))
        except Exception:
            vo = None
        times = [round(t_lo + 0.5 * i, 2) for i in range(int((t_hi - t_lo) / 0.5) + 2)]
        ov = overlay_speeds(caps, times)
        known = [v for _, v in ov if v is not None]
        stopped = spec["ego"]["behavior"] == "stopped"
        if known and len(known) >= 0.5 * len(ov) and not stopped:
            speeds = [(t, v) for t, v in ov if v is not None]
            source = "overlay"
        else:
            v0 = 0.0 if stopped else float(spec["ego"]["speed_kmh"]) / 3.6
            # When no HUD speedometer exists and ego is moving, sanity-blend VO optical-flow speed if plausible
            if not stopped and vo and vo.get("moving_frac", 0.0) >= 0.55 and vo.get("flow_speed_ms"):
                import numpy as _np
                nz = [v_ for v_ in vo["flow_speed_ms"] if 2.5 <= v_ <= 36.0]
                if len(nz) >= 6:
                    v_vo = float(_np.median(nz))
                    if 0.45 * v0 <= v_vo <= 1.85 * max(v0, 6.0):
                        v0 = 0.65 * v0 + 0.35 * v_vo
            speeds, source = [(t_lo, v0), (t_hi, v0)], "scene speed (no overlay)"
            slowed = _speed_past_crash(spec, raw_tracks, cam, v0, t_lo, t_hi, size_types)
            if slowed:
                speeds, source = slowed, "scene speed, then the standing crashed vehicle"
                cnote += "; how the ego car slowed down before %.1f s was not seen" % slowed[2][0]
        s_ego = camera_geom.travel(speeds, t_v0)
        curve = camera_geom.RoadCurve(spec["road"].get("centerline"))
        stands = camera_geom.standing(speeds) if source == "overlay" or stopped else ()
        t_leaves = t_turn if t_leaves is None else t_leaves
        vx_at = camera_geom.vx_series(lane_rows, cam.vx, pan=_pan(video, lane_rows, cam, t_lo, t_hi, raw_tracks), width=cam.w,
                                      stands=stands, t_turn=t_leaves)
        vy_at = camera_geom.vy_series(lane_rows, cam.vy, vo=vo, frame_h=h, stands=stands, t_leaves=t_leaves)
        if source == "overlay":                    # distances ahead (and so other cars' speeds) depend on the focal length
            import numpy as np
            sp_t, sp_v = [t for t, _ in speeds], [v for _, v in speeds]
            # Restrict dash matching strictly to pre-crash timestamps covered by actual HUD speed readings
            # (post-crash braking with extrapolated HUD speeds inflates f by 2x).
            dash_hi = min(t_v0 + T, sp_t[-1], t_turn if t_turn is not None else sp_t[-1])
            dash_times = [t for t in times if sp_t[0] <= t <= dash_hi]
            if len(dash_times) < 6 and t_turn is None:
                dash_times = [t for t in times if t <= sp_t[-1]]
            f_est, n_dash = camera_geom.focal_from_dashes(video, cam, dash_times, lambda t: float(np.interp(t, sp_t, sp_v)), y_b, vx_at)
            if f_est:
                cnote += "; focal %.0f px measured from %d dashed-line matches against the overlay speed (default %.0f)" % (
                    f_est, n_dash, cam.f)
                cam.f = f_est
            else:
                cnote += "; focal length could not be measured (%d dashed-line matches), default kept" % n_dash
    except Exception as e:
        log_fn("measured scene not available: %s" % e)
        return None
    tracks, obs, yolo_err = [], [], None
    try:
        if raw_tracks is not None:
            raw = {tid: [dict(o) for o in v_ if t_lo - 0.1 <= o["t"] <= t_hi + 0.1] for tid, v_ in raw_tracks.items()}
            raw = {tid: v_ for tid, v_ in raw.items() if v_}
        else:
            raw = vehicle_tracks.detect_tracks(video, t_lo, t_hi, lane_lines.WIDTH, crops_out=crops_map)
        depth_grade = None
        try:
            crop_d = lane_lines._video_crop(video)
            kf_depths = depth_geom.extract_keyframe_depths(video, t_lo, t_hi, lane_lines.WIDTH, h, crop=crop_d)
            if kf_depths:
                n_ann = depth_geom.annotate_tracks_with_depth(raw, kf_depths)
                depth_used = n_ann > 0
                if depth_used:
                    cnote += "; metric depth fused on %d observations (%d keyframes)" % (n_ann, len(kf_depths))
                dg_info = depth_geom.estimate_road_grade_from_depths(kf_depths, cam, y_bottom=y_b)
                if isinstance(dg_info, dict) and dg_info.get("hint") != "flat":
                    depth_grade = float(dg_info["grade"])
                    cnote += "; road grade %.1f%% (%s) from depth" % (depth_grade * 100.0, dg_info.get("hint"))
        except Exception as de:
            log_fn("metric depth skipped: %s" % de)
        tracks = vehicle_tracks.to_road_tracks(raw, cam, s_ego, y_b, curve=curve, vx_at=vx_at, vy_at=vy_at, stitch=True, crops_map=crops_map,
                                              size_types=size_types)
        obs = [(o["t"], o["box"]) for v_ in raw.values() for o in v_]
    except Exception as e:
        yolo_err = str(e)
        log_fn("vehicle tracking unavailable (continuing with BEV lane map and ego speed): %s" % yolo_err)
    samples, bev_err = [], None
    try:
        import numpy as np
        boxes_fn = (lambda t: [b for tt, b in obs if abs(tt - t) < 0.06]) if obs else None
        grid = bev_lanes.accumulate(video, cam, s_ego, t_lo, t_bev_hi, y_b, boxes_fn, curve=curve, vx_at=vx_at)
        road_sp = spec.get("road") or {}
        ego_lane = (spec.get("ego") or {}).get("lane")
        blocked_ego = tuple(
            sd for sd, key in (("right", "edge_right"), ("left", "edge_left"))
            if road_sp.get(key) == "barrier" and ego_lane == sd
        )
        fork_tr = fork_from_tracks(tracks, 3.5) if tracks else None
        # Also exclude outer elevated ramp vehicles (elev_ratio >= 1.25 and |d| >= 10 m) from inflating
        # the main carriageway lane count into a spurious 6-lane bulge before the split.
        elev_outer_ids = [
            tr["id"] for tr in (tracks or [])
            if tr.get("kind") == "same" and (tr.get("elev_ratio") or 0.0) >= 1.25
            and tr.get("d") and abs(float(np.median(tr["d"]))) >= 10.0
        ]
        if fork_tr:
            excl_ids = list(set(fork_tr["ids"]) | set(elev_outer_ids))
            excl = (excl_ids, fork_tr["s_split"])
        elif elev_outer_ids:
            excl = (elev_outer_ids, 0.0)
        else:
            excl = None
        samples = bev_lanes.lane_samples(
            grid, 0.0, s_ego(t_hi), tracks, blocked_sides=blocked_ego, exclude_after=excl
        ) if grid is not None else []    # beyond: only seen from afar
    except Exception as e:
        bev_err = str(e)
        log_fn("BEV lane map unavailable: %s" % bev_err)
    if not tracks and not samples and source != "overlay":
        return None
    counts = ", ".join("%d %s" % (sum(1 for t in tracks if t["kind"] == k), k) for k in ("same", "oncoming", "parked", "crossing", "turning"))
    note = "%s; ego speed from the %s; %d vehicle tracks (%s)" % (cnote, source, len(tracks), counts)
    if yolo_err:
        note += " [YOLO degraded: %s]" % yolo_err[:120]
    if bev_err:
        note += " [BEV degraded: %s]" % bev_err[:120]
    paint = None
    if not stopped:
        try:
            paint = paint_map.read(paint_map.build(video, cam, speeds, t_lo, t_v0 + T + 1.0, t_v0, y_b, vo, vy_at=vy_at))
        except Exception as e:
            log_fn("painted lines could not be read: %s" % e)
    return {"camera": cam.to_dict(), "speeds": [[round(t, 2), round(v, 2)] for t, v in speeds], "speed_source": source, "paint": paint,
            "tracks": tracks, "lane_samples": samples, "t_v0": t_v0, "t_hi": t_hi, "note": note,
            "lanes_ahead": road_interpretation.lanes_seen_ahead(lane_rows, cam), "depth_used": depth_used, "depth_grade": depth_grade, "vo": vo}


def measure_crossroad_scene(spec, video, duration, caps, t_crash, log_fn=log, raw_tracks=None, crops_map=None):
    """Calibrated camera + stitched road-coordinate vehicle tracks for a crossroad scenario, enabling
    fine-grained vehicle-type classification and full multi-vehicle replay on intersections too."""
    from agents.stages.stage1_perception import visual_odometry
    from agents.stages.stage1_perception import camera_geom
    from agents.stages.stage1_perception import depth_geom
    from agents.stages.stage1_perception import lane_lines
    from agents.stages.stage1_perception import vehicle_tracks
    t_v0, T = sim_window(spec)
    ev_m = spec.get("event") or {}
    ego_hit_moving = (ev_m.get("type") == "collision" and ev_m.get("with", "ego") == "ego" and not ev_m.get("actor2_id") and spec["ego"].get("behavior") != "stopped")
    post_pad = 1.2 if ego_hit_moving else 3.5
    t_lo, t_hi = max(t_v0 - 0.5, 0.0), min(max(duration - 0.1, 0.0), t_v0 + T + post_pad)
    vo = None
    depth_used = False
    depth_grade = None
    try:
        y_b, h = lane_lines.road_bottom(video)
        if y_b is None or h is None:
            return None
        lane_rows = lane_lines.lane_timeline(video, t_lo, t_hi)
        cam, cnote = camera_geom.calibrate(lane_rows, (h, lane_lines.WIDTH))
        cam.k1 = camera_geom.estimate_radial_k1(lane_rows, (h, lane_lines.WIDTH))
        try:
            vo = visual_odometry.estimate_ego_vo(video, t_lo, t_hi, fov_deg=camera_geom.typical_hfov(cam.w, cam.h), cam_height_m=cam.H, vy_frac=cam.vy / max(float(h), 1.0))
        except Exception:
            vo = None
        times = [round(t_lo + 0.5 * i, 2) for i in range(int((t_hi - t_lo) / 0.5) + 2)]
        ov = overlay_speeds(caps, times)
        known = [v for _, v in ov if v is not None]
        stopped = spec["ego"].get("behavior") == "stopped"
        if known and len(known) >= 0.5 * len(ov) and not stopped:
            speeds, source = [(t, v) for t, v in ov if v is not None], "overlay"
        else:
            v0 = 0.0 if stopped else float(spec["ego"].get("speed_kmh", 40.0)) / 3.6
            speeds, source = [(t_lo, v0), (t_hi, v0)], "crossroad speed estimate"
        s_ego = camera_geom.travel(speeds, t_v0)
        vx_at = camera_geom.vx_series(lane_rows, cam.vx)
        vy_at = camera_geom.vy_series(lane_rows, cam.vy, vo=vo, frame_h=h)
        if raw_tracks is not None:
            raw = {tid: [dict(o) for o in v_ if t_lo - 0.1 <= o["t"] <= t_hi + 0.1] for tid, v_ in raw_tracks.items()}
            raw = {tid: v_ for tid, v_ in raw.items() if v_}
        else:
            raw = vehicle_tracks.detect_tracks(video, t_lo, t_hi, lane_lines.WIDTH, crops_out=crops_map)
        depth_grade = None
        try:
            crop_d = lane_lines._video_crop(video)
            kf_depths = depth_geom.extract_keyframe_depths(video, t_lo, t_hi, lane_lines.WIDTH, h, crop=crop_d)
            if kf_depths:
                n_ann = depth_geom.annotate_tracks_with_depth(raw, kf_depths)
                depth_used = n_ann > 0
                if depth_used:
                    cnote += "; metric depth fused on %d observations (%d keyframes)" % (n_ann, len(kf_depths))
                dg_info = depth_geom.estimate_road_grade_from_depths(kf_depths, cam, y_bottom=y_b)
                if isinstance(dg_info, dict) and dg_info.get("hint") != "flat":
                    depth_grade = float(dg_info["grade"])
                    cnote += "; road grade %.1f%% (%s) from depth" % (depth_grade * 100.0, dg_info.get("hint"))
        except Exception as de:
            log_fn("metric depth skipped: %s" % de)
        tracks = vehicle_tracks.to_road_tracks(raw, cam, s_ego, y_b, vx_at=vx_at, vy_at=vy_at, stitch=True, crops_map=crops_map)
        if not tracks:
            return None
        counts = ", ".join("%d %s" % (sum(1 for t in tracks if t["kind"] == k), k) for k in ("same", "oncoming", "parked", "crossing", "turning"))
        note = "%s; crossroad ego speed from %s; %d vehicle tracks (%s)" % (cnote, source, len(tracks), counts)
        return {"camera": cam.to_dict(), "speeds": [[round(t, 2), round(v, 2)] for t, v in speeds],
                "speed_source": source, "tracks": tracks, "lane_samples": [], "t_v0": t_v0, "t_hi": t_hi, "note": note,
                "depth_used": depth_used, "vo": vo}
    except Exception as e:
        log_fn("crossroad measured scene unavailable: %s" % e)
        return None


def apply_ego_speed(spec, scene):
    """With the ego speed from the overlay: spec.ego.speed_profile [[sim time, km/h], ...] for the simulation, and speed_kmh =
    the mean speed until the event, so that the scene builder's timing puts the ego car where the video had it."""
    if not scene.get("speed_source") or not (scene["speed_source"] == "overlay" or "standing" in scene["speed_source"]) or spec["ego"]["behavior"] == "stopped":
        return
    import numpy as np
    t_v0, T = sim_window(spec)
    s_ego, _ = _travel_fns(scene)
    from agents.stages.stage1_perception import traj_smoothing
    ts = [t for t, _ in scene["speeds"]]
    vs = [v for _, v in scene["speeds"]]
    grid = np.arange(t_v0, max(scene["t_hi"], t_v0 + T) + 0.01, 0.5)
    v_grid = traj_smoothing.smooth_speed_series(grid, np.interp(grid, ts, vs))      # misread digits, steps -> drivable
    spec["ego"]["speed_profile"] = [[round(t - t_v0, 2), round(float(v) * 3.6, 1)] for t, v in zip(grid, v_grid)]
    if T > 0.5:
        spec["ego"]["speed_kmh"] = round(s_ego(t_v0 + T) / T * 3.6, 1)


def _faces(tr, reversing):
    """"same" or "oncoming": the way a vehicle that reverses faces, None when it stands across the road."""
    from agents.stages.stage1_perception import measured_motion
    t0, t1 = max(reversing, key=lambda r: r[1] - r[0])
    g = next(g for g in measured_motion.motion_legs(tr) if g["t0"] == t0)
    off = abs((g["heading"] + 180.0 + 180.0) % 360.0 - 180.0)
    return "same" if off < 60.0 else ("oncoming" if off > 120.0 else None)


def _keep_crash_paths(spec, crash_actors, by_raw, tracks_by_id, conv, tr_crash, t_v0, k_d, ego_side=None, t_crash=None):
    """The measured path of every crash vehicle -> `measured.path` ([[t, s, d]] like spec.replay), `path_error_m` and `reversing`."""
    from agents.stages.stage1_perception import measured_motion, vehicle_tracks
    c1 = crash_actors[0]
    for a in crash_actors:
        if a is None or a.get("type") == "pedestrian":
            continue
        if a is c1 and conv is not None:
            parts = [conv.get("prev_track"), conv["track"]]
        else:
            parts = []
            for i in a.get("track_ids") or ([a["track_id"]] if a.get("track_id") is not None else []):
                parts += [p for p in vehicle_tracks.pieces_of(list(tracks_by_id.values()), [i]) if p not in parts]
            parts = sorted(parts, key=lambda p: p["t"][0]) or [tr_crash if a is c1 else None]
        parts = [p for p in parts if p]
        path, error = measured_motion.measured_path(parts, t_v0, k_d)
        if path is None:
            continue
        m = a.get("measured") if isinstance(a.get("measured"), dict) else {"speed_kmh": a["speed_kmh"], "overtake": False}
        m["path"] = path
        if error is not None:
            m["path_error_m"] = error
        back = [r for p in parts for r in measured_motion.reversing_spans(p, ego_side, t_crash)]
        if back:
            m["reversing"] = [[round(t0 - t_v0, 2), round(t1 - t_v0, 2)] for t0, t1 in back]
        a["measured"] = m


def _as_contact(touched, lane_w):
    """touched_ego_track() in the form of converging_cutin_track()."""
    tr = touched["track"]
    d0 = max(abs(float(v)) for v in tr["d"])
    return {"track": tr, "prev_track": None, "skip_ids": [tr["id"]], "d_start": round(d0, 2), "lane_offset": max(1, int(round(d0 / max(lane_w, 1.0)))),
            "v_meas": round(float(np.median([abs(v) for v in tr.get("v") or [0.0]])), 2), "t_impact": touched["t_impact"],
            "side_strike": bool(abs(float(tr["d"][-1])) >= 1.8 and float(tr["z"][-1]) <= 12.0)}


def _adopt_track(c1, tr):
    """The crash vehicle is the one of this track: its type and colour, when another one was taken for it."""
    from agents.stages.stage1_perception.scene_spec import COLORS
    from agents.stages.stage1_perception.vehicle_types import ACTOR_TYPES
    own = {int(tr["id"])} | {int(i) for i in tr.get("raw_ids") or []}
    if c1.get("track_id") is not None and int(c1["track_id"]) in own:
        return
    c1["track_id"] = int(tr["id"])
    c1.pop("track_ids", None)
    c1["lane"] = "left" if float(np.median(tr["d"])) > 0.0 else "right"
    if tr.get("type") in ACTOR_TYPES:
        c1["type"] = tr["type"]
    if tr.get("color") in COLORS:
        c1["color"] = "%d,%d,%d" % COLORS[tr["color"]]


def apply_replay(spec, scene, t_crash, log_fn=log):
    """Every measured vehicle track that is not one of the crash vehicles is replayed along its path (spec.replay, in simulation
    time and metres from the ego start), and the crash vehicles get theirs as `measured.path`; the guessed background vehicles and
    per-lane traffic counts are dropped."""
    import numpy as np
    from agents.stages.stage1_perception import measured_motion
    from agents.stages.stage1_perception import vehicle_tracks
    tracks = scene["tracks"]
    if not tracks:
        return
    ev = spec.get("event") or {}
    third = bool(ev.get("actor2_id"))
    roadside = ev.get("with") == "roadside"
    from agents.stages.stage1_perception.scene_spec import COLORS
    c1 = next((a for a in spec["actors"] if a["id"] == ev.get("actor_id")), None)
    rgb = (c1 or {}).get("color")
    color = next((k for k, v in COLORS.items() if rgb and "%d,%d,%d" % v == rgb), None)     # crash car's colour name
    lane_w = next((x["lane_w"] for x in scene.get("lane_samples") or [] if x.get("lane_w")), None)
    w_map = float(spec["road"].get("lane_width_m") or 3.5)         # the width the lanes of the map get
    k_d = w_map / lane_w if lane_w else 1.0          # positions across the road in lanes of the map
    t_v0, T = sim_window(spec)
    conv = None
    if not third and not roadside and t_crash is not None and c1 is not None and (c1.get("relation") == "beside" or c1.get("behavior") == "cutting_in"):
        conv = vehicle_tracks.converging_cutin_track(tracks, float(t_crash), side=c1.get("lane", "left"),
                                                     color=color, lane_w=lane_w or 3.5)
        touched = vehicle_tracks.touched_ego_track(tracks, float(t_crash))
        if touched is not None:                                  # what the vehicles themselves do, not the kind of crash that is looked for
            conv = _as_contact(touched, lane_w or 3.5)
            _adopt_track(c1, touched["track"])
        elif conv is not None and abs(conv["t_impact"] - float(t_crash)) > vehicle_tracks.COARSE_S:
            conv = None                                          # it came in at another time than the event
    by_raw = {}
    for tr in tracks:
        by_raw[int(tr["id"])] = int(tr["id"])
        for rid_ in tr.get("raw_ids") or []:
            by_raw[int(rid_)] = int(tr["id"])
    for tr in sorted(tracks, key=lambda q: -len(q.get("t") or [])):
        for rid_ in tr.get("split_from") or []:                  # only a later piece of this one is left
            by_raw.setdefault(int(rid_), int(tr["id"]))
    c2 = next((a for a in spec["actors"] if a["id"] == ev.get("actor2_id")), None) if third else None
    if conv is not None:
        skip = set(conv["skip_ids"])
        tr_crash = conv["track"]
        lane_off = max(1, int(round(conv["d_start"] * k_d / w_map)))
        v_meas = conv["v_meas"]
        t_sim_ev = round(conv["t_impact"] - t_v0, 2)
        c_msg = "cut-in track matched: ids %s, starts %.1f m (%d lane(s)) from ego, impact at video %.1f s (sim %.1f s)" % (
            conv["skip_ids"], conv["d_start"], lane_off, conv["t_impact"], t_sim_ev)
        spec.setdefault("notes", []).append(c_msg)
        log_fn(c_msg)
    elif third:
        # Prefer grounded crash track IDs from vehicle_tracker (prevents crash_tracks() from misidentifying
        # a stopped gap-framing car ahead of ego as c2 when c2 enters from behind after t_crash).
        skip = set()
        for ca in (c1, c2):
            for i in (ca or {}).get("track_ids") or [(ca or {}).get("track_id")]:
                mapped = by_raw.get(int(i)) if i is not None else None
                if mapped is not None:
                    skip.add(mapped)
        if not skip and t_crash is not None:
            skip = set(vehicle_tracks.crash_tracks(tracks, float(t_crash), ego_involved=False, color=color))
        tr_crash = next((tr for tr in tracks if tr["id"] in skip), None)
        lane_off = 1
        v_meas = None
        t_sim_ev = None
    else:
        skip = set()
        if c1 and c1.get("track_id") is not None and t_crash is not None:
            mapped_c1 = by_raw.get(int(c1["track_id"]))
            tr_c1_m = next((tr for tr in tracks if int(tr["id"]) == mapped_c1), None) if mapped_c1 is not None else None
            if tr_c1_m is not None and float(tr_c1_m.get("first_t", 99.0)) <= float(t_crash) + 1.5 and float(tr_c1_m.get("last_t", -99.0)) >= float(t_crash) - 1.5:
                skip.add(mapped_c1)
        skip |= {by_raw[int(i)] for i in (c1 or {}).get("track_ids") or () if int(i) in by_raw}
        if not skip and t_crash is not None and not roadside:
            skip = set(vehicle_tracks.crash_tracks(tracks, float(t_crash), ego_involved=not third, color=color))
        tr_crash = next((tr for tr in tracks if tr["id"] in skip), None)
        lane_off = max(1, int(round(abs(tr_crash["d"][0]) * k_d / w_map))) if (tr_crash and tr_crash.get("d")) else 1
        v_meas = float(np.median([abs(v) for v in tr_crash["v"]])) if (tr_crash and tr_crash.get("v")) else None
        t_sim_ev = None
    for a in (c1, c2):
        skip |= {int(p["id"]) for p in vehicle_tracks.pieces_of(tracks, (a or {}).get("track_ids") or ())}
    # Rule 3: Always exclude grounded crash-actor track_ids (`c1`, `c2`) from replay so a crash actor is NEVER
    # spawned a second time as a background replay vehicle. When `conv` already matched a different converging
    # cut-in track (e.g. Video 1 split [77, 84] white sedan vs T60 white SUV), only also skip `c1.track_id` if
    # it overlaps `tr_crash` near `t_impact` — never falsely exclude a distinct foreground car (T60 white SUV)!
    tr_by_id_all = {int(tr["id"]): tr for tr in tracks}
    for ca in (c1, c2):
        if ca and ca.get("track_id") is not None:
            mapped_c = by_raw.get(int(ca["track_id"]))
            if mapped_c is not None and mapped_c not in skip:
                if conv is None or t_crash is None:
                    skip.add(mapped_c)
                else:
                    tr_mc = tr_by_id_all.get(mapped_c)
                    t_imp = float(conv["t_impact"])
                    if tr_mc is not None and tr_crash is not None:
                        near_t = float(tr_mc.get("first_t", 99.0)) <= t_imp + 0.5 and float(tr_mc.get("last_t", -99.0)) >= t_imp - 0.5
                        if near_t:
                            p_mc = vehicle_tracks.position_at(tr_mc, t_imp)
                            p_cr = vehicle_tracks.position_at(tr_crash, t_imp)
                            if p_mc is not None and p_cr is not None and math.hypot(p_mc[0] - p_cr[0], p_mc[1] - p_cr[1]) < 5.0:
                                skip.add(mapped_c)
    # Also suppress any spatial+kinematic duplicate track overlapping a skipped crash track around `t_crash` (e.g. Video 3 T44/T61)
    if t_crash is not None and skip:
        t_lo_dup, t_hi_dup = float(t_crash) - 2.0, float(t_crash) + 1.0
        for sid in list(skip):
            tr_s = tr_by_id_all.get(sid)
            if tr_s is None:
                continue
            for tr_o in tracks:
                oid = int(tr_o["id"])
                if oid in skip:
                    continue
                if (tr_o.get("kind") == "parked") != (tr_s.get("kind") == "parked"):
                    continue
                if not vehicle_tracks.classes_compatible(tr_s.get("type", "car"), tr_o.get("type", "car")):
                    continue
                ov_lo = max(float(tr_s.get("first_t", 0.0)), float(tr_o.get("first_t", 0.0)), t_lo_dup)
                ov_hi = min(float(tr_s.get("last_t", 0.0)), float(tr_o.get("last_t", 0.0)), t_hi_dup)
                if ov_hi - ov_lo < 0.3:
                    continue
                ts_d = [ov_lo + (ov_hi - ov_lo) * k / 4.0 for k in range(5)]
                pairs_d = [(vehicle_tracks.position_at(tr_s, tc), vehicle_tracks.position_at(tr_o, tc)) for tc in ts_d]
                pairs_d = [(a_, b_) for a_, b_ in pairs_d if a_ is not None and b_ is not None]
                if len(pairs_d) >= 2:
                    mds = float(np.median([abs(a_[0] - b_[0]) for a_, b_ in pairs_d]))
                    mdd = float(np.median([abs(a_[1] - b_[1]) for a_, b_ in pairs_d]))
                    dt_d = max(ov_hi - ov_lo, 0.2)
                    vs_s = (pairs_d[-1][0][0] - pairs_d[0][0][0]) / dt_d
                    vs_o = (pairs_d[-1][1][0] - pairs_d[0][1][0]) / dt_d
                    vd_s = (pairs_d[-1][0][1] - pairs_d[0][0][1]) / dt_d
                    vd_o = (pairs_d[-1][1][1] - pairs_d[0][1][1]) / dt_d
                    if mds < 3.5 and mdd < 2.0 and abs(vs_s - vs_o) < 4.5 and abs(vd_s - vd_o) < 3.5:
                        skip.add(oid)
    if not third and not roadside and skip and c1 is not None and (c1.get("relation") == "beside" or c1.get("behavior") == "cutting_in"):
        sp_prof = spec["ego"].get("speed_profile")
        t_eval = t_sim_ev if (t_sim_ev is not None and 2.5 <= t_sim_ev <= 12.0) else T
        v_ego_ev = (float(np.interp(t_eval, [p[0] for p in sp_prof], [p[1] for p in sp_prof])) / 3.6) if sp_prof else (float(spec["ego"]["speed_kmh"]) / 3.6)
        ratio = 0.90 if conv is not None else 0.75
        overtake = bool(tr_crash and tr_crash.get("kind") == "same" and v_meas is not None and v_ego_ev > 5.0 and v_meas < ratio * v_ego_ev)
        side_strike = bool(conv and conv.get("side_strike"))
        if overtake or lane_off >= 2 or side_strike or (t_sim_ev is not None and 2.5 <= t_sim_ev <= 12.0):
            v_kmh = round(max((v_meas or 0.0) * 3.6, 12.0), 1) if overtake else round(float(c1["speed_kmh"]), 1)
            if overtake:
                c1["speed_kmh"] = v_kmh
            meas = {"speed_kmh": v_kmh, "overtake": overtake}
            if lane_off >= 2:
                meas["lane_offset"] = lane_off
            if t_sim_ev is not None and 2.5 <= t_sim_ev <= 12.0:
                meas["t_event_s"] = t_sim_ev
                if conv is not None and abs(float(conv["t_impact"]) - float(ev.get("time_s", 0.0))) >= 0.4:
                    ev["time_s"] = round(float(conv["t_impact"]), 2)
                if conv is not None and abs(float(conv["t_impact"]) - float(t_crash)) >= 0.8 and tr_crash:
                    from agents.stages.stage1_perception.vehicle_types import ACTOR_TYPES, merge_vehicle_type
                    same_tr = (
                        c1.get("track_id") is not None
                        and int(c1["track_id"]) in ({int(tr_crash["id"])} | {int(x) for x in (tr_crash.get("raw_ids") or [])})
                    )
                    if tr_crash.get("type") in ACTOR_TYPES:
                        if same_tr:
                            # Same physical vehicle: merge without downgrading fine subtype to coarse COCO class
                            c1["type"] = merge_vehicle_type(
                                c1.get("type"), tr_crash.get("type"),
                                c1.get("type_confidence") or 0.65, tr_crash.get("type_confidence") or 0.5,
                            )
                        else:
                            # Impact shifted >=0.8 s to a different vehicle track: adopt the matched track's classified type
                            c1["type"] = tr_crash["type"]
                    if tr_crash.get("color") in COLORS and (not same_tr or not c1.get("color")):
                        c1["color"] = "%d,%d,%d" % COLORS[tr_crash["color"]]
            if side_strike:
                meas["side_strike"] = True
                if ev.get("type") == "collision":
                    ev["contact_parts"] = (
                        {"ego": "left_side", "c1": "front_right"}
                        if c1.get("lane") != "right"
                        else {"ego": "right_side", "c1": "front_left"}
                    )
            c1["measured"] = meas
    prof = spec["road"].get("lane_profile")
    if prof:
        L_max = max(int(sc["m"]) + int(sc["n"]) for sc in prof)
        idx = spec["ego"].get("lane_index")
        k_ego = (L_max - 1 - int(idx)) if idx is not None else (0 if spec["ego"]["lane"] == "right" else L_max - 1)
    else:
        L_max = int(spec["road"].get("lanes_per_direction", 2))
        k_ego = 0 if spec["ego"]["lane"] == "right" or L_max == 1 else L_max - 1
    d_ego = -(L_max - 0.5 - k_ego) * w_map
    ego_side = lambda d: bool(spec["road"].get("one_way")) or d_ego + d * k_d < 0.0
    _keep_crash_paths(spec, (c1, c2), by_raw, tr_by_id_all, conv, tr_crash if not third else None, t_v0, k_d, ego_side, t_crash)
    rep = []
    ego_hit_moving = (not third and not roadside and t_crash is not None and ev.get("type") == "collision" and spec["ego"].get("behavior") != "stopped")
    has_collision_ev = (t_crash is not None and ev.get("type") == "collision")
    is_crossroad = at_junction(spec.get("road"))
    occ_skip_ids = set()
    keep_b_pre = []
    if is_crossroad:
        # Preserve ONLY verified sightline-blocking occluder b-actors cleanly packed behind the stop line.
        # Validate each candidate against calibrated `scene["tracks"]` so uncalibrated oncoming/crossing cars
        # (e.g. Video 3 T53 oncoming at 45 km/h or T36 crossing at d=14 m) are NEVER falsely converted into
        # stopped left-lane occluders, and also promote any real stopped/slow left-lane queue vehicle (e.g. Video 3
        # T4 red SUV) that vehicle_tracker missed so the waiting queue is complete with realistic spacing.
        for a in spec.get("actors") or []:
            if not (a["id"].startswith("b") and a.get("occluder")):
                continue
            mapped = by_raw.get(int(a["track_id"])) if a.get("track_id") is not None else None
            if mapped is not None and mapped in tr_by_id_all:
                mtr = tr_by_id_all[mapped]
                v_arr_m = [abs(float(v_)) for v_ in (mtr.get("v") or [])]
                v_med_m = float(np.median(v_arr_m)) if v_arr_m else 0.0
                d_med_m = float(np.median(mtr["d"])) if mtr.get("d") else 0.0
                if mtr.get("kind") in ("oncoming", "crossing") or v_med_m > 8.0 or abs(d_med_m) > 10.0:
                    continue
                # Sync distance and color to the calibrated track so we never match against stale uncalibrated z
                # (which previously let b1 at uncalibrated 24 m swallow distinct neighbor T4 red SUV at 22.5 m).
                if mtr.get("z"):
                    a["distance_m"] = round(max(float(mtr["z"][0]), 2.0), 1)
                if mtr.get("color") in COLORS:
                    a["color"] = "%d,%d,%d" % COLORS[mtr["color"]]
                occ_skip_ids.add(mapped)
            keep_b_pre.append(a)
            # Only run proximity duplicate suppression for unmapped occluders; mapped occluders already have
            # their exact calibrated track ID in `occ_skip_ids` and must not swallow distinct queued neighbors.
            if mapped is None:
                a_dist = float(a.get("distance_m") or 12.0)
                for tr_l in tracks:
                    tid_l = int(tr_l["id"])
                    if tid_l in skip or tid_l in occ_skip_ids or not tr_l.get("d"):
                        continue
                    d_l = float(np.median(tr_l["d"]))
                    z_l = float(tr_l["z"][0]) if tr_l.get("z") else float(tr_l["s"][0])
                    v_l = float(np.median([abs(float(v_)) for v_ in (tr_l.get("v") or [0.0])]))
                    same_side = (d_l >= 0.8 and d_l <= 6.5) if a.get("lane") == "left" else (d_l <= -0.8 and d_l >= -6.5)
                    if same_side and v_l < 3.5 and abs(z_l - a_dist) <= 2.5:
                        occ_skip_ids.add(tid_l)
        # Promote any remaining verified stopped/crawling left-lane queue vehicles from calibrated tracks
        # (e.g. Video 3 T4 red SUV, T1 gray hatchback) into the stop-line occluder queue rather than dropping them.
        if keep_b_pre:
            used_bids = {a["id"] for a in keep_b_pre}
            next_bi = 1
            for tr_q in tracks:
                tid_q = int(tr_q["id"])
                if tid_q in skip or tid_q in occ_skip_ids or not tr_q.get("d") or tr_q.get("kind") in ("oncoming", "crossing"):
                    continue
                if float(tr_q.get("first_t", 99.0)) > t_v0 + 1.5:
                    continue
                d_q = float(np.median(tr_q["d"]))
                z0_q = float(tr_q["z"][0]) if tr_q.get("z") else float(tr_q["s"][0])
                v_q = float(np.median([abs(float(v_)) for v_ in (tr_q.get("v") or [0.0])]))
                if 1.2 <= d_q <= 7.5 and 2.0 <= z0_q <= 38.0 and v_q <= 4.0:
                    while ("b%d" % next_bi) in used_bids:
                        next_bi += 1
                    bid_q = "b%d" % next_bi
                    used_bids.add(bid_q)
                    keep_b_pre.append({
                        "id": bid_q,
                        "type": tr_q.get("type") or "car",
                        "relation": "ahead",
                        "lane": "left",
                        "distance_m": round(z0_q, 1),
                        "speed_kmh": 0.0,
                        "behavior": "stopped",
                        "color": "%d,%d,%d" % COLORS[tr_q["color"]] if tr_q.get("color") in COLORS else None,
                        "occluder": True,
                        "track_id": tid_q,
                    })
                    occ_skip_ids.add(tid_q)
            # Order front-to-back (closest to stop line first) so scene_builder packs the queue tightly from stop line back
            keep_b_pre.sort(key=lambda a_: -float(a_.get("distance_m") or 0.0))
    elif spec["ego"].get("behavior") == "stopped":
        # Stopped ego (e.g. Video 2 gap-crossing LTAP): preserve the stopped lead car directly ahead in ego's
        # own lane so the crossing vehicle threads cleanly between ego (back car) and the stopped car ahead.
        tr_by_id = {int(tr["id"]): tr for tr in tracks}
        lead_cands = []
        for a in spec.get("actors") or []:
            if not (a["id"].startswith("b") and a.get("relation") == "ahead" and a.get("lane") == "same"):
                continue
            is_stopped_lead = (a.get("behavior") == "stopped")
            mapped = by_raw.get(int(a["track_id"])) if a.get("track_id") is not None else None
            if not is_stopped_lead and mapped is not None and mapped in tr_by_id:
                mtr = tr_by_id[mapped]
                s_arr = [float(v) for v in (mtr.get("s") or [])]
                v_arr = [abs(float(v)) for v in (mtr.get("v") or [])]
                s_span_m = (max(s_arr) - min(s_arr)) if s_arr else 99.0
                s_iqr_m = float(np.percentile(s_arr, 90.0) - np.percentile(s_arr, 10.0)) if len(s_arr) >= 4 else s_span_m
                s_net_m = abs(s_arr[-1] - s_arr[0]) if len(s_arr) >= 2 else s_span_m
                v_med = float(np.median(v_arr)) if v_arr else 99.0
                if (mtr.get("kind") == "parked" or s_span_m < 3.0
                        or (s_iqr_m < 3.8 and s_net_m < 4.5)
                        or (v_med < 2.2 and s_net_m < 5.0)):
                    a["behavior"] = "stopped"
                    a["speed_kmh"] = 0.0
                    is_stopped_lead = True
            if is_stopped_lead:
                lead_cands.append((float(a.get("distance_m") or 20.0), a, mapped))
        if lead_cands:
            lead_cands.sort(key=lambda x: x[0])
            _, best_lead, best_mapped = lead_cands[0]
            keep_b_pre.append(best_lead)
            if best_mapped is not None:
                occ_skip_ids.add(best_mapped)
        elif third:
            # Fallback directly from measured tracks if vehicle_tracker didn't emit a b-actor for the stopped lead car
            for tr in tracks:
                if tr["id"] in skip or not tr.get("s") or not tr.get("d"):
                    continue
                s_arr = [float(v) for v in tr["s"]]
                v_arr = [abs(float(v)) for v in (tr.get("v") or [])]
                s_span_m = max(s_arr) - min(s_arr)
                s_iqr_m = float(np.percentile(s_arr, 90.0) - np.percentile(s_arr, 10.0)) if len(s_arr) >= 4 else s_span_m
                s_net_m = abs(s_arr[-1] - s_arr[0]) if len(s_arr) >= 2 else s_span_m
                v_med = float(np.median(v_arr)) if v_arr else 99.0
                d_med_m = abs(float(np.median(tr["d"])))
                z_med_m = float(np.median(tr["z"])) if tr.get("z") else float(np.median(tr["s"]))
                stopped_tr = (tr.get("kind") == "parked" or s_span_m < 3.0
                              or (s_iqr_m < 3.8 and s_net_m < 4.5)
                              or (v_med < 2.2 and s_net_m < 5.0))
                if d_med_m < 1.8 and 5.0 <= z_med_m <= 25.0 and stopped_tr:
                    b_lead = {
                        "id": "b1",
                        "type": tr.get("type") or "car",
                        "relation": "ahead",
                        "lane": "same",
                        "distance_m": round(max(z_med_m, 8.0), 1),
                        "speed_kmh": 0.0,
                        "behavior": "stopped",
                        "color": "%d,%d,%d" % COLORS[tr["color"]] if tr.get("color") in COLORS else None,
                        "track_id": int(tr["id"]),
                    }
                    keep_b_pre.append(b_lead)
                    occ_skip_ids.add(int(tr["id"]))
                    break
    for tr in tracks:
        if tr["id"] in skip or tr["id"] in occ_skip_ids or tr["last_t"] < t_v0:
            continue
        if (ego_hit_moving or has_collision_ev) and float(tr.get("first_t", 0.0)) > float(t_crash) + 0.3:
            continue
        dur_tr = float(tr["last_t"]) - float(tr["first_t"])
        v_tr_med = float(np.median([abs(v) for v in tr["v"]])) if tr.get("v") else 0.0
        if tr["kind"] != "parked" and dur_tr < 0.6 and v_tr_med > 25.0:
            continue
        from agents.stages.stage1_perception import traj_smoothing
        kind = tr["kind"]
        reversing = measured_motion.reversing_spans(tr, ego_side, t_crash)
        wrong_way = bool(spec["road"].get("one_way")) and kind == "oncoming" and measured_motion.drives_against_traffic(tr)
        if reversing:                           # the lanes it belongs to are those of the way it faces
            kind = _faces(tr, reversing) or kind
        if kind == "turning" and not is_crossroad and tr.get("s") and tr.get("d"):
            # Far-field perspective curve drift can mislabel a straight-driving car (e.g. Video 2 r28) as 'turning';
            # if it drives >= 25 m longitudinally with tight near-field lateral variance, keep it lane-following.
            s_arr, d_arr = tr["s"], tr["d"]
            s_span_tr = max(s_arr) - min(s_arr)
            half_n = max(3, len(d_arr) // 2)
            first_d_span = max(d_arr[:half_n]) - min(d_arr[:half_n])
            if s_span_tr >= 25.0 and v_tr_med >= 3.5 and first_d_span < 2.2:
                kind = "same" if (s_arr[-1] > s_arr[0]) else "oncoming"
        if kind == "oncoming" and not is_crossroad and not reversing and not wrong_way:
            lat_med = d_ego + float(np.median(tr["d"])) * k_d
            tail_d = tr["d"][max(0, (3 * len(tr["d"])) // 4):]
            lat_near = d_ego + float(np.median(tail_d)) * k_d if tail_d else lat_med
            v_med = float(np.median([abs(v) for v in tr["v"]])) if tr.get("v") else 0.0
            s_span_tr = (max(tr["s"]) - min(tr["s"])) if tr.get("s") else 0.0
            if spec["road"].get("one_way") or (lat_med < -1.0 and lat_near < -0.5 and v_med < 10.0 and s_span_tr < 20.0):
                kind = "parked"
        d_s = [float(x) for x in traj_smoothing.smooth_offsets(tr["d"], window=9)]   # detection jitter across the road
        pts = list(zip(tr["t"], tr["s"], d_s))[::5]
        if len(tr["t"]) > 1 and tr["t"][-1] - pts[-1][0] >= 0.2:
            pts.append((tr["t"][-1], tr["s"][-1], d_s[-1]))
        # speed from the positions themselves (distance over time between samples), so that speed and path agree, then made
        # drivable (no steps, comfortable acceleration)
        spd = [math.hypot(b[1] - a[1], b[2] - a[2]) / max(b[0] - a[0], 1e-3) if kind in ("crossing", "turning")
               else abs(b[1] - a[1]) / max(b[0] - a[0], 1e-3)
               for a, b in zip(pts, pts[1:])]
        spd = spd + spd[-1:] if spd else [0.0]
        if len(spd) >= 3:
            v_cls = tr["type"] if (tr["type"] in traj_smoothing.LIMITS and tr["type"] != "bike") else "car"
            spd = [float(x) for x in traj_smoothing.smooth_speed_series([p[0] for p in pts], spd, vtype=v_cls)]
        # Climbing ramp tracks project artificially fast on a flat-ground camera model (wheels rise toward horizon);
        # cap elevated outer tracks to a realistic highway ramp speed.
        if (tr.get("elev_ratio") or 0.0) >= 1.14 and kind == "same":
            v_ramp_cap = max(float(spec["ego"].get("speed_kmh", 60.0)) / 3.6 * 1.18, 21.5)
            spd = [min(v, v_ramp_cap) for v in spd]
        r_item = {
            "id": "r%d" % tr["id"],
            "type": tr["type"],
            "color": tr["color"],
            "kind": kind,
            "path": [[round(t - t_v0, 2), round(s_, 2), round(d_ * k_d, 2)] for t, s_, d_ in pts],
            "speed": [[round(p[0] - t_v0, 2), round(v * 3.6, 1)] for p, v in zip(pts, spd)],
        }
        error = measured_motion.track_error(tr)
        if error is not None:
            r_item["path_error_m"] = error
        sights = measured_motion.sightings_if_standing(tr, t_crash if has_collision_ev else None)
        if sights:
            r_item["may_stand"] = [[round(t - t_v0, 2), c, s_, round(d_ * k_d, 2)] for t, c, s_, d_ in sights]
        if reversing:
            r_item["reversing"] = [[round(a - t_v0, 2), round(b - t_v0, 2)] for a, b in reversing]
        if wrong_way:
            r_item["wrong_way"] = True
        if tr.get("type_confidence") is not None:
            r_item["type_confidence"] = round(float(tr["type_confidence"]), 3)
        if tr.get("orientation"):
            r_item["orientation"] = tr["orientation"]
        if tr.get("orientation_yaw_deg") is not None:
            r_item["orientation_yaw_deg"] = tr["orientation_yaw_deg"]
        if isinstance(tr.get("signals"), dict):
            s_tr = tr["signals"]
            b_at = round(float(s_tr["brake_at_s"]) - t_v0, 2) if s_tr.get("brake_at_s") is not None else None
            r_item["signals"] = {"brake_at_s": b_at, "turn_signal": s_tr.get("turn_signal")}
        rep.append(r_item)
    spec["replay"] = rep
    keep_b = list(keep_b_pre)
    if not keep_b and spec["ego"].get("behavior") == "stopped":
        has_rep_ahead = any(
            r["path"] and abs(float(np.median([p[2] for p in r["path"]]))) < 1.8
            and min(float(p[1]) for p in r["path"]) > 14.0
            for r in rep
        )
        if not has_rep_ahead:
            keep_b = [a for a in spec["actors"]
                      if a["id"].startswith("b") and a.get("relation") == "ahead"
                      and a.get("lane") == "same" and a.get("behavior") == "stopped"][:1]
    spec["actors"] = [a for a in spec["actors"] if not a["id"].startswith("b")] + keep_b
    if isinstance(spec.get("traffic"), dict):
        for k in ("ego_lane_ahead", "left_lane", "right_lane", "oncoming"):
            spec["traffic"][k] = 0
    msg = "replaying %d measured vehicles (crash vehicles excluded: %s)" % (len(rep), sorted(skip) or "none matched")
    spec.setdefault("notes", []).append(msg)
    log_fn(msg)
    return sorted(skip)


def refine(spec, caps, events, duration, roads=None, t_crash=None, ego_motion=None):
    """Deterministic fusion: road from the frame scores, ego motion from the pre-event motion analysis."""
    notes = []
    low = [c["text"].lower() for c in caps]
    if roads:
        spec["road"]["lanes_per_direction"] = roads["lanes"]
        is_cross = roads["intersection"] >= 0.55 or (
            roads["intersection"] >= 0.42 and _positive_mentions(low, ("intersection", "traffic light", "crossroad")) >= 3)
        spec["road"]["features"] = [four_way(roads["lanes"], signals=True, evidence="unknown")] if is_cross else []
        spec["road"]["traffic_signals"] = bool(is_cross)
        notes.append("road from frame scores: %d lane(s) per direction (%s), intersection probability %.2f -> %s" % (
            roads["lanes"], roads["lane_probs"], roads["intersection"], "junction" if is_cross else "no junction"))
    win_hi = float(t_crash) if t_crash is not None else float(duration)
    win_lo = max(0.0, win_hi - 4.5)
    win_dur = max(win_hi - win_lo, 1.0)
    stopped = sum(max(0.0, min(float(e.get("until", e["t"])), win_hi) - max(float(e["t"]), win_lo))
                  for e in events if e["type"] == "stopped")
    brake_late = (t_crash is None) and any(
        e["type"] == "brake_to_stop" and e["t"] > 0.7 * duration for e in events)
    highway = _positive_mentions(low, ("highway", "freeway")) >= max(2, len(low) // 3)
    ego = spec["ego"]
    printed = sorted(c["speed_kmh"] for c in caps or [] if c.get("speed_kmh") is not None and win_lo <= c["t"] <= win_hi)
    drives = len(printed) >= 3 and printed[len(printed) // 2] > 5.0           # the speed printed in the picture knows better
    if drives and ego_motion and ego_motion.get("ego_stopped"):
        ego_motion = {**ego_motion, "ego_stopped": False}
        notes.append("the picture looks still, but the printed speed says %.0f km/h" % printed[len(printed) // 2])
    if ego_motion and ego_motion.get("ego_stopped"):
        ego["behavior"], ego["speed_kmh"] = "stopped", 0.0
        notes.append("ego stopped from background-stable flow (pre_edge=%.2f)" % ego_motion.get("pre_edge", 0.0))
    elif stopped / win_dur > 0.6 and not (ego_motion and not ego_motion.get("ego_stopped")):
        ego["behavior"], ego["speed_kmh"] = "stopped", 0.0
    else:
        if ego["speed_kmh"] < 10:
            ego["speed_kmh"] = 90.0 if highway else 50.0
        ego["behavior"] = "slow_to_stop" if brake_late else ("cruise" if ego["behavior"] in ("stopped", "slow_to_stop") else ego["behavior"])
    notes.append("ego behaviour from motion analysis: %.0f%% stopped, late braking %s -> %s" % (100 * stopped / win_dur, brake_late, ego["behavior"]))
    spec.setdefault("notes", []).extend(notes)
    return spec


def reconcile_traffic(spec):
    """Zero out impossible traffic bins once road one-way status and final ego lane are known."""
    road = spec.get("road") or {}
    if at_junction(road):
        road["one_way"] = False
    traffic = spec.get("traffic")
    if not isinstance(traffic, dict):
        return spec
    if road.get("one_way"):
        traffic["oncoming"] = 0
    if (spec.get("ego") or {}).get("lane") == "right":
        traffic["right_lane"] = 0
    if (spec.get("event") or {}).get("type") in ("collision", "near_miss") and traffic.get("rel_speed_kmh", 0.0) == 0.0:
        cut_actor = next((a for a in spec.get("actors") or []
                          if a.get("behavior") == "cutting_in" or a.get("relation") == "beside"), None)
        if cut_actor is not None:
            src_key = "left_lane" if cut_actor.get("lane") == "left" else "right_lane"
            if int(traffic.get(src_key, 0) or 0) >= 2:
                traffic["rel_speed_kmh"] = -15.0
    return spec


def _is_genuine_oncoming(tr, spec, lane_w=3.5):
    """True when a measured 'oncoming' track is actually fast traffic on the opposite carriageway (left of the ego road)
    rather than a slow/jittery queue car inside the ego carriageway, a right frontage road, or a post-crash spin artifact."""
    if tr.get("kind") != "oncoming":
        return False
    if not tr.get("d") and not tr.get("v"):
        return True
    import numpy as np
    ev = spec.get("event") or {}
    ego = spec.get("ego") or {}
    if ev.get("type") == "collision" and ev.get("with", "ego") == "ego" and not ev.get("actor2_id") and ego.get("behavior") != "stopped":
        t_ev = ev.get("time_s")
        if t_ev is not None and tr.get("first_t") is not None and float(tr["first_t"]) > float(t_ev) + 2.0:
            return False
    if tr.get("v"):
        v_med = float(np.median([abs(v) for v in tr["v"]]))
        if v_med < 5.0:
            return False
    if tr.get("d"):
        d_med = float(np.median(tr["d"]))
        road = spec.get("road") or {}
        prof = road.get("lane_profile")
        if prof:
            from agents.stages.stage1_perception import lane_profile
            s_med = float(np.median(tr["s"])) if tr.get("s") else 0.0
            sc = lane_profile.section_at(prof, s_med)
            idx = ego.get("lane_index")
            if idx is None:
                ego_j = sc["m"] + sc["n"] - 1 if ego.get("lane", "right") == "right" else sc["m"]
            else:
                ego_j = max(sc["m"], min(int(idx), sc["m"] + sc["n"] - 1))
            left_lanes = max(ego_j - sc["m"], 0)
        else:
            L = int(road.get("lanes_per_direction", 2) or 2)
            left_lanes = (L - 1) if (ego.get("lane", "right") == "right" and L > 1) else 0
        d_left_edge = (left_lanes + 0.5) * float(lane_w or 3.5)
        if d_med < d_left_edge - 1.0:
            return False
    return True


def reconcile_one_way(spec, yellow_left=0.0, tracks=None, lane_w=3.5, yellow_px=0.0, divided=False):
    """Reconcile straight-road one-way status bidirectionally:
    - If marked one-way despite yellow centerline evidence (VLM or HSV paint) or genuine oncoming traffic/tracks, flip to two-way.
    - If marked two-way with no yellow centerline, zero genuine oncoming traffic/tracks, and strong highway cues (barrier edge,
      diverging highway branch, or >=3 same-direction tracks), promote to one-way."""
    road = spec.get("road") or {}
    if at_junction(road):
        return spec
    if divided:                                              # yellow paint and oncoming cars are then on the other side of a wall
        if not road.get("one_way"):
            spec.setdefault("notes", []).append("one-way: a wall separates the oncoming traffic")
        road["one_way"] = True
        road["edge_left"] = "barrier"
        if road.get("barrier_left") in (None, "none"):
            road["barrier_left"] = "jersey"
        return spec
    from agents.stages.stage1_perception import llm_backend
    tr_list = tracks or []
    n_same = sum(1 for t in tr_list if t.get("kind") == "same")
    n_onc = sum(1 for t in tr_list if _is_genuine_oncoming(t, spec, lane_w=lane_w))
    # In `/v1/systemone` decision mode, uncorroborated noul baselines (~0.25-0.30) when HSV detects zero yellow paint
    # must not flip a divided one-way highway to two-way; keep strict 0.15 when HSV sees yellow or in chat logprobs mode.
    y_thresh = 0.50 if (llm_backend.is_decision_mode() and float(yellow_px or 0.0) < 0.02) else 0.15
    # a yellow line with a wall behind it is the left edge of a one-way carriageway, not the middle of the road
    has_yellow = road.get("edge_left") != "barrier" and (float(yellow_left or 0.0) >= y_thresh or float(yellow_px or 0.0) >= 0.10)
    traffic = spec.get("traffic") or {}
    has_traffic_onc = int(traffic.get("oncoming", 0) or 0) > 0
    has_actor_onc = any(a.get("relation") == "oncoming" for a in spec.get("actors") or [])
    if road.get("one_way"):
        if has_yellow or n_onc > 0 or has_actor_onc:
            road["one_way"] = False
            onc_ids = {"r%d" % t["id"] for t in tr_list if "id" in t and _is_genuine_oncoming(t, spec, lane_w=lane_w)}
            for r in spec.get("replay") or []:
                if r.get("id") in onc_ids and r.get("kind") == "parked":
                    r["kind"] = "oncoming"
            reasons = []
            if has_yellow:
                reasons.append("yellow centerline %.2f/%.2f" % (float(yellow_left or 0.0), float(yellow_px or 0.0)))
            if n_onc > 0:
                reasons.append("%d oncoming track(s)" % n_onc)
            if has_actor_onc:
                reasons.append("oncoming actor")
            spec.setdefault("notes", []).append("road set to two-way (%s)" % ", ".join(reasons))
        return spec
    if has_yellow or has_traffic_onc or has_actor_onc or n_onc > 0:
        return spec
    has_branch = any(isinstance(sc, dict) and sc.get("branch") for sc in (road.get("lane_profile") or []))
    has_barrier = road.get("edge_right") == "barrier" or road.get("edge_left") == "barrier"
    if has_branch or has_barrier or n_same >= 3:
        road["one_way"] = True
        for r in spec.get("replay") or []:
            if r.get("kind") == "oncoming":
                r["kind"] = "parked"
        reasons = []
        if has_branch:
            reasons.append("diverging highway branch")
        if has_barrier:
            reasons.append("barrier edge")
        if n_same >= 3:
            reasons.append("%d same-direction tracks, 0 oncoming" % n_same)
        spec.setdefault("notes", []).append("road set to one-way (%s; yellow_left=%.2f)" % (", ".join(reasons), float(yellow_left or 0.0)))
    return spec


def measure_crossroad_approach_traffic(spec, video, duration, t_crash, log_fn=log, raw_tracks=None):
    """Count distinct queued/same-direction vehicles in adjacent lanes during the pre-crash approach to a crossroad
    using calibrated YOLO tracks (letterbox-cropped), topping up spec['traffic'] bins (accounting for already-placed
    background actors) so stopped occlusion queues blocking sightlines are faithfully populated."""
    if not at_junction(spec.get("road")) or t_crash is None:
        return spec
    try:
        import numpy as np
        from agents.stages.stage1_perception import camera_geom
        from agents.stages.stage1_perception import lane_lines
        from agents.stages.stage1_perception import vehicle_tracks
        tc = float(t_crash)
        t_hi = max(0.5, min(float(duration) - 0.1, tc - 0.4))
        t_lo = max(0.0, tc - 4.5)
        if t_hi <= t_lo + 0.3:
            return spec
        y_b, h = lane_lines.road_bottom(video)
        if y_b is None or h is None:
            return spec
        lane_rows = lane_lines.lane_timeline(video, t_lo, t_hi)
        cam, _ = camera_geom.calibrate(lane_rows, (h, lane_lines.WIDTH))
        v0 = 0.0 if spec["ego"].get("behavior") == "stopped" else float(spec["ego"].get("speed_kmh", 50.0)) / 3.6
        s_ego = camera_geom.travel([(t_lo, v0), (t_hi, v0)], t_lo)
        vx_at = camera_geom.vx_series(lane_rows, cam.vx)
        if raw_tracks is not None:
            raw = {tid: [o for o in v_ if t_lo - 0.1 <= o["t"] <= t_hi + 0.1] for tid, v_ in raw_tracks.items()}
            raw = {tid: v_ for tid, v_ in raw.items() if v_}
        else:
            raw = vehicle_tracks.detect_tracks(video, t_lo, t_hi, lane_lines.WIDTH)
        tracks = vehicle_tracks.to_road_tracks(raw, cam, s_ego, y_b, vx_at=vx_at)
        if not tracks:
            return spec
        L = int((spec.get("road") or {}).get("lanes_per_direction", 2) or 2)
        ego_lane = (spec.get("ego") or {}).get("lane", "right")
        left_lanes = (L - 1) if (ego_lane == "right" and L > 1) else 0
        right_lanes = (L - 1) if (ego_lane == "left" and L > 1) else 0
        lane_w = 3.5
        s_bins = {"left_lane": [], "right_lane": [], "ego_lane_ahead": []}
        for tr in tracks:
            if tr.get("kind") not in ("same", "parked") or len(tr.get("t") or []) < 3:
                continue
            ds, ss, zs = tr.get("d") or [], tr.get("s") or [], tr.get("z") or []
            if not ds or not ss or not zs:
                continue
            if min(zs) > 45.0 or max(zs) < 3.5:
                continue
            d_med = float(np.median(ds))
            s_med = float(np.median(ss))
            if left_lanes >= 1 and 1.6 <= d_med <= (left_lanes + 0.5) * lane_w + 1.5:
                s_bins["left_lane"].append(s_med)
            elif right_lanes >= 1 and -((right_lanes + 0.5) * lane_w + 1.5) <= d_med <= -1.6:
                s_bins["right_lane"].append(s_med)
            elif abs(d_med) < 1.6:
                s_bins["ego_lane_ahead"].append(s_med)

        def _distinct(vals, min_gap=4.5):
            if not vals:
                return 0
            vals = sorted(vals)
            kept = [vals[0]]
            for v in vals[1:]:
                if v - kept[-1] >= min_gap:
                    kept.append(v)
            return len(kept)

        existing_b = {"ego_lane_ahead": 0, "left_lane": 0, "right_lane": 0}
        for a in spec.get("actors") or []:
            if not str(a.get("id", "")).startswith("b"):
                continue
            if a.get("relation") == "ahead":
                k_b = {"same": "ego_lane_ahead", "left": "left_lane", "right": "right_lane"}.get(a.get("lane"))
                if k_b:
                    existing_b[k_b] += 1
        traffic = spec.setdefault("traffic", {"ego_lane_ahead": 0, "left_lane": 0, "right_lane": 0, "oncoming": 0, "rel_speed_kmh": 0.0})
        counts = {k: min(_distinct(vs), 6) for k, vs in s_bins.items()}
        raised = {}
        for k, cnt in counts.items():
            # Top up the residual count beyond any b-actors already placed in lane k (never skip a 4-car queue because 1 car exists)
            need_extra = max(0, cnt - existing_b.get(k, 0))
            if need_extra > int(traffic.get(k, 0) or 0):
                traffic[k] = need_extra
                raised[k] = need_extra
        if raised:
            msg = "crossroad approach traffic from YOLO (%d tracks): raised %s" % (len(tracks), raised)
            spec.setdefault("notes", []).append(msg)
            log_fn(msg)

        # Estimate realistic non-HUD crossroad ego & crossing-vehicle speeds from calibrated YOLO ground tracks
        # (stopped approach vehicles approach at -dZ/dt = v_ego; crossing c1 moves laterally at |dX/dt|).
        if spec["ego"].get("behavior") != "stopped" and not spec["ego"].get("speed_profile"):
            stopped_rates = []
            for obs_list in (raw or {}).values():
                pts_z = []
                for o in obs_list:
                    g = vehicle_tracks.ground_point(cam, o["box"], "car", y_b)
                    if g is not None and 5.0 <= g[1] <= 45.0:
                        pts_z.append((float(o["t"]), float(g[0]), float(g[1])))
                if len(pts_z) < 6:
                    continue
                dt_s = pts_z[-1][0] - pts_z[0][0]
                if dt_s < 0.8:
                    continue
                dx_s = abs(pts_z[-1][1] - pts_z[0][1])
                dz_s = pts_z[-1][2] - pts_z[0][2]
                # Stationary queue / cross-street vehicle: small lateral shift, steady negative dZ/dt
                if dx_s <= 3.5 and dz_s < -4.0 and abs(float(np.median([p[1] for p in pts_z]))) >= 1.8:
                    rate_kmh = (-dz_s / dt_s) * 3.6
                    if 15.0 <= rate_kmh <= 65.0:
                        stopped_rates.append(rate_kmh)
            if len(stopped_rates) >= 2:
                v_ego_est = round(min(max(float(np.median(stopped_rates)), 30.0), 50.0), 1)
                spec["ego"]["speed_kmh"] = v_ego_est
                for a in spec.get("actors") or []:
                    if str(a.get("id", "")).startswith("b") and a.get("behavior") == "driving" and a.get("relation") == "ahead":
                        a["speed_kmh"] = v_ego_est
                smsg = "crossroad ego speed from stopped-queue approach rate: %.1f km/h (%d tracks)" % (v_ego_est, len(stopped_rates))
                spec.setdefault("notes", []).append(smsg)
                log_fn(smsg)

        c1_actor = next((a for a in spec.get("actors") or [] if a.get("id") == "c1" and a.get("relation") in ("cross_left", "cross_right")), None)
        if c1_actor is not None:
            raw_c1 = {tid: [o for o in v_ if max(0.0, tc - 1.5) <= o["t"] <= min(float(duration) - 0.05, tc + 0.3)]
                      for tid, v_ in (raw_tracks if raw_tracks is not None else raw).items()}
            lat_speeds = []
            for obs_list in raw_c1.values():
                pts_c = []
                for o in obs_list:
                    g = vehicle_tracks.ground_point(cam, o["box"], "car", y_b)
                    if g is not None and 3.0 <= g[1] <= 30.0:
                        pts_c.append((float(o["t"]), float(g[0]), float(g[1])))
                if len(pts_c) < 4:
                    continue
                dt_c = pts_c[-1][0] - pts_c[0][0]
                dx_c = abs(pts_c[-1][1] - pts_c[0][1])
                if dt_c >= 0.35 and dx_c >= 3.5:
                    # Use step-wise median lateral speed over the clearer near half to avoid early occlusion jumps
                    near_pts = pts_c[len(pts_c) // 3:] if len(pts_c) >= 6 else pts_c
                    step_v = [abs(b[1] - a[1]) / max(b[0] - a[0], 0.05) * 3.6
                              for a, b in zip(near_pts, near_pts[1:]) if b[0] > a[0] + 0.03]
                    if step_v:
                        lat_speeds.append(float(np.median(step_v)))
            if lat_speeds:
                v_c1_est = round(min(max(max(lat_speeds), 22.0), 38.0), 1)
                c1_actor["speed_kmh"] = v_c1_est
                cmsg = "crossroad crossing vehicle speed from YOLO: %.1f km/h" % v_c1_est
                spec.setdefault("notes", []).append(cmsg)
                log_fn(cmsg)
    except Exception as e:
        log_fn("crossroad approach traffic unavailable: %s" % e)
    return spec


def _sync_actor_types_from_tracks(spec, tracks, tracked=None):
    """Propagate fine-grained classified vehicle types and colors from stitched `tracks` onto
    spec['actors'] (`c1`, `c2`, `b*`) without ever downgrading fine subtypes to coarse COCO classes."""
    from agents.stages.stage1_perception.scene_spec import COLORS
    from agents.stages.stage1_perception.vehicle_types import merge_vehicle_type

    if not tracks:
        return
    by_id = {}
    for tr in tracks:
        by_id[int(tr["id"])] = tr
        for rid in tr.get("raw_ids") or []:
            by_id[int(rid)] = tr

    for a in spec.get("actors") or []:
        tid = a.get("track_id")
        if tid is None:
            continue
        tr = by_id.get(int(tid))
        if tr is None:
            continue
        if tr.get("type"):
            a["type"] = merge_vehicle_type(
                a.get("type"), tr["type"],
                a.get("type_confidence") or 0.55, tr.get("type_confidence") or 0.55,
            )
        if tr.get("type_confidence") is not None:
            a["type_confidence"] = round(max(float(a.get("type_confidence") or 0.0), float(tr["type_confidence"])), 3)
        if not a.get("color") and tr.get("color") in COLORS:
            a["color"] = "%d,%d,%d" % COLORS[tr["color"]]


# ----------------------------------------------------------------------------------------- phase 1 stage steps

def refine_from_probes(st):
    """The scene description from the frame descriptions, video events and road probes."""
    if (st.summary or {}).get("highway", 0.0) >= 0.45 and not st.caps:
        caps_for_refine = [{"t": 0.0, "text": "highway"}, {"t": 1.0, "text": "highway"}]
    else:
        caps_for_refine = st.caps
    st.spec = refine(st.spec, caps_for_refine, st.ev["events"], st.dur, st.roads, t_crash=st.t_crash, ego_motion=st.ego_motion)
    if (st.summary or {}).get("highway", 0.0) >= 0.45 and st.spec["ego"]["behavior"] != "stopped" and not st.caps:
        st.spec["ego"]["speed_kmh"] = 90.0


def apply_crash_answer(st):
    """Put the analysed crash into the spec."""
    if st.crash:
        sp = None if st.spec["ego"]["behavior"] == "stopped" else ego_speed_near(st.caps, st.t_crash)
        st.spec = apply_crash(st.spec, st.crash, st.t_crash, ego_speed=sp, tracked=st.tracked)
        st.spec.setdefault("notes", []).append("crash at %.1f s found by %s" % (st.t_crash, st.how))
    else:
        st.spec.setdefault("notes", []).append("crash analysis failed: %s" % st.cerr)


def measure_straight_scene(st):
    """Measured straight-road scene: actors, ego speed, lane map, one-way check and replay."""
    from agents.stages.stage1_perception import camera_geom
    from agents.stages.stage1_perception import ego_path
    from agents.stages.stage1_perception import vehicle_classifier
    ts = time.time()
    st.scene = _cached(st.out, "scene_measure.json", st.reuse) or measure_scene(
        st.spec, st.video, st.dur, st.caps, log_fn=log, raw_tracks=st.active_raw, crops_map=st.crops_map, t_turn=ego_path.turns_at(st.path), t_leaves=ego_path.leaves_at(st.path),
        size_types=st.size_types,
    )
    st.from_map = False
    if st.scene:
        if st.scene.get("tracks"):
            classify_scene_vehicles(st)
            _sync_actor_types_from_tracks(st.spec, st.scene["tracks"], tracked=st.tracked)
        if st.scene.get("camera"):
            st.spec["ego"]["type"] = vehicle_classifier.estimate_ego_type(camera_geom.Camera.from_dict(st.scene["camera"]))
        _save(st.scene, os.path.join(st.out, "scene_measure.json"))
        log(st.scene["note"])
        st.spec.setdefault("notes", []).append(st.scene["note"])
        apply_ego_speed(st.spec, st.scene)
        st.from_map = lane_profile_from_map(st.spec, st.scene, st.video, st.dur)
        road_interpretation.apply_paint(st.spec, st.scene)
        if road_interpretation.doubt_lane_count(st.spec, st.scene, st.roads, st.frame_traffic, ego_path.turns_at(st.path) is not None):
            st.from_map = True                                   # the count is settled, nothing to fall back to
        lane_w_sc = next((x["lane_w"] for x in (st.scene.get("lane_samples") or []) if x.get("lane_w")), 3.5)
        if 2.9 <= float(lane_w_sc) <= 4.0 and abs(float(lane_w_sc) - 3.5) >= 0.15:
            st.spec["road"]["lane_width_m"] = round(float(lane_w_sc), 2)
        reconcile_one_way(st.spec, yellow_left=st.yellow_left, tracks=st.scene.get("tracks"), lane_w=lane_w_sc, yellow_px=st.yellow_px, divided=road_layout.divided(st.layout))
        if st.scene.get("tracks"):
            st.crash_skip_ids = apply_replay(st.spec, st.scene, st.t_crash) or []
        if not st.spec["road"].get("elevation_profile") and (st.scene.get("vo") or st.scene.get("depth_grade") is not None):
            from agents.stages.stage1_perception import visual_odometry
            sp_vo = [v for _, v in (st.scene.get("speeds") or [])]
            ep_vo = visual_odometry.elevation_profile_from_vo(
                st.scene.get("vo"), sp_vo, road_grade_hint=st.spec["road"].get("road_grade", "flat"),
                depth_grade=st.scene.get("depth_grade"),
            )
            if ep_vo:
                st.spec["road"]["elevation_profile"] = ep_vo
        road_interpretation.climb_the_ramp(st.spec, st.scene)
    st.t_stages["measured_scene"] = time.time() - ts


def reconcile_straight(st):
    """Final one-way and traffic reconciliation of a straight-road scene."""
    lane_w_sc = next((x["lane_w"] for x in ((st.scene or {}).get("lane_samples") or []) if x.get("lane_w")), 3.5)
    reconcile_one_way(st.spec, yellow_left=st.yellow_left, tracks=(st.scene or {}).get("tracks"), lane_w=lane_w_sc, yellow_px=st.yellow_px, divided=road_layout.divided(st.layout))
    reconcile_traffic(st.spec)


def measure_crossroad(st):
    """Measured crossroad scene: approach traffic, actors and replay."""
    from agents.stages.stage1_perception import camera_geom
    from agents.stages.stage1_perception import vehicle_classifier
    measure_crossroad_approach_traffic(st.spec, st.video, st.dur, st.t_crash, log_fn=log, raw_tracks=st.active_raw)
    ts = time.time()
    st.scene = _cached(st.out, "scene_measure.json", st.reuse) or measure_crossroad_scene(
        st.spec, st.video, st.dur, st.caps, st.t_crash, log_fn=log, raw_tracks=st.active_raw, crops_map=st.crops_map,
    )
    if st.scene and st.scene.get("tracks"):
        classify_scene_vehicles(st)
        _sync_actor_types_from_tracks(st.spec, st.scene["tracks"], tracked=st.tracked)
        if st.scene.get("camera"):
            st.spec["ego"]["type"] = vehicle_classifier.estimate_ego_type(camera_geom.Camera.from_dict(st.scene["camera"]))
        _save(st.scene, os.path.join(st.out, "scene_measure.json"))
        log(st.scene["note"])
        st.spec.setdefault("notes", []).append(st.scene["note"])
        st.crash_skip_ids = apply_replay(st.spec, st.scene, st.t_crash) or []
    st.t_stages["measured_scene"] = time.time() - ts
    reconcile_traffic(st.spec)


def write_tracks_manifest(st):
    """Unified dashcam_tracks.json manifest (and optional annotated tracking video)."""
    from agents.stages.stage1_perception import track_visualizer
    from agents.stages.stage1_perception import vehicle_tracks
    if st.scene and st.scene.get("tracks"):
        roles = {}
        c1_tid = next((a.get("track_id") for a in st.spec.get("actors") or [] if a.get("id") == "c1" and a.get("track_id") is not None), None)
        c2_tid = next((a.get("track_id") for a in st.spec.get("actors") or [] if a.get("id") == "c2" and a.get("track_id") is not None), None)
        occ_tids = {int(a["track_id"]) for a in st.spec.get("actors") or [] if a.get("occluder") and a.get("track_id") is not None}
        rep_ids = {r["id"] for r in st.spec.get("replay") or []}
        for tr in st.scene["tracks"]:
            tid = int(tr["id"])
            rids = set(tr.get("raw_ids") or [tid])
            if c1_tid is not None and (tid == int(c1_tid) or int(c1_tid) in rids):
                roles[tid] = "ego_crash_c1"
            elif c2_tid is not None and (tid == int(c2_tid) or int(c2_tid) in rids):
                roles[tid] = "crash_c2"
            elif tid in st.crash_skip_ids:
                roles[tid] = "ego_crash_c1"
            elif tid in occ_tids or (rids & occ_tids):
                roles[tid] = "occluder"
            elif ("r%d" % tid) in rep_ids:
                roles[tid] = "replay"
            else:
                roles[tid] = "traffic"
        manifest = vehicle_tracks.build_tracks_manifest(
            st.scene["tracks"], video=st.video, cam=st.scene.get("camera"),
            ego_type=st.spec["ego"].get("type", "car"), roles=roles, duration_s=st.dur,
        )
        _save(manifest, os.path.join(st.out, "dashcam_tracks.json"))
        by_t = manifest["summary"]["by_type"]
        t_note = "tracked %d dashcam vehicles (%s); ego=%s" % (
            manifest["summary"]["total_tracks"],
            ", ".join("%d %s" % (v, k) for k, v in by_t.items()) or "none",
            st.spec["ego"].get("type", "car"),
        )
        st.spec.setdefault("notes", []).append(t_note)
        log(t_note)
        if st.save_track_video:
            try:
                ts_v = time.time()
                out_mp4 = os.path.join(st.out, "dashcam_tracked.mp4")
                track_visualizer.render_tracked_video(st.video, manifest, out_mp4, t0=0.0, t1=st.dur)
                st.t_stages["track_video"] = time.time() - ts_v
                log("rendered tracking verification video -> %s" % out_mp4)
            except Exception as e:
                log("tracking video rendering failed: %s" % e)
