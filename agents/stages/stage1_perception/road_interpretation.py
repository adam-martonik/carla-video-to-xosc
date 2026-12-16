"""Road interpretation: curve, lane evidence, lane profile, forks / branches and environment."""
import os
import time

from agents.stages.stage1_perception import scene_spec
from agents.stages.stage1_perception.common import _cached, _save, log
from agents.stages.stage1_perception.captions import speed_series


def add_curve(spec, video, duration, t_crash, caps, log_fn=log, curve_dir=None):
    """Road centreline from the ego yaw rate over the stretch the scene shows (it starts T seconds before the crash)."""
    from agents.stages.stage1_perception import road_curve
    from agents.stages.stage1_perception import road_probes
    tc = float(t_crash) if t_crash is not None else 6.0
    T = min(max(tc, 3.0), 8.0)
    t0, t1 = max(tc - T, 0.0), min(tc + 3.0, duration)
    est = road_curve.estimate_ego_yaw(video, t0, t1)
    if not est["t"]:
        spec["road"]["curve_note"] = "no yaw estimate: straight road"
        return spec
    sp_est = speed_series(caps, est["t"])
    v_est = max([v for v in sp_est if v is not None] or [float(spec["ego"]["speed_kmh"]) / 3.6, 14.0])
    c = road_curve.centerline_from_yaw(est["t"], est["yaw_rate"], sp_est,
                                       length_m=max(550.0, v_est * (T + 8.0) + 250.0))
    c["confidence"] = round(c["confidence"] * est["confidence"], 3)
    probe_dir = curve_dir if curve_dir is not None else road_probes.curve_direction(video, duration, t0=t0, t1=t1)
    c = road_curve.reconcile_with_probe(c, probe_dir)
    if c.get("fallback"):
        spec["road"]["centerline"], spec["road"]["curve_note"] = None, c["fallback"]
    elif abs(c["points"][-1][1]) < 2.0:
        spec["road"]["centerline"], spec["road"]["curve_note"] = None, "straight road (sideways deviation %.1f m over %.0f m)" % (
            abs(c["points"][-1][1]), c["points"][-1][0])
    else:
        spec["road"]["centerline"] = c["points"]
        spec["road"]["curve_note"] = "curve from the ego yaw rate: confidence %.2f, smallest radius %.0f m, bends %s" % (
            c["confidence"], c["radius_min_m"] or 0.0, "left" if c["points"][-1][1] > 0 else "right")
    log_fn(spec["road"]["curve_note"])
    return spec


def sim_window(spec):
    """(video time at which the simulation starts, simulated event time T): the scene builder starts the ego car T seconds before
    the event, with T = event time clamped to 3..8 s (6 s and the video start without an event)."""
    ev = spec.get("event") or {}
    if ev.get("type") in ("collision", "near_miss") and ev.get("actor_id"):
        t_ev = float(ev.get("time_s", 5.0))
        T = min(max(t_ev, 3.0), 8.0)
        return max(t_ev - T, 0.0), T
    return 0.0, max(float(spec.get("duration_s") or 0.0) - 5.0, 6.0)


def vehicle_lane_evidence(video, t0, t1, samples, step=1.0, raw_tracks=None, ignore_left=False):
    """[{"t", "left", "right"}]: lanes beside the ego lane that vehicles stand in, one frame every `step` seconds (only cars on
    the ego carriageway count, agents/lane_lines). Uses fast CPU YOLO tracks when `raw_tracks` is supplied or when running in
    `/v1/systemone` decision mode (never swapping to the chat VLM); falls back to `vehicle_tracker._detect_with_image` only in
    chat mode without precomputed YOLO tracks. `ignore_left=True` suppresses opposite-direction cars across a yellow centerline."""
    import cv2
    from agents.stages.stage1_perception import lane_lines
    from agents.stages.stage1_perception import llm_backend
    from agents.stages.stage1_perception import vehicle_tracker
    from agents.stages.stage1_perception import vehicle_tracks
    out = []
    try:
        y_b, h_ana = lane_lines.road_bottom(video)
        use_yolo = (raw_tracks is not None) or llm_backend.is_decision_mode()
        if use_yolo:
            tracks_src = raw_tracks
            if tracks_src is None:
                tracks_src = vehicle_tracks.detect_tracks(video, t0, t1, lane_lines.WIDTH, fps_track=2.0)
            crop = lane_lines._video_crop(video)
            cap = cv2.VideoCapture(video)
            try:
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                t = float(t0) + 0.5 * step
                while t <= float(t1):
                    frame = lane_lines._read(cap, fps, t, crop=crop)
                    if frame is None:
                        t += step
                        continue
                    h, w = frame.shape[:2]
                    dets = []
                    for obs_list in (tracks_src or {}).values():
                        best = min(obs_list, key=lambda o: abs(float(o["t"]) - t), default=None)
                        if best is None or abs(float(best["t"]) - t) > 0.25:
                            continue
                        box = best["box"]
                        bw, bh = box[2] - box[0], box[3] - box[1]
                        if bw < 16.0 or bh < 14.0 or bw > 0.90 * w:
                            continue
                        vtype = vehicle_tracker._COCO_TO_VTYPE.get(int(best.get("cls", 2)), "car")
                        x_m, z_m = vehicle_tracker.project_box_3d(box, w, h, vtype)
                        dets.append({"box": box, "X": x_m, "Z": z_m, "ar": bw / max(bh, 1.0)})
                    near = min(samples, key=lambda r: abs(r["t"] - t), default=None)
                    vp_y = (near or {}).get("vp", [None, None])[1] if near and near.get("vp") else None
                    ev = {"t": round(t, 2), "left": 0, "right": 0}
                    for d in dets:
                        ok = lane_lines.on_ego_road(frame, d["box"], y_b, src_w=w,
                                                    vp_y=None if vp_y is None else vp_y)
                        vl = lane_lines.vehicle_lane(d, ok)
                        if vl and not (ignore_left and vl[0] == "left"):
                            ev[vl[0]] = max(ev[vl[0]], vl[1])
                    out.append(ev)
                    t += step
            finally:
                cap.release()
            return out
        t = float(t0) + 0.5 * step
        while t <= float(t1):
            dets, (w, h), im = vehicle_tracker._detect_with_image(video, t, width=896)
            near = min(samples, key=lambda r: abs(r["t"] - t), default=None)
            vp_y = (near or {}).get("vp", [None, None])[1] if near and near.get("vp") else None
            frame = cv2.resize(im, (lane_lines.WIDTH, int(round(h * lane_lines.WIDTH / float(w))))) if im is not None else None
            ev = {"t": round(t, 2), "left": 0, "right": 0}
            for d in dets:
                ok = frame is not None and lane_lines.on_ego_road(frame, d["box"], y_b, src_w=w,
                                                                  vp_y=None if vp_y is None else vp_y)
                vl = lane_lines.vehicle_lane(d, ok)
                if vl and not (ignore_left and vl[0] == "left"):
                    ev[vl[0]] = max(ev[vl[0]], vl[1])
            out.append(ev)
            t += step
    except Exception as e:
        log("vehicle lane evidence failed: %s" % e)
    return out


def _move_leaving_lanes(prof, k, side):
    """Re-attribute the lanes that leave at section k to `side`: section k and every later one keep their lane counts, and their
    m (lanes missing on the left) is set so that the lanes that stay are on the other side."""
    a, b = prof[k - 1], prof[k]
    gone = a["n"] - b["n"]
    if gone <= 0:
        return
    new_m = a["m"] + gone if side == "left" else a["m"]
    delta = new_m - b["m"]
    for sc in prof[k:]:
        sc["m"] += delta
    lo = min(sc["m"] for sc in prof)
    for sc in prof:
        sc["m"] -= lo


def _clamp_post_branch(prof, k0="d0", k1="d1"):
    """After a highway fork (`branch` on left or right), subsequent sections of the continuing road cannot regrow lanes back
    into the diverging branch's side. Clamp any regrowth and merge resulting identical adjacent sections."""
    bi = next((i for i in range(1, len(prof)) if isinstance(prof[i], dict) and prof[i].get("branch")), None)
    if bi is None:
        return prof
    b = prof[bi]
    side = b["branch"].get("side")
    for sc in prof[bi + 1:]:
        if side == "left":
            if sc["m"] < b["m"]:
                cut = b["m"] - sc["m"]
                sc["m"] = b["m"]
                sc["n"] = max(1, sc["n"] - cut)
        elif side == "right":
            right_lim = b["m"] + b["n"]
            if sc["m"] >= right_lim:
                sc["m"] = max(0, right_lim - 1)
                sc["n"] = 1
            elif sc["m"] + sc["n"] > right_lim:
                sc["n"] = max(1, right_lim - sc["m"])
    i = bi
    while i + 1 < len(prof):
        cur, nxt = prof[i], prof[i + 1]
        if not nxt.get("branch") and cur["n"] == nxt["n"] and cur["m"] == nxt["m"]:
            cur[k1] = nxt[k1]
            prof.pop(i + 1)
        else:
            i += 1
    return prof


def tag_branches(prof, t_v0, v, video, duration, probe=None, time_of=None, fork_side_probe=None, blocked_sides=()):
    """Mark the first place where lanes leave the ego road as a branch when the frames approaching it show lanes going on as
    a road of their own: rising (a flyover or ramp) or, with a stronger cue, flat. Both sides are asked; a comparative
    left-vs-right fork probe, physical road-edge barriers (`blocked_sides`), or a clearly stronger cue on the other side can
    move the leaving lanes to the true branch side — NEVER moving a branch onto a barrier-blocked side.
    time_of(d) -> the video time at which the ego car passed distance d (default: constant speed v from t_v0).
    Returns a note or None."""
    from agents.stages.stage1_perception import llm_backend
    from agents.stages.stage1_perception import road_probes
    custom_probe = probe is not None
    probe = probe or road_probes.branch_evidence
    if fork_side_probe is None and not custom_probe:
        fork_side_probe = road_probes.fork_side
    use_dec = (not custom_probe) and llm_backend.is_decision_mode()
    rise_p = road_probes.RISE_P_DECISION if use_dec else road_probes.RISE_P
    split_p = road_probes.SPLIT_P_DECISION if use_dec else road_probes.SPLIT_P
    for k in range(1, len(prof)):
        a, b = prof[k - 1], prof[k]
        if b["n"] >= a["n"] or (time_of is None and v < 1.0):
            continue
        side = "left" if b["m"] > a["m"] else "right"
        t_b = time_of(b["d0"]) if time_of else t_v0 + b["d0"] / v
        ev, fs = None, None
        if not custom_probe and fork_side_probe is road_probes.fork_side and llm_backend.can_batch_decisions():
            ev, fs = road_probes.branch_probe_batched(video, t_b, duration)
        if ev is None:
            ev = {sd: probe(video, t_b, sd, duration) for sd in ("left", "right")}
            fs = fork_side_probe(video, t_b, duration) if fork_side_probe is not None else None
        other = "right" if side == "left" else "left"
        move_other = False
        # Hard physical invariant: never re-attribute leaving lanes onto a continuous barrier side (`other in blocked_sides`)
        if other not in blocked_sides:
            if fs and fs.get(other, 0.0) >= 0.45 and fs.get(other, 0.0) > fs.get(side, 0.0) + 0.15:
                move_other = True
            elif side in blocked_sides and max(ev[other]) >= rise_p:
                move_other = True
            elif max(ev[other]) >= max(rise_p, split_p) and max(ev[other]) > max(ev[side]) + 0.2:
                move_other = True
        if move_other:
            side = other
            _move_leaving_lanes(prof, k, side)
        p_split, p_rise = ev[side]
        if p_rise >= rise_p:
            b["branch"] = {"side": side, "rise_m": 6.0}
        elif p_split >= split_p or (fs and fs.get(side, 0.0) >= 0.55 and fs.get(side, 0.0) > fs.get("none", 0.0)):
            b["branch"] = {"side": side, "rise_m": 0.0}
        what = ("a branch that climbs" if (b.get("branch") and b["branch"]["rise_m"] > 0) else "a flat branch") if b.get("branch") else "lanes that end"
        fs_txt = (", fork-side L=%.2f/R=%.2f/N=%.2f" % (fs["left"], fs["right"], fs["none"])) if fs else ""
        return "lanes leaving on the %s at %.0f m (video %.1f s): %s (split/rise left %.2f/%.2f, right %.2f/%.2f%s)" % (
            side, b["d0"], t_b, what, ev["left"][0], ev["left"][1], ev["right"][0], ev["right"][1], fs_txt)
    return None


def _travel_fns(scene):
    """(s_ego(t), time_of(d)) of a measured scene: the ego car's travel since the start of the simulated stretch and back."""
    import numpy as np
    from agents.stages.stage1_perception import camera_geom
    s_ego = camera_geom.travel([tuple(x) for x in scene["speeds"]], scene["t_v0"])
    ts = np.arange(scene["t_v0"], scene["t_hi"] + 5.0, 0.05)
    ss = np.array([s_ego(t) for t in ts])
    if ss[-1] > ss[0] + 1.0:
        return s_ego, (lambda d: float(np.interp(d, ss, ts)))
    return s_ego, (lambda d: scene["t_v0"])


MIN_MAP_TRAVEL_M = 30.0      # the lane map needs the ego car to drive along the road; a stopped car keeps the earlier count


FORK_SLOPE = 0.15            # m sideways per m along the road: a car on lanes that leave as a branch pulls away at least this fast
FORK_GENTLE_SLOPE = 0.055    # gentle highway-ramp divergence slope when combined with large net outward shift (>=4m) and elevation/far-outer position
FORK_MIN_SPAN_M = 8.0        # ... over at least this much road
FORK_MIN_TRACKS = 2
FORK_LEFT_M = 1.0            # a car has begun to pull away once it is this much further to the side than at first
FORK_HIGH = 1.2              # ground / size distance of a car that is on a road above the ego car's
FORK_BESIDE_MS = 5.0         # a car that counts as driving on the other road is at least this fast
CLIMB_RATIO = 1.2            # ground / size distance of cars on the branch above which it climbs (flat: about 0.8 .. 1.2)
CLIMB_REL = 1.15             # ... and at least this much above the cars on the ego road (the same ratio on flat ground)


def diverging_tracks(tracks, lane_w):
    """Same-direction tracks that pull away sideways beyond the continuing lanes onto a diverging branch, with their side
    and the distance s_div where divergence starts. Checks both the whole track and contiguous sub-windows (handling cars
    seen before a split that diverge and then run parallel on the branch, and gentle-angle elevated highway ramps); ignores
    ordinary interior lane changes (final |d| < 2.5 * lane_w)."""
    import numpy as np
    out = []
    lw = max(float(lane_w or 3.5), 2.5)
    min_end_d = 2.5 * lw
    for t in tracks:
        if t.get("kind") != "same" or len(t["s"]) < 6:
            continue
        s, d = np.array(t["s"], float), np.array(t["d"], float)
        if s[-1] - s[0] < FORK_MIN_SPAN_M or abs(d.mean()) < 0.5 * lw or abs(d[-1]) < min_end_d:
            continue
        side = 1.0 if d[-1] > 0 else -1.0
        whole_slope = float(np.polyfit(s, d, 1)[0]) * side
        net_shift = float((d[-1] - d[0]) * side)
        elev = float(t.get("elev_ratio") or 0.0)
        if whole_slope >= FORK_SLOPE:
            out.append((t, "left" if side > 0 else "right", float(s[0])))
            continue
        # Gentle highway ramp divergence (e.g. long shallow ramp rising away on the left: slope ~0.07 over 50-90 m,
        # net outward shift >= 4.0 m, ending well outside main carriageway or showing elevation ratio >= 1.15).
        if whole_slope >= FORK_GENTLE_SLOPE and net_shift >= 4.0 and (elev >= 1.15 or abs(d[-1]) >= 4.0 * lw):
            # Split begins where the car first leaves the continuing carriageway (> 3.0 * lw) or mid-ramp
            idx_leave = next((i for i, dv in enumerate(d) if dv * side >= 3.2 * lw), len(s) // 2)
            if idx_leave == 0:                      # it was out there from the start, in a lane of the road that is still one: where it begins to leave
                idx_leave = max(next((i for i, dv in enumerate(d) if (dv - d[0]) * side >= FORK_LEFT_M), 1) - 1, 0)
            out.append((t, "left" if side > 0 else "right", float(s[idx_leave])))
            continue
        # Vehicle already established far outside the continuing carriageway (>= 3.5 * lw) on an elevated ramp
        # climbing above ground level (elev >= 1.15) and still drifting outward (handles sim windows starting mid-ramp).
        if abs(d[-1]) >= 3.5 * lw and elev >= 1.15 and whole_slope >= 0.025 and (s[-1] - s[0]) >= 12.0:
            out.append((t, "left" if side > 0 else "right", float(s[0])))
            continue
        # Track may drive straight before or after the fork transition: look for any sustained outward-diverging segment
        # (>= FORK_MIN_SPAN_M, >= 6 pts, slope >= FORK_SLOPE, net outward shift >= 3.0 m) where the car stays outward.
        best_s = None
        for i in range(0, len(s) - 5):
            for j in range(i + 5, len(s)):
                if s[j] - s[i] < FORK_MIN_SPAN_M:
                    continue
                if (d[j] - d[i]) * side >= 3.0 and np.polyfit(s[i:j + 1], d[i:j + 1], 1)[0] * side >= FORK_SLOPE:
                    # Report where the car reaches the outer edge of the diverging transition (midpoint of ramp)
                    best_s = float(0.5 * (s[i] + s[j]))
                    break
            if best_s is not None:
                break
        if best_s is not None:
            out.append((t, "left" if side > 0 else "right", best_s))
    return out


def on_a_higher_road(tracks, lane_w, side):
    """Same-direction cars that drive beyond the lanes of the ego road on that side, on ground that is higher: they are past the split, and
    need not pull away any more."""
    import numpy as np
    sign, far = (1.0 if side == "left" else -1.0), 3.5 * max(float(lane_w or 3.5), 2.5)
    return [t for t in tracks if t.get("kind") == "same" and len(t["s"]) >= 6 and (t.get("elev_ratio") or 0.0) >= FORK_HIGH
            and min(sign * float(v) for v in t["d"]) >= far and t.get("t")
            and float(t["s"][-1]) - float(t["s"][0]) >= max(FORK_MIN_SPAN_M, FORK_BESIDE_MS * (float(t["t"][-1]) - float(t["t"][0])))]


def fork_from_tracks(tracks, lane_w):
    """A fork seen in the traffic itself: FORK_MIN_TRACKS or more cars on one side, at least one of which pulls away from the ego road; the
    others do so too or already drive on the other road, above this one. The split is where the cars began diverging (median). Returns
    {"side", "s_split", "ids"} or None."""
    import numpy as np
    div = diverging_tracks(tracks, lane_w)
    for side in ("left", "right"):
        ts = [(t, s_div) for t, sd, s_div in div if sd == side]
        ids = [t["id"] for t, _ in ts]
        if ts:
            ids += [t["id"] for t in on_a_higher_road(tracks, lane_w, side) if t["id"] not in ids]
        if len(ids) >= FORK_MIN_TRACKS:
            return {"side": side, "s_split": float(np.median([s_div for _, s_div in ts])), "ids": ids}
    return None


def branch_climbs(tracks, side, beyond_m, ids=()):
    """Whether the lanes that leave on `side` climb: the cars pulling away on the branch (`ids`, when >= 2 have an
    elevation ratio) or beyond the lanes that stay (|d| > beyond_m on that side) measure further by where their wheels
    are than by their size (vehicle_tracks.elevation_ratio), median at least CLIMB_RATIO and CLIMB_REL above ego-road
    cars. (climbs, median ratio, number of cars)."""
    import numpy as np
    sign = 1.0 if side == "left" else -1.0
    id_set = set(ids or ())
    cars = [t for t in tracks if t.get("elev_ratio") and t.get("kind") == "same"]
    rs_ids = [t["elev_ratio"] for t in cars if t.get("id") in id_set]
    if len(rs_ids) >= 2:
        # Prefer the confirmed diverging branch tracks directly so nearby flat main-road cars do not dilute their ratio.
        rs = rs_ids
        base = [t["elev_ratio"] for t in cars if t.get("id") not in id_set]
    else:
        rs = [t["elev_ratio"] for t in cars if (float(np.median(t["d"])) * sign > beyond_m or t.get("id") in id_set)]
        base = [t["elev_ratio"] for t in cars if (float(np.median(t["d"])) * sign <= beyond_m and t.get("id") not in id_set)]
    if len(rs) < 2:
        return False, None, len(rs)
    med = float(np.median(rs))
    has_base = len(base) >= 3
    ref = float(np.median(base)) if has_base else 1.0        # the ratio on flat ground in this video (car mix, calibration)
    # Relative rise over the video's flat-ground baseline cancels systematic cam.H scale bias
    # (e.g. cam.H calibrated 15% low scales both flat cars and climbing ramp cars proportionally).
    climbs = (
        (med >= CLIMB_RATIO and med >= CLIMB_REL * ref)
        or (has_base and ref > 0.5 and med >= 1.08 and (med / ref) >= 1.25)
    )
    return climbs, med, len(rs)


def lanes_before_split(prof, k, fork, tracks, lane_w, ego_j):
    """Widen the road in front of the split (section k - 1) on the side of the fork until the cars that leave have a lane there: the outer
    lanes of a wide road are often not seen on the ground. Returns the ego lane, counted from the left."""
    import numpy as np
    a, left = prof[k - 1], fork["side"] == "left"
    beside = ego_j - a["m"] if left else a["m"] + a["n"] - 1 - ego_j           # lanes there are on that side
    need = beside
    for t in tracks:
        if t.get("id") in (fork.get("ids") or []) and t.get("s") and t.get("d"):
            d = [abs(float(v)) for s, v in zip(t["s"], t["d"]) if float(s) < a["d1"]]
            if len(d) >= 5 and float(t["s"][0]) < a["d1"] - 10.0:
                need = max(need, int(round(float(np.median(d)) / max(float(lane_w or 3.5), 2.5))))
    from agents.stages.stage1_perception import lane_profile
    grow = min(need - beside, lane_profile.MAX_LANES - a["n"])
    if grow <= 0:
        return ego_j
    a["n"] += grow
    if left:                                        # the lanes are counted from the left
        for sc in prof[k:]:
            sc["m"] += grow
        ego_j += grow
    return ego_j


def apply_fork(prof, fork, tracks, lane_w, ego_j=None, base_lanes=None, branch_probe=None, video=None, duration=None, time_of=None):
    """Put a fork seen in the traffic into the lane profile: the place where lanes leave on the fork's side moves to the measured
    split, those lanes become a branch, climbing when the cars on it (or the VLM rise probe) show it. When `prof` has no
    existing lane-count drop (e.g. constant width or empty), synthesize a 2-section fork directly from the diverging tracks so
    confirmed diverging traffic always produces a diverging road. Returns a note, or None when `fork` is unusable."""
    import numpy as np
    from agents.stages.stage1_perception import lane_profile
    from agents.stages.stage1_perception import road_probes
    side = fork["side"]
    drops = [k for k in range(1, len(prof)) if prof[k]["n"] < prof[k - 1]["n"]]
    if drops:
        k = min(drops, key=lambda i: abs(prof[i]["d0"] - fork["s_split"]))
        a, b = prof[k - 1], prof[k]
        if (side == "left") != (b["m"] > a["m"]):
            _move_leaving_lanes(prof, k, side)
        # Collapse a short (<= 35 m) same-side staircase step immediately before the split (common when the
        # outer lane leaves the camera FOV shortly before the gore) so all departing lanes branch together.
        while k >= 2:
            prev, cur, nxt = prof[k - 2], prof[k - 1], prof[k]
            prev_drop_side = (cur["m"] > prev["m"]) if side == "left" else (cur["m"] + cur["n"] < prev["m"] + prev["n"])
            if cur["n"] < prev["n"] and prev_drop_side and cur.get("d0") is not None and nxt.get("d0") is not None and (nxt["d0"] - cur["d0"]) <= 35.0:
                prev["d1"] = nxt["d0"]
                prof.pop(k - 1)
                k -= 1
                a, b = prof[k - 1], prof[k]
            else:
                break
        lo = (a["d0"] if a["d0"] is not None else 0.0) + 15.0
        hi = (b["d1"] - 15.0) if b["d1"] is not None else fork["s_split"]
        new_s = min(max(fork["s_split"], lo), max(hi, lo))
        a["d1"] = b["d0"] = round(new_s, 2)
        # Ensure the continuing carriageway after the split keeps every lane actively occupied by non-fork
        # same-direction traffic between ego and the diverging branch (prevents a temporary traffic-occlusion dip
        # in the BEV lane map from shrinking a 3-lane highway to 2 lanes).
        sign_f = 1.0 if side == "left" else -1.0
        fork_id_set = set(fork.get("ids") or [])
        fork_ds = [float(np.median(t["d"])) * sign_f for t in tracks if t.get("id") in fork_id_set and t.get("d")]
        if fork_ds and b["n"] < lane_profile.MAX_LANES - 1:
            min_fork_d = min(fork_ds)
            occ_ds = [
                float(np.median(t["d"])) * sign_f for t in tracks
                if t.get("kind") == "same" and t.get("id") not in fork_id_set and t.get("d") and t.get("s")
                and float(np.median(t["s"])) >= new_s
                and 1.5 * lane_w <= float(np.median(t["d"])) * sign_f <= min_fork_d - 1.5 * lane_w
            ]
            if len(occ_ds) >= 3:
                need_stay = min(1 + int(round(float(np.percentile(occ_ds, 75)) / max(lane_w, 2.5))), lane_profile.MAX_LANES - 1)
                has_tail_drop = any(not sc_t.get("branch") and sc_t["n"] < need_stay for sc_t in prof[k + 1:])
                if need_stay > b["n"]:
                    grow = need_stay - b["n"]
                    n_leave_cur = max(a["n"] - b["n"], 1)
                    b["n"] = need_stay
                    a["n"] = min(lane_profile.MAX_LANES, max(a["n"], b["n"] + n_leave_cur))
                    if side == "left":
                        b["m"] = a["m"] + max(a["n"] - b["n"], 1)
                    if ego_j is not None:
                        ego_j += grow
                elif has_tail_drop and b["n"] > need_stay:
                    # Transition gore temporarily widened b above the true continuing lane count before an occlusion dip:
                    # settle the entire continuing carriageway onto `need_stay` lanes so there is no phantom 4->2 drop.
                    n_leave_cur = max(a["n"] - b["n"], 1)
                    shrink = b["n"] - need_stay
                    b["n"] = need_stay
                    a["n"] = min(lane_profile.MAX_LANES, need_stay + n_leave_cur)
                    if side == "left":
                        b["m"] = a["m"] + n_leave_cur
                    if ego_j is not None:
                        ego_j = max(0, ego_j - shrink)
                # Always protect confirmed occupied continuing lanes across ALL trailing post-branch sections
                # so temporary traffic occlusion / gore oscillations never create a spurious 3->4->2 drop after the split.
                for sc_tail in prof[k + 1:]:
                    if not sc_tail.get("branch") and (sc_tail["n"] < need_stay or has_tail_drop):
                        sc_tail["n"] = need_stay
                        sc_tail["m"] = b["m"]
        if ego_j is None:
            ego_j = b["m"] + b["n"] - 1                                  # unknown: assume the right-most lane
        if k == 1:
            ego_j = lanes_before_split(prof, k, fork, tracks, lane_w, ego_j)
    else:
        if base_lanes is None:
            return None
        stay_n = max(1, min(int(base_lanes), lane_profile.MAX_LANES - 1))
        div_tracks = [t for t in tracks if t.get("id") in set(fork.get("ids") or []) and t.get("d")]
        d_spread = (max(abs(float(np.median(t["d"]))) for t in div_tracks) - min(abs(float(np.median(t["d"]))) for t in div_tracks)) if len(div_tracks) >= 2 else 0.0
        n_leave = max(1, min(2 if len(div_tracks) >= 2 and d_spread >= 0.7 * max(lane_w, 2.5) else 1, lane_profile.MAX_LANES - stay_n))
        if len(div_tracks) >= 3 and stay_n + 2 <= lane_profile.MAX_LANES:
            n_leave = max(n_leave, 2)
        new_s = round(max(float(fork["s_split"]), 25.0), 2)
        if side == "left":
            prof[:] = [
                {"d0": None, "d1": new_s, "n": stay_n + n_leave, "m": 0},
                {"d0": new_s, "d1": None, "n": stay_n, "m": n_leave},
            ]
        else:
            prof[:] = [
                {"d0": None, "d1": new_s, "n": stay_n + n_leave, "m": 0},
                {"d0": new_s, "d1": None, "n": stay_n, "m": 0},
            ]
        b = prof[1]
        if ego_j is None:
            ego_j = b["m"] + b["n"] - 1
    # lanes that stay beside the ego car on the fork's side: past them (in the video's lane widths) the cars are on the branch
    stay = (ego_j - b["m"]) if side == "left" else (b["m"] + b["n"] - 1 - ego_j)
    beyond = (max(stay, 0) + 0.5) * lane_w
    climbs, med, n = branch_climbs(tracks, side, beyond, fork["ids"])
    if not climbs and (n < 2 or (med is not None and med >= 1.12)) and video and duration and time_of is not None:
        from agents.stages.stage1_perception import llm_backend as _lb
        probe = branch_probe or road_probes.branch_evidence
        rise_thr = road_probes.RISE_P_DECISION if (branch_probe is None and _lb.is_decision_mode()) else road_probes.RISE_P
        _, p_rise = probe(video, time_of(new_s), side, duration)
        if p_rise >= rise_thr:
            climbs = True
    b["branch"] = {"side": side, "rise_m": 6.0 if climbs else 0.0}
    return "fork seen in the traffic: %d cars pull away on the %s from %.0f m; %s (ground/size distance %s over %d cars)" % (
        len(fork["ids"]), side, new_s, "the branch climbs" if climbs else "level branch", "-" if med is None else "%.2f" % med, n)


def _ego_lane_in_section(sec0, left0, right0, spec):
    """Pick ego's lane offset j within sec0 (0 = leftmost in sec0 .. sec0['n']-1 = rightmost), anchoring to an outer edge
    when zero lanes are measured on that side so ego never drifts inward leaving a phantom lane beside a barrier."""
    if not left0 and not right0:
        return None
    l_med = left0[len(left0) // 2] if left0 else None
    r_med = right0[len(right0) // 2] if right0 else None
    ego_lane = (spec.get("ego") or {}).get("lane")
    road_sp = spec.get("road") or {}
    if (r_med is not None and r_med < 0.5) or (ego_lane == "right" and road_sp.get("edge_right") == "barrier" and (r_med is None or r_med < 1.0)):
        if l_med is None or l_med >= 0.5 or sec0["n"] == 1:
            return sec0["n"] - 1
    if (l_med is not None and l_med < 0.5) and (r_med is not None and r_med >= 0.5):
        return 0
    if ego_lane == "left" and road_sp.get("edge_left") == "barrier" and (l_med is None or l_med < 1.0):
        return 0
    if l_med is not None:
        return min(int(round(l_med)), sec0["n"] - 1)
    return max(0, sec0["n"] - 1 - int(round(r_med)))


def lane_profile_from_map(spec, scene, video, duration, branch_probe=None, log_fn=log):
    """Lane profile from the bird's-eye lane map (a count every few metres along the road): smoothed into sections directly in
    metres, the side of every change from where lanes left, branches tagged like in add_lane_profile. Returns True when the map
    gave a usable count."""
    from agents.stages.stage1_perception import lane_profile
    from agents.stages.stage1_perception import lane_lines
    road = spec["road"]
    s_ego, time_of = _travel_fns(scene)
    if s_ego(scene["t_hi"]) < MIN_MAP_TRAVEL_M:
        spec.setdefault("notes", []).append("lane map not used: the ego car covers only %.0f m (a stopped car sees one stretch)" % (
            s_ego(scene["t_hi"])))
        return False
    measured = [x for x in scene["lane_samples"] if x.get("probs")]
    segs = lane_profile.segment_counts(measured, switch_cost=4.0, min_dur_s=20.0)          # "t" is metres here
    if not segs:
        return False
    t_v0, T = sim_window(spec)
    need = 2 if any(a["relation"] == "beside" for a in spec["actors"]) else 1
    bounds = lane_profile.boundary_times(segs, measured)
    blocked = tuple(sd for sd, key in (("left", "edge_left"), ("right", "edge_right")) if road.get(key) == "barrier")
    sides = [lane_lines.change_side(measured, a["t1"], b["t0"], span=15.0,
                                    seg_before=(a["t0"], a["t1"]), seg_after=(b["t0"], b["t1"]), blocked_sides=blocked)
             for a, b in zip(segs, segs[1:])]
    prof = lane_profile.build_profile(segs, bounds, sides, 0.0, 1.0)
    d_ev = s_ego(t_v0 + T)
    left0 = sorted(x["lanes_left"] for x in measured if x["t"] <= 30.0)       # the very start is barely seen yet
    right0 = sorted(x["lanes_right"] for x in measured if x["t"] <= 30.0 and x.get("lanes_right") is not None)
    s_last = max(x["t"] for x in measured)
    if len(prof) > 1 and prof[0]["d1"] is not None and prof[0]["d1"] < 25.0:
        prof[1]["d0"] = None                                         # a start stretch barely seen in near-field FOV: not used
        prof.pop(0)
        lo_m = min(sc["m"] for sc in prof)
        for sc in prof:
            sc["m"] -= lo_m
    if len(prof) > 1 and prof[-1]["d0"] is not None and s_last - prof[-1]["d0"] < 25.0:
        prof[-2]["d1"] = None                                        # a last change the map barely saw: not used
        prof.pop()
    only = prof[0]["n"] if len(prof) == 1 else None
    if len(prof) < 2:
        prof = []
    lane_w = next((x["lane_w"] for x in measured if x.get("lane_w")), 3.5)
    fork = fork_from_tracks(scene.get("tracks") or [], lane_w)
    if not prof and fork:
        n_base = max(only or next((sg["n"] for sg in segs if sg["t1"] >= d_ev), segs[-1]["n"]), need)
        bnote = apply_fork(prof, fork, scene["tracks"], lane_w, base_lanes=n_base,
                           branch_probe=branch_probe, video=video, duration=duration, time_of=time_of)
        if bnote and len(prof) >= 2:
            spec.setdefault("notes", []).append(bnote)
            log_fn(bnote)
            sec_ev = lane_profile.section_at(prof, d_ev)
            road["lane_profile"] = prof
            road["lanes_per_direction"] = max(sec_ev["n"], need)
            sec0 = lane_profile.section_at(prof, 0.0)
            if fork["side"] == "left":
                spec["ego"]["lane_index"] = sec0["m"] + sec0["n"] - 1 if spec["ego"]["lane"] == "right" else sec0["m"] + max(sec0["n"] - sec_ev["n"], 0)
            else:
                spec["ego"]["lane_index"] = sec0["m"] + (sec_ev["n"] - 1 if spec["ego"]["lane"] == "right" else 0)
            txt = ", ".join("%d lanes%s" % (sc["n"], "" if sc["d0"] is None else " from %.0f m" % sc["d0"]) for sc in prof)
            spec.setdefault("notes", []).append("lane map (with traffic fork): %s" % txt)
            log_fn("lane map (with traffic fork): " + txt)
            return True
    if not prof:
        n = only or next((sg["n"] for sg in segs if sg["t1"] >= d_ev), segs[-1]["n"])
        road["lanes_per_direction"] = max(n, need)
        road["lane_profile"] = None
        j_flat = _ego_lane_in_section({"n": road["lanes_per_direction"], "m": 0}, left0, right0, spec)
        if j_flat is not None:
            spec["ego"]["lane_index"] = j_flat
        spec.setdefault("notes", []).append("lane map: %d lanes along the simulated stretch" % road["lanes_per_direction"])
        return True
    def _ensure_min_lanes(sec, req):
        if sec["n"] < req:
            grow = req - sec["n"]
            if sec["m"] > 0:
                shift = min(grow, sec["m"])
                sec["m"] -= shift
            sec["n"] = req

    sec_ev = lane_profile.section_at(prof, d_ev)
    _ensure_min_lanes(sec_ev, need)
    sec0_ = lane_profile.section_at(prof, 0.0) if prof else None
    j0 = _ego_lane_in_section(sec0_, left0, right0, spec) if sec0_ else None
    ego_j = (sec0_["m"] + j0) if (j0 is not None and sec0_) else None
    bnote = apply_fork(prof, fork, scene["tracks"], lane_w, ego_j,
                       base_lanes=max(sec_ev["n"], need), branch_probe=branch_probe,
                       video=video, duration=duration, time_of=time_of) if fork and len(prof) > 1 else None
    if bnote is None:                                                            # else ask the vision model
        bnote = tag_branches(prof, t_v0, 0.0, video, duration, branch_probe, time_of=time_of, blocked_sides=blocked)
    _clamp_post_branch(prof)
    sec_ev = lane_profile.section_at(prof, d_ev)
    _ensure_min_lanes(sec_ev, need)
    if bnote:
        spec.setdefault("notes", []).append(bnote)
        log_fn(bnote)
    road["lane_profile"] = prof
    road["lanes_per_direction"] = sec_ev["n"]
    sec0 = lane_profile.section_at(prof, 0.0)
    j = _ego_lane_in_section(sec0, left0, right0, spec)
    spec["ego"]["lane_index"] = None if j is None else sec0["m"] + j
    txt = ", ".join("%d lanes%s" % (sc["n"], "" if sc["d0"] is None else " from %.0f m" % sc["d0"]) for sc in prof)
    spec.setdefault("notes", []).append("lane map: %s (changes on the %s); ego lane %s from the left at the start" % (
        txt, "/".join(sides) or "-", "?" if j is None else j + 1))
    log_fn("lane map: " + txt)
    return True


SIDEWAYS = 0.27              # tangent of the angle (15 deg) between camera and road from which lanes far to one side are not trusted
FRAME_LANES = "ABCDEF"       # the answers of road_probes: 1 .. 5 lanes, 6 or more


AHEAD_WINDOWS = 4            # a count from fewer windows is not used


def lanes_seen_ahead(lane_rows, cam):
    """{"lanes", "lanes_left", "windows", "p"} from the windows in which the camera looked along the road, for a video in which it mostly does not.
    None when there are too few, or they do not agree."""
    vx_ahead = lambda r: abs(float(r["vp"][0]) - 0.5 * cam.w) / cam.f <= SIDEWAYS
    if abs(cam.vx - 0.5 * cam.w) / cam.f <= SIDEWAYS:
        return None
    rows = [r for r in lane_rows if r.get("vp") and r.get("probs") and r.get("lanes_left") is not None and vx_ahead(r)]
    if len(rows) < AHEAD_WINDOWS:
        return None
    p = {k: sum(float(r["probs"].get(k, 0.0)) for r in rows) / len(rows) for k in rows[0]["probs"]}
    best = max(p, key=p.get)
    if p[best] < 0.45:
        return None
    return {"lanes": int(best), "lanes_left": round(sum(float(r["lanes_left"]) for r in rows) / len(rows), 2), "windows": len(rows),
            "p": round(p[best], 2)}


def doubt_lane_count(spec, scene, seen, traffic=None, turns=False):
    """Check the lane count measured on the road against what a look at whole frames says (`seen`: lanes, lane_probs). When the
    measurement contradicts itself or was made by a camera that looks to the side, and the frames say something else, their count is
    used. `traffic`: the cars those frames show in the lanes left and right of the ego car. `turns`: the car leaves its road
    on the way, what was counted there belongs to other roads. Every doubt goes into road.unknown. Returns
    whether the count of the frames was used."""
    road, ego = spec["road"], spec["ego"]
    if (scene.get("paint") or {}).get("split"):                  # counted on the painted lines themselves
        return False
    counts = [sc["n"] for sc in road.get("lane_profile") or []] or [road["lanes_per_direction"]]
    steps = [b - a for a, b in zip(counts, counts[1:])]
    cam = scene.get("camera") or {}
    why = []
    if cam.get("f") and abs(cam["vx"] - 0.5 * cam["w"]) / cam["f"] > SIDEWAYS:
        why.append("the camera looks to the side")
    if turns:
        why.append("the car leaves its road on the way")
    if steps and max(steps) >= 2 and min(steps) <= -2:
        why.append("the count goes up and down")
    probs = (seen or {}).get("lane_probs") or {}
    near = lambda n: sum(float(probs.get(FRAME_LANES[q - 1], 0.0)) for q in (n - 1, n, n + 1) if 1 <= q <= 6)
    usual = sorted(counts)[len(counts) // 2]                     # a road may well be wider for a stretch, unless the count is in doubt
    differs = bool(probs) and near(min(max(counts) if why else usual, 6)) < 0.25
    if not why and not differs:
        return False
    text = "number of lanes: %s measured" % (str(counts[0]) if len(set(counts)) == 1 else "%d to %d" % (min(counts), max(counts)))
    if why:
        text += ", but " + " and ".join(why)
    ahead = scene.get("lanes_ahead")
    if ahead and why:
        n = int(ahead["lanes"])
        road["lane_profile"], road["lanes_per_direction"] = None, n
        ego["lane_index"] = max(0, min(int(round(ahead["lanes_left"])), n - 1))
        ego["lane"] = "right" if ego["lane_index"] == n - 1 else "left"
        text += "; built with %d, as counted in the %d moments in which it looks ahead" % (n, ahead["windows"])
        road.setdefault("unknown", []).append(text)
        spec.setdefault("notes", []).append(text)
        log(text)
        return True
    n = int((seen or {}).get("lanes") or 0)
    use = bool(why and differs and n) and float(probs.get(FRAME_LANES[min(n, 6) - 1], 0.0)) >= 0.4
    if use:
        road["lane_profile"], road["lanes_per_direction"] = None, n
        tr = traffic or {}
        left, right = int(tr.get("left_lane") or 0) > 0, int(tr.get("right_lane") or 0) > 0
        ego["lane_index"] = n // 2 if left and right and n >= 3 else (n - 1 if ego.get("lane") == "right" else 0)
        text += "; built with %d, as whole frames show" % n
    elif differs:
        text += "; whole frames show %d" % n
    road.setdefault("unknown", []).append(text)
    spec.setdefault("notes", []).append(text)
    log(text)
    return use


RAMP_CLIMB_M = 6.0           # how far a ramp is assumed to climb when the road was measured to go uphill
RAMP_LEN_M = 150.0


def apply_paint(spec, scene):
    """Lane changes of the ego car and a split of the road, as the painted lines show them (paint_map). Where they say something, they
    replace the lane profile, which comes from counts that are blurred by exactly these two things."""
    import numpy as np
    paint = scene.get("paint") or {}
    changes, split = paint.get("lane_changes") or [], paint.get("split")
    road, ego = spec["road"], spec["ego"]
    if not changes and not split:
        return
    notes = []
    off = paint.get("offset") or {}
    if changes:
        ego["lane_changes"] = [{"at_m": c["s"], "lanes": c["lanes"]} for c in changes]
        notes.append("ego car changes lanes: " + ", ".join("%d to the %s at %.0f m" % (abs(c["lanes"]), "left" if c["lanes"] > 0 else "right", c["s"]) for c in changes))
        # the measured path contains the lane changes. The road does not: take them out, and measure the others from the road too
        e0 = float(np.interp(0.0, off["s"], off["e"]))
        e = lambda s: float(np.interp(s, off["s"], off["e"])) - e0
        line = road.get("centerline")
        if line:
            p = np.asarray(line, float)
            h = np.arctan2(np.gradient(p[:, 1]), np.gradient(p[:, 0]))
            s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
            shift = np.array([e(v) for v in s])
            p = _steady(np.c_[p[:, 0] + shift * np.sin(h), p[:, 1] - shift * np.cos(h)])
            road["centerline"] = [[round(float(a), 3), round(float(b), 3)] for a, b in p]
        for tr in scene.get("tracks") or []:
            if tr.get("d"):
                tr["d"] = [round(float(d) + e(float(s)), 2) for d, s in zip(tr["d"], tr["s"])]
            for f in tr.get("frames") or []:                         # ... and the detections it came from
                f["d"] = round(float(f["d"]) + e(float(f["s"])), 3)
    if split and split.get("lanes_left") and split.get("lanes_right"):
        left, right = split["lanes_left"], split["lanes_right"]
        other = "right" if split["ego_side"] == "left" else "left"
        n, m = (left, 0) if other == "right" else (right, left)
        road["lane_profile"] = [{"d0": None, "d1": split["s"], "n": left + right, "m": 0},
                                {"d0": split["s"], "d1": None, "n": n, "m": m, "branch": {"side": other, "rise_m": 0.0}}]
        road["lanes_per_direction"] = left + right
        moved = -sum(c["lanes"] for c in changes)                    # + = to the right
        first = left if other == "left" else left - 1                # it ends on the lane beside the nose
        ego["lane_index"] = min(max(first - moved, 0), left + right - 1)
        notes.append("the road splits at %.0f m: %d lane(s) go left, %d right, the ego car goes %s" % (split["s"], left, right, split["ego_side"]))
    for n_ in notes:
        spec.setdefault("notes", []).append("painted lines: " + n_)
        log("painted lines: " + n_)


def _steady(p, sigma_m=20.0):
    """The same line without short bends: what is left of a lane change that was taken out is no curve of the road."""
    import numpy as np
    ds = np.hypot(*np.diff(p, axis=0).T)
    s = np.r_[0.0, np.cumsum(ds)]
    h = np.unwrap(np.arctan2(np.diff(p[:, 1]), np.diff(p[:, 0])))
    mid = 0.5 * (s[1:] + s[:-1])
    n = int(3.0 * sigma_m)
    grid = np.arange(-n, s[-1] + n + 1.0, 1.0)
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma_m) ** 2)
    g = np.interp(grid, mid, h)                                  # the ends go on straight
    h = np.interp(mid, grid[n:-n], np.convolve(g, k / k.sum(), mode="valid"))
    return p[0] + np.r_[np.zeros((1, 2)), np.cumsum(np.c_[ds * np.cos(h), ds * np.sin(h)], axis=0)]


def climb_the_ramp(spec, scene):
    """The way of the ego car was measured to go uphill, and it took the narrower road of a split: the ramp climbs, not the main road."""
    road, split = spec["road"], (scene.get("paint") or {}).get("split")
    ep, prof = road.get("elevation_profile"), road.get("lane_profile") or []
    if not split or not ep or ep[-1][1] < 1.0 or len(prof) != 2 or not prof[1].get("branch") or 2 * prof[1]["n"] >= prof[0]["n"]:
        return
    s0 = split["s"]
    prof[1]["branch"]["rise_m"] = -RAMP_CLIMB_M
    road["elevation_profile"] = [[0.0, 0.0], [round(s0, 1), 0.0], [round(s0 + RAMP_LEN_M, 1), RAMP_CLIMB_M], [round(s0 + 2.0 * RAMP_LEN_M, 1), RAMP_CLIMB_M]]
    spec.setdefault("notes", []).append("the ramp climbs %.0f m (assumed height): the way was measured to go uphill" % RAMP_CLIMB_M)


def add_lane_profile(spec, video, duration, t_crash=None, samples=None, step=0.5, log_fn=log, branch_probe=None, caps=None, raw_tracks=None, ignore_left=False):
    """Lane count along the simulated stretch of road (straight roads), from the lane-line and road-surface detector
    (agents/lane_lines.py): the count is measured every `step` seconds, smoothed into sections, the side of every change is
    where the road got narrower or wider, and the times become distances driven by the simulated ego car.
    Sets spec.road.lane_profile (or None), spec.road.lanes_per_direction (count at the event) and spec.ego.lane_index.
    Returns the samples so that the caller can store them."""
    from agents.stages.stage1_perception import lane_profile
    from agents.stages.stage1_perception import lane_lines
    road = spec["road"]
    if scene_spec.at_junction(road):
        return samples
    t_v0, T = sim_window(spec)
    ev_m = spec.get("event") or {}
    ego_hit_moving = (ev_m.get("type") == "collision" and ev_m.get("with", "ego") == "ego" and not ev_m.get("actor2_id") and spec["ego"].get("behavior") != "stopped")
    # Keep tracking up to +2.5 s past t_crash so converging_cutin_track sees the full impact window even if coarse
    # t_crash is slightly early, while capping BEV lane accumulation at +1.2 s so post-crash swerves don't distort lanes.
    post_pad = 1.5 if ego_hit_moving else 5.0
    t_lo, t_hi = max(t_v0 - 0.5, 0.0), min(max(duration - 0.1, 0.0), t_v0 + T + post_pad)
    if samples is None:
        samples = lane_lines.lane_timeline(video, t_lo, t_hi, step=step)
        lane_lines.apply_vehicle_evidence(samples, vehicle_lane_evidence(video, t_lo, t_hi, samples, raw_tracks=raw_tracks, ignore_left=ignore_left))
    measured = [s for s in samples if s.get("probs")]
    segs = lane_profile.segment_counts(measured)
    if not segs:
        road["lane_profile"] = None
        spec.setdefault("notes", []).append("lane count: no usable lane measurement (%d windows)" % len(samples))
        return samples
    t_ev = t_v0 + T if t_crash is None else float(t_crash)
    at_ev = next((sg for sg in segs if sg["t1"] >= t_ev), segs[-1])
    need = 2 if any(a["relation"] == "beside" for a in spec["actors"]) else 1
    v = 0.0 if spec["ego"]["behavior"] == "stopped" else float(spec["ego"]["speed_kmh"]) / 3.6
    bounds = lane_profile.boundary_times(segs, measured)
    blocked = tuple(sd for sd, key in (("left", "edge_left"), ("right", "edge_right")) if road.get(key) == "barrier")
    sides = [lane_lines.change_side(measured, a["t1"], b["t0"],
                                    seg_before=(a["t0"], a["t1"]), seg_after=(b["t0"], b["t1"]), blocked_sides=blocked)
             for a, b in zip(segs, segs[1:])]
    prof = lane_profile.build_profile(segs, bounds, sides, t_v0, v)
    if not prof:
        road["lanes_per_direction"] = max(at_ev["n"], need)
        road["lane_profile"] = None
        spec.setdefault("notes", []).append("lane count from %d windows: %d (no change on the simulated stretch)" % (
            len(measured), road["lanes_per_direction"]))
        return samples
    sec_ev = lane_profile.section_at(prof, v * T)
    if sec_ev["n"] < need:                                    # the merging car needs a lane beside the ego car
        sec_ev["n"] = need
    bnote = tag_branches(prof, t_v0, v, video, duration, branch_probe, blocked_sides=blocked)
    _clamp_post_branch(prof)
    sec_ev = lane_profile.section_at(prof, v * T)
    if sec_ev["n"] < need:
        sec_ev["n"] = need
    if bnote:
        spec.setdefault("notes", []).append(bnote)
        log_fn(bnote)
    road["lane_profile"] = prof
    road["lanes_per_direction"] = sec_ev["n"]
    sec0 = lane_profile.section_at(prof, 0.0)
    left = sorted(s["lanes_left"] for s in measured if s.get("lanes_left") is not None and t_v0 <= s["t"] <= t_v0 + 1.5)
    j = min(int(round(left[len(left) // 2])), sec0["n"] - 1) if left else None
    spec["ego"]["lane_index"] = None if j is None else sec0["m"] + j
    txt = ", ".join("%d lanes%s" % (sc["n"], "" if sc["d0"] is None else " from %.0f m" % sc["d0"]) for sc in prof)
    spec.setdefault("notes", []).append("lane profile from %d windows: %s (changes on the %s); ego lane %s from the left at the start" % (
        len(measured), txt, "/".join(sides) or "-", "?" if j is None else j + 1))
    log_fn("lane profile: " + txt)
    return samples


# ----------------------------------------------------------------------------------------- phase 1 stage steps

def estimate_environment(st):
    """Time of day, weather and sun direction from the frames."""
    from agents.stages.stage1_perception import road_probes
    env_est = road_probes.estimate_environment(st.video, st.dur)
    if env_est:
        if isinstance(st.summary, dict) and st.summary.get("sun_direction"):
            env_est["sun_direction"] = st.summary["sun_direction"]
        st.spec["environment"] = env_est
        st.spec.setdefault("notes", []).append("environment from frames: %s, %s" % (env_est["time_of_day"], env_est["weather"]))


def fit_curve(st):
    """Road curvature of a straight-road scene."""
    ts = time.time()
    st.spec = add_curve(st.spec, st.video, st.dur, st.t_crash, st.caps, curve_dir=st.curve_dir_cached)
    st.t_stages["curve"] = time.time() - ts


def fallback_lane_profile(st):
    """No tracker / lane model: lane count from the per-window detector."""
    ts = time.time()
    ignore_left_ev = bool(float(st.yellow_px or 0.0) >= 0.10 and st.spec["ego"].get("lane") == "left")
    lane_samples = add_lane_profile(st.spec, st.video, st.dur, t_crash=st.t_crash,
                                    samples=_cached(st.out, "lane_timeline.json", st.reuse), caps=st.caps,
                                    raw_tracks=st.active_raw, ignore_left=ignore_left_ev)
    if lane_samples:
        _save(lane_samples, os.path.join(st.out, "lane_timeline.json"))
    st.t_stages["lane_profile"] = time.time() - ts
