"""
Helpers of the implant step: place one actor on the map. Each returns the actor's motion plan (spec_p), or DROP when the
actor does not fit (it is then left out, as before).
"""
from agents.stages.stage4_imprint.road_frame import lane_offset
from agents.stages.stage4_imprint.vehicle_types import VEHICLE_HALF_LEN
from agents.stages.stage4_imprint.constants import CAR_LEN
from agents.stages.stage4_imprint.context import DROP
from agents.stages.stage4_imprint.junction import place_crossing, place_turning, route, way_from
from agents.stages.stage4_imprint.kinematics import _ego_travel

WALL_CLEAR_M = 1.5          # a crossing car starts this much further in when a wall stands behind it


def place_pedestrian(ctx, a, vid, is_ev, v_a, beh, lane_k):
    """A pedestrian crossing the ego path ahead of the ego car."""
    agents = ctx.agents
    agg_dt = ctx.case.agg_dt
    ego = ctx.case.ego
    event = ctx.case.event
    lane_idx = ctx.lane_idx
    road = ctx.road
    s_ego = ctx.s_ego
    T = ctx.case.T
    v_e = ctx.case.v_e

    spec_p = None
    # crosses the ego path ahead of the ego car, from the side given by the relation
    side = 1.0 if a["relation"] != "cross_right" else -1.0
    ped_dist = a["distance_m"]
    if is_ev and agg_dt is not None and agg_dt < 0.0 and ego["behavior"] == "cruise" and v_e > 1.0:
        min_walk_t = (road.L * road.W + 1.5) / 1.4
        ped_dist = max(ped_dist, v_e * (min_walk_t - agg_dt + 0.5))
    ps = min(s_ego + ped_dist, road.end_s - 10.0)
    y_edge = road.L * road.W + 1.5
    start, dest = road.frame.to_xy(ps, -side * y_edge), road.frame.to_xy(ps, side * y_edge)
    agents[vid] = {"type": "pedestrian", "x": start[0], "y": start[1], "heading": road.lane_heading(ps) + 90.0 * side}
    walk = abs(lane_offset(road.L, lane_idx, road.W) - (-side * y_edge))
    speed = 1.4
    t_ped_at_lane = walk / speed
    t_arrive = (ped_dist / max(v_e, 1.0)) if ego["behavior"] == "cruise" else T
    if is_ev and agg_dt is not None:
        t_arrive += agg_dt
    elif event["type"] == "near_miss" and is_ev:
        t_arrive += 1.0
    spec_p = {"mode": "walk", "speed_ms": speed, "path": [list(dest)],
              "start": {"type": "time", "t": round(max(t_arrive - t_ped_at_lane, 0.0), 2)}}
    return spec_p


def place_cut_in(ctx, a, vid, is_ev, v_a, beh, lane_k):
    """A vehicle beside the ego car (or cutting in) that changes into the ego lane."""
    agents = ctx.agents
    agg_long_m = ctx.case.agg_long_m
    event = ctx.case.event
    lane_idx = ctx.lane_idx
    notes = ctx.notes
    plan_ego = ctx.plan_ego
    road = ctx.road
    s_ego = ctx.s_ego
    T = ctx.case.T
    v_e = ctx.case.v_e

    spec_p = None
    # a vehicle in the neighbouring (or outer) lane that changes into the ego lane (side contact or close pass)
    left = a["lane"] != "right"
    meas = a.get("measured") if isinstance(a.get("measured"), dict) else None
    lane_off = max(1, int(meas.get("lane_offset", 1))) if meas else 1
    k_src = lane_idx
    d_check = _ego_travel(plan_ego, v_e)(T)
    for off in range(lane_off, 0, -1):
        kc = min(lane_idx + off, road.L - 1) if left else max(lane_idx - off, 0)
        if kc == lane_idx:
            continue
        if not (road.has_lane(s_ego, kc) and road.has_lane(s_ego + d_check, kc)):
            continue
        k_src = kc
        break
    if k_src == lane_idx:
        notes.append("%s: the road has no neighbouring lane, placed ahead in the ego lane" % a["id"])
        sn = s_ego + max(a["distance_m"], 15.0)
        agents[vid] = {"type": a["type"], "x": road.lane_point(sn, lane_idx)[0], "y": road.lane_point(sn, lane_idx)[1],
                       "heading": road.lane_heading(sn)}
        spec_p = {"mode": "static"}
    else:
        v = v_e if v_e > 2.0 else max(v_a, 3.0)
        lane_pt = lambda k, s_: road.lane_point(s_ego + s_, k)
        end_s = road.end_s - s_ego
        blend = lambda s_, f: road.frame.to_xy(s_ego + s_, lane_offset(road.L, k_src, road.W) + (lane_offset(road.L, lane_idx, road.W) - lane_offset(road.L, k_src, road.W)) * f)
        head = road.lane_heading(s_ego)
        lead = {"collision": 1.4, "near_miss": 0.6, "miss": 1.4}.get(event["type"], 0.0) if is_ev else 0.0
        t_start = max(T - lead, 0.8) if is_ev else 2.0          # the lane change begins this long after the start
        dur = 2.4                                                # and takes this long
        s0 = 1.0                                                 # starts alongside the ego car, 1 m ahead of its centre
        if is_ev:
            # closed loop: the motion runner steers this car from the live ego position (agents/intercept.py)
            lanes_crossed = abs(k_src - lane_idx)
            has_long_shift = agg_long_m is not None
            side_strike = bool(isinstance(meas, dict) and meas.get("side_strike") and event["type"] == "collision" and not has_long_shift)
            long_off = float(agg_long_m) if has_long_shift else (-1.2 if side_strike else 1.0)
            s0 = long_off
            cruise_ms = None
            head_i = head
            if isinstance(meas, dict) and meas.get("overtake") and not (has_long_shift and long_off > 3.0):
                v_c = max(float(meas.get("speed_kmh", 20.0)) / 3.6, 5.0)
                if v_e > 6.0:
                    v_c = min(v_c, 0.85 * v_e)
                lead = {"collision": 2.0, "near_miss": 1.0, "miss": 1.8}.get(event["type"], lead)
                s_ev = _ego_travel(plan_ego, v_e)(T)
                s0_cand = max(1.0, min(s_ev + long_off - v_c * T, road.end_s - s_ego - 20.0))
                if road.has_lane(s_ego + s0_cand, k_src):
                    s0, v = s0_cand, v_c
                    cruise_ms = round(v_c, 2)
                    head_i = road.lane_heading(s_ego + s0)
            elif has_long_shift and long_off > 3.0:
                v = max(v_e, v_a, 6.0)
                head_i = road.lane_heading(s_ego + s0)
            elif has_long_shift and long_off < -3.0:
                head_i = road.lane_heading(max(3.0, s_ego + s0))
            if lanes_crossed >= 2:
                lead = round(lead + 0.5 * (lanes_crossed - 1), 2)
            x_i, y_i = lane_pt(k_src, s0)
            agents[vid] = {"type": a["type"], "x": x_i, "y": y_i, "heading": head_i}
            d_src, d_dst = lane_offset(road.L, k_src, road.W), lane_offset(road.L, lane_idx, road.W)
            if has_long_shift and abs(long_off) >= 4.0:
                aim = 0.0
            elif event["type"] == "collision":
                aim = 0.0
            elif event["type"] == "miss":
                aim = 3.2 if d_src > d_dst else -3.2
            else:
                aim = 2.6 if d_src > d_dst else -2.6            # a near miss keeps a 0.6 m gap
            icp_d = {"kind": "cut_in", "target": "v1", "lead_s": lead, "aim_offset_m": aim, "t_event_s": round(T, 2),
                     "lane_src_d": d_src, "lane_dst_d": d_dst}
            if cruise_ms is not None:
                icp_d["cruise_speed_ms"] = cruise_ms
            if lanes_crossed >= 2:
                icp_d["max_lateral_speed_ms"] = 3.2
            if side_strike:
                icp_d["long_offset_m"] = long_off
                icp_d["side_strike"] = True
            elif has_long_shift:
                icp_d["long_offset_m"] = round(long_off, 2)
            spec_p = {"mode": "drive", "speed_kmh": round(v * 3.6, 1), "already_moving": True, "avoid": False,
                      "intercept": icp_d}
        else:
            s_ls = s0 + v * t_start
            pts = [lane_pt(k_src, s_) for s_ in [s0 + 2.0 * j for j in range(int((s_ls - s0) / 2.0) + 1)]]
            n_lc = 8
            for j in range(1, n_lc + 1):
                f = j / n_lc
                f = f * f * (3 - 2 * f)                              # smooth lateral movement
                pts.append(blend(s_ls + v * dur * j / n_lc, f))
            s_c = s_ls + v * dur
            while s_c < end_s:
                s_c += 4.0
                k_c = road.clamp_lane(s_ego + min(s_c, end_s), lane_idx)
                pts.append(lane_pt(k_c, min(s_c, end_s)))
            agents[vid] = {"type": a["type"], "x": pts[0][0], "y": pts[0][1], "heading": head}
            spec_p = {"mode": "drive", "speed_kmh": round(v * 3.6, 1), "already_moving": True, "avoid": False,
                      "polyline": [[round(x, 2), round(y, 2)] for x, y in pts]}
    return spec_p


def _braking_speed(v_a, T):
    """Mean speed until the event of a vehicle that drives on and brakes hard 1.5 s before it."""
    t = max(T - 1.5, 1.0)
    return (v_a * t + min(v_a * v_a / 12.0, v_a * 1.0)) / max(T, 1.0)


def place_road_actor(ctx, a, vid, is_ev, v_a, beh, lane_k):
    """On a way without a junction: crossing (from beside the road), ahead, behind or oncoming actor."""
    agents = ctx.agents
    agg_dt = ctx.case.agg_dt
    ev2 = ctx.case.ev2
    ev_actor = ctx.case.ev_actor
    event = ctx.case.event
    lane_idx = ctx.lane_idx
    n_cross = ctx.n_cross
    notes = ctx.notes
    placed_bg_s = ctx.placed_bg_s
    plan_ego = ctx.plan_ego
    road = ctx.road
    s_ego = ctx.s_ego
    shoulder_m = ctx.shoulder_m
    stop_behaviours = ctx.stop_behaviours
    crosses_road = ctx.crosses_road
    turns_across = ctx.turns_across
    T = ctx.case.T
    t_ego_conflict = ctx.t_ego_conflict
    t_shift = ctx.case.t_shift
    tp_c1_delay = ctx.tp_c1_delay
    tp_cross_s = ctx.tp_cross_s
    tp_k2 = ctx.tp_k2
    tp_ltap_prof = ctx.tp_ltap_prof
    tp_ltap_sd = ctx.tp_ltap_sd
    tp_t_c2 = ctx.tp_t_c2
    v_e = ctx.case.v_e

    spec_p = None
    rel = a["relation"]
    if crosses_road and a is ev2:
        s_c2 = max(tp_cross_s - max(v_a, 1.0) * tp_t_c2, 5.0)
        agents[vid] = {"type": a["type"], "x": road.lane_point(s_c2, tp_k2)[0], "y": road.lane_point(s_c2, tp_k2)[1],
                       "heading": road.lane_heading(s_c2)}
        spec_p = {"mode": "drive", "speed_kmh": a["speed_kmh"], "already_moving": True, "avoid": False,
                  "path": [road.end_point(tp_k2)]}
    elif rel in ("cross_left", "cross_right"):
        if turns_across and a is ev_actor and tp_ltap_sd:
            pts = [road.frame.to_xy(sb, db) for sb, db in tp_ltap_sd]
            head_a = road.lane_heading(tp_ltap_sd[0][0]) + 180.0
            agents[vid] = {"type": a["type"], "x": pts[0][0], "y": pts[0][1], "heading": head_a}
            v0_ltap = tp_ltap_prof[0][1] if tp_ltap_prof else a["speed_kmh"]
            spec_p = {"mode": "drive", "speed_kmh": v0_ltap, "already_moving": True, "avoid": False,
                      "polyline": [[round(x, 2), round(y, 2)] for x, y in pts]}
            if tp_ltap_prof:
                prof_use = [[round(pt[0] + tp_c1_delay, 2), pt[1]] for pt in tp_ltap_prof]
                spec_p["speed_profile"] = prof_use
            if tp_c1_delay > 0.05:
                spec_p["start"] = {"type": "time", "t": round(tp_c1_delay, 2)}
        else:
            left = rel == "cross_left"
            d_left = (0.0 if road.one_way else road.Lw * road.W) + shoulder_m - 1.5
            ps = None
            cross_delay = 0.0
            for _ in range(2 if road.varying else 1):      # the right edge (where the car starts or ends) depends on ps
                d_right = (road.right_edge_d(ps) if ps is not None else -road.L * road.W) - (shoulder_m - 1.5)
                d_start, d_end = (d_left, d_right) if left else (d_right, d_left)
                if ("left" if left else "right") in road.walls:
                    d_start += -WALL_CLEAR_M if left else WALL_CLEAR_M        # the whole car starts on the road side of the wall
                if crosses_road and a is ev_actor:
                    ps = tp_cross_s
                    cross_delay = tp_c1_delay
                elif is_ev and event["type"] != "none" and not stop_behaviours:
                    d_ego = lane_offset(road.L, lane_idx, road.W)
                    t_cross = abs(d_start - d_ego) / max(v_a, 1.0)
                    if agg_dt is None and abs(t_shift) < 1e-6:
                        # at the time and place that were measured: the crossing car waits beside the road until it has to go
                        later = 1.0 if event["type"] == "near_miss" else 0.0
                        t_ego_conflict = max(T, t_cross + later)
                        cross_delay = max(t_ego_conflict - later - t_cross, 0.0)
                    else:
                        dt_c = float(agg_dt or 0.0)
                        t_ego_conflict = max(T, t_cross - dt_c, 1.8)
                        cross_delay = max(0.0, t_ego_conflict + dt_c - t_cross)
                    ego_d_c = _ego_travel(plan_ego, v_e)(t_ego_conflict) if plan_ego.get("speed_profile") else (v_e * t_ego_conflict)
                    ps = min(s_ego + ego_d_c, road.end_s - 20.0)
                else:
                    ps = s_ego + max(a["distance_m"], 15.0) + 12.0 * n_cross
            n_cross += 1
            n_pts = max(int(abs(d_end - d_start) / 2.0), 4)
            pts = [road.frame.to_xy(ps, d_start + (d_end - d_start) * j / n_pts) for j in range(n_pts + 1)]
            head_a = road.lane_heading(ps) + (-90.0 if left else 90.0)
            agents[vid] = {"type": a["type"], "x": pts[0][0], "y": pts[0][1], "heading": head_a}
            if beh == "stopped" or v_a < 1.0:
                spec_p = {"mode": "static"}
            else:
                spec_p = {"mode": "drive", "speed_kmh": a["speed_kmh"], "already_moving": True, "avoid": False,
                          "polyline": [[round(x, 2), round(y, 2)] for x, y in pts]}
                if cross_delay > 0.05:
                    spec_p["start"] = {"type": "time", "t": round(cross_delay, 2)}
    elif rel == "ahead":
        gapd = a["distance_m"]
        if is_ev and event["type"] != "none":
            close = (v_e - (v_a if beh not in ("stopped",) else 0.0))
            if beh == "braking":
                close = v_e - _braking_speed(v_a, T)
            if event["type"] == "miss":
                extra_gap = 26.0 + 4.0 * abs(float(agg_dt or 0.0))
                gapd = max(close * T + extra_gap, 28.0)
            elif event["type"] == "near_miss":
                extra_gap = 12.0 + (4.0 * abs(float(agg_dt)) if agg_dt is not None else 0.0)
                gapd = max(close * T + extra_gap, 14.0)
            else:
                gapd = max(close * T + CAR_LEN, 8.0)
            if close <= 0.5:
                notes.append("%s: event cannot happen, the actor is not slower than the ego car" % a["id"])
        sa = s_ego + gapd
        if not road.has_lane(sa, lane_k):
            lane_k = road.clamp_lane(sa, lane_k)
        if crosses_road and not is_ev:
            if lane_k == lane_idx:
                sa = max(sa, tp_cross_s + (11.5 if turns_across else 8.5))
            elif lane_k == tp_k2:
                sa = max(sa, tp_cross_s + (25.0 if beh == "stopped" else 15.0))
        elif not crosses_road and not is_ev:
            if ev_actor is not None and ((a["lane"] == "same" and beh == "driving") or (
                    a["lane"] != "same" and ev_actor["relation"] == "beside" and a["lane"] == ev_actor["lane"])):
                sa = max(sa, s_ego + max(v_e - v_a, 0.0) * (T + 2.0) + 15.0)
            while any(abs(sa - ps0) < 9.0 for ps0 in placed_bg_s.get(lane_k, [])):
                sa += 9.0
            placed_bg_s.setdefault(lane_k, []).append(sa)
        sa = min(sa, road.end_s)
        lane_k = road.clamp_lane(sa, lane_k)
        agents[vid] = {"type": a["type"], "x": road.lane_point(sa, lane_k)[0], "y": road.lane_point(sa, lane_k)[1],
                       "heading": road.lane_heading(sa)}
        if beh in ("stopped",) or v_a < 1.0:
            spec_p = {"mode": "static"}
        else:
            spec_p = {"mode": "drive", "speed_kmh": a["speed_kmh"], "already_moving": True, "avoid": False,
                      "path": [road.end_point(lane_k)]}
            if beh == "braking":
                stop_t = max(T - 1.5, 1.0)
                if is_ev and event["type"] == "miss":
                    spec_p["stop_at_s"] = round(stop_t + max(abs(float(agg_dt or 2.0)), 1.5), 2)
                else:
                    spec_p["stop_at_s"] = round(stop_t, 2)
                    if is_ev:       # closed loop: brake when the ego car is about 2 s away, whichever comes first
                        spec_p["brake_trigger"] = {"who": "v1", "ttc_s": 2.0}
    elif rel == "behind":
        sb = s_ego - max(a["distance_m"], 10.0)
        if sb < 3.0:
            notes.append("%s: no room behind the ego car, actor dropped" % a["id"])
            return DROP
        lane_k = road.clamp_lane(sb, lane_k)
        agents[vid] = {"type": a["type"], "x": road.lane_point(sb, lane_k)[0], "y": road.lane_point(sb, lane_k)[1],
                       "heading": road.lane_heading(sb)}
        spec_p = {"mode": "drive", "speed_kmh": a["speed_kmh"], "already_moving": True, "avoid": True,
                  "path": [road.end_point(lane_k)]}
    elif road.one_way:
        notes.append("%s: oncoming on a one-way road, actor dropped" % a["id"])
        if is_ev:
            ctx.incomplete.append("%s was seen oncoming, but the road is one-way" % a["id"])
        return DROP
    else:       # oncoming
        spec_p = place_turning(ctx, a, vid, is_ev, v_a, beh, s_ego, lane_k)
        if spec_p is not None:
            return spec_p
        if is_ev and event["type"] == "collision" and not ctx.case.third_party and beh not in ("stopped",):
            ctx.incomplete.append("%s stays in the oncoming lanes, nothing that was seen brings it to the ego car" % a["id"])
        so = s_ego + a["distance_m"] + v_a * 2
        if crosses_road:
            so = max(so, tp_cross_s + 55.0)
        so = min(so, road.end_s)
        agents[vid] = {"type": a["type"], "x": road.opposite_lane_point(so, lane_k)[0], "y": road.opposite_lane_point(so, lane_k)[1],
                       "heading": road.lane_heading(so) + 180.0}
        spec_p = {"mode": "drive", "speed_kmh": a["speed_kmh"], "already_moving": True, "avoid": False,
                  "path": [list(road.opposite_lane_point(10.0, lane_k))]}
    ctx.n_cross = n_cross
    ctx.t_ego_conflict = t_ego_conflict
    return spec_p


def place_junction_actor(ctx, a, vid, is_ev, v_a, beh, lane_k):
    """On a way with a junction: ahead (queues at the stop line), behind, oncoming, or from a side road."""
    agents = ctx.agents
    agg_dt = ctx.case.agg_dt
    event = ctx.case.event
    j = ctx.junction
    notes = ctx.notes
    placed = ctx.placed_adj_y
    road = ctx.road
    s_ego = ctx.s_ego
    T = ctx.case.T
    v_e = ctx.case.v_e

    def put(s, k):
        x, y = road.lane_point(s, k)
        agents[vid] = {"type": a["type"], "x": x, "y": y, "heading": road.lane_heading(s)}

    rel = a["relation"]
    if rel in ("cross_left", "cross_right"):
        spec_p = place_crossing(ctx, a, vid, is_ev, v_a, beh)
        if spec_p is not None:
            return spec_p
        notes.append("%s: no side road was seen on its side, it comes from beside the road" % a["id"])
        return place_road_actor(ctx, a, vid, is_ev, v_a, beh, lane_k)
    if rel == "ahead":
        gapd = a["distance_m"]
        if is_ev and event["type"] != "none":
            close = v_e - {"stopped": 0.0, "braking": _braking_speed(v_a, T)}.get(beh, v_a)
            if event["type"] == "miss":
                gapd = max(close * T + 26.0 + 4.0 * abs(float(agg_dt or 0.0)), 28.0)
            elif event["type"] == "near_miss":
                gapd = max(close * T + 12.0 + (4.0 * abs(float(agg_dt)) if agg_dt is not None else 0.0), 14.0)
            else:
                gapd = max(close * T + CAR_LEN, 8.0)
        s = min(s_ego + gapd, road.end_s)
        if not is_ev and beh == "stopped" and a["lane"] != "same" and s_ego < j["s0"]:
            half_len = VEHICLE_HALF_LEN.get(a["type"], 2.4)
            queue = placed.get(lane_k) or []
            if a["id"].startswith("t"):                 # filler traffic keeps its slots, 7.5 m apart
                s = min(s, j["s0"] - 3.0)
                while any(abs(s - q) < 7.0 for q, _ in queue):
                    s -= 7.5
            elif not queue:                             # the queue starts at the stop line, with ~1.5 m between bumpers
                s_stop = j["s0"] - 2.5
                s = s_stop if (a.get("occluder") and abs(s_stop - s) <= 12.0) else min(s, s_stop)
            else:
                last, last_half = min(queue, key=lambda q: q[0])
                s = last - (last_half + half_len + 1.5)
            placed.setdefault(lane_k, []).append((s, half_len))
        elif not is_ev and not ctx.case.third_party and not ctx.stop_behaviours and ctx.conflict_s is not None and beh == "driving":
            s = max(s, j["s1"] + 8.0)
            while any(abs(s - q) < 8.5 for q in placed.get(("far", lane_k), [])):
                s += 9.0
            placed.setdefault(("far", lane_k), []).append(s)
            s = min(s, road.end_s)
        if s < 3.0:
            notes.append("%s: no room in front of the junction, actor dropped" % a["id"])
            return DROP
        lane_k = road.clamp_lane(s, lane_k)
        put(s, lane_k)
        if beh == "stopped" or v_a < 1.0:
            return {"mode": "static"}
        spec_p = {"mode": "drive", "speed_kmh": a["speed_kmh"], "already_moving": True, "avoid": False, **_onward(ctx, s, lane_k, beh)}
        if beh == "braking":
            stop_t = max(T - 1.5, 1.0)
            if is_ev and event["type"] == "miss":
                spec_p["stop_at_s"] = round(stop_t + max(abs(float(agg_dt or 2.0)), 1.5), 2)
            else:
                spec_p["stop_at_s"] = round(stop_t, 2)
                if is_ev:       # closed loop: brake when the ego car is about 2 s away, whichever comes first
                    spec_p["brake_trigger"] = {"who": "v1", "ttc_s": 2.0}
        return spec_p
    if rel == "behind":
        s = s_ego - max(a["distance_m"], 10.0)
        if s < 3.0:
            notes.append("%s: no room behind the ego car, actor dropped" % a["id"])
            return DROP
        lane_k = road.clamp_lane(s, lane_k)
        put(s, lane_k)
        return {"mode": "drive", "speed_kmh": a["speed_kmh"], "already_moving": True, "avoid": True, **_onward(ctx, s, lane_k, beh)}
    if road.one_way:
        notes.append("%s: oncoming on a one-way road, actor dropped" % a["id"])
        if is_ev:
            ctx.incomplete.append("%s was seen oncoming, but the road is one-way" % a["id"])
        return DROP
    s = min(s_ego + a["distance_m"] + v_a * 2, road.end_s)
    if not is_ev and (beh == "stopped" or v_a < 1.0):
        s = min(max(s_ego + a["distance_m"], j["s1"] + 8.0), road.end_s)
    if beh in ("turning_left", "turning_right") and v_a >= 1.0:
        spec_p = place_turning(ctx, a, vid, is_ev, v_a, beh, max(s, j["s1"] + 4.0), lane_k)
        if spec_p is not None:
            return spec_p
    x, y = road.opposite_lane_point(s, lane_k)
    agents[vid] = {"type": a["type"], "x": x, "y": y, "heading": road.lane_heading(s) + 180.0}
    if beh == "stopped" or v_a < 1.0:
        return {"mode": "static"}
    return {"mode": "drive", "speed_kmh": a["speed_kmh"], "already_moving": True, "avoid": False, **_onward(ctx, s, lane_k, beh, back=True)}


def _onward(ctx, s, k, beh, back=False):
    """Where a vehicle on the ego road goes: along its lane to the end, or over the lanes of the network where it turns or where
    the ego car's way is not the straight one."""
    road = ctx.road
    if not road.bent and beh not in ("turning_left", "turning_right"):
        return {"path": [list(road.opposite_lane_point(10.0, k)) if back else road.end_point(k)]}
    way, s0 = way_from(ctx, s, k, beh, back)
    return route(way, s0) if way is not None else {"path": [road.end_point(k)]}
