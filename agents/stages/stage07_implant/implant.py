"""
Stage 7 - implant: put the corner case (ctx.case) onto the map (ctx.road).

Steps, in order: place_ego -> add_synthetic_traffic -> plan_third_party -> place_actors ->
finish_expectations. Only the road methods listed in maps/road_model.py are used.
"""
import math

from agents.stages.stage07_implant.stage07_road_frame import lane_offset
from agents.stages.common.constants import TRAFFIC_LANES, W
from agents.stages.common.context import DROP
from agents.stages.stage07_implant.expectations import event_expectation
from agents.stages.stage07_implant.implant_actors import place_crossroad_actor, place_cut_in, place_pedestrian, place_straight_actor
from agents.stages.common.kinematics import _estimate_polyline_arrival_s
from agents.stages.stage07_implant.synthetic_traffic import crossroad_traffic_actors, traffic_actors


def place_ego(ctx):
    """Ego car: start pose, path, stop behaviour, conflict point and the time it gets there."""
    agents = ctx.agents
    agg_long_m = ctx.case.agg_long_m
    conflict = ctx.conflict
    crossroad_tp_straight = ctx.case.crossroad_tp_straight
    ego = ctx.case.ego
    ego_x = ctx.ego_x
    ev_actor = ctx.case.ev_actor
    event = ctx.case.event
    lane_idx = ctx.lane_idx
    plan_agents = ctx.plan_agents
    plan_ego = ctx.plan_ego
    road = ctx.road
    s_ego = ctx.s_ego
    s_ego0_est = ctx.case.s_ego0_est
    spec = ctx.spec
    stop_behaviours = ctx.stop_behaviours
    straight_tp_cross = ctx.case.straight_tp_cross
    T = ctx.case.T
    third_party = ctx.case.third_party
    v_e = ctx.case.v_e

    agents, plan_agents = {}, {}             # id -> {type, x, y, heading}; id -> plan spec
    expect = None

    # ---- ego geometry ---------------------------------------------------------------------------------
    s_ego = s_ego0_est
    if road.kind == "straight":
        heading = road.lane_heading(s_ego)
        end_pt = road.end_point(lane_idx)
    else:
        ego_x = road.northbound_x(lane_idx)
        heading = 90.0
        along = lambda p: p[1]
        ego_xy = None
        end_pt = [ego_x, road.C[1] + 90.0]

    stop_behaviours = ego["behavior"] in ("slow_to_stop", "stopped")
    miss_needs_avoid = (
        event["type"] == "miss"
        and ev_actor is not None
        and (
            ev_actor["relation"] == "ahead"
            or ((ev_actor["relation"] == "beside" or ev_actor["behavior"] == "cutting_in") and (agg_long_m or 0.0) > 3.0)
        )
    )
    plan_ego = {"mode": "drive", "speed_kmh": ego["speed_kmh"], "already_moving": ego["speed_kmh"] > 3 and ego["behavior"] != "stopped",
                "avoid": ev_actor is None or event["type"] == "near_miss" or third_party or miss_needs_avoid}
    if ev_actor is not None and (ev_actor["relation"] == "beside" or ev_actor["behavior"] == "cutting_in"):
        if not miss_needs_avoid:
            plan_ego["avoid"] = False

    # conflict point with the event actor (for crossing actors on a crossroad)
    conflict = None
    if ev_actor is not None and road.kind == "crossroad" and ev_actor["relation"] in ("cross_left", "cross_right") \
            and ev_actor["type"] != "pedestrian" and not crossroad_tp_straight:
        ay = road.eastbound_y(0) if ev_actor["relation"] == "cross_left" else road.westbound_y(0)
        conflict = (ego_x, ay)
    elif ev_actor is not None and ev_actor["type"] == "pedestrian":
        conflict = None

    # ---- ego start and path ---------------------------------------------------------------------------
    if road.kind == "crossroad":
        if crossroad_tp_straight and ego["behavior"] == "stopped":
            y0 = road.C[1] - road.half_j - 4.0
            plan_ego = {"mode": "static"}
            t_ego_conflict = T
        elif stop_behaviours:
            # the ego car stops short of the conflict point (collision: close enough for contact, near miss: a bit further)
            gap = {"collision": 1.5, "near_miss": 4.0}.get(event["type"], 8.0) if conflict else (road.half_j + 2.0)
            stop_y = (conflict[1] - gap) if conflict else (road.C[1] - road.half_j - 2.0)
            brake_dist = v_e * v_e / (2 * 3.0)
            d_start = brake_dist + 14.0 if v_e > 3 else 14.0
            y0 = stop_y - d_start
            if ego["behavior"] != "stopped" or v_e > 3:
                plan_ego["path"] = [[ego_x, stop_y]]
            else:
                plan_ego["path"] = [[ego_x, stop_y + 6.0]]
                y0 = stop_y
            plan_ego["avoid"] = False
            t_ego_conflict = T
        else:
            if conflict:
                T_eff = min(T, 95.0 / max(v_e, 1.0))          # the ego car reaches the conflict point at the event time
                y0 = conflict[1] - v_e * T_eff
                t_ego_conflict = T_eff
            elif spec.get("variant") and ev_actor is not None and (ev_actor["relation"] == "beside" or ev_actor["behavior"] == "cutting_in"):
                y0 = road.C[1] - 90.0
                t_ego_conflict = T
            else:
                y0 = road.C[1] - 45.0
                t_ego_conflict = T
            plan_ego["path"] = [end_pt]
            if ego["behavior"] == "turn_left":
                plan_ego["path"] = [[road.C[0] - 60.0, road.C[1] + road.off(1 if road.L > 1 else 0)]]
            elif ego["behavior"] == "turn_right":
                plan_ego["path"] = [[road.C[0] + 60.0, road.C[1] - road.off(0)]]
        y0 = max(y0, road.C[1] - 95.0)
        if not stop_behaviours and conflict is not None and not third_party:
            t_ego_conflict = (conflict[1] - y0) / max(v_e, 1.0)
        agents["v1"] = {"type": ego["type"], "x": ego_x, "y": y0, "heading": 90.0}
    else:
        x0, y0 = road.lane_point(s_ego, lane_idx)
        plan_ego["path"] = [end_pt]
        t_ego_conflict = T
        agents["v1"] = {"type": ego["type"], "x": x0, "y": y0, "heading": road.lane_heading(s_ego)}
        if (straight_tp_cross or spec.get("ego_s_start") is not None) and ego["behavior"] == "stopped":
            plan_ego = {"mode": "static"}
        elif stop_behaviours:
            stop_s = s_ego + v_e * v_e / (2 * 3.0) + 6.0
            plan_ego["path"] = [list(road.lane_point(stop_s, lane_idx))]
            plan_ego["avoid"] = False
    if ego.get("color"):
        plan_ego["color"] = ego["color"]
    if ego.get("speed_profile") and plan_ego.get("mode") == "drive":
        plan_ego["speed_profile"] = ego["speed_profile"]          # the ego speed the video overlay printed, in sim time
    plan_agents["v1"] = plan_ego
    ego_start = (agents["v1"]["x"], agents["v1"]["y"])
    ctx.agents = agents
    ctx.conflict = conflict
    ctx.ego_start = ego_start
    ctx.ego_x = ego_x
    ctx.expect = expect
    ctx.plan_agents = plan_agents
    ctx.plan_ego = plan_ego
    ctx.s_ego = s_ego
    ctx.stop_behaviours = stop_behaviours
    ctx.t_ego_conflict = t_ego_conflict


def add_synthetic_traffic(ctx):
    """Rule 3: synthetic filler traffic only when no measured replay tracks exist."""
    actors = ctx.actors
    ego = ctx.case.ego
    ego_start = ctx.ego_start
    lane_idx = ctx.lane_idx
    notes = ctx.notes
    road = ctx.road
    s_ego = ctx.s_ego
    spec = ctx.spec
    T = ctx.case.T

    tr = spec.get("traffic") or {}
    # Rule 3: Never invent synthetic traffic actors when measured video replay tracks are present.
    if any(tr.get(k, 0) for k in TRAFFIC_LANES) and not spec.get("replay"):
        if road.kind == "straight":
            extra, tnotes = traffic_actors(tr, ego["speed_kmh"], T, lane_idx, road, actors, s_ego0=s_ego)
        else:
            extra, tnotes = crossroad_traffic_actors(tr, ego["speed_kmh"], lane_idx, road, actors, ego_start[1])
        actors = actors + extra
        notes += tnotes
    ctx.actors = actors
    ctx.notes = notes


def plan_third_party(ctx):
    """Timing of a crash between two other road users (incl. the oncoming left turn, LTAP)."""
    agg_dt = ctx.case.agg_dt
    cr_tp_ay = ctx.cr_tp_ay
    cr_tp_t_c2 = ctx.cr_tp_t_c2
    crossroad_tp_straight = ctx.case.crossroad_tp_straight
    ev2 = ctx.case.ev2
    ev_actor = ctx.case.ev_actor
    lane_idx = ctx.lane_idx
    road = ctx.road
    s_ego = ctx.s_ego
    shoulder_m = ctx.shoulder_m
    straight_tp_cross = ctx.case.straight_tp_cross
    straight_tp_ltap = ctx.case.straight_tp_ltap
    T = ctx.case.T
    t_shift = ctx.case.t_shift
    tp_cross_s = ctx.tp_cross_s
    tp_k2 = ctx.tp_k2
    tp_ltap_prof = ctx.tp_ltap_prof
    tp_ltap_sd = ctx.tp_ltap_sd
    tp_t_c2 = ctx.tp_t_c2
    tp_t_cross = ctx.tp_t_cross

    tp_cross_s = (s_ego + min(max(ev_actor["distance_m"], 6.5), 11.0)) if straight_tp_cross else None
    tp_k2 = (max(lane_idx - 1, 0) if ev2["lane"] == "right" else min(lane_idx + 1, road.L - 1)) if (straight_tp_cross or crossroad_tp_straight) else None
    if straight_tp_cross:
        tp_k2 = road.clamp_lane(tp_cross_s, tp_k2)
    tp_t_cross = None
    tp_t_c2 = None
    tp_c1_delay = 0.0
    tp_ltap_sd = None
    tp_ltap_prof = None
    if straight_tp_cross:
        d_left_tp = (0.0 if road.one_way else road.Lw * W) + shoulder_m - 1.5
        d_right_tp = road.right_edge_d(tp_cross_s) - (shoulder_m - 1.5)
        d_start_tp = d_left_tp if ev_actor["relation"] == "cross_left" else d_right_tp
        d_conf_tp = lane_offset(road.L, tp_k2)
        if straight_tp_ltap:
            # Oncoming Left-Turn Across Path (LTAP): start driving normally in the inner oncoming lane
            # (d = +0.5*W, westbound) for 10 m, then execute a smooth 90-degree cubic-Bezier left turn
            # across both eastbound lanes through (tp_cross_s, d_conf_tp) and onto the right shoulder.
            d_opp = 0.5 * W
            r_turn = 11.0
            l_straight = 10.0
            s_turn = tp_cross_s + r_turn
            s_start_ltap = s_turn + l_straight
            # Segment 1: straight oncoming approach
            seg1 = [(s_start_ltap - 2.0 * j, d_opp) for j in range(int(l_straight / 2.0))]
            # Segment 2: smooth cubic Bezier from (s_turn, d_opp) heading (-1,0) to (tp_cross_s, d_conf_tp) heading (0,-1)
            p0 = (s_turn, d_opp)
            p1 = (tp_cross_s + 5.5, d_opp)
            p2 = (tp_cross_s, d_opp - 0.55 * (d_opp - d_conf_tp))
            p3 = (tp_cross_s, d_conf_tp)
            n_arc = 10
            seg2 = []
            for j in range(n_arc + 1):
                u = j / n_arc
                um = 1.0 - u
                sb = um**3 * p0[0] + 3 * um**2 * u * p1[0] + 3 * um * u**2 * p2[0] + u**3 * p3[0]
                db = um**3 * p0[1] + 3 * um**2 * u * p1[1] + 3 * um * u**2 * p2[1] + u**3 * p3[1]
                seg2.append((sb, db))
            # Segment 3: continue cleanly past the conflict point onto the right shoulder
            n_exit = max(int(abs(d_right_tp - d_conf_tp) / 2.0), 3)
            seg3 = [(tp_cross_s, d_conf_tp + (d_right_tp - d_conf_tp) * j / n_exit) for j in range(1, n_exit + 1)]
            tp_ltap_sd = seg1 + seg2 + seg3
            v_turn = max(ev_actor["speed_kmh"] / 3.6, 4.5)
            v_app = max(v_turn * 1.45, 30.0 / 3.6)
            arc_len = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(seg2, seg2[1:]))
            t_seg1_est = l_straight / v_app
            t_seg2_est = arc_len / max(v_turn, 3.0)
            tp_ltap_prof = [
                [0.0, round(v_app * 3.6, 1)],
                [round(max(t_seg1_est - 0.2, 0.2), 2), round(v_app * 3.6, 1)],
                [round(t_seg1_est + 0.55 * t_seg2_est, 2), round(v_turn * 3.6, 1)],
                [round(t_seg1_est + t_seg2_est + 4.0, 2), round(v_turn * 3.6, 1)],
            ]
            # Predict exact arrival at (tp_cross_s, d_conf_tp) under CARLA RouteFollower's curve_speed() limit
            # so c2 arrives at the conflict point simultaneously instead of 2+ seconds early.
            ltap_xy_est = [road.frame.to_xy(sb, db) for sb, db in tp_ltap_sd]
            tp_t_cross = _estimate_polyline_arrival_s(ltap_xy_est, tp_ltap_prof, len(seg1) + len(seg2) - 1, v_init_ms=v_app)
            tp_ltap_prof[-1][0] = round(tp_t_cross + 3.5, 2)
        else:
            tp_t_cross = abs(d_start_tp - d_conf_tp) / max(ev_actor["speed_kmh"] / 3.6, 1.0)
        if agg_dt is None and abs(t_shift) < 1e-6:
            tp_t_c2 = tp_t_cross
            tp_c1_delay = 0.0
        else:
            dt_tp = float(agg_dt or 0.0)
            tp_t_c2 = max(tp_t_cross + t_shift, 1.8)
            t_c1_tp = tp_t_c2 + dt_tp
            if t_c1_tp < tp_t_cross:
                shift_up = tp_t_cross - t_c1_tp
                t_c1_tp = tp_t_cross
                tp_t_c2 += shift_up
            tp_c1_delay = max(0.0, t_c1_tp - tp_t_cross)
    cr_tp_ay = cr_tp_px = cr_tp_t_c2 = cr_tp_t_c1 = None
    if crossroad_tp_straight:
        left_cr = ev_actor["relation"] == "cross_left"
        cr_tp_ay = road.eastbound_y(0) if left_cr else road.westbound_y(0)
        cr_tp_px = road.northbound_x(tp_k2)
        v_c2_cr = max(ev2["speed_kmh"] / 3.6, 1.0)
        max_t_c2 = (cr_tp_ay - (road.C[1] - 95.0)) / v_c2_cr
        cr_tp_t_c2 = max(1.8, min(T, max_t_c2))
        cr_tp_t_c1 = max(1.0, cr_tp_t_c2 + float(agg_dt or 0.0))
    ctx.cr_tp_ay = cr_tp_ay
    ctx.cr_tp_px = cr_tp_px
    ctx.cr_tp_t_c1 = cr_tp_t_c1
    ctx.cr_tp_t_c2 = cr_tp_t_c2
    ctx.tp_c1_delay = tp_c1_delay
    ctx.tp_cross_s = tp_cross_s
    ctx.tp_k2 = tp_k2
    ctx.tp_ltap_prof = tp_ltap_prof
    ctx.tp_ltap_sd = tp_ltap_sd
    ctx.tp_t_c2 = tp_t_c2
    ctx.tp_t_cross = tp_t_cross


def place_actors(ctx):
    """Place every other actor of the case on the map and give it a motion plan."""
    road = ctx.road
    lane_idx = ctx.lane_idx
    for n, a in enumerate(ctx.actors, start=2):
        vid = "v%d" % n
        ctx.idmap[a["id"]] = vid
        is_ev = a is ctx.case.ev_actor
        v_a = a["speed_kmh"] / 3.6
        beh = a["behavior"]
        lane_k = lane_idx if a["lane"] == "same" else (min(lane_idx + 1, road.L - 1) if a["lane"] == "left" else max(lane_idx - 1, 0))
        if a["type"] == "pedestrian":
            spec_p = place_pedestrian(ctx, a, vid, is_ev, v_a, beh, lane_k)
        elif a["relation"] == "beside" or beh == "cutting_in":
            spec_p = place_cut_in(ctx, a, vid, is_ev, v_a, beh, lane_k)
        elif road.kind == "straight":
            spec_p = place_straight_actor(ctx, a, vid, is_ev, v_a, beh, lane_k)
        else:   # crossroad
            spec_p = place_crossroad_actor(ctx, a, vid, is_ev, v_a, beh, lane_k)
        if spec_p is DROP:
            continue
        if spec_p is not None and a.get("color"):
            spec_p["color"] = a["color"]
        ctx.plan_agents[vid] = spec_p
        if is_ev and not ctx.case.third_party:
            event_expectation(ctx, a, vid, spec_p)


def finish_expectations(ctx):
    """Third-party expectation, dashcam actors, and the default expectation."""
    agents = ctx.agents
    cr_tp_t_c2 = ctx.cr_tp_t_c2
    crossroad_tp_straight = ctx.case.crossroad_tp_straight
    dashcam_resolved = ctx.dashcam_resolved
    ev2 = ctx.case.ev2
    ev_actor = ctx.case.ev_actor
    event = ctx.case.event
    expect = ctx.expect
    idmap = ctx.idmap
    spec = ctx.spec
    straight_tp_cross = ctx.case.straight_tp_cross
    T = ctx.case.T
    third_party = ctx.case.third_party
    tp_t_c2 = ctx.tp_t_c2

    if third_party:
        t_third = tp_t_c2 if straight_tp_cross else (cr_tp_t_c2 if crossroad_tp_straight else T)
        tp_pair = [idmap[ev_actor["id"]], idmap[ev2["id"]]]
        ev_t_tp = event["type"] if event["type"] in ("collision", "near_miss", "miss") else "near_miss"
        expect = {"type": ev_t_tp, "actors": tp_pair, "time_s": round(t_third, 2),
                  "window_s": 1.5, "contact": "any"}
        if ev_t_tp != "miss":
            expect["max_dist_m"] = 6.0
        cp_raw = event.get("contact_parts")
        if event["type"] == "collision" and isinstance(cp_raw, dict):
            mapped = {idmap[k_cp]: v_cp for k_cp, v_cp in cp_raw.items() if k_cp in idmap and idmap[k_cp] in tp_pair}
            if mapped:
                expect["contact_parts"] = mapped
    dashcam_resolved = None
    if isinstance(spec.get("dashcam_actors"), (list, tuple)) and spec["dashcam_actors"]:
        dashcam_resolved = []
        for raw_id in spec["dashcam_actors"]:
            mid = "v1" if raw_id in ("ego", "v1") else idmap.get(raw_id)
            if mid and mid in agents and mid not in dashcam_resolved:
                dashcam_resolved.append(mid)
    if expect is None:
        expect = {"type": "none", "actors": list(dashcam_resolved) if dashcam_resolved else ["v1"], "time_s": round(T, 2)}
    ctx.dashcam_resolved = dashcam_resolved
    ctx.expect = expect


def implant(ctx):
    """Run every implant step."""
    place_ego(ctx)
    add_synthetic_traffic(ctx)
    plan_third_party(ctx)
    place_actors(ctx)
    finish_expectations(ctx)
