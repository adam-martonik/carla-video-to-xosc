"""
Implant: put the corner case (ctx.case) onto the map (ctx.road).

Steps, in order: classify -> place_ego -> add_synthetic_traffic -> plan_third_party -> place_actors ->
finish_expectations -> follow_measured. The road is only ever asked through map_road.py.
"""
import math

from agents.stages.stage4_imprint.road_frame import lane_offset
from agents.stages.stage4_imprint.constants import CHANGE_S, TRAFFIC_LANES
from agents.stages.stage4_imprint.context import DROP
from agents.stages.stage4_imprint.expectations import event_expectation
from agents.stages.stage4_imprint.implant_actors import place_cut_in, place_junction_actor, place_pedestrian, place_road_actor
from agents.stages.stage4_imprint.junction import crosses, ego_start as ego_start_at_junction, pick_junction, plan_pair
from agents.stages.stage4_imprint.kinematics import _ego_travel, _estimate_polyline_arrival_s
from agents.stages.stage4_imprint.lane_net import rounded
from agents.stages.stage4_imprint.measured_scene import follow_measured
from agents.stages.stage4_imprint.synthetic_traffic import junction_traffic_actors, traffic_actors


def classify(ctx):
    """What the road offers for this case: the junction on the ego car's way, and whether a vehicle that crosses the road comes
    from beside it because no side road was seen."""
    ctx.junction = pick_junction(ctx)
    case = ctx.case
    if case.third_party and ctx.junction is None and crosses(case.ev_actor) and case.ev2["type"] != "pedestrian" \
            and case.ev2["relation"] in ("behind", "beside"):
        ctx.crosses_road = True
        ctx.turns_across = not ctx.road.one_way and case.ev_actor["relation"] == "cross_left" and case.ev_actor["behavior"] == "turning_left"


def ego_lane_changes(ctx):
    """The lanes the ego car was seen to change to, as far as the map has them. ctx.lane_idx becomes its lane at the event."""
    case, road = ctx.case, ctx.road
    changes = case.ego.get("lane_changes") or []
    if not changes or case.ego["behavior"] == "stopped":
        return
    if road.bent or ctx.junction is not None:
        ctx.notes.append("the ego car's lane changes are left out: it turns off or crosses a junction")
        return
    travel = _ego_travel({"mode": "drive", "speed_profile": case.ego.get("speed_profile")}, case.v_e)
    s_event, lane = case.s_ego0_est + travel(case.T), ctx.lane_start
    for c in changes:
        s = case.s_ego0_est + c["at_m"]
        if not 0.0 < s < road.end_s:
            continue
        new = road.clamp_lane(s, lane + c["lanes"])
        if new != lane + c["lanes"]:
            ctx.notes.append("lane change of the ego car at %.0f m: that lane was not seen, it takes the nearest one" % c["at_m"])
        if new != lane:
            lane = new
            ctx.ego_lanes.append((s, lane))
            if s <= s_event:
                ctx.lane_idx = lane


def _lane_change_line(ctx, s0, s1):
    """Points along the ego car's lanes from s0 to s1, with a smooth change of CHANGE_S seconds around every lane change."""
    road = ctx.road
    half = 0.5 * max(CHANGE_S * ctx.case.v_e, 15.0)
    pts, s = [], s0
    while True:
        d = before = lane_offset(road.L, ctx.lane_start, road.W)
        for s_c, lane in ctx.ego_lanes:
            f = max(0.0, min(1.0, (s - s_c + half) / (2.0 * half)))
            to = lane_offset(road.L, lane, road.W)
            d += (to - before) * f * f * (3.0 - 2.0 * f)
            before = to
        pts.append(road.frame.to_xy(s, d))
        if s >= s1:
            return pts
        s = min(s + 2.0, s1)


def place_ego(ctx):
    """Ego car: start pose, path, stop behaviour, conflict point and the time it gets there."""
    agents = ctx.agents
    agg_long_m = ctx.case.agg_long_m
    ego = ctx.case.ego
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
    crosses_road = ctx.crosses_road
    T = ctx.case.T
    third_party = ctx.case.third_party
    v_e = ctx.case.v_e

    agents, plan_agents = {}, {}             # id -> {type, x, y, heading}; id -> plan spec
    expect = None

    # ---- ego geometry ---------------------------------------------------------------------------------
    s_ego = s_ego0_est
    end_pt = road.end_point(ctx.ego_lanes[-1][1] if ctx.ego_lanes else lane_idx)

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

    # ---- ego start and path ---------------------------------------------------------------------------
    ctx.stop_behaviours = stop_behaviours
    t_ego_conflict = T
    differs = None
    if ctx.junction is not None:
        s_ego, differs, t_ego_conflict = ego_start_at_junction(ctx)
    x0, y0 = road.lane_point(s_ego, ctx.lane_start if ctx.ego_lanes else lane_idx)
    agents["v1"] = {"type": ego["type"], "x": x0, "y": y0, "heading": road.lane_heading(s_ego)}
    plan_ego["path"] = [end_pt]
    if ctx.junction is not None:
        if differs is not None:
            plan_ego = differs if differs.get("mode") == "static" else {**plan_ego, **differs}
    elif (crosses_road or spec.get("ego_s_start") is not None) and ego["behavior"] == "stopped":
        plan_ego = {"mode": "static"}
    elif stop_behaviours:
        stop_s = s_ego + v_e * v_e / (2 * 3.0) + 6.0
        plan_ego["path"] = [list(road.lane_point(stop_s, lane_idx))]
        plan_ego["avoid"] = False
    if road.bent and plan_ego.get("mode") == "drive":
        # the way turns off or goes round: every point of it is given
        way = road.lane_way(lane_idx)
        s_w, dest = way.along(x0, y0), way.along(*plan_ego.pop("path")[0])
        x0, y0 = way.xy(s_w)
        agents["v1"].update({"x": x0, "y": y0, "heading": way.heading(s_w)})
        pts = way.part(s_w, max(dest, s_w + 2.0), 1.0)
        # a driver goes round in one sweep: at every kink the simulated one would slow down as for a tight turn
        plan_ego["polyline"] = [[round(x, 2), round(y, 2)] for x, y in (rounded(pts) if way.ring and event["type"] == "none" else pts)]
    elif ctx.ego_lanes and plan_ego.get("mode") == "drive":
        dest = road.frame.to_sd(*plan_ego.pop("path")[0])[0]
        pts = _lane_change_line(ctx, s_ego, max(dest, s_ego + 2.0))
        agents["v1"].update({"x": pts[0][0], "y": pts[0][1]})
        plan_ego["polyline"] = [[round(x, 2), round(y, 2)] for x, y in pts]
    if ego.get("color"):
        plan_ego["color"] = ego["color"]
    if ego.get("speed_profile") and plan_ego.get("mode") == "drive":
        plan_ego["speed_profile"] = ego["speed_profile"]          # the ego speed the video overlay printed, in sim time
        if event["type"] == "none":                               # how it followed the others is in that speed already
            plan_ego["avoid"] = False
    plan_agents["v1"] = plan_ego
    ctx.agents = agents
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
    lane_idx = ctx.lane_idx
    notes = ctx.notes
    road = ctx.road
    s_ego = ctx.s_ego
    spec = ctx.spec
    T = ctx.case.T

    tr = spec.get("traffic") or {}
    # Rule 3: Never invent synthetic traffic actors when measured video replay tracks are present.
    if any(tr.get(k, 0) for k in TRAFFIC_LANES) and not spec.get("replay"):
        if ctx.junction is None:
            extra, tnotes = traffic_actors(tr, ego["speed_kmh"], T, lane_idx, road, actors, s_ego0=s_ego)
        else:
            extra, tnotes = junction_traffic_actors(tr, ego["speed_kmh"], lane_idx, road, actors, s_ego, ctx.junction)
        actors = actors + extra
        notes += tnotes
    ctx.actors = actors
    ctx.notes = notes


def plan_third_party(ctx):
    """Timing of a crash between two other road users (incl. the oncoming left turn, LTAP)."""
    agg_dt = ctx.case.agg_dt
    ev2 = ctx.case.ev2
    ev_actor = ctx.case.ev_actor
    lane_idx = ctx.lane_idx
    road = ctx.road
    s_ego = ctx.s_ego
    shoulder_m = ctx.shoulder_m
    crosses_road = ctx.crosses_road
    turns_across = ctx.turns_across
    T = ctx.case.T
    t_shift = ctx.case.t_shift
    tp_cross_s = ctx.tp_cross_s
    tp_k2 = ctx.tp_k2
    tp_ltap_prof = ctx.tp_ltap_prof
    tp_ltap_sd = ctx.tp_ltap_sd
    tp_t_c2 = ctx.tp_t_c2
    tp_t_cross = ctx.tp_t_cross

    tp_cross_s = (s_ego + min(max(ev_actor["distance_m"], 6.5), 11.0)) if crosses_road else None
    tp_k2 = (max(lane_idx - 1, 0) if ev2["lane"] == "right" else min(lane_idx + 1, road.L - 1)) if crosses_road else None
    if crosses_road:
        tp_k2 = road.clamp_lane(tp_cross_s, tp_k2)
    tp_t_cross = None
    tp_t_c2 = None
    tp_c1_delay = 0.0
    tp_ltap_sd = None
    tp_ltap_prof = None
    if crosses_road:
        d_left_tp = (0.0 if road.one_way else road.Lw * road.W) + shoulder_m - 1.5
        d_right_tp = road.right_edge_d(tp_cross_s) - (shoulder_m - 1.5)
        d_start_tp = d_left_tp if ev_actor["relation"] == "cross_left" else d_right_tp
        d_conf_tp = lane_offset(road.L, tp_k2, road.W)
        if turns_across:
            # Oncoming Left-Turn Across Path (LTAP): start driving normally in the inner oncoming lane
            # (d = +0.5*W, westbound) for 10 m, then execute a smooth 90-degree cubic-Bezier left turn
            # across both eastbound lanes through (tp_cross_s, d_conf_tp) and onto the right shoulder.
            d_opp = 0.5 * road.W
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
        if a["id"] in ctx.pair:
            ctx.agents[vid], spec_p = ctx.pair[a["id"]]
        elif a["type"] == "pedestrian":
            spec_p = place_pedestrian(ctx, a, vid, is_ev, v_a, beh, lane_k)
        elif a["relation"] == "beside" or beh == "cutting_in":
            spec_p = place_cut_in(ctx, a, vid, is_ev, v_a, beh, lane_k)
        elif ctx.junction is None:
            spec_p = place_road_actor(ctx, a, vid, is_ev, v_a, beh, lane_k)
        else:
            spec_p = place_junction_actor(ctx, a, vid, is_ev, v_a, beh, lane_k)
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
    dashcam_resolved = ctx.dashcam_resolved
    ev2 = ctx.case.ev2
    ev_actor = ctx.case.ev_actor
    event = ctx.case.event
    expect = ctx.expect
    idmap = ctx.idmap
    spec = ctx.spec
    crosses_road = ctx.crosses_road
    T = ctx.case.T
    third_party = ctx.case.third_party
    tp_t_c2 = ctx.tp_t_c2

    if third_party and not ctx.incomplete:
        t_third = tp_t_c2 if crosses_road else ctx.pair_t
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
    classify(ctx)
    ego_lane_changes(ctx)
    place_ego(ctx)
    add_synthetic_traffic(ctx)
    if ctx.crosses_road:
        plan_third_party(ctx)
    elif ctx.case.third_party:
        plan_pair(ctx)
    place_actors(ctx)
    finish_expectations(ctx)
    follow_measured(ctx)
