"""
Background traffic: vehicles measured in the video are replayed where they do not block the
corner case (Rules 2 and 3), then all trajectories are checked for 2D overlaps.
"""
import math

from agents.stages.stage4_imprint.road_frame import lane_offset
from agents.stages.stage4_imprint.deconflict import deconflict_all_trajectories, pose_functions
from agents.stages.stage4_imprint.kinematics import _ego_travel
from agents.stages.stage4_imprint.measured_scene import corridors_of
from agents.stages.stage4_imprint.replay import _replay_agents
from agents.stages.stage4_imprint.replay_net import replay_on_net
from agents.stages.stage4_imprint.waiting import place_waiting


def beside_road(road, lane_idx, s_ego, r):
    """Whether a measured vehicle spends a good part of its path beside the ego car's road, e.g. on a ramp."""
    d_ego = lane_offset(road.L, lane_idx, road.W)
    right = [d_ego + p[2] < road.right_edge_d(s_ego + p[1]) - 1.0 for p in r["path"]]
    left = [d_ego + p[2] > (0.0 if road.one_way else road.Lw * road.W) + 1.0 for p in r["path"]]
    return max(sum(right), sum(left)) > 0.3 * len(r["path"])


def _behind_wall(road, lane_idx, r):
    """Whether a vehicle measured beyond the wall on the left only seems to cross or turn there: which way it drives is not known."""
    d = sorted(lane_offset(road.L, lane_idx, road.W) + p[2] for p in r["path"])
    return r["kind"] in ("crossing", "turning") and d[len(d) // 2] > road.W


def background_traffic(ctx):
    """Replay the measured vehicles around the protected corridors, then deconflict every trajectory."""
    agents = ctx.agents
    agg_dt = ctx.case.agg_dt
    dashcam_resolved = ctx.dashcam_resolved
    dur_total_s = ctx.dur_total_s
    ev2 = ctx.case.ev2
    ev_actor = ctx.case.ev_actor
    event = ctx.case.event
    expect = ctx.expect
    idmap = ctx.idmap
    lane_idx = ctx.lane_start                # the measured positions count from the lane in which the ego car starts
    notes = ctx.notes
    plan_agents = ctx.plan_agents
    road = ctx.road
    s_ego = ctx.s_ego
    shoulder_m = ctx.shoulder_m
    spec = ctx.spec
    crosses_road = ctx.crosses_road
    turns_across = ctx.turns_across
    T = ctx.case.T
    tp_c1_delay = ctx.tp_c1_delay
    tp_cross_s = ctx.tp_cross_s
    tp_ltap_sd = ctx.tp_ltap_sd
    tp_t_c2 = ctx.tp_t_c2
    tp_t_cross = ctx.tp_t_cross
    v_e = ctx.case.v_e

    replay = list(spec.get("replay") or [])
    ways = {}
    t_hi = round(max(T, float(expect.get("time_s") or T)), 2)
    ctx.waiting = place_waiting(ctx, t_hi + 5.0)
    replay = [r for r in replay if r["id"] not in ctx.waiting]
    protected = {"v1"} | {idmap.get(a["id"]) for a in (ev_actor, ev2) if a} | set(dashcam_resolved or ())
    t_event = float(expect["time_s"]) if event["type"] != "none" else None
    behind = bool(spec["road"].get("opposite"))             # the oncoming traffic has a road of its own, behind a wall
    for r in [r for r in replay if behind and _behind_wall(road, lane_idx, r)]:
        replay.remove(r)
        notes.append("%s: behind the wall, its direction was not clear, not replayed" % r["id"])
    if road.junctions or behind:
        # with junctions on the way, who comes from or leaves to another road follows the lanes of the network; where only ramps
        # join, the vehicles on the ego car's own road are handled like on any other road, below
        on_net = replay if road.crossings() else [r for r in replay if r["kind"] != "parked" and (
            behind and r["kind"] == "oncoming" or road.junctions and beside_road(road, lane_idx, s_ego, r))]
        replay = [r for r in replay if r not in on_net]
        # without a crash the others have to keep clear of the ego car until the end of their tracks
        pose = pose_functions(agents, plan_agents, road, t_hi + (1.5 if t_event is not None else 9.0), expect)
        corridors = [(0.0, t_hi + 1.5, pose[v], 6.5, 2.1 if v == "v1" else 2.2) for v in sorted(x for x in protected if x)
                     if v in pose and plan_agents[v].get("mode") == "drive"]
        more, ways = replay_on_net(on_net, road, lane_idx, s_ego, agents, plan_agents, idmap, corridors, round(t_hi + 5.0, 1), t_event)
        notes += more
    if replay:
        s_ego_t = _ego_travel(plan_agents["v1"], v_e)
        s_ego_rp0 = s_ego
        d_ego_off = lane_offset(road.L, lane_idx, road.W)
        corridors = []                       # (d left of the ego lane centre, s(t) from the ego start, t_end[, t_start[, half_d]])
        if plan_agents["v1"].get("mode") == "drive":
            t_in, d_in = None, 0.0
            for s_c, lane in ctx.ego_lanes:
                t_c = next((0.1 * q for q in range(int(10 * (T + 5.0))) if s_ego_t(0.1 * q) >= s_c - s_ego), T + 5.0)
                corridors.append((d_in, s_ego_t, min(t_c + 1.5, T + 0.5)) + ((t_in,) if t_in else ()))
                t_in, d_in = max(t_c - 1.5, 0.0), lane_offset(road.L, lane, road.W) - d_ego_off
            if t_in is None or t_in < T + 0.5:
                corridors.append((d_in, s_ego_t, T + 0.5) + ((t_in,) if t_in else ()))
        protected_vids = {idmap.get(ev_actor["id"]) if ev_actor else None,
                          idmap.get(ev2["id"]) if ev2 else None} | set(dashcam_resolved or ())
        for vid_c, p in plan_agents.items():
            if vid_c == "v1" or not p:
                continue
            ic = p.get("intercept")
            if p.get("kinematic_track"):
                if vid_c in protected_vids:
                    corridors += corridors_of(p["kinematic_track"], road, s_ego_rp0, d_ego_off, T + 0.8)
            elif ic:                           # the cut-in car drives beside/ahead in its source lane, then crosses to ego lane
                if ic.get("cruise_speed_ms") is not None:
                    s_c0 = road.frame.to_sd(agents[vid_c]["x"], agents[vid_c]["y"])[0] - s_ego_rp0
                    vc = float(ic["cruise_speed_ms"])
                    s_ic_fn = lambda t, s0_=s_c0, vc_=vc: s0_ + vc_ * t
                else:
                    s_ic_fn = lambda t, lo_=float(ic.get("long_offset_m", 1.0)): s_ego_t(t) + lo_
                if abs(ic["lane_dst_d"] - ic["lane_src_d"]) > 4.0:
                    lead_ic = float(ic.get("lead_s", 1.4))
                    t_lc0 = max(0.0, T - lead_ic)
                    n_lanes = max(2, int(round(abs(ic["lane_dst_d"] - ic["lane_src_d"]) / road.W)))
                    lat_spd = max(float(ic.get("max_lateral_speed_ms", 1.5)), 2.2 if ic.get("cruise_speed_ms") is not None else 1.5)
                    dt_lane = road.W / max(lat_spd, 1.0)
                    corridors.append((ic["lane_src_d"] - d_ego_off, s_ic_fn, min(T + 0.5, t_lc0 + 0.8 * dt_lane), 0.0))
                    for m_i in range(1, n_lanes):
                        d_mid = ic["lane_src_d"] + (ic["lane_dst_d"] - ic["lane_src_d"]) * m_i / n_lanes
                        corridors.append((d_mid - d_ego_off, s_ic_fn, min(T + 0.5, t_lc0 + (m_i + 0.8) * dt_lane),
                                          max(0.0, t_lc0 + (m_i - 0.6) * dt_lane)))
                    corridors.append((ic["lane_dst_d"] - d_ego_off, s_ic_fn, T + 0.5,
                                      max(0.0, t_lc0 + (n_lanes - 0.8) * dt_lane)))
                else:
                    t_sweep0 = max(0.0, T - float(ic.get("lead_s", 1.4)) - 0.5)
                    corridors.append((ic["lane_src_d"] - d_ego_off, s_ic_fn, T + 0.5))
                    corridors.append((ic["lane_dst_d"] - d_ego_off, s_ic_fn, T + 0.5, t_sweep0))
            elif vid_c in agents and vid_c in protected_vids:
                s_ev0, d_ev0 = road.frame.to_sd(agents[vid_c]["x"], agents[vid_c]["y"])
                if turns_across and vid_c == idmap.get(ev_actor["id"]) and tp_ltap_sd:
                    t_c_end = max(tp_t_c2, tp_t_cross + tp_c1_delay) + 0.8
                    t_cross_start = max(0.0, tp_t_cross + tp_c1_delay - 2.2)
                    # Protect the crossing zone only during the active turn window (not t=0..4s before c1 turns!)
                    corridors.append((0.0, lambda t, sc=tp_cross_s - s_ego_rp0: sc, t_c_end, t_cross_start, road.L * road.W + 4.0))
                    corridors.append((0.5 * road.W - d_ego_off, lambda t, sc=s_ev0 - s_ego_rp0: sc - 6.0 * t, min(t_c_end, t_cross_start + 1.0), 0.0, 2.0))
                elif p.get("polyline") and abs(agents[vid_c]["heading"] - road.lane_heading(s_ev0)) > 45.0:
                    t_c_end = (max(tp_t_c2, tp_t_cross + tp_c1_delay) + 0.8) if (crosses_road and tp_t_cross is not None) else (T + 0.8)
                    corridors.append((0.0, lambda t, sc=s_ev0 - s_ego_rp0: sc, t_c_end, 0.0, road.L * road.W + 4.0))
                elif p.get("mode") == "drive":
                    ve = float(p.get("speed_kmh", 0.0)) / 3.6
                    t_d_end = (tp_t_c2 + 0.8) if (crosses_road and tp_t_c2 is not None) else (T + 0.8)
                    corridors.append((d_ev0 - d_ego_off, lambda t, s0_=s_ev0 - s_ego_rp0, ve_=ve: s0_ + ve_ * t, t_d_end))
        notes += _replay_agents(replay, road, lane_idx, s_ego_rp0, agents, plan_agents, idmap,
                                corridors, duration_s=round(max(T, float(expect.get("time_s") or T)) + 5.0, 1),
                                shoulder_m=shoulder_m,
                                t_event_s=(float(expect.get("time_s")) if event["type"] != "none" else None))
    # Rule 2 & 3: Never fabricate synthetic branch cruisers (`br1`/`br2`), and enforce global 2D OBB non-intersection
    # across all actors over the entire scenario before writing outputs.
    t_dur_ref = max(T, float(expect.get("time_s") or T))
    if agg_dt is not None and agg_dt > 0.0:
        t_dur_ref = max(t_dur_ref, float(expect.get("time_s") or T) + agg_dt)
    dur_total_s = round(t_dur_ref + 5.0, 1)
    if spec.get("replay"):
        deconflict_all_trajectories(agents, plan_agents, idmap, expect, road, dur_total_s, notes, ways)
    ctx.dur_total_s = dur_total_s
    ctx.notes = notes
