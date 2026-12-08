"""
Stage 8 - background traffic: vehicles measured in the video are replayed where they do not block the
corner case (Rules 2 and 3), then all trajectories are checked for 2D overlaps.
"""
import math

from agents.stages.stage08_background.stage08_road_frame import lane_offset
from agents.stages.common.constants import W
from agents.stages.stage08_background.deconflict import deconflict_all_trajectories
from agents.stages.common.kinematics import _ego_travel
from agents.stages.stage08_background.replay import _replay_agents, _replay_crossroad_agents


def background_traffic(ctx):
    """Replay the measured vehicles around the protected corridors, then deconflict every trajectory."""
    agents = ctx.agents
    agg_dt = ctx.case.agg_dt
    dashcam_resolved = ctx.dashcam_resolved
    dur_total_s = ctx.dur_total_s
    ego_start = ctx.ego_start
    ev2 = ctx.case.ev2
    ev_actor = ctx.case.ev_actor
    event = ctx.case.event
    expect = ctx.expect
    idmap = ctx.idmap
    lane_idx = ctx.lane_idx
    notes = ctx.notes
    plan_agents = ctx.plan_agents
    road = ctx.road
    s_ego = ctx.s_ego
    shoulder_m = ctx.shoulder_m
    spec = ctx.spec
    straight_tp_cross = ctx.case.straight_tp_cross
    straight_tp_ltap = ctx.case.straight_tp_ltap
    T = ctx.case.T
    tp_c1_delay = ctx.tp_c1_delay
    tp_cross_s = ctx.tp_cross_s
    tp_ltap_sd = ctx.tp_ltap_sd
    tp_t_c2 = ctx.tp_t_c2
    tp_t_cross = ctx.tp_t_cross
    v_e = ctx.case.v_e

    if road.kind == "straight" and spec.get("replay"):
        s_ego_t = _ego_travel(plan_agents["v1"], v_e)
        s_ego_rp0 = s_ego
        d_ego_off = lane_offset(road.L, lane_idx)
        corridors = []                       # (d left of the ego lane centre, s(t) from the ego start, t_end[, t_start[, half_d]])
        if plan_agents["v1"].get("mode") == "drive":
            corridors.append((0.0, s_ego_t, T + 0.5))
        protected_vids = {idmap.get(ev_actor["id"]) if ev_actor else None,
                          idmap.get(ev2["id"]) if ev2 else None} | set(dashcam_resolved or ())
        for vid_c, p in plan_agents.items():
            if vid_c == "v1" or not p:
                continue
            ic = p.get("intercept")
            if ic:                           # the cut-in car drives beside/ahead in its source lane, then crosses to ego lane
                if ic.get("cruise_speed_ms") is not None:
                    s_c0 = road.frame.to_sd(agents[vid_c]["x"], agents[vid_c]["y"])[0] - s_ego_rp0
                    vc = float(ic["cruise_speed_ms"])
                    s_ic_fn = lambda t, s0_=s_c0, vc_=vc: s0_ + vc_ * t
                else:
                    s_ic_fn = lambda t, lo_=float(ic.get("long_offset_m", 1.0)): s_ego_t(t) + lo_
                if abs(ic["lane_dst_d"] - ic["lane_src_d"]) > 4.0:
                    lead_ic = float(ic.get("lead_s", 1.4))
                    t_lc0 = max(0.0, T - lead_ic)
                    n_lanes = max(2, int(round(abs(ic["lane_dst_d"] - ic["lane_src_d"]) / W)))
                    lat_spd = max(float(ic.get("max_lateral_speed_ms", 1.5)), 2.2 if ic.get("cruise_speed_ms") is not None else 1.5)
                    dt_lane = W / max(lat_spd, 1.0)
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
                if straight_tp_ltap and vid_c == idmap.get(ev_actor["id"]) and tp_ltap_sd:
                    t_c_end = max(tp_t_c2, tp_t_cross + tp_c1_delay) + 0.8
                    t_cross_start = max(0.0, tp_t_cross + tp_c1_delay - 2.2)
                    # Protect the crossing zone only during the active turn window (not t=0..4s before c1 turns!)
                    corridors.append((0.0, lambda t, sc=tp_cross_s - s_ego_rp0: sc, t_c_end, t_cross_start, road.L * W + 4.0))
                    corridors.append((0.5 * W - d_ego_off, lambda t, sc=s_ev0 - s_ego_rp0: sc - 6.0 * t, min(t_c_end, t_cross_start + 1.0), 0.0, 2.0))
                elif p.get("polyline") and abs(agents[vid_c]["heading"] - road.lane_heading(s_ev0)) > 45.0:
                    t_c_end = (max(tp_t_c2, tp_t_cross + tp_c1_delay) + 0.8) if (straight_tp_cross and tp_t_cross is not None) else (T + 0.8)
                    corridors.append((0.0, lambda t, sc=s_ev0 - s_ego_rp0: sc, t_c_end, 0.0, road.L * W + 4.0))
                elif p.get("mode") == "drive":
                    ve = float(p.get("speed_kmh", 0.0)) / 3.6
                    t_d_end = (tp_t_c2 + 0.8) if (straight_tp_cross and tp_t_c2 is not None) else (T + 0.8)
                    corridors.append((d_ev0 - d_ego_off, lambda t, s0_=s_ev0 - s_ego_rp0, ve_=ve: s0_ + ve_ * t, t_d_end))
        notes += _replay_agents(spec["replay"], road, lane_idx, s_ego_rp0, agents, plan_agents, idmap,
                                corridors, duration_s=round(max(T, float(expect.get("time_s") or T)) + 5.0, 1),
                                shoulder_m=shoulder_m,
                                t_event_s=(float(expect.get("time_s")) if event["type"] != "none" else None))
    elif road.kind == "crossroad" and spec.get("replay"):
        corridors_2d = []
        t_c_hi = round(max(T, float(expect.get("time_s") or T)) + 1.5, 2)
        if plan_agents["v1"].get("mode") == "drive":
            s_ego_t = _ego_travel(plan_agents["v1"], v_e)
            # Oriented corridor along ego's northbound lane: half_long=6.5m, half_lat=2.1m (< 3.5m lane spacing!)
            corridors_2d.append((0.0, t_c_hi, lambda t, ex_=ego_start[0], ey_=ego_start[1], sf_=s_ego_t: (ex_, ey_ + sf_(t)), 90.0, 6.5, 2.1))
        protected_cr = {idmap.get(ev_actor["id"]) if ev_actor else None,
                        idmap.get(ev2["id"]) if ev2 else None} | set(dashcam_resolved or ())
        for vid_c in protected_cr:
            if not vid_c or vid_c == "v1" or vid_c not in agents or vid_c not in plan_agents:
                continue
            p_c = plan_agents[vid_c]
            if p_c.get("mode") != "drive":
                continue
            ax0, ay0 = float(agents[vid_c]["x"]), float(agents[vid_c]["y"])
            h_deg_c = float(agents[vid_c]["heading"])
            h_rad = math.radians(h_deg_c)
            vc_ms = float(p_c.get("speed_kmh", 0.0)) / 3.6
            t0_c = float((p_c.get("start") or {}).get("t", 0.0))
            corridors_2d.append((
                0.0, t_c_hi,
                lambda t, x0_=ax0, y0_=ay0, vx_=vc_ms * math.cos(h_rad), vy_=vc_ms * math.sin(h_rad), td_=t0_c:
                    (x0_ + vx_ * max(0.0, t - td_), y0_ + vy_ * max(0.0, t - td_)),
                h_deg_c, 6.5, 2.2,
            ))
        notes += _replay_crossroad_agents(
            spec["replay"], road, lane_idx, ego_start, agents, plan_agents, idmap,
            corridors_2d=corridors_2d, duration_s=round(max(T, float(expect.get("time_s") or T)) + 5.0, 1),
            t_event_s=(float(expect.get("time_s")) if event["type"] != "none" else None),
        )

    # Rule 2 & 3: Never fabricate synthetic branch cruisers (`br1`/`br2`), and enforce global 2D OBB non-intersection
    # across all actors over the entire scenario before writing outputs.
    t_dur_ref = max(T, float(expect.get("time_s") or T))
    if agg_dt is not None and agg_dt > 0.0:
        t_dur_ref = max(t_dur_ref, float(expect.get("time_s") or T) + agg_dt)
    dur_total_s = round(t_dur_ref + 5.0, 1)
    if spec.get("replay"):
        deconflict_all_trajectories(agents, plan_agents, idmap, expect, road, dur_total_s, notes)
    ctx.dur_total_s = dur_total_s
    ctx.notes = notes
