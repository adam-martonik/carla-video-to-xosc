"""
Stage 8 helpers: replay of the vehicles measured in the video (straight road and crossroad).
"""
import math

from agents.stages.stage08_background.stage08_road_frame import lane_offset
from agents.stages.stage08_background.stage08_vehicle_types import VEHICLE_HALF_LEN
from agents.stages.stage08_background.stage08_vehicle_types import VEHICLE_TYPES
from agents.stages.common.constants import CORRIDOR_HALF_D, CORRIDOR_HALF_S, DIVERGE_D_M, DIVERGE_LEN_M, SHOULDER_M, W
from agents.stages.common.kinematics import _interp
from agents.stages.stage06_map.generated import _on_carriageway, _smooth, lane_centres, snap_lane, split_index


def _in_corridor(times, ss, ds, corridors):
    """Whether a path (sampled at times) comes within half_d / CORRIDOR_HALF_S of a crash vehicle's planned position."""
    for c in corridors:
        d_c, s_c, t_end = c[0], c[1], c[2]
        t_start = c[3] if len(c) > 3 else 0.0
        half_d = c[4] if len(c) > 4 else CORRIDOR_HALF_D
        for t, s_, d_ in zip(times, ss, ds):
            if t_start <= t <= t_end and abs(d_ - d_c) < half_d and abs(s_ - s_c(t)) < CORRIDOR_HALF_S:
                return True
    return False


def enforce_replay_headway(tracks, static_obstacles=(), gap_margin=3.5):
    """Simultaneous time-stepped multi-agent headway + safe-lane-change solver.

    Steps across all timestamps in lock-step rather than a single initial-s pass, dynamically sorting
    front-to-back at every timestep so overtaking, merging, and multi-lane traffic NEVER pass through
    each other. Unsafe lateral merges into occupied target lanes are held smoothly in the current lane
    until longitudinal clearance opens, and longitudinal speeds obey physical accel/decel limits."""
    ACC_MAX, DEC_COMF, DEC_EMERG, V_MAX_ABS = 3.0, 4.5, 7.0, 30.0
    MAX_LAT_SPEED = 1.8
    for is_back in (False, True):
        group = [tr for tr in tracks if bool(tr.get("back")) == is_back]
        if not group:
            continue
        dir_sign = -1.0 if is_back else 1.0
        n_tr = len(group)
        n_t = max((len(tr["ts"]) for tr in group), default=0)
        if n_t == 0:
            continue

        s_meas = [list(tr["ss"]) for tr in group]
        d_meas = [list(tr["ds"]) for tr in group]
        v_cap = []
        init_spd = []
        for idx_tr, cur in enumerate(group):
            ts = cur["ts"]
            active = [k for k in range(len(ts)) if s_meas[idx_tr][k] is not None and d_meas[idx_tr][k] is not None]
            step_spds = []
            for idx_p, idx_c in zip(active, active[1:]):
                dt_raw = max(ts[idx_c] - ts[idx_p], 1e-3)
                sp_raw = dir_sign * (s_meas[idx_tr][idx_c] - s_meas[idx_tr][idx_p]) / dt_raw
                if 0.0 <= sp_raw <= 40.0:
                    step_spds.append(sp_raw)
            if step_spds:
                sp_sorted = sorted(step_spds)
                v_p90 = sp_sorted[min(len(sp_sorted) - 1, int(round(0.90 * (len(sp_sorted) - 1))))]
                v_cap.append(min(max(v_p90 * 1.15, 6.0), V_MAX_ABS))
                v0_cand = step_spds[0]
                if len(step_spds) >= 4:
                    head_med = sorted(step_spds[:4])[2]
                    if head_med > 1.0 and v0_cand > 1.4 * head_med:
                        v0_cand = head_med
                init_spd.append(min(v0_cand, v_cap[-1]))
            else:
                v_cap.append(15.0)
                init_spd.append(0.0)

        s_cur = [None] * n_tr
        d_cur = [None] * n_tr
        v_cur = [0.0] * n_tr
        prev_k = [None] * n_tr
        GIPPS_A = 3.0
        GIPPS_TAU = 0.65

        def _gipps_v(gap, ld_v):
            if gap <= 0.0:
                return 0.0
            at = GIPPS_A * GIPPS_TAU
            return max(0.0, -at + math.sqrt(at * at + ld_v * ld_v + 2.0 * GIPPS_A * gap))

        def _limits_against(cur_idx, s_pos, d_pos, placed_now):
            cur_type = group[cur_idx]["type"]
            s_lim = 1e9 if not is_back else -1e9
            v_safe_min = v_cap[cur_idx]
            v_obs_at_lim = v_cap[cur_idx]
            min_gap = 1e9
            for oth_idx, ls, ld_lat, ld_v in placed_now:
                if abs(ld_lat - d_pos) >= 2.4:
                    continue
                need = VEHICLE_HALF_LEN.get(cur_type, 2.4) + VEHICLE_HALF_LEN.get(group[oth_idx]["type"], 2.4) + gap_margin
                if dir_sign * (ls - s_pos) > -0.5 * need:
                    cand_lim = ls - dir_sign * need
                    if (not is_back and cand_lim < s_lim) or (is_back and cand_lim > s_lim):
                        s_lim = cand_lim
                        v_obs_at_lim = ld_v
                    gap = dir_sign * (ls - s_pos) - need
                    min_gap = min(min_gap, gap)
                    v_safe_min = min(v_safe_min, _gipps_v(gap, max(0.0, ld_v)))
            for st_s, st_d, st_type in static_obstacles:
                if abs(st_d - d_pos) >= 2.4:
                    continue
                need = VEHICLE_HALF_LEN.get(cur_type, 2.4) + VEHICLE_HALF_LEN.get(st_type, 2.4) + gap_margin
                if dir_sign * (st_s - s_pos) > -0.5 * need:
                    cand_lim = st_s - dir_sign * need
                    if (not is_back and cand_lim < s_lim) or (is_back and cand_lim > s_lim):
                        s_lim = cand_lim
                        v_obs_at_lim = 0.0
                    gap = dir_sign * (st_s - s_pos) - need
                    min_gap = min(min_gap, gap)
                    v_safe_min = min(v_safe_min, _gipps_v(gap, 0.0))
            return s_lim, v_safe_min, v_obs_at_lim, min_gap

        def _lateral_blocked(cur_idx, s_pos, d_prev, d_cand, placed_now_map, extra_pad=2.5):
            cur_type = group[cur_idx]["type"]
            hl_c = VEHICLE_HALF_LEN.get(cur_type, 2.4)
            # Check all other active vehicles (using already-updated step-k pose if available, else previous pose)
            for j in range(n_tr):
                if j == cur_idx:
                    continue
                if j in placed_now_map:
                    os_, od_, _ = placed_now_map[j]
                elif s_cur[j] is not None and d_cur[j] is not None:
                    os_, od_ = s_cur[j], d_cur[j]
                else:
                    continue
                # Block a lateral step or lane-change destination that moves INTO lateral conflict with a car beside us
                if abs(d_cand - od_) < 2.45 and abs(d_prev - od_) >= 2.15:
                    hl_o = VEHICLE_HALF_LEN.get(group[j]["type"], 2.4)
                    if abs(s_pos - os_) < hl_c + hl_o + extra_pad:
                        return True
            for st_s, st_d, st_type in static_obstacles:
                if abs(d_cand - st_d) < 2.45 and abs(d_prev - st_d) >= 2.15:
                    hl_o = VEHICLE_HALF_LEN.get(st_type, 2.4)
                    if abs(s_pos - st_s) < hl_c + hl_o + extra_pad:
                        return True
            return False

        for k in range(n_t):
            act_now = [
                i for i in range(n_tr)
                if k < len(group[i]["ts"]) and s_meas[i][k] is not None and d_meas[i][k] is not None
            ]
            if not act_now:
                continue
            # Dynamically sort front-to-back at THIS timestep (using live integrated s_cur for active vehicles)
            act_now.sort(key=lambda i: -dir_sign * (s_cur[i] if s_cur[i] is not None else s_meas[i][k]))
            placed_now = []
            placed_now_map = {}
            for i in act_now:
                cur = group[i]
                if prev_k[i] is None:
                    s0 = s_meas[i][k]
                    d0 = d_meas[i][k]
                    s_lim0, v_safe0, v_obs0, _ = _limits_against(i, s0, d0, placed_now)
                    if (not is_back and s0 >= s_lim0) or (is_back and s0 <= s_lim0):
                        s0 = s_lim0
                        v0 = min(init_spd[i], v_obs0)
                    else:
                        v0 = max(0.0, min(v_cap[i], v_safe0, init_spd[i]))
                    s_cur[i], d_cur[i], v_cur[i], prev_k[i] = s0, d0, v0, k
                    cur["ss"][k], cur["ds"][k] = s0, d0
                    placed_now.append((i, s0, d0, v0))
                    placed_now_map[i] = (s0, d0, v0)
                else:
                    pk = prev_k[i]
                    dt = max(cur["ts"][k] - cur["ts"][pk], 1e-3)
                    d_prev = d_cur[i]
                    d_want = d_meas[i][k]
                    if abs(d_want - d_prev) > 1e-3:
                        # Check BOTH the step AND the full lookahead lane-change destination (next ~2 s) before
                        # leaving the current lane so a vehicle never freezes straddling the lane divider.
                        step_d_raw = d_want - d_prev
                        dir_lat = 1.0 if step_d_raw > 0.0 else -1.0
                        d_dest = d_want
                        for k_la in range(k + 1, min(len(d_meas[i]), k + 11)):
                            d_la = d_meas[i][k_la]
                            if d_la is None:
                                break
                            if dir_lat * (d_la - d_dest) >= -0.05:
                                d_dest = d_la
                            else:
                                break
                        max_step_d = max(MAX_LAT_SPEED * dt, abs(d_meas[i][k] - d_meas[i][pk]) + 0.05)
                        d_cand = d_prev + max(-max_step_d, min(max_step_d, step_d_raw))
                        dest_blocked = abs(d_dest - d_prev) > 0.35 and _lateral_blocked(i, s_cur[i], d_prev, d_dest, placed_now_map, extra_pad=3.5)
                        if dest_blocked or _lateral_blocked(i, s_cur[i], d_prev, d_cand, placed_now_map, extra_pad=2.5):
                            d_use = d_prev
                        else:
                            d_use = d_cand
                    else:
                        d_use = d_prev
                    v_ref = max(0.0, min(v_cap[i], dir_sign * (s_meas[i][k] - s_meas[i][pk]) / dt))
                    err = dir_sign * (s_meas[i][pk] - s_cur[i])
                    v_des = max(0.0, min(v_cap[i], v_ref + max(-3.0, min(3.0, 0.5 * err))))
                    s_lim, v_safe_min, v_obs_at_lim, min_gap = _limits_against(i, s_cur[i], d_use, placed_now)
                    v_target = min(v_des, v_safe_min)
                    dec_lim = DEC_EMERG if min_gap < 4.0 else DEC_COMF
                    v_new = max(0.0, min(v_cap[i], max(v_cur[i] - dec_lim * dt, min(v_cur[i] + ACC_MAX * dt, v_target))))
                    s_new = s_cur[i] + dir_sign * v_new * dt
                    if not is_back:
                        if s_new > s_lim:
                            s_new = s_lim
                            v_new = min(v_new, max(0.0, v_obs_at_lim))
                        s_new = max(s_new, s_cur[i])
                    else:
                        if s_new < s_lim:
                            s_new = s_lim
                            v_new = min(v_new, max(0.0, v_obs_at_lim))
                        s_new = min(s_new, s_cur[i])
                    s_cur[i], d_cur[i], v_cur[i], prev_k[i] = s_new, d_use, v_new, k
                    cur["ss"][k], cur["ds"][k] = s_new, d_use
                    placed_now.append((i, s_new, d_use, v_new))
                    placed_now_map[i] = (s_new, d_use, v_new)
    return tracks


def _smooth_lane_offsets(road, s_list, lat_list, back, hyst=0.7, trans_m=25.0):
    """Snap lateral offsets along a replayed path to lane centres with hysteresis, and ramp any lane switch smoothly over
    `trans_m` metres so that measurement noise never causes abrupt zig-zags."""
    if not s_list:
        return []
    snapped = []
    cur_c = snap_lane(road, s_list[0], lat_list[0], back)
    for s_i, lat_i in zip(s_list, lat_list):
        cents = lane_centres(road, s_i, back)
        if not cents:
            snapped.append(lat_i)
            continue
        stay_c = min(cents, key=lambda c: abs(c - cur_c))
        near_c = min(cents, key=lambda c: abs(c - lat_i))
        if near_c != stay_c and abs(lat_i - near_c) + hyst < abs(lat_i - stay_c):
            cur_c = near_c
        else:
            cur_c = stay_c
        snapped.append(cur_c)
    out = list(snapped)
    for i in range(1, len(snapped)):
        if abs(snapped[i] - snapped[i - 1]) > 1.5:
            c_old, c_new = snapped[i - 1], snapped[i]
            s_mid = s_list[i]
            s_lo = s_mid - 0.5 * trans_m if s_mid - s_list[0] >= 0.5 * trans_m else s_mid
            s_hi = s_lo + trans_m
            for j, s_j in enumerate(s_list):
                if s_lo <= s_j <= s_hi:
                    f = _smooth((s_j - s_lo) / max(s_hi - s_lo, 1e-3))
                    out[j] = c_old + (c_new - c_old) * f
    return out


def _replay_agents(replay, road, lane_idx, s_ego0, agents, plan_agents, idmap, corridors=(), duration_s=15.0, shoulder_m=SHOULDER_M, t_event_s=None):
    """Vehicles measured in the video (agents/vehicle_tracks via spec.replay) replayed along their paths: path [t, s, d] in
    simulation time, metres along the road from the ego start and metres left of the ego lane centre.

    Rule 1 (SCENARIO_RULES.md): EVERY vehicle spawns at t = 0.0 and follows a decided, continuous path across the full
    scenario [0.0, duration_s + 3.0]. No mid-simulation `spawn_at_s` pop-ins and no mid-road despawns.
    Rule 2 & 3: Simultaneous multi-agent headway + lateral-change blocking prevents overtaking/merging overlaps; no blind
    longitudinal teleport-nudging that creates duplicate/phantom vehicles."""
    from agents.stages.stage08_background.stage08_scene_spec import color_rgb
    notes = []
    lw = getattr(road, "W", W)
    d_ego = lane_offset(road.L, lane_idx, lw)
    placed_sd = [(*road.frame.to_sd(a["x"], a["y"]), 0.0, a.get("type", "car")) for a in agents.values()]
    static_obs = [(*road.frame.to_sd(a["x"], a["y"]), a.get("type", "car"))
                  for vid_, a in agents.items() if (plan_agents.get(vid_) or {}).get("mode") == "static"]
    b_idx = split_index(road)
    br_sec = road.sections[b_idx] if b_idx is not None else None
    br_prev = road.sections[b_idx - 1] if b_idx is not None else None
    br_left = bool(br_sec and br_sec["branch"]["side"] == "left")
    br_edge_d = (-br_sec["m"] * lw) if (br_sec and br_left) else (-(br_sec["m"] + br_sec["n"]) * lw if br_sec else None)
    leave_j_br = (
        (list(range(br_prev["m"], br_sec["m"])) if br_left else list(range(br_sec["m"] + br_sec["n"], br_prev["m"] + br_prev["n"])))
        if (br_sec is not None and br_prev is not None) else []
    )
    n = len(agents) + 1
    kin_candidates = []
    for r in replay:
        path = [p for p in r["path"] if p[0] >= -0.5]
        if len(path) < 2:
            continue
        ts, ss, ds = [p[0] for p in path], [p[1] for p in path], [p[2] for p in path]
        is_free_path = r["kind"] in ("crossing", "turning")
        # Reclassify longitudinal "turning" tracks (e.g. perspective-drifting oncoming/same-direction cars) as
        # lane-following so they back-extrapolate onto the carriageway at t = 0 instead of hovering free-path.
        if r["kind"] == "turning":
            ds_span_t = abs(ss[-1] - ss[0])
            dd_span_t = abs(ds[-1] - ds[0])
            if ds_span_t >= 15.0 and ds_span_t > 1.8 * max(dd_span_t, 1.0):
                is_free_path = False
        back = (not is_free_path) and (r["kind"] == "oncoming" or (r["kind"] != "parked" and ss[-1] < ss[0]))
        eff_kind = ("oncoming" if back else "same") if (not is_free_path and r["kind"] == "turning") else r["kind"]
        sp = [p for p in r.get("speed") or [] if p[0] >= 0.0]
        v_sp_vals = [float(p[1]) / 3.6 for p in sp if p[1] is not None]
        v_med_sp = sorted(v_sp_vals)[len(v_sp_vals) // 2] if v_sp_vals else None
        v_first = (ss[1] - ss[0]) / max(ts[1] - ts[0], 1e-3)
        if v_sp_vals:
            v0_sp = v_sp_vals[0]
            # Filter noisy edge-frame pinhole speed spikes or far-field near-zero crawls (e.g. Video 2 r55 3.9 km/h)
            if len(v_sp_vals) >= 3 and v_med_sp >= 3.0:
                v_head = sorted(v_sp_vals[:min(4, len(v_sp_vals))])[min(4, len(v_sp_vals)) // 2]
                if v0_sp < 0.45 * v_med_sp or v0_sp > 1.55 * v_med_sp:
                    v0_sp = v_med_sp if (v_head < 0.45 * v_med_sp or v_head > 1.55 * v_med_sp) else v_head
            v_ext = (-1.0 if back else 1.0) * v0_sp
        else:
            v_ext = v_first
        v_ext = max(-28.0, min(28.0, v_ext))
        # Stabilize approaching oncoming cars with far-field perspective drift or near-field exit speed collapse
        # (e.g. Video 2 r55 drifting d=10.2->3.0 and slowing 11.7->0.0->0.6 m/s when exiting camera FOV).
        if eff_kind == "oncoming" and not is_free_path and ss[0] > ss[-1] + 10.0:
            half_ds_o = ds[max(0, len(ds) // 2):]
            tail_ds_o = ds[max(0, (3 * len(ds)) // 4):]
            d_near_o = sorted(tail_ds_o)[len(tail_ds_o) // 2] if tail_ds_o else ds[-1]
            if half_ds_o and (max(half_ds_o) - min(half_ds_o)) < 2.8 and _on_carriageway(road, s_ego0 + ss[0], d_ego + d_near_o, "oncoming"):
                ds = [d_near_o] * len(ds)
            has_rev_s = (ss[-1] > min(ss) + 0.5)
            has_wild_spd = bool(v_sp_vals and v_med_sp >= 4.0 and min(v_sp_vals) < 1.5 and max(v_sp_vals) > 3.0 * max(min(v_sp_vals), 0.1))
            if has_rev_s or has_wild_spd:
                v_onc_clean = max(v_med_sp or 0.0, (ss[0] - min(ss)) / max(ts[-1] - ts[0], 0.5))
                v_onc_clean = max(4.0, min(22.0, v_onc_clean))
                t_mid_o = ts[len(ts) // 2]
                s_mid_o = ss[len(ss) // 2]
                ss = [round(s_mid_o - v_onc_clean * (t_ - t_mid_o), 2) for t_ in ts]
                v_ext = -v_onc_clean
                sp = [[t_, round(v_onc_clean * 3.6, 1)] for t_ in ts]
                v_sp_vals = [v_onc_clean] * len(ts)
                v_med_sp = v_onc_clean
        spawn_t = 0.0
        s_obs0 = s_ego0 + ss[0]
        vtype_r = r["type"] if r["type"] in VEHICLE_TYPES else "car"
        branch_parent_j = None
        free_hold = False

        def _branch_d_rel(sr_val, j_val):
            s_b_val = br_sec["s0"]
            f_val = DIVERGE_D_M * _smooth((max(sr_val, s_b_val) - s_b_val) / DIVERGE_LEN_M) * (1.0 if br_left else -1.0)
            return (-(j_val + 0.5) * lw + f_val) - d_ego

        if eff_kind == "parked":
            # A late-observed low-speed track inside a live travel lane of a one-way freeway (e.g. Video 1 r80
            # seen at t=9 s in slow middle-lane traffic) is NOT a stationary car parked mid-freeway from t=0;
            # keep it as a slow-moving same-direction car in the traffic stream instead of freezing or dropping it.
            sr_pk = s_ego0 + ss[0]
            lat_pk = d_ego + ds[0]
            if road.one_way and ts[0] >= 4.0 and (road.right_edge_d(sr_pk) + 0.5) <= lat_pk <= -0.5:
                eff_kind = "same"
                v_slow_fw = 6.5
                v_ext = v_slow_fw
                ss = [round(ss[0] + v_slow_fw * (t_ - ts[0]), 2) for t_ in ts]
                sp = [[t_, round(v_slow_fw * 3.6, 1)] for t_ in ts]
                s0, d0 = ss[0] - v_ext * ts[0], ds[0]
            else:
                s0, d0 = ss[0], ds[0]
        elif is_free_path:
            # Always spawn at t = 0.0: back-extrapolate if it stays on paved road + shoulder, else hold at entry pose.
            s0, d0 = ss[0], ds[0]
            if ts[0] > 0.0:
                dt01 = max(ts[1] - ts[0], 0.1)
                vs0_fp = max(-15.0, min(15.0, (ss[1] - ss[0]) / dt01))
                vd0_fp = max(-10.0, min(10.0, (ds[1] - ds[0]) / dt01))
                sb_fp = ss[0] - vs0_fp * ts[0]
                db_fp = ds[0] - vd0_fp * ts[0]
                opp_edge_chk = 0.0 if road.one_way else road.Lw * lw
                pad_chk = min(float(shoulder_m), 1.5)
                sr_fp = s_ego0 + sb_fp
                lat_fp = d_ego + db_fp
                if (3.0 <= sr_fp <= road.length - 5.0
                        and (road.right_edge_d(sr_fp) - pad_chk) <= lat_fp <= (opp_edge_chk + pad_chk)):
                    s0, d0 = sb_fp, db_fp
                else:
                    free_hold = True
        elif ts[0] > 0.0:
            s0, d0 = ss[0] - v_ext * ts[0], ds[0]
        else:
            s0, d0 = _interp(0.0, ts, ss), _interp(0.0, ts, ds)

        s_road = s_ego0 + s0
        # Diverging-branch lane association:
        # 1) A car first observed past the fork s_b on a diverging ramp came from its parent lane `leave_j_br` before s_b.
        # 2) A car observed BEFORE s_b in a departing lane `leave_j_br` (e.g. Video 1 r3) should continue cleanly up the
        #    diverging branch past ts[-1] rather than holding a flat d_end that swerves sharply across the gore.
        if br_sec is not None and leave_j_br and not back and not is_free_path and eff_kind != "parked":
            s_b_val = br_sec["s0"]
            if ts[0] > 0.0 and s_obs0 > s_b_val:
                f_obs = DIVERGE_D_M * _smooth((s_obs0 - s_b_val) / DIVERGE_LEN_M) * (1.0 if br_left else -1.0)
                br_c_obs = [-(j + 0.5) * lw + f_obs for j in leave_j_br]
                main_c_obs = [lane_offset(road.L, k, lw) for k in road.lanes_at(s_obs0)]
                lat_obs0 = d_ego + ds[0]
                if br_c_obs and (not main_c_obs or min(abs(lat_obs0 - c) for c in br_c_obs) <= min(abs(lat_obs0 - c) for c in main_c_obs) + 0.5):
                    branch_parent_j = min(leave_j_br, key=lambda j: abs(lat_obs0 - (-(j + 0.5) * lw + f_obs)))
                    d0 = _branch_d_rel(s_road, branch_parent_j)
            else:
                s_end_obs = s_ego0 + ss[-1]
                lat_end_obs = d_ego + ds[-1]
                f_end = DIVERGE_D_M * _smooth((max(s_end_obs, s_b_val) - s_b_val) / DIVERGE_LEN_M) * (1.0 if br_left else -1.0)
                br_c_end = [-(j + 0.5) * lw + f_end for j in leave_j_br]
                if br_c_end and min(abs(lat_end_obs - c) for c in br_c_end) <= 0.55 * lw:
                    branch_parent_j = min(leave_j_br, key=lambda j: abs(lat_end_obs - (-(j + 0.5) * lw + f_end)))

        if corridors and (eff_kind == "parked" or is_free_path):
            v_last = (ss[-1] - ss[-2]) / max(ts[-1] - ts[-2], 1e-3)
            vd_last = (ds[-1] - ds[-2]) / max(ts[-1] - ts[-2], 1e-3) if is_free_path else 0.0
            t_obs0 = max(ts[0], 0.0)
            if eff_kind == "parked":
                obs_t, obs_s, obs_d = [k * 0.5 for k in range(40)], [s0] * 40, [d0] * 40
            else:
                pre_t_fp = [k * 0.25 for k in range(int(t_obs0 / 0.25))] if t_obs0 > 0.0 else []
                if free_hold:
                    pre_s_fp = [ss[0]] * len(pre_t_fp)
                    pre_d_fp = [ds[0]] * len(pre_t_fp)
                else:
                    pre_s_fp = [s0 + (ss[0] - s0) * (t_ / max(t_obs0, 1e-3)) for t_ in pre_t_fp]
                    pre_d_fp = [d0 + (ds[0] - d0) * (t_ / max(t_obs0, 1e-3)) for t_ in pre_t_fp]
                if ts[-1] >= t_obs0:
                    n_obs = max(int((ts[-1] - t_obs0) / 0.25) + 1, 2)
                    in_t = [t_obs0 + (ts[-1] - t_obs0) * k / (n_obs - 1) for k in range(n_obs)]
                    post = [ts[-1] + 0.25 * k for k in range(1, 13)]
                    obs_t = pre_t_fp + in_t + post
                    obs_s = pre_s_fp + [_interp(t_, ts, ss) for t_ in in_t] + [ss[-1] + v_last * (t_ - ts[-1]) for t_ in post]
                    obs_d = pre_d_fp + [_interp(t_, ts, ds) for t_ in in_t] + [ds[-1] + vd_last * (t_ - ts[-1]) for t_ in post]
                else:
                    post = [ts[-1] + 0.25 * k for k in range(1, 13)]
                    obs_t = pre_t_fp + post
                    obs_s = pre_s_fp + [ss[-1] + v_last * (t_ - ts[-1]) for t_ in post]
                    obs_d = pre_d_fp + [ds[-1] + vd_last * (t_ - ts[-1]) for t_ in post]
            if _in_corridor(obs_t, obs_s, obs_d, corridors):
                notes.append("%s: in the way of a crash vehicle before the crash, not replayed" % r["id"])
                continue

        if eff_kind != "parked" and not is_free_path and ts[0] > 0.0:
            def _d_rel_at(sr_chk):
                if branch_parent_j is not None:
                    return _branch_d_rel(sr_chk, branch_parent_j)
                return d0

            def _t0_slot_ok(s0_try, v_try):
                sr = s_ego0 + s0_try
                if not 3.0 <= sr <= road.length - 5.0:
                    return False
                lat_t = d_ego + _d_rel_at(sr)
                if not _on_carriageway(road, sr, lat_t, eff_kind):
                    return False
                lat_snap = snap_lane(road, sr, lat_t, back)
                for ps, pd, pt, ptype in placed_sd:
                    need_gap = VEHICLE_HALF_LEN.get(vtype_r, 2.4) + VEHICLE_HALF_LEN.get(ptype, 2.4) + 3.5
                    if abs(pt) < 1.5 and abs(sr - ps) < need_gap and abs(lat_snap - pd) < 2.4:
                        return False
                if corridors:
                    pre_t = [k * 0.25 for k in range(int(ts[0] / 0.25) + 1)]
                    pre_s = [s0_try + v_try * t_ for t_ in pre_t]
                    pre_d = [_d_rel_at(s_ego0 + s_) for s_ in pre_s]
                    if _in_corridor(pre_t, pre_s, pre_d, corridors):
                        return False
                return True

            if not _t0_slot_ok(s0, v_ext):
                found_t0 = False
                v_ref_abs = abs(v_ext)
                v_lo_c = 0.5 if v_ref_abs < 3.0 else max(1.5, 0.45 * v_ref_abs)
                v_hi_c = min(28.0, max(v_ref_abs * 1.40, v_ref_abs + 3.5))
                # First try small approach-speed refinements near the extrapolated t = 0 start
                if 3.0 <= s_road <= road.length - 5.0:
                    for mag in (2, 4, 6, 8, 10):
                        for delta in (-mag, mag):
                            s0_try = s0 + delta
                            v_try = (ss[0] - s0_try) / max(ts[0], 0.25)
                            v_fwd = -v_try if back else v_try
                            if v_lo_c <= v_fwd <= v_hi_c and _t0_slot_ok(s0_try, v_try):
                                s0, v_ext, s_road = s0_try, v_try, s_ego0 + s0_try
                                if branch_parent_j is not None:
                                    d0 = _branch_d_rel(s_road, branch_parent_j)
                                found_t0 = True
                                break
                        if found_t0:
                            break
                # If extrapolated t = 0 fell off the road entry (or hit a corridor/placed slot), find a valid
                # on-road t = 0 entry slot with a realistic approach speed close to measured speed (never a 2x rocket).
                if not found_t0 and 3.0 <= s_obs0 <= road.length - 5.0:
                    if not back:
                        sr_cands = [c for c in (4.0, 8.0, 14.0, 22.0, 32.0) if c < s_obs0 - 1.0]
                    else:
                        sr_cands = [c for c in (road.length - 6.0, road.length - 12.0, road.length - 20.0, road.length - 30.0) if c > s_obs0 + 1.0]
                    for sr_cand in sr_cands:
                        s0_try = sr_cand - s_ego0
                        v_try = (ss[0] - s0_try) / max(ts[0], 0.25)
                        v_fwd = -v_try if back else v_try
                        if v_lo_c <= v_fwd <= v_hi_c and _t0_slot_ok(s0_try, v_try):
                            s0, v_ext, s_road = s0_try, v_try, sr_cand
                            if branch_parent_j is not None:
                                d0 = _branch_d_rel(s_road, branch_parent_j)
                            found_t0 = True
                            break

        if not 3.0 <= s_road <= road.length - 5.0:
            notes.append("%s: measured start outside the road at t=0, not replayed" % r["id"])
            continue
        if corridors and eff_kind != "parked" and not is_free_path:
            if ts[0] > 0.0 and road.L < 4:
                pre = [k * 0.25 for k in range(int(ts[0] / 0.25) + 1)]
                pre_s_c = [s0 + v_ext * t_ for t_ in pre]
                pre_d_c = [_branch_d_rel(s_ego0 + s_, branch_parent_j) if branch_parent_j is not None else d0 for s_ in pre_s_c]
                if _in_corridor(pre, pre_s_c, pre_d_c, corridors):
                    notes.append("%s: in the way of a crash vehicle before the crash, not replayed" % r["id"])
                    continue
            if road.L < 4 and ts[-1] > ts[0]:
                n_oc = max(int((ts[-1] - ts[0]) / 0.25) + 1, 2)
                oc_t = [ts[0] + (ts[-1] - ts[0]) * k / (n_oc - 1) for k in range(n_oc)]
                oc_s = [_interp(t_, ts, ss) for t_ in oc_t]
                oc_d = [_interp(t_, ts, ds) for t_ in oc_t]
                if _in_corridor(oc_t, oc_s, oc_d, corridors):
                    notes.append("%s: in the way of a crash vehicle before the crash, not replayed" % r["id"])
                    continue
        lat = d_ego + d0
        if not is_free_path and not _on_carriageway(road, s_road, lat, eff_kind):
            d_med = sorted(ds)[len(ds) // 2]
            lat_med = d_ego + d_med
            # Approaching oncoming cars from far away (>35 m) can have far-field curve/perspective drift;
            # their near-field tail (last 25% of observations) gives the true oncoming lane offset.
            tail_ds = ds[max(0, (3 * len(ds)) // 4):]
            d_near = sorted(tail_ds)[len(tail_ds) // 2] if tail_ds else d_med
            lat_near = d_ego + d_near
            if eff_kind != "parked" and _on_carriageway(road, s_road, lat_med, eff_kind):
                d0, lat = d_med, lat_med
            elif eff_kind == "oncoming" and ss[0] > ss[-1] + 10.0 and _on_carriageway(road, s_road, lat_near, eff_kind):
                d0, lat = d_near, lat_near
                ds = [d_near] * len(ds)
            else:
                notes.append("%s: off the roads of the scene (%.1f m across), not replayed" % (r["id"], lat))
                continue
        if is_free_path:
            # Never hold a late post-event free-path vehicle parked mid-lane waiting for an event
            if free_hold and t_event_s is not None and ts[0] >= max(float(t_event_s) - 0.5, 3.5):
                notes.append("%s: post-event free-path entrant (t=%.1f s), not replayed" % (r["id"], ts[0]))
                continue
            opp_edge_fp = 0.0 if road.one_way else road.Lw * lw
            s_span_fp = max(ss) - min(ss)
            start_off_road = not ((road.right_edge_d(s_road) - 1.5) <= lat <= (opp_edge_fp + 1.5))
            if s_span_fp < 1.5 and start_off_road:
                notes.append("%s: off the roads of the scene (%.1f m across), not replayed" % (r["id"], lat))
                continue
            n_on_road = sum(
                1 for s_i, d_i in zip(ss, ds)
                if (road.right_edge_d(s_ego0 + s_i) - 0.5) <= (d_ego + d_i) <= (opp_edge_fp + 0.5)
            )
            if n_on_road < 2 or n_on_road < 0.6 * len(ss):
                notes.append("%s: off the roads of the scene (%.1f m across), not replayed" % (r["id"], lat))
                continue
            pad_fp = min(float(shoulder_m), 1.5)
            lat_lo_fp = road.right_edge_d(s_road) - pad_fp
            lat_hi_fp = opp_edge_fp + pad_fp
            lat0 = max(lat_lo_fp, min(lat_hi_fp, lat))
            x_a, y_a = road.frame.to_xy(s_road, lat0)
            lat1 = max(road.right_edge_d(s_ego0 + ss[1]) - pad_fp, min(opp_edge_fp + pad_fp, d_ego + ds[1]))
            x_b, y_b = road.frame.to_xy(s_ego0 + ss[1], lat1)
            heading = math.degrees(math.atan2(y_b - y_a, x_b - x_a)) if math.hypot(x_b - x_a, y_b - y_a) > 0.05 else road.lane_heading(s_road)
        elif eff_kind == "parked":
            opp_edge = 0.0 if road.one_way else road.Lw * lw
            if road.right_edge_d(s_road) <= lat <= opp_edge:
                on_opp = lat > 0.0 and not road.one_way
                lat0 = snap_lane(road, s_road, lat, oncoming=on_opp)
                heading = road.lane_heading(s_road) + (180.0 if on_opp else 0.0)
            else:
                lat0 = lat
                heading = road.lane_heading(s_road)
        else:
            lat0 = snap_lane(road, s_road, lat, back)
            heading = road.lane_heading(s_road) + (180.0 if back else 0.0)

        def _is_too_close(sr_chk, lat_chk, st_chk):
            for ps, pd, pt, ptype in placed_sd:
                need_gap = VEHICLE_HALF_LEN.get(vtype_r, 2.4) + VEHICLE_HALF_LEN.get(ptype, 2.4) + 3.5
                if abs(st_chk - pt) < 1.5 and abs(sr_chk - ps) < need_gap and abs(lat_chk - pd) < 2.4:
                    return True
            return False

        if _is_too_close(s_road, lat0, 0.0):
            # Never pop in mid-sim and never blind-teleport an overlapping car +9/+15/+22 m (which spawns phantom duplicates).
            notes.append("%s: too close to a vehicle already placed at t=0, not replayed" % r["id"])
            continue
        x0, y0 = road.frame.to_xy(s_road, lat0)
        vid = "v%d" % n
        n += 1
        agents[vid] = {"type": vtype_r, "x": x0, "y": y0, "heading": heading}
        placed_sd.append((s_road, lat0, 0.0, vtype_r))
        idmap[r["id"]] = vid
        if eff_kind == "parked":
            plan = {"mode": "static"}
            static_obs.append((s_road, lat0, vtype_r))
        else:
            pts = [(s0, d0)]
            if branch_parent_j is not None and s_road < br_sec["s0"] < s_obs0:
                s_b_rel = br_sec["s0"] - s_ego0
                pts.append((s_b_rel, _branch_d_rel(br_sec["s0"], branch_parent_j)))
            pts += [(s_, d_) for t_, s_, d_ in zip(ts, ss, ds) if t_ > 0.0]
            s_end, d_end = pts[-1]
            if not is_free_path:
                step = -4.0 if back else 4.0
                s_c = s_end
                while (s_c + step >= 3.0 - s_ego0) if back else (s_c + step <= road.end_s - s_ego0):
                    s_c += step
                    d_c = _branch_d_rel(s_ego0 + s_c, branch_parent_j) if branch_parent_j is not None else d_end
                    pts.append((s_c, d_c))
                dense = [pts[0]]                       # a point every 4 m along the road: a long chord would cut a bend
                for (sa, da), (sb, db) in zip(pts, pts[1:]):
                    n_in = max(int(math.ceil(abs(sb - sa) / 4.0)), 1)
                    dense += [(sa + (sb - sa) * i / n_in, da + (db - da) * i / n_in) for i in range(1, n_in + 1)]
                sm_lats = _smooth_lane_offsets(road, [s_ego0 + s_ for s_, _ in dense], [d_ego + d_ for _, d_ in dense], back)
                poly = [list(road.frame.to_xy(s_ego0 + s_, lat_i)) for (s_, _), lat_i in zip(dense, sm_lats)]
            else:
                poly = [list(road.frame.to_xy(s_ego0 + s_, d_ego + d_)) for s_, d_ in pts]
            v0 = 0.0 if (is_free_path and free_hold and ts[0] > 0.0) else (abs(v_ext) * 3.6 if ts[0] > 0.0 or not sp else sp[0][1])
            prof = [[0.0, round(v0, 1)]] + [p for p in sp if p[0] > 0.0]
            v0 = float(v0)
            plan = {"mode": "drive", "speed_kmh": round(v0, 1), "already_moving": bool(v0 > 3.0), "avoid": True,
                    "polyline": [[round(x, 2), round(y, 2)] for x, y in poly], "speed_profile": prof}
            v_last_obs = (ss[-1] - ss[-2]) / max(ts[-1] - ts[-2], 1e-3)
            vd_last_obs = (ds[-1] - ds[-2]) / max(ts[-1] - ts[-2], 1e-3)
            v_post = v_last_obs if is_free_path else (((-1.0 if back else 1.0) * max(sp[-1][1] / 3.6, 2.0)) if sp else v_last_obs)
            if eff_kind == "oncoming" and not is_free_path and v_med_sp is not None and v_med_sp >= 4.0 and abs(v_post) < 0.4 * v_med_sp:
                v_post = -v_med_sp
            v_post = max(-28.0, min(28.0, v_post))
            vd_post = max(-15.0, min(15.0, vd_last_obs)) if is_free_path else 0.0
            kin_candidates.append({
                "vid": vid, "rid": r["id"], "type": vtype_r, "back": back, "free_path": is_free_path,
                "free_hold": free_hold, "branch_parent_j": branch_parent_j,
                "spawn_t": 0.0, "ts_raw": ts, "ss_raw": ss, "ds_raw": ds, "s0": s0, "d0": d0,
                "v_ext": v_ext, "v_post": v_post, "vd_post": vd_post,
            })
        if r.get("color"):
            plan["color"] = color_rgb(r["color"])
        if isinstance(r.get("signals"), dict):
            plan["signals"] = dict(r["signals"])
        plan["replay"] = r["id"]
        plan_agents[vid] = plan

    if kin_candidates:
        ts_grid = [round(0.2 * i, 2) for i in range(int(round((duration_s + 3.0) / 0.2)) + 1)]
        kin_tracks = []
        free_tracks = []
        for kc in kin_candidates:
            ts_r, ss_r, ds_r = kc["ts_raw"], kc["ss_raw"], kc["ds_raw"]
            if kc.get("free_path"):
                # Keep crossing/turning vehicles on their smoothed (s(t), d(t)) path over the full [0.0 .. T_end]
                # window, clipped to paved road + shoulder and clamped cleanly at the boundary (never despawning).
                s_arr, d_arr = [None] * len(ts_grid), [None] * len(ts_grid)
                t_stop = min(ts_r[-1] + 2.0, duration_s + 2.0)
                opp_edge_g = 0.0 if road.one_way else road.Lw * lw
                pad_g = min(float(shoulder_m), 1.5)
                pad_exit = max(float(shoulder_m) + 2.5, 5.5)
                last_ok_sd = None
                for idx_g, tg in enumerate(ts_grid):
                    if tg <= ts_r[0]:
                        if kc.get("free_hold") or ts_r[0] <= 1e-6:
                            sg, dg = s_ego0 + ss_r[0], d_ego + ds_r[0]
                        else:
                            frac = max(0.0, min(1.0, tg / ts_r[0]))
                            sg = s_ego0 + kc["s0"] + (ss_r[0] - kc["s0"]) * frac
                            dg = d_ego + kc["d0"] + (ds_r[0] - kc["d0"]) * frac
                    elif tg <= ts_r[-1]:
                        sg = s_ego0 + _interp(tg, ts_r, ss_r)
                        dg = d_ego + _interp(tg, ts_r, ds_r)
                    elif tg <= t_stop:
                        sg = s_ego0 + ss_r[-1] + kc["v_post"] * (tg - ts_r[-1])
                        dg = d_ego + ds_r[-1] + kc["vd_post"] * (tg - ts_r[-1])
                    else:
                        sg, dg = (last_ok_sd if last_ok_sd is not None else (s_ego0 + ss_r[-1], d_ego + ds_r[-1]))
                    pad_now = pad_exit if tg > ts_r[-1] else pad_g
                    in_b = 3.0 <= sg <= road.end_s and (road.right_edge_d(sg) - pad_now) <= dg <= (opp_edge_g + pad_now)
                    if in_b:
                        s_arr[idx_g], d_arr[idx_g] = sg, dg
                        last_ok_sd = (sg, dg)
                    elif last_ok_sd is not None:
                        s_arr[idx_g], d_arr[idx_g] = last_ok_sd
                free_tracks.append({"id": kc["rid"], "vid": kc["vid"], "type": kc["type"], "back": False,
                                    "free_path": True, "ts": ts_grid, "ss": s_arr, "ds": d_arr})
                continue
            bpj = kc.get("branch_parent_j")
            d_span = (max(ds_r) - min(ds_r)) if ds_r else 0.0
            on_branch = bpj is not None
            if not on_branch and br_sec is not None and ds_r and ss_r:
                lats_r = [d_ego + dd for dd in ds_r]
                if br_left and any(lt >= br_edge_d - 0.5 * lw for lt in lats_r):
                    on_branch = True
                elif (not br_left) and any(lt <= br_edge_d + 0.5 * lw for lt in lats_r):
                    on_branch = True
            d_flat = sorted(ds_r)[len(ds_r) // 2] if (ds_r and d_span < 2.8 and not on_branch) else None
            # On a curved road, a car first observed far ahead (>= 30 m) that approaches into the near field with
            # steady near-field lane offset suffers far-field perspective drift rather than a real multi-lane swerve
            # (e.g. Video 1 r5 drifting d=1.4 -> 7.1 m on a R=187 m curve): lock to its accurate near-field lane.
            if d_flat is None and not on_branch and not kc["back"] and ds_r and ss_r and len(ds_r) >= 4:
                h_start_r = road.lane_heading(min(s_ego0, road.length - 1.0))
                h_mid_r = road.lane_heading(min(s_ego0 + 120.0, road.length - 1.0))
                road_bend_deg = abs(((h_mid_r - h_start_r + 180.0) % 360.0) - 180.0)
                tail_dr = ds_r[max(0, (2 * len(ds_r)) // 3):]
                if road_bend_deg >= 4.0 and ss_r[0] >= 30.0 and (max(tail_dr) - min(tail_dr)) < 2.2:
                    d_near_c = sorted(tail_dr)[len(tail_dr) // 2]
                    if _on_carriageway(road, s_ego0 + ss_r[-1], d_ego + d_near_c, "same"):
                        d_flat = d_near_c
            s_arr, d_arr = [None] * len(ts_grid), [None] * len(ts_grid)
            act_idx, act_s, act_d = [], [], []
            for idx_g, tg in enumerate(ts_grid):
                if tg <= ts_r[0]:
                    sg = s_ego0 + kc["s0"] + kc["v_ext"] * tg
                    if bpj is not None:
                        s_b_val = br_sec["s0"]
                        f_g = DIVERGE_D_M * _smooth((max(sg, s_b_val) - s_b_val) / DIVERGE_LEN_M) * (1.0 if br_left else -1.0)
                        dg = -(bpj + 0.5) * lw + f_g
                    else:
                        dg = d_ego + (d_flat if d_flat is not None else kc["d0"])
                elif tg <= ts_r[-1]:
                    sg = s_ego0 + _interp(tg, ts_r, ss_r)
                    if bpj is not None:
                        s_b_val = br_sec["s0"]
                        f_g = DIVERGE_D_M * _smooth((max(sg, s_b_val) - s_b_val) / DIVERGE_LEN_M) * (1.0 if br_left else -1.0)
                        dg = -(bpj + 0.5) * lw + f_g
                    else:
                        dg = d_ego + (d_flat if d_flat is not None else _interp(tg, ts_r, ds_r))
                else:
                    sg = s_ego0 + ss_r[-1] + kc["v_post"] * (tg - ts_r[-1])
                    if bpj is not None:
                        s_b_val = br_sec["s0"]
                        f_g = DIVERGE_D_M * _smooth((max(sg, s_b_val) - s_b_val) / DIVERGE_LEN_M) * (1.0 if br_left else -1.0)
                        dg = -(bpj + 0.5) * lw + f_g
                    else:
                        dg = d_ego + (d_flat if d_flat is not None else ds_r[-1])
                # Clamp smoothly to [3.0, road.end_s] so no vehicle disappears mid-scenario; headway queues behind road end
                sg = max(3.0, min(road.end_s, sg))
                act_idx.append(idx_g)
                act_s.append(sg)
                act_d.append(dg)
            if act_idx:
                sm_d = _smooth_lane_offsets(road, act_s, act_d, kc["back"])
                # Apply lateral rate-limiting & gore-guard BEFORE headway solving so lateral shifts cannot undo headway!
                if len(act_idx) >= 2:
                    prev_t_r, prev_s_r, d_cur_r = ts_grid[act_idx[0]], act_s[0], sm_d[0]
                    for j_r in range(1, len(act_idx)):
                        dt_r = max(ts_grid[act_idx[j_r]] - prev_t_r, 1e-3)
                        s_cur_r = act_s[j_r]
                        step_s_r = abs(s_cur_r - prev_s_r)
                        br_dd_r = 0.0
                        if br_sec is not None and s_cur_r > br_sec["s0"]:
                            s_b_r = br_sec["s0"]
                            f0_r = DIVERGE_D_M * _smooth((max(prev_s_r, s_b_r) - s_b_r) / DIVERGE_LEN_M)
                            f1_r = DIVERGE_D_M * _smooth((s_cur_r - s_b_r) / DIVERGE_LEN_M)
                            br_dd_r = abs(f1_r - f0_r)
                        max_dd_r = 0.0 if step_s_r < 0.4 else (min(1.8 * dt_r, 0.22 * step_s_r) + 1.2 * br_dd_r)
                        d_cur_r = d_cur_r + max(-max_dd_r, min(max_dd_r, sm_d[j_r] - d_cur_r))
                        if br_sec is not None and leave_j_br and s_cur_r > br_sec["s0"]:
                            f_cur_r = DIVERGE_D_M * _smooth((s_cur_r - br_sec["s0"]) / DIVERGE_LEN_M)
                            if br_left:
                                main_edge_r = -br_sec["m"] * lw
                                br_inner_r = -(max(leave_j_br) + 1) * lw + f_cur_r
                                if main_edge_r < d_cur_r < br_inner_r:
                                    d_cur_r = sm_d[j_r]
                            else:
                                main_edge_r = -(br_sec["m"] + br_sec["n"]) * lw
                                br_inner_r = -min(leave_j_br) * lw - f_cur_r
                                if br_inner_r < d_cur_r < main_edge_r:
                                    d_cur_r = sm_d[j_r]
                        sm_d[j_r] = d_cur_r
                        prev_t_r, prev_s_r = ts_grid[act_idx[j_r]], s_cur_r
                for idx_g, sg, dg in zip(act_idx, act_s, sm_d):
                    s_arr[idx_g] = sg
                    d_arr[idx_g] = dg
            kin_tracks.append({"id": kc["rid"], "vid": kc["vid"], "type": kc["type"], "back": kc["back"],
                               "free_path": False, "ts": ts_grid, "ss": s_arr, "ds": d_arr})
        if kin_tracks:
            enforce_replay_headway(kin_tracks, static_obstacles=static_obs)
        for kt_d in kin_tracks + free_tracks:
            ts_k, ss_k, ds_k = kt_d["ts"], kt_d["ss"], kt_d["ds"]
            act_k = [i for i in range(len(ts_k)) if ss_k[i] is not None and ds_k[i] is not None]
            vid, rid = kt_d["vid"], kt_d["id"]
            pts_ok = [(t_g, s_g, d_g) for t_g, s_g, d_g in zip(ts_k, ss_k, ds_k)
                      if s_g is not None and d_g is not None]
            if len(pts_ok) < 2:
                notes.append("%s: blocked outside road after headway adjustment, not replayed" % rid)
                agents.pop(vid, None)
                plan_agents.pop(vid, None)
                idmap.pop(rid, None)
                continue
            if corridors and _in_corridor([p[0] for p in pts_ok], [p[1] - s_ego0 for p in pts_ok],
                                          [p[2] - d_ego for p in pts_ok], corridors):
                # Before dropping a real vehicle that grazed a crash corridor, try shifting it cleanly along its own
                # lane (ahead/behind the crash sweep) or one lane outward (NEVER into ego's own lane).
                rescued_pts = None
                if not kt_d.get("free_path") and road.L >= 4:
                    nudge_cands = [
                        (10.0, 0.0), (-10.0, 0.0), (16.0, 0.0), (-16.0, 0.0),
                        (24.0, 0.0), (-24.0, 0.0), (34.0, 0.0), (-34.0, 0.0),
                        (46.0, 0.0), (-46.0, 0.0),
                        (0.0, lw), (0.0, -lw),
                        (12.0, lw), (12.0, -lw), (-12.0, lw), (-12.0, -lw),
                        (24.0, lw), (24.0, -lw), (-24.0, lw), (-24.0, -lw),
                    ]
                    other_tracks = [o for o in kin_tracks if o["vid"] != vid and o["vid"] in agents]
                    other_maps = [
                        (o, {round(t_, 2): (s_, d_) for t_, s_, d_ in zip(o["ts"], o["ss"], o["ds"])
                             if s_ is not None and d_ is not None})
                        for o in other_tracks
                    ]
                    hl_me = VEHICLE_HALF_LEN.get(kt_d["type"], 2.4)
                    for ds_sh, dd_sh in nudge_cands:
                        s0_cand = pts_ok[0][1] + ds_sh
                        if not (3.0 <= s0_cand <= road.end_s - 20.0):
                            continue
                        cand_pts = []
                        ok_c = True
                        for t_g, s_g, d_g in pts_ok:
                            sc_n = max(3.0, min(road.end_s, s_g + ds_sh))
                            cents_n = lane_centres(road, sc_n, oncoming=kt_d["back"])
                            dc_raw = d_g + dd_sh
                            if not cents_n or min(abs(dc_raw - c_) for c_ in cents_n) > 1.2:
                                ok_c = False
                                break
                            dc_n = min(cents_n, key=lambda c_: abs(c_ - dc_raw))
                            if abs(dc_n - d_ego) < 2.0:
                                ok_c = False
                                break
                            cand_pts.append((t_g, sc_n, dc_n))
                        if not ok_c or len(cand_pts) < 2:
                            continue
                        if _in_corridor([p[0] for p in cand_pts], [p[1] - s_ego0 for p in cand_pts],
                                        [p[2] - d_ego for p in cand_pts], corridors):
                            continue
                        # Verify spawn and timestamp-aligned trajectory clearance against static & other vehicles
                        clash = False
                        for st_s, st_d, st_t in static_obs:
                            need_st = hl_me + VEHICLE_HALF_LEN.get(st_t, 2.4) + 2.5
                            if any(abs(st_d - p[2]) < 2.3 and abs(p[1] - st_s) < need_st for p in cand_pts):
                                clash = True
                                break
                        if not clash:
                            for ot, ot_map in other_maps:
                                need_ot = hl_me + VEHICLE_HALF_LEN.get(ot["type"], 2.4) + 2.5
                                for p_c in cand_pts:
                                    op = ot_map.get(round(p_c[0], 2))
                                    if op is not None and abs(op[1] - p_c[2]) < 2.3 and abs(op[0] - p_c[1]) < need_ot:
                                        clash = True
                                        break
                                if clash:
                                    break
                        if not clash:
                            rescued_pts = cand_pts
                            for idx_u, p_u in zip(act_k, cand_pts):
                                ss_k[idx_u], ds_k[idx_u] = p_u[1], p_u[2]
                            break
                if rescued_pts is not None:
                    pts_ok = rescued_pts
                else:
                    notes.append("%s: in the way of a crash vehicle before the crash, not replayed" % rid)
                    agents.pop(vid, None)
                    plan_agents.pop(vid, None)
                    idmap.pop(rid, None)
                    continue
            xys = [road.frame.to_xy(p[1], p[2]) for p in pts_ok]
            _wrap = lambda a: ((a + 180.0) % 360.0) - 180.0
            kt_rows = []
            is_fp = bool(kt_d.get("free_path"))
            for j, (t_g, s_g, d_g) in enumerate(pts_ok):
                x_j, y_j = xys[j]
                if j + 1 < len(pts_ok):
                    dt_j = max(pts_ok[j + 1][0] - t_g, 1e-3)
                    dx_j, dy_j = xys[j + 1][0] - x_j, xys[j + 1][1] - y_j
                else:
                    dt_j = max(t_g - pts_ok[j - 1][0], 1e-3)
                    dx_j, dy_j = x_j - xys[j - 1][0], y_j - xys[j - 1][1]
                step_dist = math.hypot(dx_j, dy_j)
                spd_j = step_dist / dt_j
                h_road = road.lane_heading(s_g) + (180.0 if kt_d["back"] else 0.0)
                if is_fp:
                    if step_dist > 0.08:
                        h_des = math.degrees(math.atan2(dy_j, dx_j))
                    else:
                        h_des = kt_rows[-1][3] if kt_rows else h_road
                    max_yaw_rate = 65.0
                else:
                    if step_dist > 0.1:
                        h_raw = math.degrees(math.atan2(dy_j, dx_j))
                        dh_road = max(-18.0, min(18.0, _wrap(h_raw - h_road)))
                        blend = 1.0 if step_dist >= 0.4 else (step_dist - 0.1) / 0.3
                        h_des = h_road + blend * dh_road
                    else:
                        h_des = h_road
                    max_yaw_rate = 30.0
                if kt_rows:
                    dh = max(-max_yaw_rate * dt_j, min(max_yaw_rate * dt_j, _wrap(h_des - kt_rows[-1][3])))
                    h_j = _wrap(kt_rows[-1][3] + dh)
                else:
                    h_j = _wrap(h_des)
                kt_rows.append([round(t_g, 2), round(x_j, 2), round(y_j, 2), round(h_j, 1), round(spd_j, 2)])
            agents[vid]["x"], agents[vid]["y"], agents[vid]["heading"] = kt_rows[0][1], kt_rows[0][2], kt_rows[0][3]
            plan_agents[vid]["kinematic_track"] = kt_rows
            plan_agents[vid]["speed_kmh"] = round(kt_rows[0][4] * 3.6, 1)
            plan_agents[vid]["already_moving"] = bool(kt_rows[0][4] > 0.8)
    return notes


def _replay_crossroad_agents(replay, road, lane_idx, ego_start, agents, plan_agents, idmap,
                             corridors_2d=(), duration_s=15.0, t_event_s=None):
    """Replay measured dashcam vehicles on a crossroad map.
    Road-frame (s ahead of ego_start, d left of ego lane) maps to SUMO crossroad world coordinates
    (wx = ego_x - d, wy = ego_y0 + s), since ego drives northbound (+y, heading 90 deg)."""
    from agents.stages.stage08_background.stage08_scene_spec import color_rgb

    notes = []
    ego_x, ego_y0 = float(ego_start[0]), float(ego_start[1])
    cx, cy = float(road.C[0]), float(road.C[1])
    lw = getattr(road, "W", W)
    arm_w = road.L * lw
    placed_xy = [
        (float(a["x"]), float(a["y"]), float((plan_agents.get(vid_) or {}).get("spawn_at_s") or 0.0),
         a.get("type", "car"), float(a.get("heading", 90.0)))
        for vid_, a in agents.items()
    ]
    n = len(agents) + 1
    _wrap = lambda a: ((a + 180.0) % 360.0) - 180.0
    cr_moving = []     # {"vid", "axis", "lane", "dir_s", "vtype", "pts": [(tg, wx, wy), ...]}
    cr_static = [
        (float(a["x"]), float(a["y"]), a.get("type", "car"))
        for vid_, a in agents.items() if (plan_agents.get(vid_) or {}).get("mode") == "static"
    ]

    def _overlaps_placed_cr(x_c, y_c, t_c, vt_c, h_c):
        """Oriented 2D vehicle footprint check so cars in adjacent 3.5 m lanes are never dropped as 'too close'."""
        hc_rad = math.radians(float(h_c))
        ch, sh = math.cos(hc_rad), math.sin(hc_rad)
        hl_c = VEHICLE_HALF_LEN.get(vt_c, 2.4)
        for px, py, pt, ptype, ph in placed_xy:
            if abs(t_c - pt) >= 1.5:
                continue
            dx, dy = x_c - px, y_c - py
            hl_p = VEHICLE_HALF_LEN.get(ptype, 2.4)
            need_long = hl_c + hl_p + 1.5
            if math.hypot(dx, dy) > need_long + 1.0:
                continue
            along = abs(dx * ch + dy * sh)
            across = abs(-dx * sh + dy * ch)
            if along < need_long and across < 2.15:
                return True
        return False

    def _in_corridor_2d(pts_txy):
        for entry in corridors_2d:
            if len(entry) == 6:
                t_lo, t_hi, fn_xy, h_deg, half_long, half_lat = entry
                hr = math.radians(float(h_deg))
                ch, sh = math.cos(hr), math.sin(hr)
                for tg, wx, wy in pts_txy:
                    if t_lo <= tg <= t_hi:
                        qx, qy = fn_xy(tg)
                        dx, dy = wx - qx, wy - qy
                        along = abs(dx * ch + dy * sh)
                        across = abs(-dx * sh + dy * ch)
                        if along < half_long and across < half_lat:
                            return True
            else:
                t_lo, t_hi, fn_xy, rad = entry
                for tg, wx, wy in pts_txy:
                    if t_lo <= tg <= t_hi:
                        qx, qy = fn_xy(tg)
                        if math.hypot(wx - qx, wy - qy) < rad:
                            return True
        return False

    def _snap_crossroad_static(wx, wy, kind):
        # Snap parked/queued vehicles onto valid north/south or east/west lanes outside the junction box
        if abs(wx - cx) <= arm_w + 2.5 and abs(wy - cy) > road.half_j - 2.0:
            if wx >= cx:
                ks = [road.northbound_x(k) for k in range(road.L)]
                best_x = min(ks, key=lambda xv: abs(xv - wx))
                best_y = min(wy, cy - road.half_j - 2.5) if wy < cy else max(wy, cy + road.half_j + 2.5)
                return best_x, best_y, 90.0
            ks = [road.southbound_x(k) for k in range(road.L)]
            best_x = min(ks, key=lambda xv: abs(xv - wx))
            best_y = max(wy, cy + road.half_j + 2.5) if wy > cy else min(wy, cy - road.half_j - 2.5)
            return best_x, best_y, -90.0
        if abs(wy - cy) <= arm_w + 2.5 and abs(wx - cx) > road.half_j - 2.0:
            if wy <= cy:
                ks = [road.eastbound_y(k) for k in range(road.L)]
                best_y = min(ks, key=lambda yv: abs(yv - wy))
                best_x = min(wx, cx - road.half_j - 2.5) if wx < cx else max(wx, cx + road.half_j + 2.5)
                return best_x, best_y, 0.0
            ks = [road.westbound_y(k) for k in range(road.L)]
            best_y = min(ks, key=lambda yv: abs(yv - wy))
            best_x = max(wx, cx + road.half_j + 2.5) if wx > cx else min(wx, cx - road.half_j - 2.5)
            return best_x, best_y, 180.0
        return None

    def _place_crossroad_static(r_obj, x0_s, y0_s, h0_s, vtype_s):
        nonlocal n
        # Nudge slightly along the lane if another waiting car already occupies the stop-line spot
        hr_s = math.radians(float(h0_s))
        fx_s, fy_s = math.cos(hr_s), math.sin(hr_s)
        chosen = None
        for shift in (0.0, -7.5, -15.0, 7.5, -22.5):
            xc = x0_s + fx_s * shift
            yc = y0_s + fy_s * shift
            if not (cx - 90.0 <= xc <= cx + 90.0 and cy - 90.0 <= yc <= cy + 90.0):
                continue
            # Keep stopped waiting cars strictly outside the central junction box
            if abs(xc - cx) < road.half_j + 1.5 and abs(yc - cy) < road.half_j + 1.5:
                continue
            if _in_corridor_2d([(k * 0.5, xc, yc) for k in range(int(duration_s * 2) + 1)]):
                continue
            if _overlaps_placed_cr(xc, yc, 0.0, vtype_s, h0_s):
                continue
            chosen = (xc, yc)
            break
        if chosen is None:
            return False
        xc, yc = chosen
        vid_s = "v%d" % n
        n += 1
        agents[vid_s] = {"type": vtype_s, "x": round(xc, 2), "y": round(yc, 2), "heading": h0_s}
        placed_xy.append((xc, yc, 0.0, vtype_s, h0_s))
        cr_static.append((xc, yc, vtype_s))
        idmap[r_obj["id"]] = vid_s
        pl_s = {"mode": "static", "replay": r_obj["id"]}
        if r_obj.get("color"):
            pl_s["color"] = color_rgb(r_obj["color"])
        plan_agents[vid_s] = pl_s
        return True

    for r in replay:
        path = [p for p in r["path"] if p[0] >= -0.5]
        if len(path) < 2:
            continue
        # Clip post-crash camera shake observations so crash-induced dashcam pitch/roll never makes
        # background crossroad vehicles suddenly U-turn or fly sideways onto sidewalks.
        if t_event_s is not None:
            pre_path = [p for p in path if float(p[0]) <= float(t_event_s) - 0.2]
            if len(pre_path) >= 2:
                path = pre_path
        ts = [float(p[0]) for p in path]
        xs = [ego_x - float(p[2]) for p in path]
        ys = [ego_y0 + float(p[1]) for p in path]
        vtype_r = r["type"] if r["type"] in VEHICLE_TYPES else "car"
        kind = r.get("kind", "same")

        # Keep inside crossroad map bounds
        if not (cx - 95.0 <= xs[0] <= cx + 95.0 and cy - 95.0 <= ys[0] <= cy + 95.0):
            notes.append("%s: outside crossroad map bounds, not replayed" % r["id"])
            continue
        if t_event_s is not None and ts[0] >= max(float(t_event_s) - 0.3, 3.0):
            notes.append("%s: post-event mid-road spawn (t=%.1f s), not replayed" % (r["id"], ts[0]))
            continue

        if kind == "parked":
            snapped = _snap_crossroad_static(xs[0], ys[0], kind)
            if snapped is None:
                notes.append("%s: parked off crossroad arms, not replayed" % r["id"])
                continue
            if not _place_crossroad_static(r, snapped[0], snapped[1], snapped[2], vtype_r):
                notes.append("%s: blocked or too close on crossroad, not replayed" % r["id"])
            continue

        # Snap EVERY moving crossroad vehicle cleanly onto a valid N/S or E/W arm lane so noisy flat-road
        # camera projection can never send cars drifting diagonally across lanes, sidewalks, or lawns.
        mx = sorted(xs)[len(xs) // 2]
        my = sorted(ys)[len(ys) // 2]
        dx_obs = xs[-1] - xs[0]
        dy_obs = ys[-1] - ys[0]
        dt_obs = max(ts[-1] - ts[0], 0.2)
        on_ns_arm = abs(mx - cx) <= arm_w + 3.0
        on_ew_arm = abs(my - cy) <= arm_w + 3.0 and abs(mx - cx) > road.half_j - 2.0

        lane_axis = None   # ("ns", x_lane, h_deg) or ("ew", y_lane, h_deg)
        if on_ew_arm and not on_ns_arm:
            # East or West cross-street arm
            if my <= cy:
                y_lane = min((road.eastbound_y(k) for k in range(road.L)), key=lambda v_: abs(v_ - my))
                h_lane = 0.0
                fwd_obs = dx_obs
            else:
                y_lane = min((road.westbound_y(k) for k in range(road.L)), key=lambda v_: abs(v_ - my))
                h_lane = 180.0
                fwd_obs = -dx_obs
            # Perpendicular depth-jitter on a waiting cross-street vehicle -> place as clean stopped waiting car
            if fwd_obs < 2.5 or abs(dy_obs) > 0.85 * max(abs(dx_obs), 0.1):
                snapped_w = _snap_crossroad_static(mx, my, "parked")
                if snapped_w is None or not _place_crossroad_static(r, snapped_w[0], snapped_w[1], snapped_w[2], vtype_r):
                    notes.append("%s: waiting cross-street car blocked, not replayed" % r["id"])
                continue
            lane_axis = ("ew", y_lane, h_lane)
        elif on_ns_arm:
            # North or South arm
            if dy_obs >= 2.0 or (abs(dy_obs) < 2.0 and mx >= cx):
                x_lane = min((road.northbound_x(k) for k in range(road.L)), key=lambda v_: abs(v_ - mx))
                h_lane = 90.0
                fwd_obs = dy_obs
            else:
                x_lane = min((road.southbound_x(k) for k in range(road.L)), key=lambda v_: abs(v_ - mx))
                h_lane = -90.0
                fwd_obs = -dy_obs
            if fwd_obs < 1.5:
                snapped_n = _snap_crossroad_static(mx, my, "parked")
                if snapped_n is None or not _place_crossroad_static(r, snapped_n[0], snapped_n[1], snapped_n[2], vtype_r):
                    notes.append("%s: stopped N/S car blocked, not replayed" % r["id"])
                continue
            lane_axis = ("ns", x_lane, h_lane)
        else:
            notes.append("%s: off crossroad arms, not replayed" % r["id"])
            continue

        axis_kind, lane_coord, h_lane = lane_axis
        v_lane = max(2.5, min(14.0, fwd_obs / dt_obs))
        dir_s = 1.0 if h_lane in (0.0, 90.0) else -1.0
        coord_obs0 = xs[0] if axis_kind == "ew" else ys[0]
        # Rule 1: EVERY crossroad vehicle spawns at t = 0.0 with a continuous path across [0.0, duration_s + 3.0].
        lo_lim, hi_lim = (cx - 90.0, cx + 90.0) if axis_kind == "ew" else (cy - 90.0, cy + 90.0)
        lo_exit, hi_exit = (cx - 94.0, cx + 94.0) if axis_kind == "ew" else (cy - 94.0, cy + 94.0)
        center_ax = cx if axis_kind == "ew" else cy
        v_app = v_lane
        coord_t0 = coord_obs0 - dir_s * v_lane * max(0.0, ts[0])
        if not (lo_lim <= coord_t0 <= hi_lim):
            c_clamp = max(lo_lim, min(hi_lim, coord_t0))
            v_try_cr = (coord_obs0 - c_clamp) * dir_s / max(ts[0], 0.25)
            if 0.5 <= v_try_cr <= 16.0:
                coord_t0 = c_clamp
                v_app = v_try_cr
            elif abs(coord_obs0 - center_ax) >= road.half_j + 2.0 and (t_event_s is None or ts[0] < max(float(t_event_s) - 0.5, 3.0)):
                coord_t0 = coord_obs0
                v_app = 0.0
            else:
                notes.append("%s: crossroad start outside arm bounds at t=0, not replayed" % r["id"])
                continue
        ts_grid = [round(0.2 * k, 2) for k in range(int(round((duration_s + 3.0) / 0.2)) + 1)]
        pts_txy = []
        for tg in ts_grid:
            if tg <= ts[0]:
                c_g = coord_t0 + dir_s * v_app * tg
            elif tg <= ts[-1]:
                raw_c = _interp(tg, ts, xs) if axis_kind == "ew" else _interp(tg, ts, ys)
                # Blend smoothed measured progress with monotonic forward lane speed (never reverse/jitter)
                lin_c = coord_obs0 + dir_s * v_lane * (tg - ts[0])
                c_g = 0.5 * raw_c + 0.5 * lin_c
                if pts_txy:
                    prev_c = pts_txy[-1][1] if axis_kind == "ew" else pts_txy[-1][2]
                    c_g = max(c_g, prev_c + 0.4 * 0.2) if dir_s > 0 else min(c_g, prev_c - 0.4 * 0.2)
            else:
                prev_c = pts_txy[-1][1] if (pts_txy and axis_kind == "ew") else (pts_txy[-1][2] if pts_txy else coord_obs0)
                c_g = prev_c + dir_s * v_lane * 0.2
            c_g = max(lo_exit, min(hi_exit, c_g))
            wx, wy = (c_g, lane_coord) if axis_kind == "ew" else (lane_coord, c_g)
            pts_txy.append((tg, wx, wy))
        if len(pts_txy) < 2:
            notes.append("%s: off crossroad arms, not replayed" % r["id"])
            continue
        if _in_corridor_2d(pts_txy):
            notes.append("%s: in the way of a crash vehicle on crossroad, not replayed" % r["id"])
            continue
        x0, y0 = pts_txy[0][1], pts_txy[0][2]
        if _overlaps_placed_cr(x0, y0, 0.0, vtype_r, h_lane):
            notes.append("%s: too close to existing crossroad actor at t=0, not replayed" % r["id"])
            continue
        kt_rows = []
        for j, (tg, wx, wy) in enumerate(pts_txy):
            if j + 1 < len(pts_txy):
                dt_j = max(pts_txy[j + 1][0] - tg, 1e-3)
                step_d = math.hypot(pts_txy[j + 1][1] - wx, pts_txy[j + 1][2] - wy)
            else:
                dt_j = max(tg - pts_txy[j - 1][0], 1e-3)
                step_d = math.hypot(wx - pts_txy[j - 1][1], wy - pts_txy[j - 1][2])
            spd_j = min(step_d / dt_j, 15.0)
            kt_rows.append([round(tg, 2), round(wx, 2), round(wy, 2), round(h_lane, 1), round(spd_j, 2)])
        vid = "v%d" % n
        n += 1
        agents[vid] = {"type": vtype_r, "x": kt_rows[0][1], "y": kt_rows[0][2], "heading": kt_rows[0][3]}
        placed_xy.append((kt_rows[0][1], kt_rows[0][2], 0.0, vtype_r, kt_rows[0][3]))
        idmap[r["id"]] = vid
        plan = {
            "mode": "drive",
            "speed_kmh": round(kt_rows[0][4] * 3.6, 1),
            "already_moving": bool(kt_rows[0][4] > 0.8),
            "avoid": False,
            "replay": r["id"],
            "kinematic_track": kt_rows,
        }
        if r.get("color"):
            plan["color"] = color_rgb(r["color"])
        plan_agents[vid] = plan
        cr_moving.append({"vid": vid, "axis": axis_kind, "lane": lane_coord, "dir_s": dir_s,
                          "h": h_lane, "vtype": vtype_r, "pts": list(pts_txy)})

    # Enforce same-lane headway across crossroad moving & static vehicles so trailing cars yield smoothly
    # instead of ghosting through slower/stopped vehicles ahead in the exact same lane.
    if cr_moving:
        by_lane = {}
        for m in cr_moving:
            by_lane.setdefault((m["axis"], round(m["lane"], 2), m["dir_s"]), []).append(m)
        for (ax_l, lane_c, ds_l), group in by_lane.items():
            # Sort front-to-back along travel direction so lead vehicle clamps first
            def _coord0(m_):
                return m_["pts"][0][1] if ax_l == "ew" else m_["pts"][0][2]
            group.sort(key=lambda m_: -ds_l * _coord0(m_))
            stat_in_lane = [
                (sx if ax_l == "ew" else sy, stype)
                for sx, sy, stype in cr_static
                if abs((sy if ax_l == "ew" else sx) - lane_c) < 1.8
            ]
            for gi, m in enumerate(group):
                hl_m = VEHICLE_HALF_LEN.get(m["vtype"], 2.4)
                # Static obstacles ahead of this car's start position in the same lane
                c0_m = _coord0(m)
                stat_ahead = [(sc, st) for sc, st in stat_in_lane if (sc - c0_m) * ds_l > 0.5]
                leads = group[:gi]
                lead_maps = [{round(p[0], 2): (p[1] if ax_l == "ew" else p[2]) for p in ld["pts"]} for ld in leads]
                new_pts = []
                prev_c = None
                for tg, wx, wy in m["pts"]:
                    cur_c = wx if ax_l == "ew" else wy
                    if prev_c is not None:
                        cur_c = max(cur_c, prev_c) if ds_l > 0 else min(cur_c, prev_c)
                    for sc, st in stat_ahead:
                        gap_min = hl_m + VEHICLE_HALF_LEN.get(st, 2.4) + 2.5
                        lim_c = sc - ds_l * gap_min
                        cur_c = min(cur_c, lim_c) if ds_l > 0 else max(cur_c, lim_c)
                    for ld, lmap in zip(leads, lead_maps):
                        lc = lmap.get(round(tg, 2))
                        if lc is None:
                            continue
                        gap_min = hl_m + VEHICLE_HALF_LEN.get(ld["vtype"], 2.4) + 2.5
                        lim_c = lc - ds_l * gap_min
                        cur_c = min(cur_c, lim_c) if ds_l > 0 else max(cur_c, lim_c)
                    if prev_c is not None:
                        cur_c = max(cur_c, prev_c) if ds_l > 0 else min(cur_c, prev_c)
                    prev_c = cur_c
                    new_pts.append((tg, cur_c, lane_c) if ax_l == "ew" else (tg, lane_c, cur_c))
                m["pts"] = new_pts
                kt_new = []
                for j, (tg, wx, wy) in enumerate(new_pts):
                    if j + 1 < len(new_pts):
                        dt_j = max(new_pts[j + 1][0] - tg, 1e-3)
                        step_d = math.hypot(new_pts[j + 1][1] - wx, new_pts[j + 1][2] - wy)
                    else:
                        dt_j = max(tg - new_pts[j - 1][0], 1e-3)
                        step_d = math.hypot(wx - new_pts[j - 1][1], wy - new_pts[j - 1][2])
                    kt_new.append([round(tg, 2), round(wx, 2), round(wy, 2), round(m["h"], 1), round(min(step_d / dt_j, 15.0), 2)])
                vid_m = m["vid"]
                agents[vid_m]["x"], agents[vid_m]["y"] = kt_new[0][1], kt_new[0][2]
                plan_agents[vid_m]["kinematic_track"] = kt_new
                plan_agents[vid_m]["speed_kmh"] = round(kt_new[0][4] * 3.6, 1)
    return notes
