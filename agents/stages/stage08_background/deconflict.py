"""
Stage 8 helpers: global 2D oriented-bounding-box trajectory deconfliction.
"""
import math

from agents.stages.stage08_background.stage08_vehicle_types import VEHICLE_HALF_LEN
from agents.stages.common.constants import RISE_LEN_M, RISE_START_M, VEHICLE_HALF_WID, W
from agents.stages.common.kinematics import _interp
from agents.stages.stage06_map.generated import _smooth, lane_centres, split_index


def obb_overlap_2d(pose_a, pose_b, margin_long=0.45, margin_lat=0.25):
    """Exact 2D Separating Axis Theorem (SAT) overlap test for two oriented vehicle bounding boxes.
    Each pose is `(x, y, heading_deg, half_len, half_wid[, z])`. Returns False if separated by >= 2.5 m vertically."""
    xa, ya, ha, hla, hwa = float(pose_a[0]), float(pose_a[1]), float(pose_a[2]), float(pose_a[3]), float(pose_a[4])
    xb, yb, hb, hlb, hwb = float(pose_b[0]), float(pose_b[1]), float(pose_b[2]), float(pose_b[3]), float(pose_b[4])
    za = float(pose_a[5]) if len(pose_a) > 5 else 0.0
    zb = float(pose_b[5]) if len(pose_b) > 5 else 0.0
    if abs(za - zb) >= 2.5:
        return False
    a_l, a_w = hla + float(margin_long), hwa + float(margin_lat)
    b_l, b_w = hlb + float(margin_long), hwb + float(margin_lat)
    dx, dy = xb - xa, yb - ya
    r_sum = math.hypot(a_l, a_w) + math.hypot(b_l, b_w)
    if dx * dx + dy * dy >= r_sum * r_sum:
        return False
    ra, rb = math.radians(ha), math.radians(hb)
    ca, sa = math.cos(ra), math.sin(ra)
    cb, sb = math.cos(rb), math.sin(rb)
    for ax, ay in ((ca, sa), (-sa, ca), (cb, sb), (-sb, cb)):
        dist = abs(dx * ax + dy * ay)
        proj_a = a_l * abs(ca * ax + sa * ay) + a_w * abs(-sa * ax + ca * ay)
        proj_b = b_l * abs(cb * ax + sb * ay) + b_w * abs(-sb * ax + cb * ay)
        if dist >= proj_a + proj_b:
            return False
    return True


def _branch_z_at(road, x, y):
    """Return approximate elevation (m) on a climbing diverging branch, else 0.0."""
    if road is None or road.kind != "straight" or road.frame is None:
        return 0.0
    bi = split_index(road)
    if bi is None:
        return 0.0
    b_sec = road.sections[bi]
    br = b_sec.get("branch") or {}
    rise_m = float(br.get("rise_m") or 0.0)
    if abs(rise_m) < 0.2:
        return 0.0
    s_b = float(b_sec["s0"])
    lw = getattr(road, "W", W)
    s_r, d_r = road.frame.to_sd(x, y)
    if s_r <= s_b:
        return 0.0
    br_left = br.get("side") == "left"
    br_edge = (-b_sec["m"] * lw) if br_left else (-(b_sec["m"] + b_sec["n"]) * lw)
    on_br = (d_r > br_edge + 0.5) if br_left else (d_r < br_edge - 0.5)
    if not on_br:
        return 0.0
    return rise_m * _smooth((s_r - s_b - RISE_START_M) / RISE_LEN_M)


def _sample_actor_poses(agents, plan_agents, road, t_grid, expect=None):
    """Sample `(x, y, heading_deg, half_len, half_wid, z)` for every actor at every `t in t_grid`."""
    _wrap = lambda a: ((a + 180.0) % 360.0) - 180.0
    crash_pair = (
        set(expect["actors"][:2])
        if (expect and expect.get("type") == "collision" and expect.get("time_s") is not None and len(expect.get("actors") or []) >= 2)
        else set()
    )
    t_crash_stop = (float(expect["time_s"]) + 0.5) if crash_pair else None

    def _speed_at(p_spec, t_eff):
        prof = p_spec.get("speed_profile")
        if prof:
            pts_t = [float(r[0]) for r in prof]
            pts_v = [float(r[1]) / 3.6 for r in prof]
            return max(0.0, _interp(t_eff, pts_t, pts_v))
        return max(0.0, float(p_spec.get("speed_kmh", 0.0)) / 3.6)

    def _travel_dist(p_spec, t_val, stop_override=None):
        trig = p_spec.get("start") or {}
        t_delay = float(trig.get("t", 0.0)) if trig.get("type") == "time" else 0.0
        stop_at = p_spec.get("stop_at_s")
        if stop_override is not None:
            stop_at = min(float(stop_at), float(stop_override)) if stop_at is not None else float(stop_override)
        t_eff = max(0.0, t_val - t_delay)
        if stop_at is not None:
            t_eff = min(t_eff, max(0.0, float(stop_at) - t_delay))
        if t_eff <= 0.0:
            return 0.0
        if p_spec.get("speed_profile"):
            n_sub = max(1, int(math.ceil(t_eff / 0.1)))
            dt_sub = t_eff / n_sub
            return sum(_speed_at(p_spec, t_delay + (k + 0.5) * dt_sub) * dt_sub for k in range(n_sub))
        return _speed_at(p_spec, t_val) * t_eff

    ego_id = "v1"
    ego_s_fn = None
    ego_stop_ov = t_crash_stop if ego_id in crash_pair else None
    if ego_id in agents and ego_id in plan_agents and road is not None and road.kind == "straight" and road.frame is not None:
        s_e0 = road.frame.to_sd(agents[ego_id]["x"], agents[ego_id]["y"])[0]
        pe = plan_agents[ego_id] or {}
        ego_s_fn = (lambda t_: s_e0 + _travel_dist(pe, t_, stop_override=ego_stop_ov)) if pe.get("mode") == "drive" else (lambda t_: s_e0)

    out = {}
    for aid, a in agents.items():
        p = plan_agents.get(aid) or {}
        if p.get("mode") == "skip":
            continue
        stop_ov = t_crash_stop if aid in crash_pair else None
        vtype = a.get("type", "car")
        hl = VEHICLE_HALF_LEN.get(vtype, 2.4)
        hw = VEHICLE_HALF_WID.get(vtype, 0.95)
        x0, y0, h0 = float(a["x"]), float(a["y"]), float(a["heading"])
        kt = p.get("kinematic_track")
        poses = []
        if kt and len(kt) >= 1:
            kt_t = [float(r[0]) for r in kt]
            for tg in t_grid:
                if tg <= kt_t[0]:
                    x, y, h = float(kt[0][1]), float(kt[0][2]), float(kt[0][3])
                elif tg >= kt_t[-1]:
                    x, y, h = float(kt[-1][1]), float(kt[-1][2]), float(kt[-1][3])
                else:
                    lo, hi = 0, len(kt) - 1
                    while hi - lo > 1:
                        mid = (lo + hi) // 2
                        if kt_t[mid] <= tg:
                            lo = mid
                        else:
                            hi = mid
                    f = (tg - kt_t[lo]) / max(kt_t[hi] - kt_t[lo], 1e-6)
                    x = float(kt[lo][1]) + f * (float(kt[hi][1]) - float(kt[lo][1]))
                    y = float(kt[lo][2]) + f * (float(kt[hi][2]) - float(kt[lo][2]))
                    dh = _wrap(float(kt[hi][3]) - float(kt[lo][3]))
                    h = _wrap(float(kt[lo][3]) + f * dh)
                poses.append((x, y, h, hl, hw, _branch_z_at(road, x, y)))
        elif p.get("mode") == "static":
            z0 = _branch_z_at(road, x0, y0)
            poses = [(x0, y0, h0, hl, hw, z0)] * len(t_grid)
        elif p.get("intercept") and road is not None and road.kind == "straight" and road.frame is not None and ego_s_fn is not None:
            ic = p["intercept"]
            s_ic0 = road.frame.to_sd(x0, y0)[0]
            t_ev = float(ic.get("t_event_s", 5.0))
            lead_s = float(ic.get("lead_s", 1.4))
            d_src, d_dst = float(ic["lane_src_d"]), float(ic["lane_dst_d"])
            t_lc0 = max(0.0, t_ev - lead_s)
            vc = ic.get("cruise_speed_ms")
            lo_m = float(ic.get("long_offset_m", 1.0))
            for tg in t_grid:
                t_u = min(tg, stop_ov) if stop_ov is not None else tg
                sg = (s_ic0 + float(vc) * t_u) if vc is not None else (ego_s_fn(t_u) + lo_m)
                sg = max(1.0, min(road.length - 1.0, sg))
                f_lc = _smooth((t_u - t_lc0) / max(lead_s, 0.4)) if t_u > t_lc0 else 0.0
                dg = d_src + (d_dst - d_src) * f_lc
                x, y = road.frame.to_xy(sg, dg)
                h = road.lane_heading(sg)
                poses.append((x, y, h, hl, hw, _branch_z_at(road, x, y)))
        elif p.get("polyline") and len(p["polyline"]) >= 2:
            poly = [(float(pt[0]), float(pt[1])) for pt in p["polyline"]]
            cum = [0.0]
            for pa_, pb_ in zip(poly, poly[1:]):
                cum.append(cum[-1] + math.hypot(pb_[0] - pa_[0], pb_[1] - pa_[1]))
            total_l = cum[-1]
            for tg in t_grid:
                dist = min(_travel_dist(p, tg, stop_override=stop_ov), total_l)
                lo, hi = 0, len(cum) - 1
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if cum[mid] <= dist:
                        lo = mid
                    else:
                        hi = mid
                seg = max(cum[hi] - cum[lo], 1e-6)
                f = max(0.0, min(1.0, (dist - cum[lo]) / seg))
                x = poly[lo][0] + f * (poly[hi][0] - poly[lo][0])
                y = poly[lo][1] + f * (poly[hi][1] - poly[lo][1])
                dx_, dy_ = poly[hi][0] - poly[lo][0], poly[hi][1] - poly[lo][1]
                h = math.degrees(math.atan2(dy_, dx_)) if math.hypot(dx_, dy_) > 1e-3 else h0
                poses.append((x, y, h, hl, hw, _branch_z_at(road, x, y)))
        elif p.get("mode") in ("drive", "walk") and p.get("path"):
            dest = (float(p["path"][-1][0]), float(p["path"][-1][1]))
            if road is not None and road.kind == "straight" and road.frame is not None and p.get("mode") == "drive":
                s0_a, d0_a = road.frame.to_sd(x0, y0)
                s_dest, _ = road.frame.to_sd(dest[0], dest[1])
                dir_a = 1.0 if s_dest >= s0_a else -1.0
                max_trav = abs(s_dest - s0_a)
                for tg in t_grid:
                    trav = min(_travel_dist(p, tg, stop_override=stop_ov), max_trav)
                    sg = max(1.0, min(road.length - 1.0, s0_a + dir_a * trav))
                    x, y = road.frame.to_xy(sg, d0_a)
                    h = road.lane_heading(sg) + (180.0 if dir_a < 0 else 0.0)
                    poses.append((x, y, h, hl, hw, _branch_z_at(road, x, y)))
            else:
                dx_, dy_ = dest[0] - x0, dest[1] - y0
                dist_tot = math.hypot(dx_, dy_)
                ux, uy = (dx_ / dist_tot, dy_ / dist_tot) if dist_tot > 1e-4 else (math.cos(math.radians(h0)), math.sin(math.radians(h0)))
                h_use = math.degrees(math.atan2(uy, ux)) if dist_tot > 1e-4 else h0
                v_walk = float(p.get("speed_ms", 1.4)) if p.get("mode") == "walk" else None
                trig = p.get("start") or {}
                t_delay = float(trig.get("t", 0.0)) if trig.get("type") == "time" else 0.0
                for tg in t_grid:
                    trav = min(v_walk * max(0.0, tg - t_delay), dist_tot) if v_walk is not None else min(_travel_dist(p, tg, stop_override=stop_ov), dist_tot)
                    x, y = x0 + ux * trav, y0 + uy * trav
                    poses.append((x, y, h_use, hl, hw, 0.0))
        else:
            poses = [(x0, y0, h0, hl, hw, _branch_z_at(road, x0, y0))] * len(t_grid)
        out[aid] = poses
    return out


def check_plan_conflicts(agents, plan_agents, expect=None, road=None, duration_s=None, dt=0.2,
                         margin_long=0.45, margin_lat=0.25):
    """Check every non-expected actor pair across `[0.0, duration_s]` for 2D OBB intersections.
    Returns list of `{"a": aid, "b": bid, "t": t_first, "dist_m": d}` dicts (empty == conflict-free)."""
    if not agents or len(agents) < 2:
        return []
    t_max = float(duration_s) if duration_s is not None else 15.0
    for p in (plan_agents or {}).values():
        kt = (p or {}).get("kinematic_track")
        if kt:
            t_max = max(t_max, float(kt[-1][0]))
    t_grid = [round(dt * k, 2) for k in range(int(round(t_max / dt)) + 1)]
    expected_pair = (
        frozenset(expect["actors"][:2])
        if (expect and expect.get("type") == "collision" and len(expect.get("actors") or []) >= 2)
        else frozenset()
    )
    poses_by_id = _sample_actor_poses(agents, plan_agents, road, t_grid, expect=expect)
    aids = sorted(poses_by_id.keys())
    conflicts = []
    for i in range(len(aids)):
        aid = aids[i]
        pa_list = poses_by_id[aid]
        ta_type = (agents.get(aid) or {}).get("type", "car")
        for j in range(i + 1, len(aids)):
            bid = aids[j]
            if frozenset((aid, bid)) == expected_pair:
                continue
            tb_type = (agents.get(bid) or {}).get("type", "car")
            if ta_type == "pedestrian" and tb_type == "pedestrian":
                continue
            pb_list = poses_by_id[bid]
            for k, tg in enumerate(t_grid):
                if obb_overlap_2d(pa_list[k], pb_list[k], margin_long=margin_long, margin_lat=margin_lat):
                    d_c = math.hypot(pa_list[k][0] - pb_list[k][0], pa_list[k][1] - pb_list[k][1])
                    conflicts.append({"a": aid, "b": bid, "t": tg, "dist_m": round(d_c, 2)})
                    break
    return conflicts


def deconflict_all_trajectories(agents, plan_agents, idmap, expect, road, duration_s, notes):
    """Enforce Rule 2 across ALL actors in the built scenario before writing files:
    no two vehicles may intersect/overlap at any t in [0, duration_s] unless they are the designated
    expected collision pair.

    Never deletes ego (`v1`) or event actors (`expect["actors"]`) or non-replay scripted actors.
    For crossroad perpendicular conflicts inside the junction box, tries holding the lower-priority
    replay car at the stop line until clear before falling back to removing the conflicting replay car."""
    protected = {"v1"}
    if expect and expect.get("actors"):
        protected.update(expect["actors"])

    def _priority(aid):
        if aid in protected:
            return (0, 0)
        p = plan_agents.get(aid) or {}
        if not p.get("replay"):
            return (1, 0)
        if p.get("mode") == "static":
            return (2, 0)
        kt = p.get("kinematic_track") or []
        # Longer moving tracks / earlier actors have higher priority than shorter tracks
        return (3, -len(kt), aid)

    def _try_crossroad_yield(loser, winner, t_conflict):
        if road is None or road.kind != "crossroad":
            return False
        pl = plan_agents.get(loser) or {}
        kt = pl.get("kinematic_track")
        if not kt or len(kt) < 3:
            return False
        cx, cy = float(road.C[0]), float(road.C[1])
        half_j = float(road.half_j)
        # Determine axis and travel direction from first/last points
        dx_tot = float(kt[-1][1]) - float(kt[0][1])
        dy_tot = float(kt[-1][2]) - float(kt[0][2])
        if abs(dx_tot) < 1.0 and abs(dy_tot) < 1.0:
            return False
        is_ew = abs(dx_tot) >= abs(dy_tot)
        dir_s = 1.0 if (dx_tot if is_ew else dy_tot) >= 0.0 else -1.0
        center = cx if is_ew else cy
        c0 = float(kt[0][1]) if is_ew else float(kt[0][2])
        stop_c = center - dir_s * (half_j + 3.5)
        # Only yield if the car actually starts BEFORE the stop line and crosses into the junction
        if (stop_c - c0) * dir_s < 1.0:
            return False
        # Hold the vehicle at/before stop_c for the rest of the scenario (clean waiting car at red/yield line)
        new_kt = []
        stopped = False
        for row in kt:
            tg, wx, wy, h_d, spd = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4])
            c_cur = wx if is_ew else wy
            if not stopped and (c_cur - stop_c) * dir_s >= 0.0:
                stopped = True
            if stopped:
                c_use = stop_c
                spd_use = 0.0
            else:
                c_use = c_cur
                spd_use = spd
            nx, ny = (round(c_use, 2), round(wy, 2)) if is_ew else (round(wx, 2), round(c_use, 2))
            new_kt.append([round(tg, 2), nx, ny, round(h_d, 1), round(spd_use, 2)])
        old_kt = pl["kinematic_track"]
        pl["kinematic_track"] = new_kt
        still = [c for c in check_plan_conflicts(agents, plan_agents, expect=expect, road=road, duration_s=duration_s)
                 if c["a"] == loser or c["b"] == loser]
        if not still:
            pl["speed_kmh"] = round(new_kt[0][4] * 3.6, 1)
            notes.append("%s: yielded at crossroad stop line to avoid intersecting %s at t=%.1f s"
                         % (pl.get("replay") or loser, winner, t_conflict))
            return True
        pl["kinematic_track"] = old_kt
        return False

    def _try_straight_shift(loser, winner, t_conflict):
        if road is None or road.kind != "straight":
            return False
        pl = plan_agents.get(loser) or {}
        kt = pl.get("kinematic_track")
        if not kt or len(kt) < 2:
            return False
        sd_orig = [road.frame.to_sd(float(r[1]), float(r[2])) for r in kt]
        s_min_o, s_max_o = min(p[0] for p in sd_orig), max(p[0] for p in sd_orig)
        is_back_l = sd_orig[-1][0] < sd_orig[0][0] - 1.0
        old_kt = pl["kinematic_track"]
        old_ag = dict(agents[loser])
        for ds_sh in (10.0, -10.0, 18.0, -18.0, 26.0, -26.0, 36.0, -36.0, 48.0, -48.0):
            if not (3.0 <= sd_orig[0][0] + ds_sh <= road.end_s - 20.0):
                continue
            new_kt = []
            ok_sh = True
            for row, (s_o, d_o) in zip(kt, sd_orig):
                sn = max(3.0, min(road.end_s, s_o + ds_sh))
                cents_s = lane_centres(road, sn, oncoming=is_back_l)
                if not cents_s or min(abs(d_o - c_) for c_ in cents_s) > 1.5:
                    ok_sh = False
                    break
                dn = min(cents_s, key=lambda c_: abs(c_ - d_o))
                xn, yn = road.frame.to_xy(sn, dn)
                hn = road.lane_heading(sn) + (180.0 if is_back_l else 0.0)
                new_kt.append([row[0], round(xn, 2), round(yn, 2), round(hn, 1), row[4]])
            if not ok_sh:
                continue
            pl["kinematic_track"] = new_kt
            agents[loser]["x"] = new_kt[0][1]
            agents[loser]["y"] = new_kt[0][2]
            agents[loser]["heading"] = new_kt[0][3]
            still = [c for c in check_plan_conflicts(agents, plan_agents, expect=expect, road=road, duration_s=duration_s)
                     if c["a"] == loser or c["b"] == loser]
            if not still:
                notes.append("%s: shifted %+.0f m along lane to avoid intersecting %s at t=%.1f s"
                             % (pl.get("replay") or loser, ds_sh, winner, t_conflict))
                return True
        pl["kinematic_track"] = old_kt
        agents[loser].update(old_ag)
        return False

    yielded = set()
    for _ in range(max(len(agents), 1) + 4):
        conflicts = check_plan_conflicts(agents, plan_agents, expect=expect, road=road, duration_s=duration_s)
        rep_conflicts = [
            c for c in conflicts
            if (plan_agents.get(c["a"]) or {}).get("replay") or (plan_agents.get(c["b"]) or {}).get("replay")
        ]
        if not rep_conflicts:
            break
        c0 = rep_conflicts[0]
        a_id, b_id, t_c = c0["a"], c0["b"], c0["t"]
        if _priority(a_id) <= _priority(b_id):
            winner, loser = a_id, b_id
        else:
            winner, loser = b_id, a_id
        if not (plan_agents.get(loser) or {}).get("replay"):
            winner, loser = loser, winner
        if not (plan_agents.get(loser) or {}).get("replay"):
            break
        if loser not in yielded and _try_crossroad_yield(loser, winner, t_c):
            yielded.add(loser)
            continue
        if loser not in yielded and _try_straight_shift(loser, winner, t_c):
            yielded.add(loser)
            continue
        rid = (plan_agents.get(loser) or {}).get("replay")
        agents.pop(loser, None)
        plan_agents.pop(loser, None)
        if rid:
            idmap.pop(rid, None)
        notes.append("%s: trajectory conflicted with %s at t=%.1f s, removed to guarantee non-intersection"
                     % (rid or loser, winner, t_c))
    return notes
