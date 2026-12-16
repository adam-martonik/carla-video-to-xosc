"""
Background helpers: global 2D oriented-bounding-box trajectory deconfliction.
"""
import math

from agents.stages.stage4_imprint.vehicle_types import VEHICLE_HALF_LEN
from agents.stages.stage4_imprint.constants import VEHICLE_HALF_WID, W
from agents.stages.stage4_imprint.kinematics import _interp, arrival_times
from agents.stages.stage4_imprint.map_road import _smooth, lane_centres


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


def _height_at(road, x, y, heading=None):
    """Height (m) of the road at x, y: from the lanes when they have one, or on a climbing branch; else 0."""
    if road is None:
        return 0.0
    if getattr(road, "has_height", False):
        hit = road.net.nearest(x, y, heading, 6.0) or road.net.nearest(x, y, None, 12.0)
        return road.net.z_at(hit[0], hit[1]) if hit else 0.0
    bi = road.split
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
    return rise_m * _smooth((s_r - s_b - road.rise_start_m) / road.rise_len_m)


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

    def _driven_time(p_spec, t_val, stop_override=None):
        trig = p_spec.get("start") or {}
        t_delay = float(trig.get("t", 0.0)) if trig.get("type") == "time" else 0.0
        stop_at = p_spec.get("stop_at_s")
        if stop_override is not None:
            stop_at = min(float(stop_at), float(stop_override)) if stop_at is not None else float(stop_override)
        t_eff = max(0.0, t_val - t_delay)
        if stop_at is not None:
            t_eff = min(t_eff, max(0.0, float(stop_at) - t_delay))
        return t_eff, t_delay

    def _travel_dist(p_spec, t_val, stop_override=None):
        t_eff, t_delay = _driven_time(p_spec, t_val, stop_override)
        if t_eff <= 0.0:
            return 0.0
        if p_spec.get("timeline"):
            return _interp(t_eff, [q[0] for q in p_spec["timeline"]], [q[1] for q in p_spec["timeline"]])
        if p_spec.get("speed_profile"):
            n_sub = max(1, int(math.ceil(t_eff / 0.1)))
            dt_sub = t_eff / n_sub
            return sum(_speed_at(p_spec, t_delay + (k + 0.5) * dt_sub) * dt_sub for k in range(n_sub))
        return _speed_at(p_spec, t_val) * t_eff

    def _travel_fn(p_spec, pts, stop_override=None):
        """Distance driven along pts at a time: the simulated driver slows down for tight bends."""
        if p_spec.get("timeline"):                              # along the road; where that is on pts
            along = [road.frame.to_sd(*q)[0] for q in pts]
            cum = [0.0]
            for q, r in zip(pts, pts[1:]):
                cum.append(cum[-1] + math.hypot(r[0] - q[0], r[1] - q[1]))
            return lambda t_: _interp(along[0] + _travel_dist(p_spec, t_, stop_override=stop_override), along, cum)
        prof = p_spec.get("speed_profile")
        times = arrival_times(pts, prof, len(pts) - 1, None if prof else max(_speed_at(p_spec, 0.0), 0.1))
        cum = [0.0]
        for q, r in zip(pts, pts[1:]):
            cum.append(cum[-1] + math.hypot(r[0] - q[0], r[1] - q[1]))
        return lambda t_: _interp(_driven_time(p_spec, t_, stop_override)[0], times, cum)

    def _axis_travel(p_spec, s0, stop_override=None):
        if not getattr(road, "bent", False) or p_spec.get("mode") != "drive":
            return lambda t_: _travel_dist(p_spec, t_, stop_override=stop_override)
        n_ax = max(int(road.length - s0), 2)
        return _travel_fn(p_spec, [road.frame.to_xy(s0 + (road.length - s0) * i / n_ax) for i in range(n_ax + 1)], stop_override)

    ego_id = "v1"
    ego_s_fn = None
    ego_stop_ov = t_crash_stop if ego_id in crash_pair else None
    if ego_id in agents and ego_id in plan_agents and road is not None:
        s_e0 = road.frame.to_sd(agents[ego_id]["x"], agents[ego_id]["y"])[0]
        pe = plan_agents[ego_id] or {}
        ego_s_fn = (lambda t_, f_=_axis_travel(pe, s_e0, ego_stop_ov): s_e0 + f_(t_)) if pe.get("mode") == "drive" else (lambda t_: s_e0)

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
                tg = min(tg, stop_ov) if stop_ov is not None else tg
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
                poses.append((x, y, h, hl, hw, _height_at(road, x, y, h)))
        elif p.get("mode") == "static":
            z0 = _height_at(road, x0, y0, h0)
            poses = [(x0, y0, h0, hl, hw, z0)] * len(t_grid)
        elif p.get("intercept") and road is not None and ego_s_fn is not None:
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
                poses.append((x, y, h, hl, hw, _height_at(road, x, y, h)))
        elif p.get("polyline") and len(p["polyline"]) >= 2:
            poly = [(float(pt[0]), float(pt[1])) for pt in p["polyline"]]
            cum = [0.0]
            for pa_, pb_ in zip(poly, poly[1:]):
                cum.append(cum[-1] + math.hypot(pb_[0] - pa_[0], pb_[1] - pa_[1]))
            total_l = cum[-1]
            driven = _travel_fn(p, poly, stop_ov)
            for tg in t_grid:
                dist = min(driven(tg), total_l)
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
                poses.append((x, y, h, hl, hw, _height_at(road, x, y, h)))
        elif p.get("mode") in ("drive", "walk") and p.get("path"):
            dest = (float(p["path"][-1][0]), float(p["path"][-1][1]))
            # along the ego car's way, or on another road
            along_axis = road is not None and not 45.0 < abs(_wrap(h0 - road.lane_heading(road.frame.to_sd(x0, y0)[0]))) < 135.0
            if along_axis and getattr(road, "bent", False):         # it may go straight on where the ego car's way turns off
                q = road.frame.to_xy(road.frame.to_sd(*dest)[0], road.frame.to_sd(x0, y0)[1])
                along_axis = math.hypot(q[0] - dest[0], q[1] - dest[1]) < 8.0
            if p.get("mode") == "drive" and along_axis:
                s0_a, d0_a = road.frame.to_sd(x0, y0)
                s_dest, _ = road.frame.to_sd(dest[0], dest[1])
                dir_a = 1.0 if s_dest >= s0_a else -1.0
                max_trav = abs(s_dest - s0_a)
                driven = _axis_travel(p, s0_a, stop_ov) if dir_a > 0 else (lambda t_: _travel_dist(p, t_, stop_override=stop_ov))
                for tg in t_grid:
                    trav = min(driven(tg), max_trav)
                    sg = max(1.0, min(road.length - 1.0, s0_a + dir_a * trav))
                    x, y = road.frame.to_xy(sg, d0_a)
                    h = road.lane_heading(sg) + (180.0 if dir_a < 0 else 0.0)
                    poses.append((x, y, h, hl, hw, _height_at(road, x, y, h)))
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
            poses = [(x0, y0, h0, hl, hw, _height_at(road, x0, y0, h0))] * len(t_grid)
        out[aid] = poses
    return out


def pose_functions(agents, plan_agents, road, t_end, expect=None, dt=0.2):
    """{id: function t -> (x, y, heading)} of where every vehicle is according to its plan."""
    grid = [round(dt * i, 2) for i in range(int(t_end / dt) + 2)]
    poses = _sample_actor_poses(agents, plan_agents, road, grid, expect=None)

    def at(rows):
        def f(t):
            q = max(0.0, min(t / dt, len(rows) - 1.0))
            i = min(int(q), len(rows) - 2)
            a, b, u = rows[i], rows[i + 1], q - i
            return a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] if u < 0.5 else b[2]
        return f
    return {v: at(rows) for v, rows in poses.items()}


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


def deconflict_all_trajectories(agents, plan_agents, idmap, expect, road, duration_s, notes, ways=None):
    """Enforce Rule 2 across ALL actors in the built scenario before writing files:
    no two vehicles may intersect/overlap at any t in [0, duration_s] unless they are the designated
    expected collision pair.

    Never deletes ego (`v1`) or event actors (`expect["actors"]`) or non-replay scripted actors.
    ways: {id: way} of the cars that follow the lanes of a junction. Of two that conflict there, tries holding the lower-priority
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

    def _try_yield(loser, winner, t_conflict):
        way = (ways or {}).get(loser)
        pl = plan_agents.get(loser) or {}
        kt = pl.get("kinematic_track")
        if way is None or not kt or len(kt) < 3:
            return False
        # hold at the next stop line the car has in front of it, for the rest of the scenario
        s_of = [way.along(float(r[1]), float(r[2])) for r in kt]
        stop = next((q - 3.5 for q in way.stops if q - 3.5 >= s_of[0] + 1.0), None)
        if stop is None:
            return False
        x_s, y_s = way.xy(stop)
        new_kt = []
        for row, s in zip(kt, s_of):
            if s >= stop or (new_kt and new_kt[-1][4] == 0.0 and s >= stop - 0.01):
                new_kt.append([round(float(row[0]), 2), round(x_s, 2), round(y_s, 2), round(way.heading(stop), 1), 0.0])
            else:
                new_kt.append([round(float(row[0]), 2)] + list(row[1:5]))
        old_kt = pl["kinematic_track"]
        pl["kinematic_track"] = new_kt
        still = [c for c in check_plan_conflicts(agents, plan_agents, expect=expect, road=road, duration_s=duration_s)
                 if c["a"] == loser or c["b"] == loser]
        if not still:
            pl["speed_kmh"] = round(new_kt[0][4] * 3.6, 1)
            notes.append("%s: yielded at the stop line to avoid intersecting %s at t=%.1f s"
                         % (pl.get("replay") or loser, winner, t_conflict))
            return True
        pl["kinematic_track"] = old_kt
        return False

    def _try_shift(loser, winner, t_conflict):
        if road is None or loser in (ways or {}):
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
        if loser not in yielded and _try_yield(loser, winner, t_c):
            yielded.add(loser)
            continue
        if loser not in yielded and _try_shift(loser, winner, t_c):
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
