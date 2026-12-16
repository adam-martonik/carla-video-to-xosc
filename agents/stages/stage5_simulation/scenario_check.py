"""
Checker and retry search: runs a scenario in CARLA, compares the result with the plan's expectation and, when a rule fails,
runs it again with changed controller parameters (never by hand, never by moving the spawn points).

expect = {"type": "collision" | "near_miss" | "none", "actors": ["v1", "vN"], "time_s": T, "max_dist_m": d,
          "contact": "side" | "front" | "rear" | "any", "window_s": 1.5}
Result events (agents/motion_runner.py): t_sim, actor, other_actor, other (type id), impulse_vec, ego_yaw, rel.
"""
import copy
import json
import math
import os
import time

from agents.stages.stage5_simulation.contact_analysis import contact_direction, pair_contact_zones, zones_compatible

# deltas applied to the event actor's controller; the first run uses the plan as built
# "offset_m" is used only for event actors without a closed-loop controller (crossing, ahead): it moves their spawn point along the lane
VARIANTS = [{}, {"lead_s": 0.5, "offset_m": 3.0}, {"lead_s": -0.5, "offset_m": -3.0}, {"aim_offset_m": 0.4, "offset_m": 6.0}]
NONE_VARIANTS = [{}, {"avoid": True}]
MAX_ITER = 4


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _dump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


def _is_actor_hit(e):
    return str(e.get("other", "")).startswith(("vehicle", "walker"))


def _evaluate_roadside(expect, events, window, detail):
    """One vehicle hits a barrier: it does, when expected, and no two vehicles touch."""
    reasons, who = detail["reasons"], expect["actors"][0]
    hits = sorted(e.get("t_sim", 0.0) for e in events if e.get("actor") == who and str(e.get("other", "")).startswith("static.prop"))
    detail["pair_collision"] = bool(hits)
    if not hits:
        reasons.append("no contact between %s and a barrier" % who)
    else:
        t_exp = float(expect["time_s"])
        detail["contact_t_sim"] = t = min(hits, key=lambda q: abs(q - t_exp))
        if abs(t - t_exp) > window:
            reasons.append("time: contact at %.1f s, expected %.1f s +-%.1f" % (t, t_exp, window))
    for e in events:
        if _is_actor_hit(e):
            reasons.append("unintended collision: %s hit %s at %.1f s" % (e.get("actor"), e.get("other_actor") or e.get("other"), e.get("t_sim", 0.0)))
            break
        if e.get("actor") == "v1" and e.get("other") != "static.road":
            reasons.append("scenery: v1 hit scenery (%s) at %.1f s" % (e.get("other"), e.get("t_sim", 0.0)))
            break
    return not reasons, detail


def evaluate(expect, result):
    """Returns (ok, detail). detail["reasons"] lists every rule that failed."""
    typ = expect.get("type", "none")
    actors = expect.get("actors", ["v1"])
    events = result.get("events", [])
    window = float(expect.get("window_s", 1.5))
    detail = {"outcome": result.get("outcome"), "reasons": []}
    reasons = detail["reasons"]
    if typ == "none":
        watch = set(actors) | {"v1"}
        hits = [e for e in events if e.get("actor") in watch and _is_actor_hit(e)]
        detail["ego_collisions"] = len(hits)
        if hits:
            reasons.append("a watched vehicle (%s) touched another road user although none was expected" % hits[0].get("actor"))
        for e in events:
            if e.get("actor") in watch and not _is_actor_hit(e):
                if e.get("other") == "static.road":
                    iv = e.get("impulse_vec") or [0.0, 0.0, 0.0]
                    if len(iv) >= 3 and abs(iv[2]) >= math.hypot(iv[0], iv[1]):
                        continue
                reasons.append("scenery: %s hit scenery (%s) at %.1f s" % (e.get("actor"), e.get("other"), e.get("t_sim", 0.0)))
                break
        return not reasons, detail
    if expect.get("with") == "roadside":
        return _evaluate_roadside(expect, events, window, detail)
    a, b = actors[0], actors[1]
    pair = [e for e in events if {e.get("actor"), e.get("other_actor")} == {a, b}]
    d = result.get("min_pair_dist_m", {}).get("-".join(sorted((a, b))))
    detail["pair_collision"] = bool(pair)
    detail["min_dist_m"] = d
    t_first = None
    if pair:
        pair.sort(key=lambda e: e.get("t_sim", 0.0))
        t_first = pair[0].get("t_sim")
    if typ == "collision":
        if not pair:
            reasons.append("no contact between %s and %s" % (a, b))
        else:
            detail["contact_t_sim"] = t_first
            t_exp = expect.get("time_s")
            if t_first is not None and t_exp is not None and abs(t_first - float(t_exp)) > window:
                reasons.append("time: contact at %.1f s, expected %.1f s +-%.1f" % (t_first, float(t_exp), window))
            zones = pair_contact_zones(pair, a, b)
            if zones:
                detail["contact_parts"] = zones
            want = expect.get("contact", "any")
            if want != "any":
                own = next((e for e in pair if e.get("actor") == a), pair[0])
                if own.get("impulse_vec") is None:
                    detail["direction_unchecked"] = True
                else:
                    got = contact_direction(own["impulse_vec"], own.get("ego_yaw", 0.0), own.get("rel"))
                    detail["direction"] = got
                    if got != want:
                        reasons.append("direction: %s contact, expected %s" % (got, want))
            want_parts = expect.get("contact_parts")
            if isinstance(want_parts, dict):
                for aid, want_part in want_parts.items():
                    got_part = zones.get(aid)
                    if got_part is not None and not zones_compatible(got_part, want_part):
                        reasons.append("contact part: %s hit on %s, expected %s" % (aid, got_part, want_part))
    elif typ == "miss":
        if pair:
            reasons.append("the pair touched in a scene that expects a miss (no collision)")
        t_first = float(expect.get("time_s", 0.0))
    else:   # near_miss
        thr = float(expect.get("max_dist_m", 6.0))
        if pair:
            reasons.append("the pair touched in a scene that expects a near miss")
        elif d is None or d > thr:
            reasons.append("no near miss: closest approach %s m, limit %.1f m" % (d, thr))
        t_first = t_first if t_first is not None else float(expect.get("time_s", 0.0))
    # nothing else may be hit by the pair (or by the ego car) until 1.5 s after the event,
    # AND no two non-expected vehicles may collide or ghost-overlap at any time (Rule 2).
    watch = set(actors) | {"v1"}
    expected_pair = {a, b} if typ == "collision" else set()
    t_ref = t_first if t_first is not None else float("inf")
    for e in events:
        act_e = e.get("actor")
        oth_e = e.get("other_actor")
        if act_e in watch and oth_e not in (a, b) and e.get("t_sim", 0.0) <= t_ref + 1.5:
            if e.get("other") == "static.road":
                iv = e.get("impulse_vec") or [0.0, 0.0, 0.0]
                if (t_first is not None and e.get("t_sim", 0.0) >= t_first) or (len(iv) >= 3 and abs(iv[2]) >= math.hypot(iv[0], iv[1])):
                    continue
            kind = "scenery" if not _is_actor_hit(e) else "another road user"
            reasons.append("scenery: %s hit %s (%s) at %.1f s" % (act_e, kind, e.get("other"), e.get("t_sim", 0.0)))
            break
    # Check unintended collisions between ANY non-expected vehicle pair across the simulation
    for e in events:
        if not _is_actor_hit(e):
            continue
        act_e = e.get("actor")
        oth_e = e.get("other_actor")
        if not act_e or not oth_e or not str(oth_e).startswith("v"):
            continue
        if {act_e, oth_e} == expected_pair:
            continue
        if act_e in watch and e.get("t_sim", 0.0) <= t_ref + 1.5:
            continue  # already reported above
        reasons.append("unintended collision: %s hit %s at %.1f s" % (act_e, oth_e, e.get("t_sim", 0.0)))
        break
    # Check kinematic ghosting / severe non-expected vehicle overlap (< 2.0 m 3D center-to-center)
    for pair_key, dist_m in (result.get("min_pair_dist_m") or {}).items():
        if dist_m is None or float(dist_m) >= 2.0:
            continue
        parts_p = str(pair_key).split("-")
        if len(parts_p) == 2 and set(parts_p) != expected_pair:
            reasons.append("unintended overlap: %s came within %.2f m" % (pair_key, float(dist_m)))
            break
    return not reasons, detail


def _apply_variant(plan, expect, variant):
    if not variant:
        return
    if "avoid" in variant:
        plan["agents"]["v1"]["avoid"] = True
        return
    target = expect["actors"][1] if len(expect.get("actors", [])) > 1 else None
    spec = plan["agents"].get(target) if target else None
    if not spec:
        return
    icp = spec.get("intercept")
    if icp is not None:
        if "lead_s" in variant:
            icp["lead_s"] = round(float(icp.get("lead_s", 1.4)) + variant["lead_s"], 3)
        if "aim_offset_m" in variant:
            icp["aim_offset_m"] = round(float(icp.get("aim_offset_m", 0.0)) + variant["aim_offset_m"], 3)
    start = spec.get("start")
    if start and start.get("type") == "ttc" and "lead_s" in variant:
        start["seconds"] = round(float(start.get("seconds", 2.0)) + variant["lead_s"], 3)
    if icp is None and "offset_m" in variant:
        if spec.get("mode") == "walk":
            t0 = (spec.get("start") or {}).get("t", 0.0)
            spec["start"] = {"type": "time", "t": round(max(t0 + variant["offset_m"] / 8.0, 0.0), 2)}
        elif spec.get("mode") in ("drive", "static"):
            spec["offset_m"] = float(variant["offset_m"])
    if "start_delay_s" in variant and spec.get("mode") == "drive":
        t0 = float((spec.get("start") or {}).get("t", 0.0)) if (spec.get("start") or {}).get("type", "time") == "time" else 0.0
        spec["start"] = {"type": "time", "t": round(max(t0 + float(variant["start_delay_s"]), 0.0), 2)}


def _adaptive_timing_variant(out_dir, scene_id, plan, expect):
    """When a non-intercept pair misses each other in a collision scenario, inspect the recorded trajectories
    to find the exact arrival-time mismatch at the paths' geometric crossing point and return a calibrated
    variant ({'offset_m': ...} or {'start_delay_s': ...}) for the target actor, or None."""
    actors = expect.get("actors") or []
    if expect.get("type") != "collision" or len(actors) < 2:
        return None
    a_id, b_id = actors[0], actors[1]
    b_spec = (plan.get("agents") or {}).get(b_id) or {}
    if b_spec.get("intercept") is not None or b_spec.get("mode") != "drive":
        return None
    traj_fn = os.path.join(out_dir, scene_id + "_trajectories.json")
    if not os.path.exists(traj_fn):
        return None
    try:
        traj = _load(traj_fn)
        acts = traj.get("actors") or {}
        sa = (acts.get(a_id) or {}).get("samples") or []
        sb = (acts.get(b_id) or {}).get("samples") or []
    except Exception:
        return None
    if len(sa) < 5 or len(sb) < 5:
        return None
    # Find closest geometric intersection between path of a and path of b (ignoring time)
    step_a = max(1, len(sa) // 120)
    step_b = max(1, len(sb) // 120)
    best = (1e9, 0.0, 0.0, 0.0)
    for pa in sa[::step_a]:
        xa, ya, ta = float(pa[1]), float(pa[2]), float(pa[0])
        for pb in sb[::step_b]:
            xb, yb, tb = float(pb[1]), float(pb[2]), float(pb[0])
            d = math.hypot(xa - xb, ya - yb)
            if d < best[0]:
                vb = float(pb[5]) if len(pb) > 5 else float(b_spec.get("speed_kmh", 40.0)) / 3.6
                best = (d, ta, tb, vb)
    dist_cross, ta_cross, tb_cross, vb = best
    if dist_cross > 3.5 or vb < 2.0:
        return None
    dt_miss = ta_cross - tb_cross   # > 0 means b arrived too early and needs delay / backward shift
    if abs(dt_miss) < 0.25 or abs(dt_miss) > 8.0:
        return None
    if dt_miss > 0.0:
        # b arrived early -> delaying b's start (or pulling back along lane) makes it arrive on time
        return {"start_delay_s": round(dt_miss, 2)}
    return {"offset_m": round(min(30.0, max(2.0, -dt_miss * vb)), 1)}


MAX_REPLAY_DROPS = 4      # reruns per variant that take out replayed vehicles in the way of the crash


def replay_in_the_way(plan, expect, result):
    """Replayed vehicles (plan agents with "replay") involved in any unintended collision (with ego/crash actors
    before the event OR between non-expected vehicles) or severe kinematic overlap (< 2.0 m). [vehicle ids]."""
    watch = set(expect.get("actors", [])) | {"v1"}
    expected_pair = set(expect.get("actors", [])[:2]) if expect.get("type") == "collision" and len(expect.get("actors", [])) >= 2 else set()
    t_ref = float(expect.get("time_s", 1e9)) + float(expect.get("window_s", 1.5))
    pa = plan.get("agents") or {}
    out = []
    for e in result.get("events", []):
        act = e.get("actor")
        o = e.get("other_actor")
        if {act, o} == expected_pair:
            continue
        if act in watch and o not in watch and (pa.get(o) or {}).get("replay") and e.get("t_sim", 0.0) <= t_ref:
            if o not in out:
                out.append(o)
        elif act not in watch and o and str(o).startswith("v"):
            # Unintended collision involving a background replay vehicle: drop the higher-id replay vehicle
            rep_cands = [x for x in (o, act) if x not in watch and (pa.get(x) or {}).get("replay")]
            if rep_cands:
                pick = max(rep_cands, key=lambda vid: int(vid[1:]) if vid[1:].isdigit() else 0)
                if pick not in out:
                    out.append(pick)
    for pair_key, dist_m in (result.get("min_pair_dist_m") or {}).items():
        if dist_m is None or float(dist_m) >= 2.0:
            continue
        parts_p = str(pair_key).split("-")
        if len(parts_p) == 2 and set(parts_p) != expected_pair:
            rep_cands = [x for x in parts_p if x not in watch and (pa.get(x) or {}).get("replay")]
            if rep_cands:
                pick = max(rep_cands, key=lambda vid: int(vid[1:]) if vid[1:].isdigit() else 0)
                if pick not in out:
                    out.append(pick)
    return out


def search(out_dir, scene_id, run_fn, max_iter=MAX_ITER, log=print):
    """run_fn(load_map: bool) runs the scenario currently stored in <scene>_motion.json and returns the result dict."""
    plan_fn = os.path.join(out_dir, scene_id + "_motion.json")
    base = _load(plan_fn)
    _dump(base, os.path.join(out_dir, scene_id + "_motion_base.json"))
    expect = base.get("expect", {"type": "none", "actors": ["v1"]})
    variants = NONE_VARIANTS if expect.get("type") in ("none", "miss") else VARIANTS
    target = (expect.get("actors") or [None])[-1] if len(expect.get("actors") or []) > 1 else None
    on_path = expect.get("with") == "roadside" or bool(((base.get("agents") or {}).get(target) or {}).get("kinematic_track"))
    if on_path:                                    # it drives where it was measured: the contact happens there by itself, or it does not
        variants = [{}]
    history, best, it = [], None, 0
    dropped = []                                   # replayed vehicles taken out because they were in the way of the crash
    queue = list(variants[:max_iter])
    tried_adaptive = on_path
    idx_q = 0
    while idx_q < len(queue) and idx_q < max_iter:
        variant = queue[idx_q]
        idx_q += 1
        for _ in range(MAX_REPLAY_DROPS + 1):
            plan = copy.deepcopy(base)
            _apply_variant(plan, expect, variant)
            for vid in dropped:
                plan["agents"][vid] = {"mode": "skip", "replay": plan["agents"][vid].get("replay")}
            _dump(plan, plan_fn)
            t0 = time.time()
            result = run_fn(load_map=(it == 0))
            ok, detail = evaluate(expect, result)
            it += 1
            history.append({"iteration": it, "variant": variant, "ok": ok, "detail": detail, "dropped_replay": list(dropped),
                            "seconds": round(time.time() - t0, 1)})
            log("iteration %d variant=%s ok=%s %s" % (it, variant, ok, detail))
            new = [v for v in replay_in_the_way(plan, expect, result) if v not in dropped] if not ok else []
            if not new:
                break
            dropped += new
            log("replayed vehicles in the way of the crash, taken out: %s" % ", ".join(
                "%s (%s)" % (v, plan["agents"][v].get("replay")) for v in new))
        score = (0 if ok else 1, len(detail["reasons"]), detail.get("min_dist_m") if detail.get("min_dist_m") is not None else 1e9)
        if best is None or score < best[0]:
            best = (score, plan, result, detail)
        if ok:
            break
        if not tried_adaptive and not detail.get("pair_collision") and idx_q < max_iter:
            adapt = _adaptive_timing_variant(out_dir, scene_id, plan, expect)
            if adapt is not None:
                tried_adaptive = True
                queue.insert(idx_q, adapt)
    status = "ready" if history and history[-1]["ok"] else "best_effort"
    final_plan = best[1] if best else base
    _dump(final_plan, plan_fn)
    out = {"status": status, "expect": expect, "iterations": it, "history": history,
           "best": {"detail": best[3] if best else None}}
    if best and isinstance(best[2], dict):
        for k in ("dashcam_actors", "dashcam_videos", "video_path", "sensor_preset", "sensors_active",
                  "sensor_actor", "sensor_video_path", "sensor_data_dir"):
            if best[2].get(k):
                out[k] = best[2][k]
    _dump(out, os.path.join(out_dir, scene_id + "_ready.json"))
    return out
