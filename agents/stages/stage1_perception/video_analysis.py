"""Video analysis: ego motion, full-video vehicle tracking, model start, crash moment search, HUD speed OCR and road probes."""
import os
import time

from agents.stages.stage1_perception.common import _cached, _save, log
from agents.stages.stage1_perception.captions import backfill_caption_speeds, caption_timeline, default_fps


# ----------------------------------------------------------------------------------------- crash moment
SCORE_PREFIX = ("These 4 consecutive frames (0.75 seconds in total) are from a dashcam video. The camera is in the ego vehicle "
                "(the car carrying the camera). ")
SCORE_QUESTIONS = (
    SCORE_PREFIX + "Does a vehicle from a neighbouring lane move INTO the ego vehicle's lane or toward the ego vehicle across these "
                   "frames, getting so close that it touches the ego vehicle or almost does? Answer YES or NO.",
    SCORE_PREFIX + "Do two vehicles touch each other (a collision) in these frames? Answer YES or NO.")

CRASH_DECISION_QUESTIONS = {
    "impact": {
        "type": "noul",
        "instructions": "Do two vehicles collide or make physical contact (or does a car hit the camera car) in these frames?",
    },
    "cutin": {
        "type": "noul",
        "instructions": "Does a vehicle cut dangerously across the camera car's own path within 2 meters of the bumper?",
    },
    "aftermath": {
        "type": "noul",
        "instructions": "Do these frames show crash impact or immediate aftermath (tilted camera, smoke, debris, crashed cars)?",
    },
}


def window_scores_rich(video, t, duration, width=448):
    """(impact_p, cutin_p, aftermath_p) for the 4-frame window around t using one batched decision call
    (or fast logprobs fallback)."""
    from agents.stages.stage1_perception import llm_backend
    from agents.stages.stage1_perception import video_events
    fr = video_events.grab_frames(video, [min(max(t - 0.375 + 0.25 * i, 0.0), max(duration - 0.1, 0.0)) for i in range(4)], width=width)
    if not fr:
        return 0.0, 0.0, 0.0
    try:
        if llm_backend.can_batch_decisions():
            ans = llm_backend.decide(
                CRASH_DECISION_QUESTIONS, images=fr,
                state="Four consecutive front-dashcam frames (0.75 s total) from the ego camera car.",
            )
            return (
                float(ans.get("impact", 0.0)),
                float(ans.get("cutin", 0.0)),
                float(ans.get("aftermath", 0.0)),
            )
        ps = [llm_backend.yes_probability(q, fr) for q in SCORE_QUESTIONS]
        return float(ps[1]), float(ps[0]), 0.0
    except Exception:
        return 0.0, 0.0, 0.0


def window_scores(video, t, duration, width=576):
    """[cut-in probability, contact probability] for the 4-frame window around t."""
    from agents.stages.stage1_perception import llm_backend
    from agents.stages.stage1_perception import video_events
    if llm_backend.can_batch_decisions():
        imp, cut, _ = window_scores_rich(video, t, duration, width=min(width, 576))
        return [cut, imp]
    fr = video_events.grab_frames(video, [min(max(t - 0.375 + 0.25 * i, 0.0), max(duration - 0.1, 0.0)) for i in range(4)], width=width)
    try:
        return [llm_backend.yes_probability(q, fr) for q in SCORE_QUESTIONS]
    except Exception:
        return [0.0, 0.0]


def fuse_crash_scores(vlm_rows, phys_proposals=None):
    """Fuse per-window VLM (impact, cutin, aftermath) with physical YOLO+flow crash proposals.
    Adds aftermath transition jump (`aftermath(t) - min(prior 2s)`) so true impacts beat harmless near-passes."""
    phys_list = phys_proposals or []

    def _phys_at(t_q):
        vals = [float(p["phys_score"]) for p in phys_list if abs(float(p["t"]) - t_q) <= 0.6]
        return max(vals) if vals else 0.0

    out = []
    for i, r in enumerate(vlm_rows):
        t = float(r["t"])
        imp = float(r.get("contact", 0.0))
        cut = float(r.get("cutin", 0.0))
        aft = float(r.get("aftermath", 0.0))
        prior_aft = [float(vlm_rows[j].get("aftermath", 0.0)) for j in range(max(0, i - 2), i)]
        aft_jump = max(0.0, aft - min(prior_aft)) if prior_aft else 0.0
        ps = _phys_at(t)
        vlm_s = imp + 0.45 * cut + 0.55 * aft_jump
        # Physical proposals corroborate visual evidence (multiplicative boost + tiny capped tie-breaker)
        # so a harmless 2D box overlap with near-zero visual crash probability never beats a real impact.
        phys_boost = ps * min(0.45, 0.08 + 1.1 * vlm_s)
        fused = vlm_s + phys_boost
        row = dict(r)
        row["aftermath_jump"] = round(aft_jump, 3)
        row["phys"] = round(ps, 3)
        row["score"] = round(fused, 3)
        out.append(row)
    return out


def crash_scores(video, duration, step=None, width=576, phys_proposals=None, log_fn=log):
    """Coarse crash likelihood across the video: batched decision-model sweep fused with physical YOLO/flow proposals."""
    from agents.stages.stage1_perception import llm_backend
    eff_step = float(step) if step is not None else (1.0 if llm_backend.is_decision_mode() else 0.5)
    raw = []
    t = 0.5 if eff_step <= 0.6 else 1.0
    t0 = time.time()
    while t < duration - 0.35:
        imp, cut, aft = window_scores_rich(video, t, duration, width=width)
        raw.append({
            "t": round(t, 2),
            "cutin": round(cut, 3),
            "contact": round(imp, 3),
            "aftermath": round(aft, 3),
            "score": round(0.5 * (imp + cut), 3),
        })
        t += eff_step
    out = fuse_crash_scores(raw, phys_proposals) if (phys_proposals is not None or llm_backend.is_decision_mode()) else raw
    log_fn("crash scores for %d windows (%.1f s)" % (len(out), time.time() - t0))
    return out


def pick_crash_time(scores, duration):
    """Strongest smoothed window. Returns (time, how it was found)."""
    if not scores:
        return float(0.7 * duration), "no scores: assumed at 70% of the video"
    sm = []
    for i in range(len(scores)):
        w = [scores[j]["score"] for j in range(max(i - 1, 0), min(i + 2, len(scores)))]
        sm.append(sum(w) / len(w))
    i = max(range(len(sm)), key=lambda k: sm[k])
    return float(scores[i]["t"]), "strongest cut-in/contact score %.2f" % sm[i]
LANES_Q = ("A frame from a dashcam video (the camera is in the ego vehicle). How many lanes does the road have in the ego vehicle's "
           "own driving direction (not counting the opposite direction)?\nA) 1\nB) 2\nC) 3\nD) 4\nE) 5\nF) 6 or more")
CROSS_Q = ("A frame from a dashcam video (the camera is in the ego vehicle). Is there an intersection where another road crosses "
           "the ego vehicle's road within about 30 meters ahead, with traffic lights or a crossing street? Answer YES or NO.")


def road_scores(video, duration, n=10, t0=None, t1=None, t_crash=None, log_fn=log):
    """Number of lanes and intersection yes/no from several frames (averaged probabilities)."""
    from agents.stages.stage1_perception import llm_backend
    from agents.stages.stage1_perception import road_probes
    from agents.stages.stage1_perception import video_events
    hi = float(duration) if t1 is None else float(t1)
    if t0 is None and t_crash is not None:
        cand_lo = max(0.0, float(t_crash) - 4.5)
        lo = cand_lo if hi - cand_lo >= 2.0 else 0.0
    else:
        lo = 0.0 if t0 is None else float(t0)
    times = [round(lo + (hi - lo) * (i + 0.5) / n, 2) for i in range(n)]
    lanes = {k: 0.0 for k in "ABCDEF"}
    cross = 0.0
    used = 0
    for t in times:
        fr = video_events.grab_frames(video, [t], width=512)
        if not fr:
            continue
        try:
            pl = llm_backend.choice_probabilities(LANES_Q, fr, "ABCDEF")
            cr = llm_backend.yes_probability(CROSS_Q, fr)
            for k in lanes:
                lanes[k] += pl[k]
            cross += cr
            used += 1
        except Exception:
            pass
    if used:
        lanes = {k: v / used for k, v in lanes.items()}
        cross /= used
    n_lanes = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6}[max(lanes, key=lanes.get)]
    if used and n_lanes == 6:
        n_lanes = road_probes.wide_road_lanes(video, times)
    return {"lanes": n_lanes, "lane_probs": {k: round(v, 2) for k, v in lanes.items()}, "intersection": round(cross, 2)}


# ----------------------------------------------------------------------------------------- phase 1 stage steps

def analyse_ego_motion(st):
    """Ego motion (stopped phases, video cuts) from optical flow; sets st.ev and st.dur."""
    from agents.stages.stage1_perception import video_events
    log("analysing ego motion and single-pass multi-vehicle tracking")
    ts = time.time()
    st.ev = video_events.analyze(st.video)
    _save(st.ev, os.path.join(st.out, "video_events.json"))
    st.dur = st.ev.get("effective_duration_s") or st.ev["duration_s"]
    st.t_stages["video_events"] = time.time() - ts


def track_all_vehicles(st):
    """One full-video YOLO + BoT-SORT tracking pass (reused by crash search, tracker, BEV & replay)."""
    from agents.stages.stage1_perception import lane_lines
    from agents.stages.stage1_perception import vehicle_tracks
    from agents.stages.stage1_perception import video_events
    # Step 1: Single full-video YOLO26 + BoT-SORT tracking pass (reused by crash search, tracker, BEV & replay)
    st.phys_proposals = []
    st.frame_hw_yolo = None
    st.raw_all = None
    st.crops_map = {}
    ts_py = time.time()
    try:
        y_b_tmp, h_tmp = lane_lines.road_bottom(st.video)
        st.frame_hw_yolo = (h_tmp or int(round(lane_lines.WIDTH * 9 / 16)), lane_lines.WIDTH)
        st.raw_all = vehicle_tracks.detect_tracks(
            st.video, 0.0, st.dur, lane_lines.WIDTH, fps_track=float(st.track_fps or 10.0),
            model_path=st.yolo_model, crops_out=st.crops_map,
        )
        st.phys_proposals = video_events.physical_crash_proposals(
            st.raw_all, st.frame_hw_yolo[1], st.frame_hw_yolo[0], st.dur,
            impulse_series=st.ev.get("impulse_series"),
        )
    except Exception as e:
        log("full-video YOLO+BoT-SORT tracking unavailable (%s): falling back to model-only crash scan" % e)
    finally:
        # Release DirectML GPU session before llama-server.exe starts Vulkan inference (avoids GPU queue contention)
        try:
            vehicle_tracks.release_model()
        except Exception:
            pass
    st.t_stages["yolo_track"] = time.time() - ts_py


def start_model(st):
    """Start the local model. False (with a degraded fallback spec) when it cannot be started."""
    from agents.stages.stage1_perception import llm_backend
    from agents.stages.stage1_perception import scene_spec
    if not llm_backend.ensure_server():
        st.degraded = "the local model could not be started (is A:\\llm complete?): fallback scene"
        log(st.degraded)
        st.spec, _ = scene_spec.normalize({})
        return False
    mode_tag = "vllm-d3 /v1/systemone" if llm_backend.is_decision_mode() else "Qwen chat fallback"
    log("local model ready (%s)" % mode_tag)
    return True


NEARLY = 0.4                 # a second moment that scores this share of the best one is looked at too
NO_CRASH = 0.35              # a best moment that scores less does not stand out (0.23 in a video without a crash, 0.5 and more with one)


def find_crash_moment(st):
    """The moment that stands out most (hybrid physical + coarse-to-fine decision sweep). What happens there, and whether anything does, is
    decided afterwards (event_evidence)."""
    from agents.stages.stage1_perception import road_probes
    # Step 2: Locate t_crash FIRST (hybrid physical + coarse-to-fine decision sweep)
    st.t_crash = st.how = None
    if st.assume_crash:
        ts = time.time()
        scores = _cached(st.out, "crash_scores.json", st.reuse) or crash_scores(st.video, st.dur, phys_proposals=st.phys_proposals)
        _save(scores, os.path.join(st.out, "crash_scores.json"))
        cands = road_probes.pick_crash_candidates(scores, k=2, min_gap_s=1.2)
        st.t_crash = None
        if cands:
            phys_map = st.phys_proposals or []

            def _phys_near(tq):
                vals = [float(p["phys_score"]) for p in phys_map if abs(float(p["t"]) - tq) <= 0.45]
                return max(vals) if vals else 0.0

            def _fine_score(imp, cut, aft_jump, ps):
                vlm_f = imp + 0.50 * cut + 0.45 * aft_jump
                return round(vlm_f + ps * min(0.45, 0.08 + 1.1 * vlm_f), 3)

            score_cache = {
                round(float(s["t"]), 2): _fine_score(
                    float(s.get("contact", 0.0)),
                    float(s.get("cutin", 0.0)),
                    float(s.get("aftermath_jump", 0.0)),
                    _phys_near(float(s["t"])),
                )
                for s in scores
            }

            def cached_win(t):
                k = round(float(t), 2)
                if k not in score_cache:
                    imp, cut, aft = window_scores_rich(st.video, t, st.dur, width=512)
                    base_aft = min((float(s.get("aftermath", 0.0)) for s in scores if k - 2.5 <= float(s["t"]) <= k - 0.8), default=0.0)
                    aft_jump = max(0.0, aft - base_aft)
                    score_cache[k] = _fine_score(imp, cut, aft_jump, _phys_near(k))
                return score_cache[k]
            best = sorted((road_probes.refine_crash_time([c], cached_win, span=0.8, step=0.2) for c in cands), key=lambda r: -r[1])
            st.t_crash, sc = best[0]
            st.other_moments = [q for q, s in best[1:] if s >= NEARLY * sc]
            st.how = "hybrid fine search around %s, score %.2f" % (cands, sc)
            st.crash_score = sc
        if st.t_crash is None:
            st.t_crash, st.how = pick_crash_time(scores, st.dur)
        st.contact_score = max((float(s.get("contact", 0.0)) for s in scores if abs(float(s["t"]) - st.t_crash) <= 1.1), default=0.0)
        st.t_stages["crash_search"] = time.time() - ts
        log("the moment that stands out: %.1f s (%s)" % (st.t_crash, st.how))


def read_hud_speeds(st):
    """VFR schedule centred on t_crash and fast CPU HUD speed OCR (the frame descriptions)."""
    from agents.stages.stage1_perception import hud_ocr
    from agents.stages.stage1_perception import llm_backend
    from agents.stages.stage1_perception import video_events
    # Step 3: Variable Frame Rate (VFR) schedule centered on t_crash + fast CPU HUD speed OCR
    ts = time.time()
    st.vfr_times = video_events.build_vfr_schedule(st.t_crash, st.dur)
    st.t_active = min(st.dur, max(float(st.t_crash) + 2.0, 4.0)) if st.t_crash is not None else st.dur
    use_legacy_caps = os.environ.get("LLM_LEGACY_CAPTIONS") == "1"
    st.caps = _cached(st.out, "frame_descriptions.json", st.reuse)
    if st.caps is None:
        if use_legacy_caps and not llm_backend.is_decision_mode():
            eff_fps = float(st.fps) if st.fps is not None else default_fps(st.dur)
            st.caps = caption_timeline(st.video, st.t_active, eff_fps)
            backfill_caption_speeds(st.caps)
        else:
            # Fast RapidOCR HUD speedometer reading over active pre-crash stretch (~0.3-2 s on CPU)
            ocr_ts = [round(t, 2) for t in st.vfr_times if t <= st.t_active]
            ocr_grid = []
            for t_val in ocr_ts:
                if not ocr_grid or t_val - ocr_grid[-1] >= 1.0:
                    ocr_grid.append(t_val)
            hud_rows = hud_ocr.read_overlay_speeds(st.video, ocr_grid)
            st.caps = [
                {"t": r["t"], "label": "NONE", "text": "", "speed_kmh": r["speed_kmh"], "speed_unit": r["speed_unit"]}
                for r in hud_rows
            ]
            if hud_rows:
                log("HUD speedometer read from %d/%d frames via RapidOCR (median %.0f km/h)" % (
                    len(hud_rows), len(ocr_grid), sorted(r["speed_kmh"] for r in hud_rows)[len(hud_rows) // 2]))
    _save(st.caps, os.path.join(st.out, "frame_descriptions.json"))
    st.t_stages["hud_ocr_vfr"] = time.time() - ts


def probe_road(st):
    """Batched road/traffic/edges/curve/highway probe on VFR pre-crash keyframes; road scores and ego motion."""
    from agents.stages.stage1_perception import road_probes
    from agents.stages.stage1_perception import scene_spec
    from agents.stages.stage1_perception import video_events
    st.spec, _ = scene_spec.normalize({})
    st.summary = road_probes.road_summary_probe(st.video, st.dur, t_crash=st.t_crash, t1=st.t_active)
    st.roads = (st.summary or {}).get("roads") or _cached(st.out, "road_scores.json", st.reuse) or road_scores(st.video, st.dur, t1=st.t_active, t_crash=st.t_crash)
    _save(st.roads, os.path.join(st.out, "road_scores.json"))
    st.ego_motion = video_events.ego_motion_metrics(st.video, st.t_crash, st.dur) if st.t_crash is not None else None


def probe_road_details(st):
    """Traffic bins, road edges, yellow centre line and road grade / traffic light from the probes."""
    from agents.stages.stage1_perception import road_probes
    tb = (st.summary or {}).get("traffic")
    if tb is None:
        t_pre = min(st.dur, max(float(st.t_crash) - 0.3, 2.0)) if (st.t_crash is not None and float(st.t_crash) >= 2.5) else st.t_active
        tb = road_probes.traffic_bins(st.video, st.dur, st.t_crash, t1=t_pre)
    if tb:
        st.spec["traffic"] = tb
        st.frame_traffic = dict(tb)                              # the spec's own counts go down as cars are placed
        st.spec.setdefault("notes", []).append("traffic measured from the frames: %s" % {k: v for k, v in tb.items() if k != "rel_speed_kmh"})
    st.edges = (st.summary or {}).get("edges") or road_probes.road_edges(st.video, st.dur, t1=st.t_active)
    if st.edges:
        st.spec["road"].update(st.edges)
        st.spec.setdefault("notes", []).append("road edges from the frames: right %s, left %s, %s" % (
            st.edges["edge_right"], st.edges["edge_left"], "one-way" if st.edges["one_way"] else "two-way"))
    st.yellow_left = (st.summary or {}).get("yellow_left")
    if st.yellow_left is None:
        st.yellow_left = road_probes.yellow_centerline_left(st.video, st.dur, t_crash=st.t_crash)
    st.yellow_px = road_probes.yellow_line_left_score(st.video, st.dur, t_crash=st.t_crash)
    st.curve_dir_cached = (st.summary or {}).get("curve")
    if isinstance(st.summary, dict):
        # Rule 4: Only keep road-geometry/traffic-signal fields (never decorative biome/roadside_features).
        for rk in ("road_grade", "traffic_light_ego"):
            if st.summary.get(rk):
                st.spec["road"][rk] = st.summary[rk]


def slice_active_tracks(st):
    """Slice the active window from the single full-video BoT-SORT tracking pass."""
    # Step 5: Slice active window from the single full-video BoT-SORT tracking pass
    st.active_raw = None
    if st.raw_all is not None:
        t_v0_est = max(0.0, float(st.t_crash) - 8.5) if st.t_crash is not None else 0.0
        t_hi_est = min(max(st.dur - 0.05, 0.5), (float(st.t_crash) + 5.0) if st.t_crash is not None else st.dur)
        st.active_raw = {
            tid: [o for o in obs_l if t_v0_est - 0.1 <= o["t"] <= t_hi_est + 0.1]
            for tid, obs_l in st.raw_all.items()
        }
        st.active_raw = {tid: obs_l for tid, obs_l in st.active_raw.items() if obs_l}
