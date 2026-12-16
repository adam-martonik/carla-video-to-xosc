"""
Frame probes that read the road and the traffic from the video with calibrated probabilities
(batched `/v1/systemone` via `vllm-d3-mini` when available, with automatic `Qwen3.5` `think=False`
logprobs fallback), and coarse-to-fine crash-time search. Every probe returns None when the model
is not available, so the caller keeps its defaults.
"""
from agents.stages.stage1_perception import llm_backend
from agents.stages.stage1_perception import video_events

BIN_LETTERS = "ABCD"
BIN_COUNTS = (0, 2, 4, 8)
BIN_OPTIONS = "\nA) none\nB) 1 or 2\nC) 3 to 5\nD) 6 or more"
BIN_CRITERIA = {"A": "none (0 vehicles)", "B": "1 or 2 vehicles", "C": "3 to 5 vehicles", "D": "6 or more vehicles"}
CTX = "A frame from a dashcam video. The camera is in the ego vehicle (the car that carries the camera, its hood is visible). "
LANE_QUESTIONS = {
    "ego_lane_ahead": CTX + "How many vehicles are in the ego vehicle's own lane, ahead of it?",
    "left_lane": CTX + "How many vehicles are in the lane or lanes to the LEFT of the ego vehicle, driving the same way as it "
                       "(beside it or ahead; choose A if there is no lane to the left or no vehicles there)?",
    "right_lane": CTX + "How many vehicles are in a lane to the RIGHT of the ego vehicle, driving the same way as it "
                        "(choose A if the ego vehicle is already in the right-most lane or there are none)?",
    "oncoming": CTX + "How many oncoming vehicles are driving toward the camera in opposite-direction lanes "
                      "(choose A if all visible vehicles drive the same way as the ego vehicle)?",
}
RIGHT_EDGE_Q = (CTX + "Look at the RIGHT edge of the road, beside the right-most lane of the ego vehicle's driving direction. "
                "What forms the outer boundary there?\n"
                "A) a concrete barrier, jersey wall, retaining wall or metal guardrail (choose A whenever a wall or barrier runs along the right edge, even if a white edge line or narrow shoulder strip lies in front of it)\n"
                "B) a curb, sidewalk or wide paved shoulder with NO concrete wall, barrier or guardrail\n"
                "C) open ground, grass, dirt or sand with NO wall, barrier or guardrail")
LEFT_EDGE_Q = (CTX + "Look at the LEFT edge of the road, beside the left-most lane of the ego vehicle's driving direction. "
               "What is there?\n"
               "A) a concrete barrier, jersey wall or metal guardrail (even if a narrow shoulder line is in front of it)\n"
               "B) lanes with oncoming traffic driving toward the camera or a painted yellow median\n"
               "C) a curb, sidewalk or paved shoulder (with no barrier or wall)\n"
               "D) open ground, grass, dirt or sand (with no barrier or wall)")
ONCOMING_Q = (CTX + "Is there a separate set of lanes next to the ego vehicle's road with oncoming vehicles driving the opposite way "
              "(toward the camera, not the same way as the ego vehicle)? Answer YES or NO.")
CURVE_Q = (CTX + "Looking at the road far ahead, does the road bend?\nA) it bends to the left\nB) it bends to the right\nC) it is straight")
CURVE_KEYS = {"A": "left", "B": "right", "C": "straight"}
YELLOW_LEFT_Q = (
    "A dashcam frame from the ego vehicle. Look immediately to the LEFT edge of the ego vehicle's own lane. "
    "Is a yellow center line (dividing opposite traffic) directly next to the left side of the ego vehicle's lane? Answer YES or NO."
)
MIN_CHOICE_PROB = 0.34


def _times(duration, n, t0=None, t1=None, avoid=None, margin=1.5):
    t0 = 0.0 if t0 is None else t0
    t1 = duration if t1 is None else t1
    times = [round(t0 + (t1 - t0) * (i + 0.5) / n, 2) for i in range(n)]
    if avoid is not None:
        kept = [t for t in times if abs(t - avoid) >= margin]
        times = kept or times
    return times


def _avg_choice(video, times, question, letters, think=False):
    acc = {k: 0.0 for k in letters}
    used = 0
    for t in times:
        fr = video_events.grab_frames(video, [t], width=512)
        if not fr:
            continue
        p = llm_backend.choice_probabilities(question, fr, letters, think=True) if think else llm_backend.choice_probabilities(question, fr, letters)
        for k in letters:
            acc[k] += p[k]
        used += 1
    if not used:
        raise RuntimeError("no frames could be read")
    return {k: v / used for k, v in acc.items()}


WIDE_ROAD_Q = (CTX + "How many driving lanes does the road have in the ego vehicle's own driving direction (not counting opposite traffic)?\n"
               "A) 6\nB) 7\nC) 8\nD) 9\nE) 10\nF) 11\nG) 12 or more")


def wide_road_lanes(video, times):
    """Number of lanes (6 to 12) of a road for which "6 or more" was the answer. Asked only then, so that other roads keep their answers."""
    p = _avg_choice(video, times, WIDE_ROAD_Q, "ABCDEFG")
    return 6 + "ABCDEFG".index(max(p, key=p.get)) if p else 6


def road_summary_probe(video, duration, t_crash=None, t0=None, t1=None, n=6, width=640):
    """Single batched `/v1/systemone` multi-question probe over `n` pre-crash frames.
    Reads road geometry (lanes, intersection, edges, one-way, curve, highway/urban class, yellow centerline,
    road grade, traffic light state), per-lane traffic bins, and sun direction in ONE forward pass per frame.
    Returns dict {'roads', 'edges', 'traffic', 'curve', 'yellow_left', 'highway',
    'road_grade', 'traffic_light_ego', 'sun_direction'} or None."""
    try:
        dur = max(float(duration), 0.5)
        hi = min(dur, max(float(t_crash) + 1.5, 4.0)) if (t1 is None and t_crash is not None) else (dur if t1 is None else float(t1))
        if t0 is None and t_crash is not None:
            cand_lo = max(0.0, float(t_crash) - 5.5)
            lo = cand_lo if hi - cand_lo >= 2.0 else 0.0
        else:
            lo = 0.0 if t0 is None else float(t0)
        times = _times(dur, n, t0=lo, t1=hi, avoid=t_crash, margin=0.8)
        pre_cut = (float(t_crash) - 0.25) if (t_crash is not None and float(t_crash) >= 2.0) else hi

        questions = {
            "lanes": {
                "type": "choice",
                "instructions": "How many driving lanes does the road have in the ego vehicle's OWN driving direction (not counting opposite traffic or parked cars)?",
                "criteria": {"A": "1 lane", "B": "2 lanes", "C": "3 lanes", "D": "4 lanes", "E": "5 lanes", "F": "6 or more lanes"},
            },
            "intersection": {
                "type": "noul",
                "instructions": "Is there a signalized intersection where another street crosses the ego vehicle's road ahead, with overhead traffic lights or a crossing street?",
            },
            "edge_right": {
                "type": "choice",
                "instructions": "Look at the RIGHT outer boundary beside the rightmost lane of the ego vehicle's direction.",
                "criteria": {
                    "A": "a concrete jersey barrier or concrete retaining wall along the right edge",
                    "B": "a metal highway guardrail along the right edge",
                    "C": "a curb, sidewalk or paved shoulder with NO wall or guardrail",
                    "D": "open ground, grass, dirt or sand with NO wall or guardrail",
                },
            },
            "edge_left": {
                "type": "choice",
                "instructions": "Look at the LEFT boundary beside the leftmost lane of the ego vehicle's direction.",
                "criteria": {
                    "A": "a concrete jersey barrier or concrete retaining wall",
                    "B": "a metal highway guardrail",
                    "C": "lanes with oncoming traffic driving toward the camera or a painted yellow median",
                    "D": "a curb, sidewalk or paved shoulder with no barrier",
                    "E": "open ground, grass, dirt or sand with no barrier",
                },
            },
            "oncoming": {
                "type": "noul",
                "instructions": "Is there a separate set of lanes next to the ego vehicle's road with oncoming vehicles driving toward the camera?",
            },
            "curve": {
                "type": "choice",
                "instructions": "Looking at the road ahead, does it bend?",
                "criteria": {"A": "it bends to the left", "B": "it bends to the right", "C": "it is straight"},
            },
            "yellow_left": {
                "type": "noul",
                "instructions": "Is a painted yellow center line (dividing opposite-direction traffic) directly next to the LEFT edge of the ego vehicle's own lane?",
            },
            "highway": {
                "type": "noul",
                "instructions": "Is this a divided multi-lane highway or freeway (not a city street or signalized intersection)?",
            },
            "ego_lane_ahead": {
                "type": "choice",
                "instructions": "How many vehicles are in the ego vehicle's own lane, ahead of it?",
                "criteria": BIN_CRITERIA,
            },
            "left_lane": {
                "type": "choice",
                "instructions": "How many vehicles are in the lane or lanes to the LEFT of the ego vehicle driving the same way (choose A if none or no left lane)?",
                "criteria": BIN_CRITERIA,
            },
            "right_lane": {
                "type": "choice",
                "instructions": "How many vehicles are in a lane to the RIGHT of the ego vehicle driving the same way (choose A if already in rightmost lane or none)?",
                "criteria": BIN_CRITERIA,
            },
            "oncoming_cnt": {
                "type": "choice",
                "instructions": "How many oncoming vehicles are driving toward the camera in opposite-direction lanes (choose A if none)?",
                "criteria": BIN_CRITERIA,
            },
            "road_grade": {
                "type": "choice",
                "instructions": "Looking along the road ahead, what is its vertical slope or elevation profile?",
                "criteria": {
                    "A": "flat and level road",
                    "B": "climbing uphill",
                    "C": "descending downhill",
                    "D": "elevated overpass, bridge, or climbing highway ramp",
                },
            },
            "traffic_light_ego": {
                "type": "choice",
                "instructions": "If there is a traffic light facing the ego vehicle ahead, what color is lit?",
                "criteria": {
                    "A": "green light",
                    "B": "yellow or amber light",
                    "C": "red light",
                    "D": "no visible traffic light facing ego",
                },
            },
            "sun_direction": {
                "type": "choice",
                "instructions": "Where is the main sunlight or illumination coming from?",
                "criteria": {
                    "A": "high bright midday sun (short shadows)",
                    "B": "low sun directly ahead or behind (long forward/back shadows)",
                    "C": "sun from the left or right side (diagonal shadows across road)",
                    "D": "overcast cloudy sky, dusk, or night (diffuse/dark lighting)",
                },
            },
        }

        static_keys = {"road_grade", "traffic_light_ego", "sun_direction"}
        core_questions = {k: v for k, v in questions.items() if k not in static_keys}
        static_idxs = {0, len(times) // 2, max(0, len(times) - 1)}

        acc_lanes = {k: 0.0 for k in "ABCDEF"}
        acc_er = {k: 0.0 for k in "ABCD"}
        acc_el = {k: 0.0 for k in "ABCDE"}
        acc_curv = {k: 0.0 for k in "ABC"}
        acc_grade = {k: 0.0 for k in "ABCD"}
        acc_tl = {k: 0.0 for k in "ABCD"}
        acc_sun = {k: 0.0 for k in "ABCD"}
        acc_bins = {k: {b: 0.0 for b in BIN_LETTERS} for k in ("ego_lane_ahead", "left_lane", "right_lane", "oncoming")}
        acc_cross = acc_onc = acc_yel = acc_hw = 0.0
        used = 0
        used_pre = 0
        used_static = 0
        for idx_t, t in enumerate(times):
            fr = video_events.grab_frames(video, [t], width=width)
            if not fr:
                continue
            ask_static = idx_t in static_idxs
            q_frame = questions if ask_static else core_questions
            ans = llm_backend.decide(
                q_frame, images=fr,
                state="A front dashcam frame from the ego vehicle (the camera car).",
            )
            if not ans:
                continue
            for k in acc_lanes:
                acc_lanes[k] += float((ans.get("lanes") or {}).get(k, 0.0))
            for k in acc_er:
                acc_er[k] += float((ans.get("edge_right") or {}).get(k, 0.0))
            for k in acc_el:
                acc_el[k] += float((ans.get("edge_left") or {}).get(k, 0.0))
            for k in acc_curv:
                acc_curv[k] += float((ans.get("curve") or {}).get(k, 0.0))
            if ask_static:
                for k in acc_grade:
                    acc_grade[k] += float((ans.get("road_grade") or {}).get(k, 0.0))
                for k in acc_tl:
                    acc_tl[k] += float((ans.get("traffic_light_ego") or {}).get(k, 0.0))
                for k in acc_sun:
                    acc_sun[k] += float((ans.get("sun_direction") or {}).get(k, 0.0))
                used_static += 1
            acc_cross += float(ans.get("intersection", 0.0))
            acc_onc += float(ans.get("oncoming", 0.0))
            acc_yel += float(ans.get("yellow_left", 0.0))
            acc_hw += float(ans.get("highway", 0.0))
            used += 1
            if t <= pre_cut + 0.15 or used_pre == 0:
                for dst, src in (("ego_lane_ahead", "ego_lane_ahead"), ("left_lane", "left_lane"),
                                 ("right_lane", "right_lane"), ("oncoming", "oncoming_cnt")):
                    for b in BIN_LETTERS:
                        acc_bins[dst][b] += float((ans.get(src) or {}).get(b, 0.0))
                used_pre += 1
        if not used:
            return None

        lanes_p = {k: v / used for k, v in acc_lanes.items()}
        n_lanes = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6}[max(lanes_p, key=lanes_p.get)]
        if n_lanes == 6:
            n_lanes = wide_road_lanes(video, times)
        r_p = {k: v / used for k, v in acc_er.items()}
        l_p = {k: v / used for k, v in acc_el.items()}
        c_p = {k: v / used for k, v in acc_curv.items()}
        ns = max(used_static, 1)
        grade_p = {k: v / ns for k, v in acc_grade.items()}
        tl_p = {k: v / ns for k, v in acc_tl.items()}
        sun_p = {k: v / ns for k, v in acc_sun.items()}

        def pick(p, names):
            k = max(p, key=p.get)
            return names.get(k, "shoulder") if p[k] >= MIN_CHOICE_PROB else "shoulder"

        yes_onc = acc_onc / used
        p_bar_r = r_p["A"] + r_p["B"]
        if p_bar_r >= max(r_p["C"], r_p["D"]) and p_bar_r >= MIN_CHOICE_PROB:
            edge_r = "barrier"
            bar_r = "jersey" if r_p["A"] >= r_p["B"] else "guardrail"
        else:
            edge_r = pick({"C": r_p["C"], "D": r_p["D"]}, {"C": "shoulder", "D": "open"})
            bar_r = "none"
        p_bar_l = l_p["A"] + l_p["B"]
        if p_bar_l >= max(l_p["C"], l_p["D"], l_p["E"]) and p_bar_l >= MIN_CHOICE_PROB:
            edge_l = "barrier"
            bar_l = "jersey" if l_p["A"] >= l_p["B"] else "guardrail"
        else:
            edge_l = pick({"C": l_p["C"], "D": l_p["D"], "E": l_p["E"]}, {"C": "shoulder", "D": "shoulder", "E": "open"})
            bar_l = "none"
        edges = {
            "edge_right": edge_r,
            "edge_left": edge_l,
            "barrier_right": bar_r,
            "barrier_left": bar_l,
            "one_way": yes_onc < 0.25 or (yes_onc < 0.45 and l_p["C"] < 0.30),
        }
        traffic = {"rel_speed_kmh": 0.0}
        for lane in ("ego_lane_ahead", "left_lane", "right_lane", "oncoming"):
            p = {b: acc_bins[lane][b] / max(used_pre, 1) for b in BIN_LETTERS}
            traffic[lane] = 0 if p["A"] > 0.5 else int(round(sum(BIN_COUNTS[i] * p[l] for i, l in enumerate(BIN_LETTERS))))

        grade_map = {"A": "flat", "B": "uphill", "C": "downhill", "D": "overpass_ramp"}
        tl_map = {"A": "green", "B": "yellow", "C": "red", "D": "none"}
        sun_map = {"A": "high_noon", "B": "front_low", "C": "side", "D": "overcast_night"}
        best_g = max(grade_p, key=grade_p.get)
        best_tl = max(tl_p, key=tl_p.get)
        best_s = max(sun_p, key=sun_p.get)
        return {
            "roads": {
                "lanes": n_lanes,
                "lane_probs": {k: round(v, 2) for k, v in lanes_p.items()},
                "intersection": round(acc_cross / used, 2),
            },
            "edges": edges,
            "traffic": traffic,
            "curve": CURVE_KEYS[max(c_p, key=c_p.get)],
            "yellow_left": round(acc_yel / used, 3),
            "highway": round(acc_hw / used, 3),
            "road_grade": grade_map[best_g] if grade_p[best_g] >= 0.45 else "flat",
            "traffic_light_ego": tl_map[best_tl] if tl_p[best_tl] >= 0.40 else "none",
            "sun_direction": sun_map[best_s] if sun_p[best_s] >= MIN_CHOICE_PROB else "high_noon",
        }
    except Exception:
        return None


def traffic_bins(video, duration, t_crash, n=8, t0=None, t1=None):
    """Vehicles per lane group from the probabilities of four count bins, away from the crash moment.
    {"ego_lane_ahead", "left_lane", "right_lane", "oncoming": int, "rel_speed_kmh": 0.0} or None."""
    try:
        if t1 is None and t_crash is not None:
            t1 = min(duration, max(float(t_crash) + 2.0, 4.0))
        times = _times(duration, n, t0=t0, t1=t1, avoid=t_crash)
        acc = {lane: {k: 0.0 for k in BIN_LETTERS} for lane in LANE_QUESTIONS}
        used = 0
        for t in times:
            fr = video_events.grab_frames(video, [t], width=512)
            if not fr:
                continue
            for lane, q in LANE_QUESTIONS.items():
                p = llm_backend.choice_probabilities(q + BIN_OPTIONS, fr, BIN_LETTERS)
                for k in BIN_LETTERS:
                    acc[lane][k] += p[k]
            used += 1
        if not used:
            return None
        out = {}
        for lane in LANE_QUESTIONS:
            p = {k: v / used for k, v in acc[lane].items()}
            out[lane] = 0 if p["A"] > 0.5 else int(round(sum(BIN_COUNTS[i] * p[l] for i, l in enumerate(BIN_LETTERS))))
        out["rel_speed_kmh"] = 0.0
        return out
    except Exception:
        return None


def road_edges(video, duration, n=6, t0=None, t1=None, think=False):
    """{"edge_right": barrier|shoulder|open, "edge_left": ..., "one_way": bool} or None."""
    try:
        times = _times(duration, n, t0, t1)
        r = {k: 0.0 for k in "ABC"}
        l = {k: 0.0 for k in "ABCD"}
        yes = 0.0
        used = 0
        for t in times:
            fr = video_events.grab_frames(video, [t], width=640)
            if not fr:
                continue
            pr = llm_backend.choice_probabilities(RIGHT_EDGE_Q, fr, "ABC", think=think)
            for k in r:
                r[k] += pr[k]
            pl = llm_backend.choice_probabilities(LEFT_EDGE_Q, fr, "ABCD", think=think)
            for k in l:
                l[k] += pl[k]
            yes += llm_backend.yes_probability(ONCOMING_Q, fr, think=think)
            used += 1
        if not used:
            return None
        r = {k: v / used for k, v in r.items()}
        l = {k: v / used for k, v in l.items()}

        def pick(p, names):
            k = max(p, key=p.get)
            return names.get(k, "shoulder") if p[k] >= MIN_CHOICE_PROB else "shoulder"
        yes_avg = yes / used
        return {"edge_right": pick(r, {"A": "barrier", "B": "shoulder", "C": "open"}),
                "edge_left": pick(l, {"A": "barrier", "B": "shoulder", "C": "shoulder", "D": "open"}),
                "one_way": yes_avg < 0.25 or (yes_avg < 0.45 and l["B"] < 0.30)}
    except Exception:
        return None


def curve_direction(video, duration, n=6, t0=None, t1=None):
    """'left', 'right' or 'straight' for the road ahead (averaged over frames), or None."""
    try:
        p = _avg_choice(video, _times(duration, n, t0, t1), CURVE_Q, "ABC")
        return CURVE_KEYS[max(p, key=p.get)]
    except Exception:
        return None


def yellow_centerline_left(video, duration, t_crash=None, n=3):
    """Probability that a yellow center line runs directly to the left of the ego vehicle's lane."""
    try:
        if t_crash is not None:
            tc = float(t_crash)
            times = sorted({round(min(max(tc - 4.0 + 1.2 * i, 0.5), max(duration - 0.1, 0.5)), 2) for i in range(n)})
        else:
            times = _times(duration, n, t0=0.5, t1=max(duration - 0.5, 1.0))
        acc, used = 0.0, 0
        for t in times:
            fr = video_events.grab_frames(video, [t], width=640)
            if not fr:
                continue
            acc += llm_backend.yes_probability(YELLOW_LEFT_Q, fr)
            used += 1
        return round(acc / used, 3) if used else 0.0
    except Exception:
        return 0.0


def yellow_line_left_score(video, duration, t_crash=None, n=8):
    """Vision-only yellow-centerline score (0..1): pixel-weighted fraction of lane-marking pixels in the lower-left road half
    that have yellow HSV paint across pre-crash frames. Weighting by marking-pixel area naturally lets unobstructed frames
    dominate stopped/occluded frames where a queue hides the centerline."""
    try:
        import cv2
        import numpy as np
        from agents.stages.stage1_perception import lane_lines
        dur = max(float(duration), 0.5)
        t1 = min(dur - 0.2, float(t_crash) - 0.5) if (t_crash is not None and float(t_crash) > 1.5) else max(dur - 0.2, 0.5)
        t0 = min(0.2, max(t1 - 0.4, 0.0))
        times = _times(dur, n, t0=t0, t1=max(t1, t0 + 0.2))
        raws = video_events.grab_frames(video, times, width=640)
        if not raws:
            return 0.0
        kernel = np.ones((5, 5), np.uint8)
        tot_yel, tot_ll = 0, 0
        for raw in raws:
            arr = np.frombuffer(raw, np.uint8)
            im = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
            if im is None or im.size == 0:
                continue
            h, w = im.shape[:2]
            y0, y1 = int(0.45 * h), int(0.92 * h)
            x0, x1 = int(0.05 * w), int(0.50 * w)
            if y1 - y0 < 16 or x1 - x0 < 16:
                continue
            mm = lane_lines.model_masks(im)
            ll = mm[0] if mm is not None else lane_lines.marking_mask(im, y0, y1)
            ll_roi = cv2.dilate((ll[y0:y1, x0:x1] > 0).astype(np.uint8), kernel) > 0
            denom = int(ll_roi.sum())
            if denom < 30:
                continue
            hsv = cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
            yellow = (hsv[..., 0] >= 12) & (hsv[..., 0] <= 38) & (hsv[..., 1] >= 70) & (hsv[..., 2] >= 90)
            tot_yel += int((yellow & ll_roi).sum())
            tot_ll += denom
        if tot_ll < 30 or tot_yel < 100:
            return 0.0
        return round(float(tot_yel) / float(tot_ll), 3)
    except Exception:
        return 0.0


def pick_crash_candidates(scores, k=3, min_gap_s=1.0):
    """The k strongest center-weighted smoothed windows that are at least min_gap_s apart
    (ties: strongest raw score, then earliest). Uses a [0.2, 0.6, 0.2] kernel rather than a flat
    boxcar so a low-scoring valley between two peaks can never outscore and suppress the true peak."""
    if not scores:
        return []
    n = len(scores)
    sm = []
    for i in range(n):
        w_sum = 0.6 * float(scores[i]["score"])
        w_den = 0.6
        if i - 1 >= 0:
            w_sum += 0.2 * float(scores[i - 1]["score"])
            w_den += 0.2
        if i + 1 < n:
            w_sum += 0.2 * float(scores[i + 1]["score"])
            w_den += 0.2
        sm.append(w_sum / w_den)
    order = sorted(range(n), key=lambda i: (-sm[i], -scores[i]["score"], scores[i]["t"]))
    picked = []
    for i in order:
        t = float(scores[i]["t"])
        if all(abs(t - u) >= min_gap_s for u in picked):
            picked.append(t)
        if len(picked) >= k:
            break
    return picked


def refine_crash_time(candidates, score_fn, span=0.6, step=0.15):
    """Evaluate score_fn(t) around every candidate on a fine grid. Returns (best time, its score); ties go to the earlier
    candidate and to the grid point nearest to it. (None, 0.0) without candidates."""
    n = int(round(span / step))
    offsets = sorted((o * step for o in range(-n, n + 1)), key=lambda o: (abs(o), o))
    best_t, best = None, float("-inf")
    for c in candidates:
        for o in offsets:
            t = max(c + o, 0.0)
            sc = score_fn(t)
            if sc > best:
                best_t, best = t, sc
    return (best_t, best) if best_t is not None else (None, 0.0)


# ----------------------------------------------------------------------------------------- lanes that leave as a branch
BRANCH_RISE_Q = (CTX + "Is there a road or lanes on the %s that are HIGHER than the ego vehicle's road, rising up on a ramp, "
                 "embankment or bridge? Answer YES or NO.")
BRANCH_SPLIT_Q = (CTX + "Look at the %s side of the ego vehicle's road. Do some lanes on the %s separate from the ego vehicle's road "
                  "and continue as a different road (a fork, an exit ramp, a separate carriageway or a flyover), divided from it by a "
                  "barrier, a gap or a different height? Answer YES or NO.")
FORK_SIDE_Q = (CTX + "Look ahead along the highway or road. Does the road split or fork so that some lanes separate away as a "
               "different carriageway, main highway, exit ramp or flyover?\n"
               "A) yes, lanes separate away on the LEFT side of the ego vehicle's road\n"
               "B) yes, lanes separate away on the RIGHT side of the ego vehicle's road\n"
               "C) no, the road does not split into separate roads")
RISE_P = 0.5           # mean YES probability above which the lanes that leave climb (chat logprobs); decision mode uses RISE_P_DECISION
RISE_P_DECISION = 0.36  # calibrated threshold for vllm-d3-mini noul probabilities approaching a rising ramp
SPLIT_P = 0.5          # ... above which they go on as a flat road of their own
SPLIT_P_DECISION = 0.42


def branch_evidence(video, t, side, duration, n=4, span=4.0, think=False):
    """(P(lanes on `side` go on as a separate road), P(that road rises)) from frames APPROACHING the gore
    (before the ego passes behind any embankment), when lanes leave the ego road on that side. (0, 0) when unavailable."""
    try:
        # Look primarily BEFORE t (approaching the gore where the diverging ramp & elevation are visible in forward FOV)
        t0 = max(float(t) - 3.5, 0.0)
        t1 = min(max(float(t) + 0.5, t0 + 1.5), max(float(duration) - 0.1, 0.0))
        if t1 <= t0:
            t1 = max(float(duration) - 0.1, 0.0)
        times = [t0 + (t1 - t0) * i / max(n - 1, 1) for i in range(n)]
        word = side.upper()
        ps, pr, used = 0.0, 0.0, 0
        for tt in times:
            fr = video_events.grab_frames(video, [tt], width=640)
            if not fr:
                continue
            ps += llm_backend.yes_probability(BRANCH_SPLIT_Q % (word, word), fr, think=think)
            pr += llm_backend.yes_probability(BRANCH_RISE_Q % word, fr, think=think)
            used += 1
        return (ps / used, pr / used) if used else (0.0, 0.0)
    except Exception:
        return 0.0, 0.0


def fork_side(video, t, duration, n=4, span=4.0, think=False):
    """Comparative left-vs-right fork probe APPROACHING video time t: {'left', 'right', 'none'} probabilities, or None."""
    try:
        t0 = max(float(t) - 3.5, 0.0)
        t1 = min(max(float(t) + 0.5, t0 + 1.5), max(float(duration) - 0.1, 0.0))
        if t1 <= t0:
            t1 = max(float(duration) - 0.1, 0.0)
        times = [t0 + (t1 - t0) * i / max(n - 1, 1) for i in range(n)]
        p = _avg_choice(video, times, FORK_SIDE_Q, "ABC", think=think)
        return {"left": round(p["A"], 3), "right": round(p["B"], 3), "none": round(p["C"], 3)}
    except Exception:
        return None


def branch_probe_batched(video, t, duration, n=5, width=768):
    """Batched `/v1/systemone` branch & fork-side probe over `n` frames approaching video time `t` (4 calls vs 20).
    Returns ({'left': (p_split, p_rise), 'right': (p_split, p_rise)}, {'left', 'right', 'none'}) or (None, None)."""
    try:
        t0 = max(float(t) - 3.5, 0.0)
        t1 = min(max(float(t) + 0.5, t0 + 1.5), max(float(duration) - 0.1, 0.0))
        if t1 <= t0:
            t1 = max(float(duration) - 0.1, 0.0)
        times = [t0 + (t1 - t0) * i / max(n - 1, 1) for i in range(n)]
        qs = {
            "left_split": {
                "type": "noul",
                "instructions": "Look at the LEFT side of the ego vehicle's road. Do some lanes on the LEFT separate away as a different carriageway, highway fork, exit ramp or flyover?",
            },
            "left_rise": {
                "type": "noul",
                "instructions": "Is there a road or lanes on the LEFT that are HIGHER than the ego vehicle's road, rising up on a ramp, embankment or bridge?",
            },
            "right_split": {
                "type": "noul",
                "instructions": "Look at the RIGHT side of the ego vehicle's road. Do some lanes on the RIGHT separate away as a different carriageway, highway fork, exit ramp or flyover?",
            },
            "right_rise": {
                "type": "noul",
                "instructions": "Is there a road or lanes on the RIGHT that are HIGHER than the ego vehicle's road, rising up on a ramp, embankment or bridge?",
            },
            "fork_side": {
                "type": "choice",
                "instructions": "Looking ahead along the road, does it split or fork so that some lanes separate away as a different road, exit ramp, or flyover?",
                "criteria": {
                    "A": "yes, lanes separate away on the LEFT side of the ego vehicle's road",
                    "B": "yes, lanes separate away on the RIGHT side of the ego vehicle's road",
                    "C": "no, the road does not split into separate roads",
                },
            },
        }
        ls = lr = rs = rr = 0.0
        fs_acc = {"A": 0.0, "B": 0.0, "C": 0.0}
        used = 0
        for tt in times:
            fr = video_events.grab_frames(video, [tt], width=width)
            if not fr:
                continue
            ans = llm_backend.decide(qs, images=fr, state="A front dashcam frame from the ego vehicle driving on a road.")
            if not ans:
                continue
            ls += float(ans.get("left_split", 0.0))
            lr += float(ans.get("left_rise", 0.0))
            rs += float(ans.get("right_split", 0.0))
            rr += float(ans.get("right_rise", 0.0))
            fp = ans.get("fork_side") or {}
            for k in fs_acc:
                fs_acc[k] += float(fp.get(k, 0.0))
            used += 1
        if not used:
            return None, None
        ev = {"left": (ls / used, lr / used), "right": (rs / used, rr / used)}
        fs = {"left": round(fs_acc["A"] / used, 3), "right": round(fs_acc["B"] / used, 3), "none": round(fs_acc["C"] / used, 3)}
        return ev, fs
    except Exception:
        return None, None


ENVIRONMENT_QUESTIONS = {
    "time_of_day": {
        "type": "choice",
        "instructions": "What time of day is it? Judge by the sky and by whether street lights and headlights are needed to see the road, "
                        "not by how dark the picture is.",
        "criteria": {
            "A": "daytime, also under a dark overcast sky or in heavy rain or snow",
            "B": "dusk or dawn: the sun is at or just below the horizon",
            "C": "night: the sky is black",
        },
    },
    "weather": {
        "type": "choice",
        "instructions": "What is the weather?",
        "criteria": {
            "A": "clear or partly cloudy sky, nothing is falling",
            "B": "overcast sky, nothing is falling",
            "C": "light or moderate rain (drops on the windshield, spray behind vehicles)",
            "D": "heavy rain or a thunderstorm that limits the view",
            "E": "snow is falling",
            "F": "fog or mist that hides the road in the distance",
        },
    },
    "road_surface": {
        "type": "choice",
        "instructions": "What is the surface of the road ahead like?",
        "criteria": {
            "A": "dry",
            "B": "wet: it shines, reflects lights or has puddles",
            "C": "covered with snow or slush, at least in part",
        },
    },
}
ENVIRONMENT_KEYS = {
    "time_of_day": {"A": "day", "B": "dusk", "C": "night"},          # one frame does not tell dawn from dusk
    "weather": {"A": "clear", "B": "cloudy", "C": "rain", "D": "storm", "E": "snow", "F": "fog"},
    "road_surface": {"A": "dry", "B": "wet", "C": "snow"},
}


def estimate_environment(video, duration, n=3, log_fn=print):
    """{'time_of_day', 'weather', 'road_surface'} as the vision model sees them in `n` frames spread over the drive.
    What the model cannot tell is "unknown"; after an error all three are."""
    out = {k: "unknown" for k in ENVIRONMENT_QUESTIONS}
    try:
        acc = {q: {k: 0.0 for k in names} for q, names in ENVIRONMENT_KEYS.items()}
        used = 0
        for t in _times(max(float(duration), 0.5), n):
            fr = video_events.grab_frames(video, [t], width=640)
            if not fr:
                continue
            ans = llm_backend.decide(ENVIRONMENT_QUESTIONS, images=fr, state="A front dashcam frame from the ego vehicle (the camera car).")
            for q, probs in acc.items():
                for k in probs:
                    probs[k] += float(ans[q][k])
            used += 1
        if not used:
            raise RuntimeError("no frames could be read")
        for q, probs in acc.items():
            best = max(probs, key=probs.get)
            if probs[best] / used >= MIN_CHOICE_PROB:
                out[q] = ENVIRONMENT_KEYS[q][best]
    except Exception as e:
        log_fn("environment unknown: %s" % e)
    return out
