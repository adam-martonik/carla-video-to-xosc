"""
Which roads join, leave or cross the ego car's road (road.features in the scene description).

1. The decision model answers short questions about frames from the whole drive: WHAT is there (probe, decide).
2. Only when those answers are unclear, the chat model describes the layout in a fixed form (describe).
3. The measured paths of the other cars and of the ego car say WHERE it is and at which angle (locate, arms_from_tracks).

What stays unclear is not built: the ego car's road is, and the rest is listed in road.unknown. Nothing is looked up on a map.
"""
import math

from agents.stages.stage1_perception.common import log
from agents.stages.stage1_perception.scene_spec import at_junction, four_way

N_FRAMES = 14
QUESTIONS = {
    "junction": "Is there a road junction ahead, where another road crosses or joins the ego vehicle's road at ground level?",
    "left": "Does a side road or cross street lead away to the LEFT from a junction ahead?",
    "right": "Does a side road or cross street lead away to the RIGHT from a junction ahead?",
    "ends": "Does the ego vehicle's road END at a junction ahead, so that it must turn left or right?",
    "lights": "Are there traffic lights at a junction ahead?",
    "roundabout": "Is there a roundabout ahead: a circular road around a round central island?",
    "bridge_above": "Does a bridge or overpass carrying another road cross ABOVE the ego vehicle's road ahead?",
    "on_bridge": "Is the ego vehicle driving ON a bridge or flyover that passes over another road?",
    "joins_left": "Does an entry ramp or slip road merge into the ego vehicle's road from the LEFT?",
    "joins_right": "Does an entry ramp or slip road merge into the ego vehicle's road from the RIGHT?",
    "leaves_left": "Does an exit ramp or slip road leave the ego vehicle's road on the LEFT?",
    "leaves_right": "Does an exit ramp or slip road leave the ego vehicle's road on the RIGHT?",
}
# More about bridges and divided roads. The model's answers depend on which questions are asked together, and the limits below were found
# with these two sets: never add a question to a set, or ask a part of it, without measuring again.
DETAILS = {
    "under": "Is the ego vehicle right at a bridge now, about to pass under it, so that the bridge deck is very near and reaches the top edge of the picture?",
    "over_us": "Does the NEAREST bridge ahead cross over the lane in which the ego vehicle is driving?",
    "over_left": "Does the nearest bridge cross only over another road to the LEFT of the ego vehicle's road, and not over the ego vehicle's own road?",
    "over_right": "Does the nearest bridge cross only over another road to the RIGHT of the ego vehicle's road, and not over the ego vehicle's own road?",
    "climbs": "Does the ego vehicle's own road climb uphill ahead?",
    "other_low": "Is there another road beside the ego vehicle's road that lies clearly LOWER than it?",
    "other_high": "Is there another road beside the ego vehicle's road that lies clearly HIGHER than it, on an embankment or on pillars?",
    "median_wall": "Is there a wall, barrier or guardrail directly to the left of the yellow line, between the ego vehicle's road and the oncoming traffic?",
}
OTHER_SIDE = {
    "oncoming_behind": "Are there cars or trucks on the LEFT that drive towards the camera on a separate road, behind a wall, barrier, guardrail or strip of grass?",
}
_WITH_DETAILS = ("climbs", "other_low", "other_high")       # asked with them; the answers are not reliable and not used
UNDER = (0.60, 0.35)         # from above the first to below the second: the car has passed under a bridge
WALL = 0.70
ONCOMING = 0.70              # in two frames, like the wall
# (yes, no), in between it is unclear. From the five videos and 14 recordings of known roads: the decision model is good at junctions,
# roundabouts, lights and bridges, takes sign gantries for bridges, and says yes to ramps on any wide road, so those are always asked again.
LIMITS = {
    "junction": (0.55, 0.27), "left": (0.80, 0.20), "right": (0.80, 0.20), "ends": (0.90, 0.20), "lights": (0.50, 0.50),
    "roundabout": (0.35, 0.20), "bridge_above": (0.85, 0.40), "on_bridge": (0.85, 0.35),
    "joins_left": (0.97, 0.55), "joins_right": (0.97, 0.45), "leaves_left": (0.97, 0.55), "leaves_right": (0.97, 0.60),
}
CONFIRM_S = 2.0
MAX_ASKED = 5                # moments shown to the chat model in one video
WORDS = {"junction": "a junction", "left": "a road to the left", "right": "a road to the right", "ends": "the end of the ego road",
         "roundabout": "a roundabout", "bridge_above": "a bridge above", "on_bridge": "a road below", "joins_left": "a ramp joining on the left",
         "joins_right": "a ramp joining on the right", "leaves_left": "a ramp leaving on the left", "leaves_right": "a ramp leaving on the right"}
PLACES = ("roundabout", "junction", "bridge_above", "on_bridge", "joins_left", "joins_right", "leaves_left", "leaves_right")
BEHIND_WALL_M = 7.0          # from the ego car's lanes to those behind the wall: a shoulder on both sides of it
OUT_OF_VIEW_M = 8.0          # what was ahead leaves the picture about this far before the car reaches it
STILL_AHEAD_M = 25.0         # ... and is about this far away when the video ends with it in view


def probe(video, duration, n=N_FRAMES):
    """[{"t", question: probability of yes}] for frames over the whole drive; [] when no model answers."""
    rows = _ask(video, [round(float(duration) * (i + 0.5) / n, 2) for i in range(n)], QUESTIONS)
    more = {r["t"]: r for r in _ask(video, [r["t"] for r in rows], DETAILS)}
    if len(more) < len(rows):                               # all or none: what is said about a stretch compares its frames
        return rows
    rows = [{**r, **{k: v for k, v in more[r["t"]].items() if k not in _WITH_DETAILS}} for r in rows]
    if divided(rows):
        seen = {r["t"]: r for r in _ask(video, [r["t"] for r in rows], OTHER_SIDE)}
        rows = [{**r, **seen.get(r["t"], {})} for r in rows]
    for a, b in list(zip(rows, rows[1:])):                  # when exactly did it pass under the bridge?
        if a["under"] >= UNDER[0] and b["under"] < UNDER[1]:
            lo, hi = a["t"], b["t"]
            while hi - lo > 0.3:
                mid = _ask(video, [round(0.5 * (lo + hi), 2)], DETAILS)
                if not mid:
                    break
                lo, hi = (mid[0]["t"], hi) if mid[0]["under"] >= 0.5 * sum(UNDER) else (lo, mid[0]["t"])
            a["passed_under"] = round(0.5 * (lo + hi), 2)
    return rows


def _ask(video, times, wanted):
    from agents.stages.stage1_perception import llm_backend, video_events
    questions = {k: {"type": "noul", "instructions": q} for k, q in wanted.items()}
    rows = []
    for t in times:
        try:
            frames = video_events.grab_frames(video, [t], width=640)
            ans = llm_backend.decide(questions, images=frames, state="A front dashcam frame from the ego vehicle (the camera car).") if frames else None
        except Exception as e:
            log("road layout: no answer for %.1f s: %s" % (t, e))
            ans = None
        if ans:
            rows.append({"t": t, **{k: round(float(ans.get(k) or 0.0), 3) for k in wanted}})
    return rows


def _smooth(rows, key):
    v = [r[key] for r in rows]
    return [sum(v[max(i - 1, 0):i + 2]) / len(v[max(i - 1, 0):i + 2]) for i in range(len(v))]


def seen_from_to(rows, key, level):
    """Stretches [(first index, last index)] of the drive in which `key` stays above `level`; one frame alone does not count."""
    v, out = _smooth(rows, key), []
    for i, p in enumerate(v):
        if p >= level:
            if out and out[-1][1] == i - 1:
                out[-1][1] = i
            else:
                out.append([i, i])
    return [tuple(s) for s in out if s[1] > s[0]]


def _answer(rows, span, key):
    """True, False or None (unclear) for a stretch of the drive: the mean of the stronger half of its frames."""
    v = sorted((rows[i][key] for i in range(span[0], span[1] + 1)), reverse=True)
    p = sum(v[:max((len(v) + 1) // 2, 1)]) / max((len(v) + 1) // 2, 1)
    yes, no = LIMITS[key]
    return True if p >= yes else (False if p < no else None)


def bridges(rows, a, b):
    """The bridges in one stretch [a, b] of the drive in which a bridge was seen ahead: [(first, last index, time passed under it or
    None, side of the only road it crosses or None)]."""
    cuts = [i for i in range(a, b + 1) if rows[i].get("passed_under") is not None]
    out, start = [], a
    for i in cuts:
        out.append((start, i, rows[i]["passed_under"], None))
        start = i + 1
    if start > b or (cuts and b - start < 1):               # what is left is one frame: nothing new
        return out
    late = rows[max(start, b - max((b - start + 1) // 2, 1)):b + 1]           # near the bridge it shows best
    side = None
    if all("over_us" in r for r in late):
        us, left, right = (sum(r[k] for r in late) / len(late) for k in ("over_us", "over_left", "over_right"))
        side = "left" if left > us and left - right >= 0.2 else ("right" if right > us and right - left >= 0.2 else None)
    return out + [(start, b, None, side)]


def divided(rows):
    """Whether a wall was seen between the ego car and the oncoming traffic: clearly in two frames in a row, or on average in four."""
    v = [r.get("median_wall", 0.0) for r in rows or []]
    return any(min(p, q) >= WALL for p, q in zip(v, v[1:])) or any(sum(v[i:i + 4]) >= 4 * WALL for i in range(len(v) - 3))


def behind_wall(tracks):
    """Measured cars that come towards the ego car beyond a wall on its left."""
    return [t for t in tracks or [] if t.get("kind") == "oncoming" and sorted(t["d"])[len(t["d"]) // 2] >= BEHIND_WALL_M]


def opposite(rows, lanes, tracks=()):
    """The carriageway behind the wall (road.opposite), when cars were seen to come from there at least twice: in a frame, or as a car
    whose path was measured. None otherwise."""
    frames = sum(r.get("oncoming_behind", 0.0) >= ONCOMING for r in rows or [])
    if not divided(rows) or frames + len(behind_wall(tracks)) < 2:
        return None
    return {"lanes": lanes, "gap_m": BEHIND_WALL_M, "evidence": "seen", "assumed": ["lanes", "gap_m"]}


def decide(rows, has_branch=False):
    """What the answers say. Returns (places, unclear): places [{"key", "t0", "t1", "to_end", "left", "right", "ends", "lights"}] in
    driving order; unclear [(time, key)] is what neither counts as seen nor as absent.
    has_branch: lanes that leave were already measured (lane profile), the ramp questions then say nothing new."""
    places, unclear = [], []
    taken = []
    rows = [dict(r, junction=max(r["junction"], 0.3)) if r["lights"] >= 0.8 else r for r in rows]        # lights hint at a junction

    def strongest(a, b, key):
        return rows[max(range(a, b + 1), key=lambda i: rows[i][key])]["t"]
    for key in PLACES:
        if has_branch and key.startswith("leaves"):
            continue
        yes, no = LIMITS[key]
        sure = seen_from_to(rows, key, yes)
        for a, b in sure:
            if key in ("roundabout", "junction"):
                if any(a <= q and p <= b for p, q in taken):          # a roundabout is no junction as well
                    continue
                taken.append((a, b))
            if key == "bridge_above":
                places += [{"key": key, "t0": rows[i]["t"], "t1": rows[j]["t"], "to_end": j == len(rows) - 1, "passed": t, "crosses": side}
                           for i, j, t, side in bridges(rows, a, b)]
                continue
            p = {"key": key, "t0": rows[a]["t"], "t1": rows[b]["t"], "to_end": b == len(rows) - 1}
            if key in ("roundabout", "junction"):
                for q in ("left", "right", "ends", "lights"):
                    p[q] = _answer(rows, (a, b), q)
                    if p[q] is None:
                        unclear.append((strongest(a, b, q), q))
            places.append(p)
        for a, b in seen_from_to(rows, key, no):
            if not any(a <= q and p <= b for p, q in sure) and not (key == "junction" and any(a <= q and p <= b for p, q in taken)):
                unclear.append((strongest(a, b, key), key))
    return sorted(places, key=lambda p: p["t0"]), sorted(unclear)


# ------------------------------------------------------------------------------------------------- the chat model, when unclear
# two questions that a plain yes or no gets wrong
OVER = {"nothing": False, "sign gantry": False, "traffic lights": False, "bridge with a road on it": True, "not visible": None}
AHEAD = {"goes on in the same direction": False, "goes on behind a junction": False, "ends, only left or right is possible": True, "not visible": None}
YES_NO = sorted(k for k in QUESTIONS if k not in ("bridge_above", "ends"))


def _schema():
    yn = {"anyOf": [{"type": "boolean"}, {"type": "null"}]}
    answers = {"type": "object", "additionalProperties": False, "required": YES_NO, "properties": {k: yn for k in YES_NO}}
    return {"type": "object", "additionalProperties": False, "required": ["seen", "over_the_road", "road_ahead", "answers"],
            "properties": {"seen": {"type": "string"}, "over_the_road": {"enum": list(OVER)}, "road_ahead": {"enum": list(AHEAD)}, "answers": answers}}


HINTS = ("A frame of poles that carries signs, cameras or traffic lights is NOT a bridge: a bridge is a solid deck that carries a road. "
         "Driveways, parking lots and lanes of the same road are NOT side roads. A side road shows as a gap in the edge of the ego road, "
         "where its surface continues to the side. A roundabout shows as a round island in the middle that the road runs around.")


def describe(video, t, span=1.0):
    """{question: True | False | None} from the chat model for the frames around time t, or {} when it is not available."""
    from agents.stages.stage1_perception import llm_backend, video_events
    frames = video_events.grab_frames(video, [max(t - span, 0.0), t, t + span], width=896)
    if not frames:
        return {}
    prompt = ("These frames come from a dashcam, in the order in which they were recorded. Look only at the roads, not at the traffic. " + HINTS +
              "\nFirst describe in 'seen', in two or three sentences, where the edges of the road run, where the road surface opens to the left or to "
              "the right, and what stands over the road. Choose over_the_road from: " + "; ".join(OVER) + ". Choose road_ahead from: " + "; ".join(AHEAD) +
              ". Then answer every question with true or false, or with null when the frames do not show it.\n" +
              "\n".join("%s: %s" % kv for kv in ((k, QUESTIONS[k]) for k in YES_NO)) +
              '\nReply with one JSON object: {"seen": "...", "over_the_road": "...", "road_ahead": "...", "answers": {question: true|false|null, ...}}')

    def check(obj):
        a = obj.get("answers") if isinstance(obj.get("answers"), dict) else None
        if a is None or any(v not in (True, False, None) for v in a.values()):
            return None, "answers must map every question to true, false or null"
        return {**{k: a.get(k) for k in YES_NO}, "bridge_above": OVER.get(obj.get("over_the_road")), "ends": AHEAD.get(obj.get("road_ahead")), "seen": str(obj.get("seen") or "")[:600]}, None
    try:
        out, err = llm_backend.ask_json(prompt, images=frames, check=check, retries=2, max_tokens=700, schema=_schema())
    except Exception as e:
        out, err = None, str(e)
    if out is None:
        log("road layout: the chat model gave no answer: %s" % err)
    return out or {}


def settle(rows, unclear, ask):
    """Answers of the chat model (ask(t)) instead of the unclear ones. Returns (rows, number of questions that were settled)."""
    rows, n = [dict(r) for r in rows], 0
    first = {}
    for t, key in unclear:                                  # what matters most first
        first[t] = min(first.get(t, 99), PLACES.index(key) if key in PLACES else 0)
    answers = {t: ask(t) for t in sorted(first, key=lambda t: (first[t], t))[:MAX_ASKED]}
    for t, said in answers.items():
        for _, key in [u for u in unclear if u[0] == t]:
            if key in ("left", "right"):                    # a side road shows only from some places: seen once is seen
                seen = [a.get(key) for a in answers.values() if a.get("junction") and a.get(key) is not None]
                if any(seen):
                    said = {**said, key: True}
                elif next(r[key] for r in rows if r["t"] == t) >= 0.5:
                    continue                                # the two models disagree: it stays unclear
            if said.get(key) is None:
                continue
            if said[key] and key.startswith(("joins", "leaves")):           # a ramp stays in view: another moment has to show it too
                later = t + CONFIRM_S if t + CONFIRM_S <= rows[-1]["t"] else t - CONFIRM_S
                second = ask(later)
                again = second.get(key)
                if again and (said.get("junction") or second.get("junction")):
                    continue                                # a side street, not a ramp: it stays unclear
                if not again:
                    said = {**said, key: again}
                    if again is None:
                        continue
            n += 1
            yes, no = LIMITS[key]
            mid = min(range(len(rows)), key=lambda i: abs(rows[i]["t"] - t))
            i, j = mid, mid
            while i > 0 and rows[i - 1][key] >= no - 0.1:
                i -= 1
            while j < len(rows) - 1 and rows[j + 1][key] >= no - 0.1:
                j += 1
            for r in rows[max(i - 1, 0):j + 2]:
                r[key] = max(r[key], min(yes + 0.05, 1.0)) if said[key] else min(r[key], no - 0.15)
    return rows, n


# --------------------------------------------------------------------------------------------------------- measurements
def arms_from_tracks(tracks):
    """Side roads that other cars were seen driving on: [{"angle_deg", "in", "out", "s", "n"}], angle from the ego car's view (0 ahead,
    90 left, -90 right). A car that comes from the left shows a road on the left; where it goes shows another one."""
    import numpy as np
    ends = []
    for tr in tracks or []:
        if tr.get("kind") not in ("crossing", "turning") or len(tr.get("t") or []) < 5:
            continue
        s, d = np.asarray(tr["s"], float), np.asarray(tr["d"], float)
        if float(np.max(d) - np.min(d)) < 8.0:
            continue
        near = int(np.argmin(np.abs(d)))
        for leaving, i0 in ((False, 0), (True, len(d) - 1)):
            if abs(d[i0]) < 7.0:
                continue                                    # still on the ego road
            part = slice(i0, near + 1) if not leaving else slice(near, i0 + 1)
            if abs(d[i0] - d[near]) < 6.0 or part.stop - part.start < 3:
                continue
            ends.append((math.degrees(math.atan2(d[i0] - d[near], s[i0] - s[near])), leaving, float(s[near])))
    arms = []
    for side in (1, -1):
        e = [x for x in ends if x[0] * side > 20.0 and abs(x[0]) < 160.0]
        if e:
            arms.append({"angle_deg": round(float(np.median([x[0] for x in e])), 0), "in": any(not x[1] for x in e), "out": any(x[1] for x in e),
                         "s": float(np.median([x[2] for x in e])), "n": len(e)})
    return arms


def locate(place, s_ego):
    """Distance (m) from the start of the simulation to what was seen from t0 to t1."""
    if place.get("passed") is not None:
        return s_ego(place["passed"])
    return s_ego(place["t1"]) + (STILL_AHEAD_M if place["to_end"] else OUT_OF_VIEW_M)


def features(places, lanes, s_ego, tracks=(), t_event=None, event_crosses=False, one_way=False):
    """road.features from what was seen. A junction at which the event happens keeps at_m None: the event fixes its distance."""
    out, unknown = [], []
    seen_arms = arms_from_tracks(tracks)
    here = None
    if event_crosses and t_event is not None:
        near = [p for p in places if p["key"] in ("junction", "roundabout") and p["t0"] - 1.0 <= t_event and (p["to_end"] or t_event <= p["t1"] + 2.5)]
        here = near[-1] if near else None
    for p in places:
        k = p["key"]
        at = None if p is here else round(locate(p, s_ego), 1)
        if k in ("junction", "roundabout"):
            arms = []
            for side, angle in (("left", 90.0), ("right", -90.0)):
                m = next((a for a in seen_arms if a["angle_deg"] * angle > 0), None) if p is here or len([q for q in places if q["key"] in ("junction", "roundabout")]) == 1 else None
                if m:
                    # one car's path is good for about 15 degrees
                    arms.append({"angle_deg": m["angle_deg"] if abs(m["angle_deg"] - angle) > 15.0 else angle, "lanes": lanes, "lanes_opposite": lanes, "evidence": "measured",
                                 "assumed": ["lanes"]})
                elif p[side]:
                    arms.append({"angle_deg": angle, "lanes": lanes, "lanes_opposite": lanes, "evidence": "seen",
                                 "assumed": ["angle_deg", "lanes"]})
                elif p[side] is None:
                    unknown.append("%s at the %s at %.1f s" % (WORDS[side], k, p["t1"]))
            if not arms:
                unknown.append("which roads meet at the %s at %.1f s" % (k, p["t1"]))
                continue
            f = {"kind": k, "at_m": at, "through": not p["ends"], "signals": bool(p["lights"]), "arms": arms, "evidence": "seen"}
            if k == "roundabout":
                f["lanes"] = min(lanes, 2)
            elif p["ends"] and len(arms) < 1:
                continue
            out.append(f)
        elif k in ("bridge_above", "on_bridge"):
            f = {"kind": "crossing_road", "at_m": at, "angle_deg": 90.0, "height_m": 6.0 if k == "bridge_above" else -6.0, "lanes": 2, "lanes_opposite": 2,
                 "evidence": "seen", "assumed": ["at_m", "angle_deg", "height_m", "lanes"], **({"crosses": p["crosses"]} if p.get("crosses") else {})}
            seen = p.get("view") or {}
            if seen.get("at_m") is not None:
                f.update(at_m=seen["at_m"], evidence="measured")
                f["assumed"].remove("at_m")
            if seen.get("t_under") is not None:
                f.update(at_m=round(s_ego(seen["t_under"]), 1), evidence="measured")
                f["assumed"].remove("at_m")
            for size in ("angle_deg", "height_m"):
                if seen.get(size) is not None:
                    f[size] = seen[size]
                    f["assumed"].remove(size)
            if seen.get("reach_m") is not None:
                f["reach_m"] = seen["reach_m"]
            out.append(f)
        else:
            side = k.split("_")[1]
            if side == "left" and not one_way:
                unknown.append("%s at %.1f s: the road has oncoming traffic on that side" % (WORDS[k], p["t1"]))
                continue
            out.append({"kind": "on_ramp" if k.startswith("joins") else "exit", "at_m": at, "side": side, "lanes": 1, "evidence": "seen"})
    return out, unknown


def ring_feature(ring, lanes, at_m, lane_w=3.5):
    """road.features entry of the roundabout that the ego car drove through (ego_path.roundabout)."""
    arm = lambda deg, evidence: {"angle_deg": deg, "lanes": lanes, "lanes_opposite": lanes, "evidence": evidence, "assumed": ["lanes"]}
    straight = abs(ring["exit_deg"]) < 20.0
    f = {"kind": "roundabout", "at_m": round(at_m, 1), "through": straight, "signals": False, "evidence": "measured", "lanes": 1,
         "radius_m": round(max(ring["radius_m"] - 0.5 * lane_w, 6.0), 1),
         # the car drives on the right half of its road
         "offset_m": round(ring["offset_m"] - 0.5 * lane_w * lanes, 1),
         "arms": [arm(deg, "seen") for deg, _ in ring["passed"]] +
                 ([] if straight else [{**arm(ring["exit_deg"], "measured"), "offset_m": round(ring["exit_offset_m"] - 0.5 * lane_w * lanes, 1)}])}
    if not straight:
        f["ego_exit_deg"] = ring["exit_deg"]
    return f


# ------------------------------------------------------------------------------------------------------------ stage 1 steps
def follow_path(st, data):
    """The path the ego car drove (only with a printed speed), and what is seen on the outside of a long tight bend in it."""
    import numpy as np
    from agents.stages.stage1_perception import camera_geom, ego_path, hud_ocr
    if len([c for c in st.caps or [] if c.get("speed_kmh") is not None]) < 3:
        return
    rows = hud_ocr.read_overlay_speeds(st.video, [round(0.5 + i, 1) for i in range(int(min(st.dur, 120.0)))])
    if len(rows) < 3:
        return
    frame = camera_geom_frame(st.video)
    heads = ego_path.headings(st.video, camera_geom.typical_hfov(*frame) if frame else camera_geom.DEFAULT_HFOV_DEG)
    if len(heads) < 10:
        return
    t, v = [r["t"] for r in rows], [r["speed_kmh"] / 3.6 for r in rows]
    path = ego_path.drive(heads, lambda q: np.interp(q, t, v))
    data["path"] = [[round(float(x), 2) for x in p] for p in path]
    times = ego_path.asked_at(path)
    more = {r["t"]: r for r in _ask(st.video, times, DETAILS)}
    data["in_bend"] = [{**r, **{k: v for k, v in more.get(r["t"], {}).items() if k not in _WITH_DETAILS}} for r in _ask(st.video, times, QUESTIONS)]


def camera_geom_frame(video):
    """(width, height) of the picture without black bars, or None."""
    from agents.stages.stage1_perception import lane_lines
    _, h = lane_lines.road_bottom(video)
    return (lane_lines.WIDTH, h) if h else None


def recognise(st):
    """Ask what is there. Runs before the scene is measured, because the measurement differs at a junction."""
    from agents.stages.stage1_perception import llm_backend
    from agents.stages.stage1_perception.common import _cached, _save
    import os
    fn = os.path.join(st.out, "road_layout.json")
    data = _cached(st.out, "road_layout.json", st.reuse)
    if not data:
        rows = probe(st.video, st.dur)
        asked = {}
        if rows:
            _, unclear = decide(rows)
            if unclear and llm_backend.has_chat_model():
                def ask(t):
                    asked[str(t)] = describe(st.video, t)
                    return asked[str(t)]
                decides = llm_backend.is_decision_mode()
                rows, n = settle(rows, unclear, ask)
                if decides:                                 # the steps after this one ask the decision model again
                    llm_backend.ensure_server(mode="decision")
                log("road layout: %d unclear answers, %d settled by the chat model" % (len(unclear), n))
        data = {"answers": rows, "chat": asked}
        follow_path(st, data)
        _save(data, fn)
    st.layout = data["answers"]
    st.path, st.in_bend = data.get("path"), data.get("in_bend") or []
    if not st.layout:
        return
    places, _ = decide(st.layout)
    log("road layout: " + (", ".join("%s (%.1f-%.1f s)" % (p["key"], p["t0"], p["t1"]) for p in places) or "nothing joins or crosses the road"))


def _at(path, t, k):
    import numpy as np
    return float(np.interp(t, [p[0] for p in path], [p[k] for p in path]))


def _minus(sd, s0):
    return sd[0] - s0, sd[1]


def _speed_at(speeds, t):
    import numpy as np
    return float(np.interp(t, [x[0] for x in speeds], [x[1] for x in speeds]))


SIZES = {"at_m": "distance", "angle_deg": "angle", "height_m": "height", "lanes": "number of lanes", "gap_m": "distance from the wall"}


def guesses(found, behind=None):
    """What was built with usual sizes because nothing in the video tells them, for road.unknown."""
    out = []
    for f in found:
        where = "the event" if f["at_m"] is None else "%.0f m" % f["at_m"]
        if f.get("assumed"):
            out.append("%s at %s: %s assumed" % (f["kind"], where, ", ".join(SIZES[k] for k in f["assumed"])))
        for a in f.get("arms") or []:
            if a.get("assumed"):
                out.append("road at %.0f deg of the %s at %s: %s assumed" % (a["angle_deg"], f["kind"], where, ", ".join(SIZES[k] for k in a["assumed"])))
    if behind and behind.get("assumed"):
        out.append("road of the oncoming traffic: %s assumed" % ", ".join(SIZES[k] for k in behind["assumed"]))
    return out


def ramp_foot(road, side):
    """Where the ramp begins on which the ego car climbs away from the road on this side, or None."""
    for sc in road.get("lane_profile") or []:
        br = sc.get("branch") or {}
        if br.get("side") == side and br.get("rise_m", 0.0) < 0.0 and road.get("elevation_profile"):
            return float(sc["d0"])
    return None


RAMP_GRADE = 0.10            # steepest ramp that is built
MEETS_AFTER_M = (15.0, 60.0)        # a ramp meets the road of the bridge this far behind the bridge
LEVEL_M = 15.0               # ... and is level for the last metres


def lead_up(road, found):
    """A ramp beside which a bridge was measured climbs up to the road on that bridge (its own height was only assumed)."""
    for f in found:
        foot = ramp_foot(road, f.get("crosses")) if f["kind"] == "crossing_road" and f.get("crosses") else None
        if foot is None or "height_m" in f["assumed"]:
            continue
        top = max(f["at_m"] + MEETS_AFTER_M[0] - LEVEL_M, foot + f["height_m"] / RAMP_GRADE)
        if top + LEVEL_M > f["at_m"] + MEETS_AFTER_M[1]:
            continue
        for sc in road["lane_profile"]:
            if sc.get("branch"):
                sc["branch"]["rise_m"] = -f["height_m"]
        road["elevation_profile"] = [[0.0, 0.0], [round(foot, 1), 0.0], [round(top, 1), f["height_m"]], [round(top + 150.0, 1), f["height_m"]]]
        return "the ramp leads up to the road on the bridge at %.0f m, %.1f m high (that the two meet is assumed)" % (f["at_m"], f["height_m"])
    return None


def place(st):
    """Turn what was seen into road.features, with the distances and angles that were measured."""
    from agents.stages.stage1_perception import bridge_view, camera_geom
    from agents.stages.stage1_perception.road_interpretation import sim_window
    road, rows = st.spec["road"], getattr(st, "layout", None)
    if not rows:
        return
    places, unclear = decide(rows, has_branch=any(sc.get("branch") for sc in road.get("lane_profile") or []))
    t_v0, _ = sim_window(st.spec)
    speeds = [tuple(x) for x in (st.scene or {}).get("speeds") or []] or [(0.0, st.spec["ego"]["speed_kmh"] / 3.6)]
    ev = st.spec.get("event") or {}
    involved = [a for a in st.spec["actors"] if a["id"] in (ev.get("actor_id"), ev.get("actor2_id"))]
    crosses = any(a["relation"] in ("cross_left", "cross_right") or a["behavior"] in ("turning_left", "turning_right") for a in involved)
    was_here = at_junction(road)
    cam = (st.scene or {}).get("camera")
    for p in places:
        if p["key"] == "bridge_above" and p.get("passed") is not None and cam:
            known = (st.scene or {}).get("speed_source") == "overlay"
            p["view"] = bridge_view.measure(st.video, p["passed"], cam, _speed_at(speeds, p["passed"]) if known else None)
        elif p["key"] == "bridge_above" and p.get("crosses") and cam:
            p["view"] = bridge_view.measure_beside(st.video, p["t0"], p["t1"], cam, camera_geom.travel(speeds, t_v0), road.get("centerline"),
                                                   ramp_foot(road, p["crosses"]), p["crosses"])
    ring = None
    if st.path:
        from agents.stages.stage1_perception import ego_path
        ring = ego_path.roundabout(st.path, sorted(rows + st.in_bend, key=lambda r: r["t"]))
    left_side = bool(ring and ring["clockwise"])
    if left_side:
        ring = None
    if ring:                                                # what the frames show from its approach on is the roundabout itself
        s_at = lambda t: _at(st.path, t, 1)
        places = [p for p in places if s_at(p["t1"]) < ring["s_m"] - 60.0]
        unclear = [(t, k) for t, k in unclear if s_at(t) < ring["s_m"] - 60.0]
    found, unknown = features(places, int(road["lanes_per_direction"]), camera_geom.travel(speeds, t_v0), (st.scene or {}).get("tracks"),
                              ev.get("time_s"), crosses or was_here, bool(road.get("one_way")))
    if left_side:
        unknown.append("a roundabout driven clockwise: traffic on the left side of the road is not supported, not built")
    if ring:
        found.append(ring_feature(ring, int(road["lanes_per_direction"]), ring["s_m"] - s_at(t_v0)))
        road["centerline"] = None                           # the bend of the drive is the roundabout, not the road in front of it
        road["one_way"] = False
        st.spec["notes"].append("roundabout from the path of the ego car: radius %.1f m, left at %.0f deg after passing %d road(s)" % (
            ring["radius_m"], ring["exit_deg"], len(ring["passed"])))
        if st.spec["ego"].get("speed_profile"):             # so that the ego car is in the ring when the video shows it there
            st.spec["ego"]["speed_profile"] = [[t, round(max(s_at(t_v0 + t + 0.5) - s_at(t_v0 + t - 0.5), 0.0) * 3.6 / max(
                min(t_v0 + t + 0.5, st.path[-1][0]) - max(t_v0 + t - 0.5, 0.0), 0.1), 1)] for t, _ in st.spec["ego"]["speed_profile"]]
        ego_s = camera_geom.travel(speeds, t_v0)
        for r in st.spec.get("replay") or []:               # they were measured along the path of the ego car, which goes round
            r["path"] = [[t, *(round(float(v), 2) for v in _minus(ego_path.in_approach_frame(st.path, ring, t + t_v0, s - ego_s(t + t_v0), d), s_at(t_v0)))]
                         for t, s, d in r["path"]]
    if not ring and was_here and not any(f["kind"] in ("junction", "roundabout") and f["at_m"] is None for f in found):
        # the frames around the event show a junction, its side roads stayed unclear
        found.insert(0, four_way(int(road["lanes_per_direction"]), road.get("traffic_signals"), evidence="unknown"))
        unknown.append("which roads meet at the junction of the event: built with four")
    led = lead_up(road, found)
    if led:
        unknown.append(led)
    road["features"] = found
    road["traffic_signals"] = any(f.get("signals") for f in found)
    behind = opposite(rows, min(int(road["lanes_per_direction"]), 3), (st.scene or {}).get("tracks")) if road.get("one_way") else None
    if divided(rows) and not behind:
        unknown.append("the road behind the wall on the left: too little of it seen, not built")
    if behind:
        road["opposite"] = behind
        ids = {"r%s" % t.get("id") for t in behind_wall((st.scene or {}).get("tracks"))}
        for r in st.spec.get("replay") or []:                   # on a one-way road they were taken for parked cars
            if r.get("id") in ids:
                r["kind"] = "oncoming"
        st.spec.setdefault("notes", []).append("oncoming traffic drives on a road of its own behind the wall on the left (%d lanes assumed)" % behind["lanes"])
    road["unknown"] = list(road.get("unknown") or []) + unknown + guesses(found, behind) + ["%s at %.1f s" % (WORDS.get(k, k), t) for t, k in unclear if k in PLACES]
    if found or road["unknown"]:
        st.spec.setdefault("notes", []).append("road layout: %s; unclear: %s" % (
            ", ".join("%s at %s" % (f["kind"], "the event" if f["at_m"] is None else "%.0f m" % f["at_m"]) for f in found) or "one road",
            "; ".join(road["unknown"]) or "nothing"))
