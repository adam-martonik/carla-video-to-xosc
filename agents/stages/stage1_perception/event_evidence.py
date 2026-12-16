"""
What happened in the video, if anything: who touched whom or what, decided from evidence and not from a kind of crash that is expected.

1. The model is asked neutrally (QUESTIONS) about the moments around the one that stands out. Normal driving is one of the answers, and so
   are two other vehicles, a barrier at the side of the road, and a close call. The camera car is not assumed to be part of it.
2. The detections say what was possible: the camera car can only touch a vehicle that came near it, two vehicles only touch when their
   bodies came together, and a vehicle only hits the side of the road when it left its course (bodies, touching_pairs, near_ego, swerves).
3. conclude() keeps what both allow. When something happened but nothing explains it, that is said, and no crash is made up.
"""
import math

import numpy as np

from agents.stages.stage1_perception import camera_geom
from agents.stages.stage1_perception.common import log
from agents.stages.stage1_perception.vehicle_types import canonical_type, spec_for

QUESTIONS = {
    "what": {
        "type": "choice",
        "instructions": "These frames are in order of time. What happens to the vehicles in them?",
        "criteria": {
            "A": "normal driving: nothing touches anything",
            "B": "the camera car itself hits, or is hit by, another vehicle",
            "C": "two other vehicles hit each other; the camera car is not touched",
            "D": "another vehicle hits a barrier, guardrail, wall, pole or leaves the road; the camera car is not touched",
            "E": "a vehicle gets dangerously close, but nothing touches",
        },
    },
    "ego": {"type": "noul", "instructions": "Is the camera car itself hit, or does it hit something?"},
    "two": {"type": "noul", "instructions": "Do two other vehicles, not the camera car, hit each other?"},
    "obj": {"type": "noul", "instructions": "Does a vehicle hit a guardrail, barrier, wall or pole?"},
    "norm": {"type": "noul", "instructions": "Is this normal driving without any accident?"},
}
LONG = (-1.0, 3.0, 8)        # from, to (s around a moment), frames: what happens is clear from what comes after it
SHORT = (-0.4, 0.4, 5)       # when it happens
TIGHT = (-1.0, 1.0, 8)       # a short contact falls between the frames of LONG
# s after the moment that stands out. An impact is seen in some of these windows only: 0.4 s earlier or later the same one is "normal driving"
MOMENTS = [(dt, LONG) for dt in (-0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 2.5)] + [(dt, TIGHT) for dt in (-0.4, 0.0, 0.4, 0.8)]
# the least "normal driving" around the moment that stands out: 0.00 to 0.59 in the five videos with a crash, 0.84 in the one without
NORMAL = 0.75
NORMAL_WEAK = 0.50           # ... when the crash search did not find that moment remarkable either
CLEARER = 0.10               # another moment is only taken when it looks this much less like normal driving
UNSEEN = 0.60                # a contact that the model does not see itself needs less "normal driving" than this
SAID = 0.30                  # the direct question about a kind of contact has to be answered with at least this
SEARCH_S = (-1.0, 4.5)       # where the contact is looked for around the moment that stands out
RISE = 0.80                  # the contact is where its answer first comes this near its highest value

NEAR_M = 5.5                 # centre of a vehicle from the camera: nearer than this it can have touched the camera car
FAR_M = 45.0
SIZE_ERR = 0.12              # error of a distance from the size of a vehicle
SIDE_GAP_M = 0.5
APART_M = 1.6                # two centres nearer than this are one vehicle that was detected twice
MOVED_M = 2.0                # two vehicles that only drive one behind the other do not move against each other that much
SWERVE_M = 3.0               # sideways within SWERVE_S
SWERVE_S = 3.0
LOST_S = 2.2                 # a vehicle the tracker lost (dust, spin) is the same one when it shows up this soon where it could be


# ------------------------------------------------------------------------------------------------ what the model says
def ask(video, duration, t, span):
    """The answers to QUESTIONS for the frames around video time t, or None."""
    from agents.stages.stage1_perception import llm_backend, video_events
    a, b, n = span
    times = [min(max(t + a + (b - a) * i / (n - 1), 0.0), max(duration - 0.05, 0.0)) for i in range(n)]
    frames = video_events.grab_frames(video, times, width=512)
    if not frames:
        return None
    try:
        return llm_backend.decide(QUESTIONS, images=frames, state="%d frames from a dashcam, in order of time, %.1f s in total." % (n, b - a))
    except Exception as e:
        log("event question failed at %.1f s: %s" % (t, e))
        return None


def summarise(answers):
    """One answer from several moments: those in which most happens count most. "norm" is the least normal of them."""
    answers = [a for a in answers if a]
    if not answers:
        return None
    w = [((1.0 - a["norm"]) * (1.0 - a["what"]["A"])) ** 2 + 1e-4 for a in answers]
    mean = lambda get: sum(k * get(a) for k, a in zip(w, answers)) / sum(w)
    out = {"what": {k: round(mean(lambda a: a["what"][k]), 3) for k in "ABCDE"}}
    out.update({k: round(mean(lambda a: a[k]), 3) for k in ("ego", "two", "obj")})
    out["norm"] = round(min(a["norm"] for a in answers), 3)
    return out


# ------------------------------------------------------------------------------------------------ what was possible
def bodies(raw, frame_hw, types=None, pan=None):
    """{id: {"type", "t", "x" (m right of the camera), "z" (m ahead), "box", "cut" (by the edge of the picture)}} from raw detections. The distance
    comes from the size of the vehicle: it does not need the horizon, which moves with the camera. pan(t): how far (px) the picture moved
    sideways because the camera turned."""
    from agents.stages.stage1_perception.vehicle_tracks import COCO_TO_VTYPE
    h, w = frame_hw
    f = camera_geom.default_focal(w, camera_geom.typical_hfov(w, h))
    out = {}
    for tid, obs in (raw or {}).items():
        if not obs:
            continue
        names = [COCO_TO_VTYPE.get(int(o.get("cls", 2)), "car") for o in obs]
        vt = canonical_type((types or {}).get(tid) or max(set(names), key=names.count), "car")
        box = np.array([o["box"] for o in obs], dtype=float)
        z = f * spec_for(vt)["height_m"] / np.maximum(box[:, 3] - box[:, 1], 4.0)
        t = np.array([o["t"] for o in obs], dtype=float)
        shift = np.array([pan(q) for q in t]) if pan is not None else 0.0
        out[tid] = {"type": vt, "t": t, "z": z, "x": (0.5 * (box[:, 0] + box[:, 2]) - 0.5 * w - shift) * z / f, "box": box, "f": f,
                    "cut": (box[:, 0] < 4) | (box[:, 2] > w - 4) | (box[:, 3] > h - 4)}
    return out


def _at(b, t, tol=0.16):
    i = int(np.abs(b["t"] - t).argmin())
    return i if abs(b["t"][i] - t) <= tol else None


def touching_pairs(bs, t0, t1):
    """[{"ids", "t" (first contact), "n" (moments), "moved" (m against each other before)}]: two vehicles whose bodies came together."""
    found = {}
    for t in np.arange(t0, t1 + 1e-6, 0.1):
        here = [(i, b, k) for i, b in bs.items() for k in [_at(b, t, 0.08)] if k is not None and b["z"][k] <= FAR_M]
        for n, (i, a, ka) in enumerate(here):
            for j, b, kb in here[n + 1:]:
                za, zb = a["z"][ka], b["z"][kb]
                near = min(za, zb)
                gap = max(a["box"][ka][0], b["box"][kb][0]) - min(a["box"][ka][2], b["box"][kb][2])
                reach = 0.5 * (spec_for(a["type"])["length_m"] + spec_for(b["type"])["length_m"])
                if max(gap, 0.0) * near / a["f"] > SIDE_GAP_M or abs(za - zb) > reach + SIZE_ERR * near:
                    continue
                dx = 0.5 * (a["box"][ka][0] + a["box"][ka][2] - b["box"][kb][0] - b["box"][kb][2]) * near / a["f"]
                r = found.setdefault((i, j), {"ids": [i, j], "t": float(t), "n": 0, "apart": [], "moved": 0.0})
                r["n"] += 1
                r["apart"].append(math.hypot(dx, za - zb))
                for back in (1.0, 1.5, 2.0):
                    pa, pb = _at(a, t - back), _at(b, t - back)
                    if (pa is None) != (pb is None):            # one of them came into the picture only now: how far the other one moved
                        q, p, k = (a, pa, ka) if pb is None else (b, pb, kb)
                        new = b if pb is None else a
                        if new["t"][0] > t - back and not q["cut"][p] and not q["cut"][k]:
                            r["moved"] = max(r["moved"], abs(q["x"][k] - q["x"][p]))
                    if pa is None or pb is None:
                        continue
                    z0 = min(a["z"][pa], b["z"][pb])
                    dx0 = 0.5 * (a["box"][pa][0] + a["box"][pa][2] - b["box"][pb][0] - b["box"][pb][2]) * z0 / a["f"]
                    noise = SIZE_ERR * near
                    r["moved"] = max(r["moved"], abs(dx - dx0), abs((za - zb) - (a["z"][pa] - b["z"][pb])) - noise)
    out = []
    for r in found.values():
        apart = float(np.median(r.pop("apart")))
        if r["n"] >= 3 and apart >= APART_M and r["moved"] >= MOVED_M:
            out.append(dict(r, apart=round(apart, 1), moved=round(r["moved"], 1), t=round(r["t"], 2)))
    return sorted(out, key=lambda r: -r["moved"])


def near_ego(bs, t0, t1):
    """[(m, id)] of the vehicles that came close enough to the camera car to touch it."""
    out = []
    for i, b in bs.items():
        m = (b["t"] >= t0) & (b["t"] <= t1)
        if m.sum() >= 2:
            d = float(np.hypot(b["x"][m], b["z"][m]).min())
            if d <= NEAR_M:
                out.append((round(d, 1), i))
    return sorted(out)


def chain(bs, tid):
    """The ids one vehicle was tracked under, in order of time: the tracker loses a vehicle that spins or drives through dust."""
    ids = [tid]
    for forward in (True, False):
        while True:
            a, best = bs[ids[-1] if forward else ids[0]], None
            ia = -1 if forward else 0
            for j, b in bs.items():
                if j in ids or len(b["t"]) < 3:
                    continue
                ib = 0 if forward else -1
                gap = (b["t"][ib] - a["t"][ia]) * (1 if forward else -1)
                if not -0.05 <= gap <= LOST_S:
                    continue
                dx, dz = abs(b["x"][ib] - a["x"][ia]), abs(b["z"][ib] - a["z"][ia])
                if dx <= 2.5 + 3.0 * gap and dz <= 3.0 + 4.0 * gap and (best is None or dx + dz + 2.0 * gap < best[0]):
                    best = (dx + dz + 2.0 * gap, j)
            if best is None:
                break
            ids.insert(len(ids) if forward else 0, best[1])
    return ids


def swerves(bs, t0, t1):
    """[{"ids", "side_m", "t"}]: vehicles (with all the ids they were tracked under) that moved sideways a lot in a short time."""
    out, done = [], set()
    for i, b in bs.items():
        m = (b["t"] >= t0) & (b["t"] <= t1)
        if i in done or m.sum() < 4 or float(np.median(b["z"][m])) > 0.6 * FAR_M:
            continue
        ids = chain(bs, i)
        done.update(ids)
        rows = sorted((t, x) for j in ids for t, x, c in zip(bs[j]["t"], bs[j]["x"], bs[j]["cut"]) if t0 <= t <= t1 and not c)
        if len(rows) < 4:
            continue
        t, x = np.array(rows).T
        x = np.convolve(np.pad(x, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
        moved = [abs(x[k] - x[n]) for k in range(len(t)) for n in range(k) if t[k] - t[n] <= SWERVE_S]
        if max(moved, default=0.0) >= SWERVE_M:
            out.append({"ids": ids, "side_m": round(float(max(moved)), 1), "t": round(float(t[0]), 2)})
    return sorted(out, key=lambda r: -r["side_m"])


# ------------------------------------------------------------------------------------------------ both together
def conclude(said, pairs, near, swerved, contact=0.0, remarkable=True):
    """{"type": collision | near_miss | none, "with": ego | vehicle | roadside | None, "ids": the tracks of it, "why"}. said: summarise(); contact: how
    surely the crash search saw a contact there."""
    if said is None:
        return {"type": "none", "with": None, "ids": [], "why": "the model gave no answer about what happens", "unclear": True}
    if said["norm"] >= (NORMAL if remarkable else NORMAL_WEAK):
        return {"type": "none", "with": None, "ids": [], "why": "normal driving (%.2f)" % said["norm"]}
    p = said["what"]
    can = {}
    if near:
        can["ego"] = max(p["B"], said["ego"])
    if pairs and said["two"] >= SAID:
        can["vehicle"] = p["C"]
    if swerved and said["obj"] >= SAID:
        can["roadside"] = p["D"]
    shown = {k: v for k, v in can.items() if k != "ego" or v >= SAID}
    if shown:
        best = max(shown, key=shown.get)
        why = "seen by the model (%.2f) and possible from the detections" % shown[best]
    elif "ego" in can and said["norm"] < UNSEEN:
        # it is no normal driving, and only the camera car had a vehicle near enough: the contact can be outside the picture
        best = "ego"
        why = "nothing else came together, and a vehicle was %.1f m from the camera" % near[0][0]
    else:
        return {"type": "none", "with": None, "ids": [], "unclear": True,
                "why": "something happens (normal driving only %.2f), but no vehicle that was followed explains it" % said["norm"]}
    ids = {"ego": [[near[0][1]]] if near else [], "vehicle": [[i] for i in pairs[0]["ids"]] if pairs else [],
           "roadside": [swerved[0]["ids"]] if swerved else []}[best]
    touched = {"ego": max(p["B"], contact), "vehicle": p["C"], "roadside": p["D"]}[best]
    kind = "near_miss" if p["E"] > touched else "collision"
    if kind == "near_miss" and best == "roadside":              # it came near the edge of the road: nothing to show
        return {"type": "none", "with": None, "ids": [], "why": "a vehicle swerved, but nothing was touched"}
    return {"type": kind, "with": best, "ids": ids, "why": why}


def contact_time(times, answers, key, default):
    """The moment at which the answer to the question for this kind of contact (nearly) reaches its highest value."""
    rows = [(t, a[key]) for t, a in zip(times, answers) if a]
    top = max((v for _, v in rows), default=0.0)
    return next((t for t, v in rows if v >= RISE * top), default) if top >= SAID else default


def look(video, duration, t, ask_fn=ask):
    """summarise() of the moments around video time t."""
    times = [(min(max(t + dt, 0.0), duration), span) for dt, span in MOMENTS if t + dt < duration - 0.3 or dt == 0.0]
    return summarise([ask_fn(video, duration, q, span) for q, span in dict.fromkeys(times)])


def recognise(video, duration, t, score, raw, frame_hw, contact=0.0, types_of=None, ask_fn=ask, pan_of=None, others=()):
    """What happened around video time t (the moment the crash search found). types_of([ids]) -> {id: type}, for the sizes of the vehicles;
    pan_of(t0, t1) -> pan(t), how far the camera turned (bodies). raw: None when there are no detections. others: moments that stand out
    nearly as much; the one that looks least like normal driving is taken."""
    from agents.stages.stage1_perception.video_analysis import NO_CRASH
    looks = [(q, look(video, duration, q, ask_fn)) for q in [t] + [o for o in others if abs(o - t) > 0.5]]
    t, said = min(looks, key=lambda r: (r[1]["norm"] if r[1] else 2.0) + (CLEARER if r[0] != t else 0.0))
    event = {"time_s": round(float(t), 2), "said": said}
    remarkable = score is None or score >= NO_CRASH
    if said is None or said["norm"] >= (NORMAL if remarkable else NORMAL_WEAK):
        return dict(event, **conclude(said, [], [], [], remarkable=remarkable))
    if raw is None:
        if said["ego"] >= SAID:
            return dict(event, type="near_miss" if said["what"]["E"] > max(said["what"]["B"], contact) else "collision", ids=[],
                        why="seen by the model (%.2f), no detections" % said["ego"], **{"with": "ego"})
        return dict(event, type="none", ids=[], unclear=True, why="something happens, but there are no detections to say to whom", **{"with": None})
    t0, t1 = t + SEARCH_S[0], min(t + SEARCH_S[1], duration)
    pan = pan_of(max(t0 - 2.0, 0.0), t1) if pan_of is not None else None
    bs = bodies(raw, frame_hw, pan=pan)
    if types_of is not None:
        close = [i for i, b in bs.items() if ((b["t"] >= t0) & (b["t"] <= t1)).sum() >= 4 and float(b["z"].min()) <= 1.8 * FAR_M]
        bs = bodies(raw, frame_hw, types=types_of(close), pan=pan)
    pairs, near, swerved = touching_pairs(bs, t0, t1), near_ego(bs, t - 1.2, t + 1.5), swerves(bs, t0 - 1.0, t1)
    event.update(conclude(said, pairs, near, swerved, contact, remarkable))
    event["possible"] = {"pairs": pairs[:4], "near_ego": near[:4], "swerves": swerved[:4]}
    if event["type"] != "none" and event["with"] in ("vehicle", "roadside"):
        times = [round(float(q), 2) for q in np.arange(t0, t1 + 1e-6, 0.5)]
        key = "two" if event["with"] == "vehicle" else "obj"
        answers = [ask_fn(video, duration, q, SHORT) for q in times]
        event["time_s"] = round(float(contact_time(times, answers, key, t)), 2)
        event["answers"] = [[q, round(a[key], 2)] for q, a in zip(times, answers) if a]
    if event["with"] == "vehicle":                              # the pair that is together at that time
        pair = min(pairs, key=lambda r: max(r["t"] - event["time_s"], event["time_s"] - r["t"] - 0.1 * r["n"], 0.0) - 0.2 * r["moved"])
        event["ids"] = [chain(bs, i) for i in pair["ids"]]
        side = [np.ptp(bs[i]["x"][(bs[i]["t"] >= t0 - 1.0) & (bs[i]["t"] <= event["time_s"] + 0.5)]) if (
            (bs[i]["t"] >= t0 - 1.0) & (bs[i]["t"] <= event["time_s"] + 0.5)).any() else 0.0 for i in pair["ids"]]
        if side[1] > side[0]:                                   # the one that left its course first
            event["ids"].reverse()
    return event
