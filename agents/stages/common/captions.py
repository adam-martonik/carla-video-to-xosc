"""Frame descriptions (captions) of the video: model prompt, parsing, overlay speeds and the text helpers built on them."""
import re
import time

from .pipeline import log


# ----------------------------------------------------------------------------------------- timeline captions
CAPTION_PROMPT = (
    "One frame from a dashcam video. The camera is mounted in the ego vehicle (the car that carries the camera). "
    "If a speed is printed in the video overlay, START with SPEED=<number><MPH or KMH>. "
    "Then answer in ONE short sentence: the road (number of lanes in the ego vehicle's direction, which lane the ego vehicle "
    "is in, and mention an intersection only if traffic lights or a cross-street are clearly visible) and every vehicle you "
    "see with its type (car, SUV, pickup, van, truck, motorcycle, bus), colour, position (ahead in my lane, in the left lane, "
    "in the right lane, oncoming, crossing) and distance (very close under 3 m, near, far). Only state what you can see.")

LABEL_RE = re.compile(r"^\W*(CONTACT|CLOSE|NONE)\b[\s:\-\.]*", re.I)
SPEED_RE = re.compile(r"(?:the\s+speed\s+is\s+|speed\s*[:=]\s*)?(\d{1,3})\s*(MPH|KMH|KM/H)\b|SPEED\s*=\s*(\d{1,3})\s*(MPH|KMH|KM/H)?", re.I)
UNITLESS_SPEED_RE = re.compile(r"(?:the\s+speed\s+is\s+|speed\s*[:=]\s*)(\d{1,3})(?:\b|$)", re.I)


def parse_caption(t, text):
    m = LABEL_RE.match(text)
    label = m.group(1).upper() if m else "NONE"
    body = text[m.end():] if m else text
    sp = SPEED_RE.search(text)
    speed = None
    unit = None
    if sp:
        num = sp.group(1) or sp.group(3)
        unit = (sp.group(2) or sp.group(4) or "MPH").upper()
        speed = float(num) * (1.609 if unit == "MPH" else 1.0)
    out = {"t": t, "label": label, "text": SPEED_RE.sub("", body).strip(" .,:;-"), "speed_kmh": speed}
    if unit is not None:
        out["speed_unit"] = unit
    return out


def backfill_caption_speeds(caps):
    """Recover truncated unitless overlay speeds (e.g. 'The speed is 39') when other captions establish the video's unit."""
    units = [c.get("speed_unit") for c in caps if c.get("speed_unit")]
    if not units:
        # Cached captions from older runs may not have speed_unit: infer MPH if any speed matches n * 1.609
        mph_votes = sum(1 for c in caps if c.get("speed_kmh") and abs(c["speed_kmh"] / 1.609 - round(c["speed_kmh"] / 1.609)) < 0.02)
        kmh_votes = sum(1 for c in caps if c.get("speed_kmh") and abs(c["speed_kmh"] - round(c["speed_kmh"])) < 0.02)
        if mph_votes + kmh_votes == 0:
            return caps
        dom_unit = "MPH" if mph_votes >= kmh_votes else "KMH"
    else:
        dom_unit = max(set(units), key=units.count)
    scale = 1.609 if dom_unit == "MPH" else 1.0
    for c in caps:
        if c.get("speed_kmh") is not None:
            continue
        m = UNITLESS_SPEED_RE.search(c.get("text") or "")
        if m:
            val = float(m.group(1))
            if 5.0 <= val <= 140.0:
                c["speed_kmh"] = val * scale
    return caps


def default_fps(duration):
    """Default caption sampling rate: 4.0 fps on short clips, 3.0 fps on >=10 s videos."""
    return 3.0 if float(duration) >= 10.0 else 4.0


def caption_timeline(video, duration, fps, width=896, log_fn=log):
    """One labelled description per sampled frame over the whole video."""
    from agents.stages.stage01_video_analysis import stage01_llm_backend as llm_backend
    from agents.stages.stage01_video_analysis import stage01_video_events as video_events
    n = max(int(duration * fps), 4)
    times = [round(duration * (i + 0.5) / n, 2) for i in range(n)]
    caps = []
    t0 = time.time()
    for i, t in enumerate(times):
        fr = video_events.grab_frames(video, [t], width=width)
        if not fr:
            continue
        try:
            c = llm_backend.chat(CAPTION_PROMPT, images=fr, json_mode=False, max_tokens=120, temperature=0.1, think=False).strip()
        except Exception as e:
            c = "NONE: (description failed: %s)" % e
        caps.append(parse_caption(t, " ".join(c.split())))
        if (i + 1) % 20 == 0 or i + 1 == len(times):
            log_fn("described %d/%d frames (%.0f s)" % (i + 1, len(times), time.time() - t0))
    return backfill_caption_speeds(caps)


# ----------------------------------------------------------------------------------------- scene description
def condensed(caps, t_focus=None, limit=70):
    """Caption lines for the text step: all lines within 2 s of the crash moment plus an even spread of the rest."""
    keep = {i for i, c in enumerate(caps) if t_focus is not None and abs(c["t"] - t_focus) <= 2.0}
    rest = [i for i in range(len(caps)) if i not in keep]
    room = max(limit - len(keep), 12)
    step = max(len(rest) // room, 1)
    keep |= set(rest[::step][:room])
    lines, last = [], None
    for i in sorted(keep):
        c = caps[i]
        if c["text"] != last:
            lines.append("t=%.1fs: %s" % (c["t"], c["text"]))
        last = c["text"]
    return lines


def build_prompt2(caps, duration, t_focus=None):
    from agents.stages.stage01_video_analysis.stage01_scene_spec import PROMPT_SCHEMA
    return (
        "A dashcam video of %.0f seconds was described frame by frame (the camera is in the ego vehicle):\n%s\n"
        "Using only these descriptions, produce ONE JSON object with exactly this structure and nothing else:\n%s\n"
        "Rules: use only the allowed words. 'actors' are the other road users that matter, at most 5, each listed once. "
        "relation beside = a vehicle driving next to the ego vehicle in the neighbouring lane; ahead/behind = in front of/behind it; "
        "cross_left/cross_right = a vehicle crossing in front of the ego vehicle at an intersection. "
        "Use road type crossroad only if a crossing street or traffic lights are described. "
        "'ego.lane' = the lane of the ego vehicle (right = right-most lane). 'event' can be left as none." %
        (duration, "\n".join(condensed(caps, t_focus=t_focus)), PROMPT_SCHEMA))


NEGATIONS = ("no visible traffic light", "no traffic light", "without traffic light", "no intersection", "not an intersection",
             "no visible intersection", "no crossing street")


def _positive_mentions(low, words):
    n = 0
    for c in low:
        for neg in NEGATIONS:
            c = c.replace(neg, " ")
        if any(w in c for w in words):
            n += 1
    return n


def ego_speed_near(caps, t, window=4.0):
    if len(caps) >= 10:
        pos_count = sum(1 for c in caps if (c.get("speed_kmh") or 0) > 0)
        if pos_count < 0.4 * len(caps):
            return None
    near = [c["speed_kmh"] for c in caps if c.get("speed_kmh") is not None and abs(c["t"] - t) <= window]
    if near:
        near.sort()
        return near[len(near) // 2]
    allv = sorted(c["speed_kmh"] for c in caps if c.get("speed_kmh") is not None)
    return allv[len(allv) // 2] if allv else None


def speed_series(caps, ts, window=1.5):
    """Ego speed in m/s at the given times from the overlay speeds in the captions (None where no overlay speed exists)."""
    out = []
    for t in ts:
        v = ego_speed_near(caps, t, window)
        out.append(None if v is None else v / 3.6)
    return out


# ----------------------------------------------------------------------------------------- measured scene: tracks + lane map
def overlay_speeds(caps, times):
    """[(t, m/s or None)]: the ego speed printed in the video overlay near each time (from the frame descriptions)."""
    out = []
    for t in times:
        v = ego_speed_near(caps, t, 0.75) if caps else None
        out.append((t, None if v is None else v / 3.6))
    return out
