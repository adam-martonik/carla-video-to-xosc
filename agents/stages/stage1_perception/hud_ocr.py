"""
Fast CPU dashcam HUD speedometer reader (RapidOCR ONNX).

Probes 2 frames across common HUD strips (bottom-left, bottom-right, top) to detect whether
a video prints an overlay speed (e.g. '50MPH', '64 KM/H'). Videos without a HUD overlay exit
in <0.5 s; videos with one read speeds across the active window in ~1-3 s with zero GPU usage.
"""
import re

import cv2

_OCR = None
_OCR_FAILED = False

_SPEED_STRICT_RE = re.compile(r"(?:^|[^A-Za-z0-9.])([0-9OoIl|SsTtBbZz]{1,3})(\s*)(MPH|KMH|KM/H)\b", re.IGNORECASE)
_SPEED_GLUED_GPS_RE = re.compile(r"\.\d{4,}([0-9OoIl|SsTtBbZz]{2})\s*(MPH|KMH|KM/H)\b", re.IGNORECASE)
_SPEED_GLUED_GPS5_RE = re.compile(r"\.\d{5}([0-9OoIl|SsTtBbZz]{1,3})\s*(MPH|KMH|KM/H)\b", re.IGNORECASE)      # 5 decimals, the usual number
_DIGIT_FIX = str.maketrans("OoIl|SsTtBbZz", "0011155778822")


def despike_speeds(rows, max_jump_kmh=14.0):
    """Hampel / 5-sample median despiker on HUD speed rows `[{'t', 'speed_kmh', ...}]` so single-frame
    OCR digit misreads (e.g. '41 MPH' amidst '33 MPH') never corrupt ego speed profiles."""
    if not rows or len(rows) < 3:
        return list(rows or [])
    out = [dict(r) for r in rows]
    vals = [float(r["speed_kmh"]) for r in out]
    for i in range(len(vals)):
        lo, hi = max(0, i - 2), min(len(vals), i + 3)
        win = sorted(vals[lo:hi])
        med = win[len(win) // 2]
        if abs(vals[i] - med) > float(max_jump_kmh):
            out[i]["speed_kmh"] = round(med, 3)
    return out


def _get_ocr():
    """Lazy singleton for RapidOCR (CPU ONNX). Returns None if rapidocr-onnxruntime is unavailable."""
    global _OCR, _OCR_FAILED
    if _OCR is not None:
        return _OCR
    if _OCR_FAILED:
        return None
    try:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR(use_angle_cls=False)
        return _OCR
    except Exception:
        _OCR_FAILED = True
        return None


def _decode_speed_token(tok, sep, unit_raw):
    # If the token has no real ASCII digit (e.g. 'SOMPH' for '50MPH'), require direct attachment to the unit
    # so ordinary English words like 'to MPH' are never mistaken for a speed.
    if not any(ch.isdigit() for ch in tok) and (sep or len(tok) < 2):
        return None, None
    digits = tok.translate(_DIGIT_FIX)
    if not digits.isdigit():
        return None, None
    v = int(digits)
    u = unit_raw.upper().replace("KM/H", "KMH")
    max_v = 140 if u == "MPH" else 220
    if 0 <= v <= max_v:
        return v, u
    return None, None


def parse_hud_speed(text):
    """Parse (value_kmh, unit) from OCR text, handling GPS longitude digits glued to MPH/KMH and common
    pixel-font OCR digit lookalikes (e.g. '4IMPH'->41, 'SOMPH'->50, '3TMPH'->37).
    Returns (speed_kmh, unit) or (None, None)."""
    s = str(text or "")
    if not s:
        return None, None
    val, unit = None, None
    for m in _SPEED_STRICT_RE.finditer(s):
        v, u = _decode_speed_token(m.group(1), m.group(2), m.group(3))
        if v is not None:
            val, unit = v, u
            break
    if val is None:
        m2 = _SPEED_GLUED_GPS5_RE.search(s) or _SPEED_GLUED_GPS_RE.search(s)
        if m2:
            v, u = _decode_speed_token(m2.group(1), "", m2.group(2))
            if v is not None:
                val, unit = v, u
    if val is None:
        return None, None
    kmh = round(float(val) * (1.609 if unit == "MPH" else 1.0), 3)
    return kmh, unit


def _hud_strips(frame):
    """Candidate overlay strips (bottom-left, bottom-right, top) where dashcams print speed."""
    h, w = frame.shape[:2]
    y_bot = int(0.84 * h)
    y_top = max(int(0.14 * h), 20)
    return (
        frame[y_bot:, :int(0.65 * w)],
        frame[y_bot:, int(0.40 * w):],
        frame[:y_top, :],
    )


def _ocr_strip_text(ocr, strip):
    if strip is None or strip.size == 0:
        return ""
    h, w = strip.shape[:2]
    if h < 70:
        scale = 2.4 if h < 45 else 2.0
        strip = cv2.resize(strip, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    elif w > 720:
        scale = 720.0 / float(w)
        strip = cv2.resize(strip, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    res, _ = ocr(strip)
    if not res:
        return ""
    return " ".join(str(r[1]) for r in res if len(r) >= 2)


def _ocr_strip(ocr, strip):
    txt = _ocr_strip_text(ocr, strip)
    if not txt:
        return None, None
    return parse_hud_speed(txt)


def read_overlay_speeds(video, times):
    """Read overlay speed (km/h) at `times` (seconds). Returns list of {'t', 'speed_kmh', 'speed_unit'}
    for frames where a HUD speed was read, or [] when no HUD speedometer is present."""
    ts = sorted({round(float(t), 2) for t in (times or []) if float(t) >= 0.0})
    if not ts:
        return []
    ocr = _get_ocr()
    if ocr is None:
        return []
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        def _grab(t):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(max(t, 0.0) * fps))
            ok, fr = cap.read()
            return fr if ok else None

        # Fast 2-frame probe across all 3 strips to detect whether this video has a speed HUD at all
        probe_idxs = sorted({min(1, len(ts) - 1), len(ts) // 2})
        strip_idx = None
        for pi in probe_idxs:
            fr = _grab(ts[pi])
            if fr is None:
                continue
            for si, st in enumerate(_hud_strips(fr)):
                kmh, _ = _ocr_strip(ocr, st)
                if kmh is not None:
                    strip_idx = si
                    break
            if strip_idx is not None:
                break
        if strip_idx is None:
            return []

        out = []
        for t in ts:
            fr = _grab(t)
            if fr is None:
                continue
            strips = _hud_strips(fr)
            kmh, unit = _ocr_strip(ocr, strips[strip_idx])
            for si in range(len(strips)):                   # a strip may cut off what stands in front of the speed
                if kmh is None and si != strip_idx:
                    kmh, unit = _ocr_strip(ocr, strips[si])
            if kmh is not None:
                out.append({"t": t, "speed_kmh": kmh, "speed_unit": unit})
        return despike_speeds(out)
    finally:
        cap.release()
