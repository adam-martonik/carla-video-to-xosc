"""Colour words of the scene description -> CARLA colour attribute."""

COLORS = {"white": (235, 235, 235), "black": (25, 25, 25), "silver": (175, 175, 180), "gray": (125, 125, 130), "grey": (125, 125, 130),
          "red": (180, 30, 30), "blue": (40, 60, 160), "green": (40, 120, 60), "yellow": (225, 190, 40), "orange": (220, 110, 30),
          "brown": (110, 70, 40), "beige": (200, 180, 140), "tan": (200, 180, 140), "gold": (200, 170, 70),
          "maroon": (100, 30, 30), "dark": (40, 40, 45)}


def color_rgb(v):
    """'silver' or 'dark gray' or '120,120,125' -> 'r,g,b' string for the CARLA colour attribute, or None."""
    if v is None:
        return None
    t = str(v).lower()
    for name, rgb in COLORS.items():
        if name in t:
            return "%d,%d,%d" % rgb
    import re as _re
    m = _re.findall(r"\d+", t)
    if len(m) == 3 and all(0 <= int(x) <= 255 for x in m):
        return ",".join(m)
    return None
