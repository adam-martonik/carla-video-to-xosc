"""
Questions about the road plan in <scene>_motion.json (agents/stages/README.md: road_plan).
"""
import math

LANE_WIDTH = 3.5


def lane_width(plan):
    try:
        w = float((plan or {}).get("lane_width_m") or LANE_WIDTH)
    except (TypeError, ValueError):
        w = LANE_WIDTH
    return max(2.8, min(4.2, w))


def crossings(plan):
    """Junctions and roundabouts on the ego car's way."""
    return [j for j in (plan or {}).get("junctions") or [] if j.get("crossing")]


def single_road(plan):
    """Whether everything happens along one line: no other road crosses or joins the ego car's way at an angle."""
    return bool((plan or {}).get("centerline")) and not crossings(plan)


def lane_gap(plan, x, y, z=None, same_level_m=3.0):
    """Distance (m) from x, y (net frame) to the edge of the nearest lane of a road network, negative on a lane; None when the plan
    lists no lanes. With z only roads at that height count."""
    best = None
    for ln in (plan or {}).get("lane_lines") or []:
        pts, half = ln["line"], 0.5 * ln["width_m"]
        for a, b in zip(pts, pts[1:]):
            if z is not None and min(abs(a[2] - z), abs(b[2] - z)) > same_level_m:
                continue
            ux, uy = b[0] - a[0], b[1] - a[1]
            n = ux * ux + uy * uy
            f = max(0.0, min(1.0, ((x - a[0]) * ux + (y - a[1]) * uy) / n)) if n > 0.0 else 0.0
            d = math.hypot(x - a[0] - f * ux, y - a[1] - f * uy) - half
            if best is None or d < best:
                best = d
    return best
