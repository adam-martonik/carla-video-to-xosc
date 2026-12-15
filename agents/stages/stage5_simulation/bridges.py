"""
Bridges. CARLA draws only the top of a road, so from below a bridge could not be seen at all. Where a road runs over another one it
gets a deck and a wall on both sides here, made of plain blocks. Which roads those are follows from the heights in
road_plan.lane_lines; nothing has to be marked as a bridge.
"""
import math

BLOCK_MESH = "/Engine/BasicShapes/Cube.Cube"        # 1 m x 1 m x 1 m
BLOCK_M = 1.3
MIN_HEIGHT_M = 4.0           # a road this far above another one is a bridge
SPAN_MARGIN_M = 5.0          # the deck reaches this far beyond the lanes below
MAX_BLOCKS = 1500


def _along(line, step):
    """(x, y, z, ux, uy) every `step` metres of the line."""
    left = 0.0
    for a, b in zip(line, line[1:]):
        n = math.hypot(b[0] - a[0], b[1] - a[1])
        if n < 1e-6:
            continue
        s = left
        while s < n:
            f = s / n
            yield (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), (b[0] - a[0]) / n, (b[1] - a[1]) / n)
            s += step
        left = s - n


def _edge_gap(lines, x, y, ok):
    """Distance to the edge of the nearest lane whose height there is accepted by ok(z), or None."""
    best = None
    for ln in lines:
        for a, b in zip(ln["line"], ln["line"][1:]):
            ux, uy = b[0] - a[0], b[1] - a[1]
            n = ux * ux + uy * uy
            f = max(0.0, min(1.0, ((x - a[0]) * ux + (y - a[1]) * uy) / n)) if n > 0.0 else 0.0
            if not ok(a[2] + f * (b[2] - a[2])):
                continue
            d = math.hypot(x - a[0] - f * ux, y - a[1] - f * uy) - 0.5 * ln["width_m"]
            best = d if best is None or d < best else best
    return best


def plan_bridges(road_plan):
    """[(x, y, z of the block centre, heading deg, "deck" | "wall")] in the net frame."""
    lines = [ln for ln in (road_plan or {}).get("lane_lines") or [] if len(ln["line"][0]) > 2]
    zs = [p[2] for ln in lines for p in ln["line"]]
    if not zs or max(zs) - min(zs) < MIN_HEIGHT_M:
        return []
    side = float(road_plan.get("shoulder_m") or 0.0) if "barrier" in (road_plan.get("edge_left"), road_plan.get("edge_right")) \
        or "shoulder" in (road_plan.get("edge_left"), road_plan.get("edge_right")) else 0.0
    out, taken = [], set()

    def put(x, y, z, h, kind):
        key = (round(x / (0.7 * BLOCK_M)), round(y / (0.7 * BLOCK_M)), kind)
        if key not in taken:
            taken.add(key)
            out.append((x, y, z, h, kind))
    for ln in lines:
        half = 0.5 * ln["width_m"]
        for x, y, z, ux, uy in _along(ln["line"], BLOCK_M):
            below = _edge_gap(lines, x, y, lambda q: q < z - MIN_HEIGHT_M)
            if below is None or below > SPAN_MARGIN_M:
                continue
            h = math.degrees(math.atan2(uy, ux))
            reach = [half, half]                    # to the left and to the right of the lane centre
            for q, sign in enumerate((1.0, -1.0)):
                e = half + 0.8
                gap = _edge_gap(lines, x - uy * e * sign, y + ux * e * sign, lambda q_: abs(q_ - z) < 1.5)
                if gap is None or gap > 0.3:        # the outer lane: shoulder and wall follow
                    reach[q] = half + side
                    d = sign * (reach[q] + 0.5 * BLOCK_M)
                    put(x - uy * d, y + ux * d, z + 0.2, h, "wall")
            n = max(int(math.ceil((reach[0] + reach[1]) / BLOCK_M)), 1)
            for q in range(n):
                d = -reach[1] + (q + 0.5) * (reach[0] + reach[1]) / n
                put(x - uy * d, y + ux * d, z - 0.1 - 0.5 * BLOCK_M, h, "deck")
    return out


def spawn_bridges(world, bp_lib, road_plan, spawned_ids):
    """Place the blocks. Returns (placed, failed)."""
    blocks = plan_bridges(road_plan)
    if not blocks:
        return 0, 0
    import carla
    bps = [b for b in bp_lib.filter("static.prop.mesh") if b.has_attribute("mesh_path")]
    if not bps:
        return 0, len(blocks)
    bp = bps[0]
    bp.set_attribute("mesh_path", BLOCK_MESH)
    bp.set_attribute("scale", str(BLOCK_M))
    if bp.has_attribute("role_name"):
        bp.set_attribute("role_name", "bridge")
    placed = 0
    for x, y, z, h, _ in blocks[:MAX_BLOCKS]:
        p = world.try_spawn_actor(bp, carla.Transform(carla.Location(x, -y, z), carla.Rotation(yaw=-h)))
        if p is not None:
            placed += 1
            spawned_ids.append(p.id)
    return placed, len(blocks) - placed
