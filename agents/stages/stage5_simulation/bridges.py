"""
Bridges. CARLA draws only the top of a road, so from below a bridge could not be seen at all. Where a road runs over another one it
gets a deck and a wall on both sides here, made of plain blocks, and at both ends of the deck an abutment that stands on the ground and
reaches into the earth CARLA heaps up under the rest of that road. Which roads those are follows from the heights in road_plan.lane_lines;
nothing has to be marked as a bridge. Only where a bridge was seen to go on over ground on which no road was built does the plan say so
(road_plan.open_spans): the deck then goes on as well, on piers, and roadside.open_below has CARLA heap up no earth there.
"""
import math

BLOCK_MESH = "/Engine/BasicShapes/Cube.Cube"        # 1 m x 1 m x 1 m
BLOCK_M = 1.3
MIN_HEIGHT_M = 4.0           # a road this far above another one is a bridge
SPAN_MARGIN_M = 5.0          # the deck reaches this far beyond the lanes below
MAX_BLOCKS = 3000
PIER_EVERY_M = 22.0          # under an open span
ABUTMENT_ROWS = 2            # blocks as high as the bridge, one behind the other: CARLA's slope begins somewhere behind the first one
IN_GROUND_M = 0.3            # an abutment begins this far under the lanes below
PIER_CLEAR_M = 1.0           # between a lane and the pier at the end of a road that just stops beside it
PIER_REACH_M = 12.0          # ... which is looked for this far beyond that end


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


def _ground(lines, x, y, top):
    """Height of the nearest lane below `top`, where the ground is."""
    best = None
    for ln in lines:
        for a, b in zip(ln["line"], ln["line"][1:]):
            ux, uy = b[0] - a[0], b[1] - a[1]
            n = ux * ux + uy * uy
            f = max(0.0, min(1.0, ((x - a[0]) * ux + (y - a[1]) * uy) / n)) if n > 0.0 else 0.0
            z = a[2] + f * (b[2] - a[2])
            d = math.hypot(x - a[0] - f * ux, y - a[1] - f * uy)
            if z < top and (best is None or d < best[0]):
                best = (d, z)
    return best[1]


def plan_bridges(road_plan):
    """[(x, y, z of the block centre, heading deg, "deck" | "wall" | "abutment" | "pier", edge length m)] in the net frame."""
    lines = [ln for ln in (road_plan or {}).get("lane_lines") or [] if len(ln["line"][0]) > 2]
    zs = [p[2] for ln in lines for p in ln["line"]]
    if not zs or max(zs) - min(zs) < MIN_HEIGHT_M:
        return []
    side = float(road_plan.get("shoulder_m") or 0.0) if "barrier" in (road_plan.get("edge_left"), road_plan.get("edge_right")) \
        or "shoulder" in (road_plan.get("edge_left"), road_plan.get("edge_right")) else 0.0
    out, taken = [], set()

    def put(x, y, z, h, kind, size=BLOCK_M):
        key = (round(x / (0.7 * size)), round(y / (0.7 * size)), round(z / (0.7 * size)), kind)
        if key not in taken:
            taken.add(key)
            out.append((x, y, z, h, kind, size))

    def low(x, y, z):
        """Distance to the edge of the nearest lane this far below."""
        return _edge_gap(lines, x, y, lambda q: q < z - MIN_HEIGHT_M)

    def widths(ln, x, y, z, ux, uy):
        """How far the road reaches to the left and to the right of this lane's centre, and whether it ends there: (reach, outer)."""
        half = 0.5 * ln["width_m"]
        reach, outer = [half, half], [False, False]
        for q, sign in enumerate((1.0, -1.0)):
            e = half + 0.8
            gap = _edge_gap(lines, x - uy * e * sign, y + ux * e * sign, lambda q_: abs(q_ - z) < 1.5)
            if gap is None or gap > 0.3:            # the outer lane: shoulder and wall follow
                reach[q], outer[q] = half + side, True
        return reach, outer

    def across(x, y, z, ux, uy, reach, outer, walls=True, deck=True):
        h = math.degrees(math.atan2(uy, ux))
        for q, sign in enumerate((1.0, -1.0)):
            if outer[q] and walls:
                d = sign * (reach[q] + 0.5 * BLOCK_M)
                wx, wy = x - uy * d, y + ux * d
                gap = _edge_gap(lines, wx, wy, lambda q_: abs(q_ - z) < 2.0)
                if gap is None or gap >= 0.5 * BLOCK_M:             # not across a road that the bridge leads into
                    put(wx, wy, z + 0.2, h, "wall")
        n = max(int(math.ceil((reach[0] + reach[1]) / BLOCK_M)), 1) if deck else 0
        for q in range(n):
            d = -reach[1] + (q + 0.5) * (reach[0] + reach[1]) / n
            put(x - uy * d, y + ux * d, z - 0.1 - 0.5 * BLOCK_M, h, "deck")

    def abutment(x, y, z, ux, uy, reach, outer):
        """Rows of blocks from the ground up to the road, from (x, y) on in the direction (ux, uy) away from the lanes below."""
        top = z - 0.1
        size = top - _ground(lines, x, y, z - MIN_HEIGHT_M) + IN_GROUND_M
        right, left = (reach[q] + (BLOCK_M if outer[q] else 0.0) for q in (1, 0))       # under the walls too
        n = max(int(math.ceil((right + left) / size)), 1)
        for row in range(ABUTMENT_ROWS):
            a = (row + 0.5) * size
            bx, by = x + ux * a, y + uy * a
            for q in range(n):
                d = 0.5 * (left - right) if n == 1 else -right + 0.5 * size + q * (right + left - size) / (n - 1)
                px, py = bx - uy * d, by + ux * d
                gap = low(px, py, z)
                if gap is None or gap >= 0.5 * size + PIER_CLEAR_M:     # never on another road
                    put(px, py, top - 0.5 * size, math.degrees(math.atan2(uy, ux)), "abutment", size)

    def pier(x, y, z, ux, uy, reach, outer):
        """The road just stops at (x, y), above or beside lanes: the deck goes on in the direction (ux, uy) to the first place with room for
        a wall of blocks down to the ground."""
        ground = _ground(lines, x, y, z - MIN_HEIGHT_M)
        for i in range(int(PIER_REACH_M / 0.5) + 1):
            px, py = x + ux * 0.5 * i, y + uy * 0.5 * i
            n = max(int(math.ceil((reach[0] + reach[1]) / BLOCK_M)), 1)
            row = [-reach[1] + (q + 0.5) * (reach[0] + reach[1]) / n for q in range(n)]
            if any((low(px - uy * d, py + ux * d, z) or 0.0) < 0.5 * BLOCK_M + PIER_CLEAR_M for d in row):
                continue
            for q in range(int(math.ceil(0.5 * i / BLOCK_M)) + 1):
                a = min(q * BLOCK_M, 0.5 * i)
                across(x + ux * a, y + uy * a, z, ux, uy, reach, outer)
            h = math.degrees(math.atan2(uy, ux))
            zc = z - 0.1 - 1.5 * BLOCK_M
            while zc + 0.5 * BLOCK_M > ground - IN_GROUND_M:
                for d in row:
                    put(px - uy * d, py + ux * d, zc, h, "pier")
                zc -= BLOCK_M
            return

    spans = (road_plan or {}).get("open_spans") or []

    def is_open(x, y, z):
        return any(abs(z - c) < 1.5 and math.hypot(x - a, y - b) <= sp["half_m"] for sp in spans for a, b, c in sp["line"])

    for sp in spans:
        half, since = sp["half_m"], 0.5 * PIER_EVERY_M
        for x, y, z, ux, uy in _along(sp["line"], BLOCK_M):
            since += BLOCK_M
            row = [(x - uy * d, y + ux * d) for d in (-0.6 * half, 0.6 * half)]
            if since < PIER_EVERY_M or any((low(px, py, z) or 0.0) < 0.5 * BLOCK_M + PIER_CLEAR_M for px, py in row):
                continue
            since, zc = 0.0, z - 0.1 - 1.5 * BLOCK_M
            while zc + 0.5 * BLOCK_M > _ground(lines, x, y, z - MIN_HEIGHT_M) - IN_GROUND_M:
                for px, py in row:
                    put(px, py, zc, math.degrees(math.atan2(uy, ux)), "pier")
                zc -= BLOCK_M

    for ln in lines:
        pts = list(_along(ln["line"], BLOCK_M))
        gaps = [low(*p[:3]) for p in pts]
        span = [g is not None and (g <= SPAN_MARGIN_M or is_open(*p[:3])) for g, p in zip(gaps, pts)]
        for i, (x, y, z, ux, uy) in enumerate(pts):
            if not span[i]:
                continue
            reach, outer = widths(ln, x, y, z, ux, uy)
            across(x, y, z, ux, uy, reach, outer)
            for step in (-1, 1):
                j = i + step
                if 0 <= j < len(pts) and span[j]:
                    continue
                # the deck ends here: on an abutment where the road goes on, otherwise on a pier
                vx, vy = (ux, uy) if step > 0 else (-ux, -uy)
                r_, o_ = (reach, outer) if step > 0 else (reach[::-1], outer[::-1])
                if not 0 <= j < len(pts):
                    pier(x, y, z, vx, vy, r_, o_)
                    continue
                abutment(x + vx * 0.5 * BLOCK_M, y + vy * 0.5 * BLOCK_M, z, vx, vy, r_, o_)
                long = ABUTMENT_ROWS * (z - _ground(lines, x, y, z - MIN_HEIGHT_M))
                while 0 <= j < len(pts) and not span[j] and abs(j - i) * BLOCK_M <= long:
                    across(*pts[j], reach, outer, deck=False)
                    j += step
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
    if bp.has_attribute("role_name"):
        bp.set_attribute("role_name", "bridge")
    placed = 0
    for x, y, z, h, _, size in blocks[:MAX_BLOCKS]:
        bp.set_attribute("scale", str(round(size, 2)))
        p = world.try_spawn_actor(bp, carla.Transform(carla.Location(x, -y, z), carla.Rotation(yaw=-h)))
        if p is not None:
            placed += 1
            spawned_ids.append(p.id)
    return placed, len(blocks) - placed
