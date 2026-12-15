"""
Synthetic filler traffic (only used when the spec has no measured replay tracks, Rule 3).
"""
from agents.stages.stage4_imprint.constants import MAX_TRAFFIC, S_START, TRAFFIC_LANES, TRAFFIC_TYPES


# ----------------------------------------------------------------------------------------- measured traffic
def traffic_actors(traffic, ego_kmh, T, lane_idx, road, existing, s_ego0=S_START):
    """Extra, non-event vehicles from the per-lane counts measured in the video. Returns (actors, notes).
    Vehicles in front are placed far enough ahead that neither the ego car nor the cutting car reaches them before the event
    has finished (T + 3 s), even when they are slower than the ego car."""
    notes, out = [], []
    n = {k: int(max(0, traffic.get(k, 0))) for k in TRAFFIC_LANES}
    has_cross = any(a["relation"] in ("cross_left", "cross_right") for a in existing)
    if has_cross:
        n["oncoming"] = 0
    while sum(n.values()) > MAX_TRAFFIC:
        n[max(TRAFFIC_LANES, key=lambda k: n[k])] -= 1
    v_e = ego_kmh / 3.6
    v_t_kmh = max(ego_kmh + float(traffic.get("rel_speed_kmh", 0.0)), 0.0)
    base = max(v_e - v_t_kmh / 3.6, 0.0) * (T + 3.0) + 25.0
    if has_cross:
        base = max(base, v_e * T + 35.0)
    room = road.end_s - s_ego0
    taken = {}
    for a in existing:
        taken.setdefault((a["relation"], a["lane"]), []).append(a["distance_m"])
        if a["relation"] == "beside" or a["behavior"] == "cutting_in":
            taken.setdefault(("ahead", "right" if a["lane"] == "right" else "left"), []).append(1.0)

    def add(relation, lane, d0, speed_kmh):
        d = d0
        while any(abs(d - x) < 9.0 for x in taken.get((relation, lane), [])):
            d += 9.0
        if relation == "ahead" and d > room:
            notes.append("traffic: a vehicle in the %s lane would stand beyond the end of the road, dropped" % lane)
            return
        taken.setdefault((relation, lane), []).append(d)
        out.append({"id": "t%d" % (len(out) + 1), "type": TRAFFIC_TYPES[len(out) % len(TRAFFIC_TYPES)], "relation": relation, "lane": lane,
                    "distance_m": d, "speed_kmh": speed_kmh, "behavior": "driving", "color": None})

    for i in range(n["ego_lane_ahead"]):
        add("ahead", "same", base + 12.0 * i, v_t_kmh)
    if n["left_lane"]:
        if not road.has_lane(s_ego0, lane_idx + 1):
            notes.append("traffic: the ego car is in the left-most lane, no left lane for %d vehicle(s)" % n["left_lane"])
        else:
            for i in range(n["left_lane"]):
                add("ahead", "left", base + 12.0 * i, v_t_kmh)
    if n["right_lane"]:
        if not road.has_lane(s_ego0, lane_idx - 1):
            notes.append("traffic: the ego car is in the right-most lane, no right lane for %d vehicle(s)" % n["right_lane"])
        else:
            for i in range(n["right_lane"]):
                add("ahead", "right", base + 12.0 * i, v_t_kmh)
    for i in range(n["oncoming"]):
        add("oncoming", "left" if (road.Lw > 1 and i % 2) else "same", 20.0 + 15.0 * i, 40.0)
    return out, notes


def junction_traffic_actors(traffic, ego_kmh, lane_idx, road, existing, s_ego, j):
    """Extra non-event vehicles at a junction: adjacent lanes queue at the stop line; ego-lane traffic drives beyond the junction."""
    notes, out = [], []
    n = {k: int(max(0, traffic.get(k, 0))) for k in TRAFFIC_LANES}
    while sum(n.values()) > MAX_TRAFFIC:
        n[max(TRAFFIC_LANES, key=lambda k: n[k])] -= 1
    taken = {}
    for a in existing:
        if a["relation"] in ("ahead", "oncoming"):
            taken.setdefault((a["relation"], a["lane"]), []).append(s_ego + a["distance_m"])

    def add_at(relation, lane, y0, speed_kmh, behavior, max_s):
        y = y0
        while any(abs(y - x) < 8.5 for x in taken.get((relation, lane), [])):
            y += 9.0
        if y > max_s:
            return
        taken.setdefault((relation, lane), []).append(y)
        out.append({"id": "t%d" % (len(out) + 1), "type": TRAFFIC_TYPES[len(out) % len(TRAFFIC_TYPES)],
                    "relation": relation, "lane": lane, "distance_m": round(y - s_ego, 2),
                    "speed_kmh": speed_kmh, "behavior": behavior, "color": None})

    s_stop = j["s0"] - 3.0
    s_far = j["s1"] + 20.0
    queue_types = ("suv", "car", "van", "car", "suv", "car")
    for i in range(n["ego_lane_ahead"]):
        add_at("ahead", "same", s_far + 12.0 * i, max(ego_kmh, 40.0), "driving", road.end_s)
    for key, adj_lane, ok, edge_name in (
        ("left_lane", "left", road.has_lane(s_ego, lane_idx + 1), "left-most"),
        ("right_lane", "right", road.has_lane(s_ego, lane_idx - 1), "right-most"),
    ):
        if not n[key]:
            continue
        if not ok:
            notes.append("traffic: the ego car is in the %s lane, no %s lane for %d vehicle(s)" % (edge_name, adj_lane, n[key]))
            continue
        for i in range(n[key]):
            s_slot = s_stop - 7.5 * i
            if s_slot >= s_ego + 3.0 and not any(abs(s_slot - x) < 7.0 for x in taken.get(("ahead", adj_lane), [])):
                taken.setdefault(("ahead", adj_lane), []).append(s_slot)
                out.append({"id": "t%d" % (len(out) + 1), "type": queue_types[i % len(queue_types)],
                            "relation": "ahead", "lane": adj_lane, "distance_m": round(s_slot - s_ego, 2),
                            "speed_kmh": 0.0, "behavior": "stopped", "color": None})
            else:
                add_at("ahead", adj_lane, s_far + 12.0 * i, max(ego_kmh, 35.0), "driving", road.end_s)
    for i in range(0 if road.one_way else n["oncoming"]):
        lane = "left" if (road.Lw > 1 and i % 2) else "same"
        add_at("oncoming", lane, j["s1"] + 8.0 + 10.0 * i, 0.0, "stopped", road.end_s)
    return out, notes
