"""
Corner case: read the scene spec and work out WHAT happens, without placing anything on a map.

Timing is solved analytically later (imprint stage): the event actor reaches the conflict point at the event time
(collision: with the ego car, near miss: about a second later).
"""
from agents.stages.stage2_corner_case.constants import S_START

CASE_VERSION = 1


def analyse_corner_case(spec):
    """What happens, independent of any map: actor spacing, the event actors, third-party flags, timing."""
    ego = spec["ego"]
    event = spec["event"]
    v_e = ego["speed_kmh"] / 3.6
    actors = spec["actors"]
    # several actors given at (almost) the same place would overlap: keep a spacing of 9 m within the same lane and direction
    groups = {}
    for a in actors:                                   # an actor beside/merging occupies its lane at the ego position
        if a["relation"] == "beside" or a["behavior"] == "cutting_in":
            groups[("ahead", "right" if a["lane"] == "right" else "left")] = 1.0
    for a in sorted(actors, key=lambda a: a["distance_m"]):
        key = (a["relation"], a["lane"])
        if a["relation"] in ("ahead", "behind", "oncoming"):
            last = groups.get(key)
            # Stopped adjacent-lane intersection queues sit bumper-to-bumper (~6.3 m center-to-center) rather than 9 m apart
            min_sp_a = 6.3 if (spec["road"]["type"] == "crossroad" and a.get("behavior") == "stopped" and a.get("lane") != "same") else 9.0
            if last is not None and a["distance_m"] < last + min_sp_a:
                a["distance_m"] = last + min_sp_a
            groups[key] = a["distance_m"]
    ev_actor = next((a for a in actors if a["id"] == event.get("actor_id")), None) if event["type"] != "none" else None
    ev2 = next((a for a in actors if a["id"] == event.get("actor2_id")), None) if ev_actor is not None else None
    third_party = ev_actor is not None and ev2 is not None and ev2 is not ev_actor
    straight_tp_cross = (
        third_party
        and spec["road"]["type"] == "straight"
        and ev_actor["relation"] in ("cross_left", "cross_right")
        and ev2["relation"] in ("behind", "beside")
    )
    straight_tp_ltap = (
        straight_tp_cross
        and not spec["road"].get("one_way", False)
        and ev_actor["relation"] == "cross_left"
        and ev_actor.get("behavior") == "turning_left"
    )
    crossroad_tp_straight = (
        third_party
        and spec["road"]["type"] == "crossroad"
        and ev_actor["relation"] in ("cross_left", "cross_right")
        and ev2["relation"] in ("behind", "beside")
    )
    agg_dt = float(event["aggressor_time_offset_s"]) if event.get("aggressor_time_offset_s") is not None else None
    agg_long_m = float(event["aggressor_long_offset_m"]) if event.get("aggressor_long_offset_m") is not None else None
    t_shift = float(event.get("time_shift_s") or 0.0)
    t_ev_meas = ((ev_actor.get("measured") or {}).get("t_event_s")) if (ev_actor is not None and not third_party) else None
    if t_ev_meas is not None:
        T = min(max(float(t_ev_meas), 3.0), 12.0)
    else:
        T = min(max(event["time_s"], 3.0), 8.0) if ev_actor is not None else 6.0       # simulated time of the event
    if spec.get("ego_s_start") is not None:
        s_ego0_est = float(spec["ego_s_start"])
    elif straight_tp_cross:
        v_c2_est = max(ev2["speed_kmh"] / 3.6, 1.0)
        if straight_tp_ltap:
            t_c2_need = 6.2 + max(t_shift, 0.0) + max(-(agg_dt or 0.0), 0.0)
            s_ego0_est = max(65.0, round(v_c2_est * t_c2_need + 12.0, 1))
        elif agg_dt is not None or abs(t_shift) > 1e-6:
            t_c2_need = 3.2 + max(t_shift, 0.0) + max(-(agg_dt or 0.0), 0.0)
            s_ego0_est = max(65.0, round(v_c2_est * t_c2_need + 10.0, 1))
        else:
            s_ego0_est = 65.0
    elif agg_long_m is not None and agg_long_m < -5.0:
        s_ego0_est = max(S_START, round(abs(agg_long_m) + 10.0, 1))
    else:
        s_ego0_est = S_START
    if third_party and not straight_tp_cross and not crossroad_tp_straight:
        # the crash is between two other road users: they meet in a junction while the ego car passes by
        ev_actor.update({"relation": "cross_left", "behavior": "driving", "type": ev_actor["type"] if ev_actor["type"] != "pedestrian" else "car"})
        ev2.update({"relation": "cross_right", "behavior": "turning_left", "type": ev2["type"] if ev2["type"] != "pedestrian" else "car"})
    return {
        "version": CASE_VERSION,
        "spec": spec,
        "ego_speed_ms": v_e,
        "event_actor_id": ev_actor["id"] if ev_actor is not None else None,
        "event_actor2_id": ev2["id"] if ev2 is not None else None,
        "third_party": third_party,
        "needs_junction": bool(third_party and not straight_tp_cross and not crossroad_tp_straight),
        "straight_tp_cross": straight_tp_cross,
        "straight_tp_ltap": straight_tp_ltap,
        "crossroad_tp_straight": crossroad_tp_straight,
        "aggressor_time_offset_s": agg_dt,
        "aggressor_long_offset_m": agg_long_m,
        "time_shift_s": t_shift,
        "event_time_s": T,
        "ego_start_s": s_ego0_est,
    }
