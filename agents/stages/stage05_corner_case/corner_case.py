"""
Stage 5 - corner case: read the scene spec and work out WHAT happens, without placing anything on a map.

Output: ctx.case (CornerCase) and ctx.actors. Timing is solved analytically later (stage 7): the event actor
reaches the conflict point at the event time (collision: with the ego car, near miss: about a second later).
"""
from agents.stages.common.constants import S_START
from agents.stages.common.context import CornerCase


def analyse_corner_case(ctx):
    """Stage 5: what happens, independent of any map: actor spacing, the event actors, third-party flags, timing."""
    spec = ctx.spec

    notes = []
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
    ctx.notes = notes
    ctx.actors = actors
    ctx.case = CornerCase(
        ego=ego,
        event=event,
        v_e=v_e,
        ev_actor=ev_actor,
        ev2=ev2,
        third_party=third_party,
        straight_tp_cross=straight_tp_cross,
        straight_tp_ltap=straight_tp_ltap,
        crossroad_tp_straight=crossroad_tp_straight,
        agg_dt=agg_dt,
        agg_long_m=agg_long_m,
        t_shift=t_shift,
        T=T,
        s_ego0_est=s_ego0_est,
    )
