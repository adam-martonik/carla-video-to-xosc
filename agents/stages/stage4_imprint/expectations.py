"""
Helper of the implant step: the expected outcome (collision / near miss / miss) for the event actor.
"""

def event_expectation(ctx, a, vid, spec_p):
    """What the check expects between the ego car and the event actor."""
    event = ctx.case.event
    expect = ctx.expect
    idmap = ctx.idmap
    stop_behaviours = ctx.stop_behaviours
    T = ctx.case.T
    t_ego_conflict = ctx.t_ego_conflict
    third_party = ctx.case.third_party

    pair = ["v1", vid]
    side = a["relation"] in ("cross_left", "cross_right")
    turns = a["relation"] == "oncoming" and a["behavior"] in ("turning_left", "turning_right")
    use_conflict = not stop_behaviours and not third_party and (side or turns) and a["type"] != "pedestrian"
    wide = ctx.junction is None or a["relation"] in ("ahead", "behind")
    t_exp = t_ego_conflict if use_conflict else T
    if event["type"] == "collision":
        expect = {"type": "collision", "actors": pair, "time_s": round(t_exp, 2), "window_s": 1.5,
                  "contact": "side" if (spec_p or {}).get("intercept") else "any"}
        cp_raw = event.get("contact_parts")
        if isinstance(cp_raw, dict):
            mapped = {}
            for k_cp, v_cp in cp_raw.items():
                mk = "v1" if k_cp in ("ego", "v1") else idmap.get(k_cp)
                if mk in pair:
                    mapped[mk] = v_cp
            if mapped:
                expect["contact_parts"] = mapped
    elif event["type"] == "near_miss":
        expect = {"type": "near_miss", "actors": pair, "time_s": round(t_exp, 2), "window_s": 1.5, "contact": "any",
                  "max_dist_m": 8.0 if wide else 6.0}
    elif event["type"] == "miss":
        expect = {"type": "miss", "actors": pair, "time_s": round(t_exp, 2), "window_s": 1.5, "contact": "any"}
    ctx.expect = expect
