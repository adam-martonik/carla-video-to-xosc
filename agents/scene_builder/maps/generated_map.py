"""
Stage 6 - map: the generated road (today the only map source).

A map stage fills ctx.road (a RoadModel), ctx.lane_idx (ego lane), ctx.has_straight_cross, ctx.shoulder_m and
writes <scene>.net.xml. A custom map would be another class with the same build(ctx) method.
"""
from agents.scene_builder.constants import SHOULDER_M
from agents.scene_builder.kinematics import _ego_travel
from agents.scene_builder.maps.generated import Road, _required_road_length, _road_with_profile
from agents.scene_builder.maps.net_export import write_net


class GeneratedMap:
    """Straight road (optionally curved / with lane profile and fork) or a 4-way crossroad, sized for the case."""

    def build(self, ctx):
        """Create the road for the corner case, write the .net.xml (netconvert may shift the road frame)."""
        actors = ctx.actors
        crossroad_tp_straight = ctx.case.crossroad_tp_straight
        ego = ctx.case.ego
        ev2 = ctx.case.ev2
        ev_actor = ctx.case.ev_actor
        has_straight_cross = ctx.has_straight_cross
        notes = ctx.notes
        out_dir = ctx.out_dir
        road = ctx.road
        s_ego0_est = ctx.case.s_ego0_est
        scene_id = ctx.scene_id
        spec = ctx.spec
        straight_tp_cross = ctx.case.straight_tp_cross
        T = ctx.case.T
        third_party = ctx.case.third_party
        v_e = ctx.case.v_e

        min_len = _required_road_length(spec, s_ego0_est, v_e, T)
        lw_spec = spec["road"].get("lane_width_m")
        road = Road(spec["road"]["type"], spec["road"]["lanes_per_direction"], spec["road"].get("centerline"), spec["road"].get("one_way", False), min_length=min_len, lane_width=lw_spec)
        lane_idx = 0 if ego["lane"] == "right" or road.L == 1 else road.L - 1
        if (straight_tp_cross or crossroad_tp_straight) and road.L < 2:
            road = Road(spec["road"]["type"], 2, spec["road"].get("centerline"), spec["road"].get("one_way", False), min_length=min_len, lane_width=lw_spec)
            lane_idx = 0 if ego["lane"] == "right" else road.L - 1
        if road.kind == "straight" and spec["road"].get("lane_profile") and not (third_party and not straight_tp_cross):
            s_ego0 = s_ego0_est
            ego_trav_est = _ego_travel({"mode": "static" if ego["behavior"] == "stopped" else "drive",
                                        "speed_profile": ego.get("speed_profile")}, v_e)(T)
            road, lane_idx, pnote = _road_with_profile(spec, road, s_ego0, ego_trav_est, ev_actor, min_length=min_len)
            notes.append(pnote)
        if third_party and not straight_tp_cross and not crossroad_tp_straight:
            # the crash is between two other road users: they meet in the junction while the ego car passes by
            if spec["road"]["type"] == "straight":
                notes.append("third-party crash needs a junction: road changed to crossroad")
                road = Road("crossroad", spec["road"]["lanes_per_direction"], lane_width=lw_spec)
            ev_actor.update({"relation": "cross_left", "behavior": "driving", "type": ev_actor["type"] if ev_actor["type"] != "pedestrian" else "car"})
            ev2.update({"relation": "cross_right", "behavior": "turning_left", "type": ev2["type"] if ev2["type"] != "pedestrian" else "car"})
        has_straight_cross = (road.kind == "straight" and (straight_tp_cross or (not third_party and any(
            a["relation"] in ("cross_left", "cross_right") and a["type"] != "pedestrian" for a in actors))))
        shoulder_m = 6.0 if has_straight_cross else SHOULDER_M
        net = write_net(road, out_dir, scene_id, spec["road"]["traffic_signals"])      # first: netconvert may shift the road frame
        ctx.has_straight_cross = has_straight_cross
        ctx.lane_idx = lane_idx
        ctx.road = road
        ctx.shoulder_m = shoulder_m
