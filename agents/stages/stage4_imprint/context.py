"""
State passed between the steps of the imprint stage.

CornerCase is the map-independent description of what happens (from <scene>_case.json). BuildContext adds the map
(from <scene>_map.json), the placed agents and their plans, and the background traffic.
"""
from dataclasses import dataclass, field
from typing import Any, Optional

DROP = object()          # returned by a placement helper when the actor does not fit and is left out


@dataclass
class CornerCase:
    ego: dict                       # the spec's ego entry
    event: dict                     # the spec's event entry
    v_e: float                      # ego speed, m/s
    ev_actor: Optional[dict]        # the actor the event is with (None: no event)
    ev2: Optional[dict]             # second actor of a crash between two other road users
    third_party: bool               # the crash is between ev_actor and ev2, not with the ego car
    straight_tp_cross: bool         # third party on a straight road: ev_actor crosses, ev2 drives along
    straight_tp_ltap: bool          # ... where ev_actor is an oncoming car turning left across the path
    crossroad_tp_straight: bool     # third party on a crossroad: ev_actor crosses, ev2 drives straight on
    agg_dt: Optional[float]         # aggressor time offset, s
    agg_long_m: Optional[float]     # aggressor longitudinal offset, m
    t_shift: float                  # event time shift, s
    T: float                        # simulated time of the event, s
    s_ego0_est: float               # road length the ego car needs before the event, m


@dataclass
class BuildContext:
    spec: dict
    out_dir: str
    scene_id: str
    notes: list = field(default_factory=list)
    case: Optional[CornerCase] = None
    actors: list = field(default_factory=list)        # actors to place (case actors + synthetic traffic)
    # the map
    road: Any = None                                  # a MapRoad (map_road.py)
    lane_idx: Optional[int] = None                    # ego lane
    road_plan: dict = field(default_factory=dict)     # passed on to the simulation unread
    shoulder_m: Optional[float] = None
    # implant
    agents: dict = field(default_factory=dict)        # id -> {type, x, y, heading}
    plan_agents: dict = field(default_factory=dict)   # id -> motion plan spec
    idmap: dict = field(default_factory=dict)         # spec actor id -> v<n>
    expect: Optional[dict] = None
    s_ego: Optional[float] = None
    ego_x: Optional[float] = None
    ego_start: Optional[tuple] = None
    conflict: Optional[tuple] = None
    plan_ego: Optional[dict] = None
    stop_behaviours: bool = False
    t_ego_conflict: Optional[float] = None
    tp_cross_s: Optional[float] = None
    tp_k2: Optional[int] = None
    tp_t_cross: Optional[float] = None
    tp_t_c2: Optional[float] = None
    tp_c1_delay: float = 0.0
    tp_ltap_sd: Optional[list] = None
    tp_ltap_prof: Optional[list] = None
    cr_tp_ay: Optional[float] = None
    cr_tp_px: Optional[float] = None
    cr_tp_t_c2: Optional[float] = None
    cr_tp_t_c1: Optional[float] = None
    n_cross: int = 0
    placed_bg_s: dict = field(default_factory=dict)
    placed_adj_y: dict = field(default_factory=dict)
    dashcam_resolved: Optional[list] = None
    # background
    dur_total_s: Optional[float] = None
