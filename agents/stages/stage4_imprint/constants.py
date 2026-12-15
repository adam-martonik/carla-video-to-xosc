"""
Constants of the imprint stage (lane width, ego start, replay spacing). The shape of the road comes from the map.
"""

W = 3.5                 # lane width
S_START = 15.0          # distance along a straight road where the ego car starts
CAR_LEN = 4.8
CHANGE_S = 3.0          # duration of a lane change
HALF_J = None           # set per road
TRAFFIC_TYPES = ("car", "suv", "car", "car", "van")
TRAFFIC_LANES = ("ego_lane_ahead", "left_lane", "right_lane", "oncoming")
MAX_TRAFFIC = 12
SHOULDER_M = 3.0
# ----------------------------------------------------------------------------------------- measured vehicles
REPLAY_GAP_M = 5.5           # a replayed vehicle is not spawned closer than this (centre to centre) to one already placed
CORRIDOR_HALF_D = 1.65       # a replayed vehicle closer than this across the road (< 0.5 lane width) ...
CORRIDOR_HALF_S = 6.0        # ... and this along it to where a crash vehicle will be is in its way
# ---------------------------------------------------------------------- global 2D OBB trajectory deconfliction
VEHICLE_HALF_WID = {
    "car": 0.95, "suv": 1.02, "pickup": 1.05, "van": 1.05, "minivan": 1.02,
    "truck": 1.25, "bus": 1.30, "motorcycle": 0.45, "bicycle": 0.40, "pedestrian": 0.40,
}
