"""Simulation constants shared by the motion runner stages.

Moved verbatim from the former agents/motion_runner.py."""

DT = 0.05
MAX_CONTACTS = 200      # contacts kept in the result (all of them are counted in contacts_total)
LANE_WIDTH = 3.5
CAR_LENGTH = 4.8
OFF_ROAD_M = 3.5        # further than this beside its lane (the paved shoulder) a vehicle stands on the ground, not on the road

# Realistic Unreal static mesh candidates per detected roadside barrier style (CARLA 1.0).
# Never falls back to wooden construction sawhorses (SM_StreetBarrier).
BARRIER_MESH_CANDIDATES = {
    "jersey": (
        "/Game/Carla/Static/Wall/SM_BarrierCurb01.SM_BarrierCurb01",
        "/Game/Carla/Static/Wall/SM_WallBarrier.SM_WallBarrier",
        "/Game/Carla/Static/Dynamic/Construction/SM_ConcreteFence01.SM_ConcreteFence01",
        "/Game/Carla/Static/Static/Town_C/Props/SM_RoadBarrier02.SM_RoadBarrier02",
    ),
    "guardrail": (
        "/Game/Carla/Static/GuardRail/SM_Guardrail.SM_Guardrail",
        "/Game/Carla/Static/GuardRail/SM_Guardrail02.SM_Guardrail02",
        "/Game/Carla/Static/GuardRail/SM_GuardRail_high.SM_GuardRail_high",
        "/Game/Carla/Static/Wall/SM_BarrierCurb01.SM_BarrierCurb01",
    ),
    "none": (),
}
