"""
The 11 pipeline stages, each in its own package:

  stage01_video_analysis       Video analysis (ego motion, tracking, crash moment, HUD speed, road probes)
  stage02_crash_analysis       Crash analysis (3D tracker, crash window, contact parts, vehicle types)
  stage03_road_interpretation  Road interpretation (curve, lane profile, forks, environment)
  stage04_actor_interpretation Actor interpretation -> scene spec
  stage05_corner_case          Corner case (what happens, independent of any map) -> CornerCase
  stage06_map                  Map (road geometry + .net.xml); GeneratedMap today, custom maps via RoadModel
  stage07_implant              Implant the corner case onto the map (ego, actors, expectations)
  stage08_background           Background traffic (measured replay + 2D deconfliction)
  stage09_output               Output (_scene_obj.txt, _motion.json, _spec.json)
  stage10_simulation           Simulation in CARLA (SimSession: setup / simulate / finish)
  stage11_check_export         Check & export (CARLA check loop, variants, OpenSCENARIO export, report)
"""
