# Scenario Generation & Simulation Rules

These rules are mandatory invariants for the `carla-video-to-xosc` pipeline (`agents/vehicle_tracks.py`, `agents/local_pipeline.py`, `agents/scene_builder.py`, `agents/map_builder.py`, `agents/scenery_builder.py`, `agents/motion_runner.py`, `agents/carla_env.py`, and `agents/scenario_check.py`).

## 1. Spawn at `t = 0` with Full-Scenario Decided Paths
- **Begin-of-simulation spawning only**: Every vehicle in a scenario MUST be spawned at `t = 0.0`. Mid-simulation spawning (`spawn_at_s > 0` / `pending_spawns`) is forbidden.
- **Full-duration trajectories**: Every moving vehicle MUST have a decided, continuous path covering the entire simulation window `[0.0, duration_s + 3.0]` (never abruptly vanishing/despawning mid-road while the scenario is running).
- **Back-extrapolation or clean drop**: A vehicle first observed at `t > 0` must be back-extrapolated along its valid lane (including parent lanes before a highway fork) or arm entry to a physically plausible, conflict-free `t = 0.0` pose. If no valid `t = 0.0` placement exists on the road network, drop the track cleanly rather than spawning it mid-simulation.

## 2. Zero Unintended Vehicle / Path Intersections
- **No ghosting or unintended crashes**: Non-colliding vehicles MUST NOT intersect, overlap, or pass through each other (or through static/ego/event actors) at any timestamp `t in [0, T_end]`.
- **Expected collision exception only**: Only the designated expected collision pair (when `event.type == "collision"`) may intersect.
- **Global spatio-temporal verification**:
  - Lateral paths (including lane-change smoothing and gore guards) must be finalized *before* longitudinal headway enforcement.
  - Multi-agent headway must resolve dynamically at every timestep (never single-pass initial-`s` sorting) and block/defer unsafe merges into occupied lanes.
  - A global 2D Oriented Bounding Box (SAT) deconfliction pass must verify all actor pairs across `[0, T_end]` (respecting elevation separation `|dz| >= 2.5 m` on elevated flyovers/ramps), resolving or removing any conflicting non-event trajectory before writing the motion plan.
  - `scenario_check.evaluate()` must reject runs with unintended vehicle-to-vehicle contacts or non-expected-pair overlaps.

## 3. Strict Vehicle Count Fidelity (No Accidental Extra Vehicles)
- **No duplicate cars from tracking artifacts**: Do not accidentally create more cars than exist in the video due to cars changing lanes behind/beside the camera, brief occlusions behind other vehicles, or tracker ID-switches.
  - Split ID-switch segments must receive unique segment identifiers so one detection/track can never appear in two output vehicles.
  - Stitch lane-changing and briefly occluded tracklets using kinematics + class compatibility + appearance similarity, and suppress temporally overlapping spatial duplicates and behind-camera exit/re-entry duplicates.
- **No double-spawning across actor lists**: Crash actors (`c1`, `c2`) and grounded occluder/lead actors (`b*`) must always be excluded from `replay` (via both canonical and raw track IDs as well as spatio-temporal overlap).
- **No phantom nudging or synthetic filler traffic**: Never teleport-nudge an overlapping duplicate track into a phantom car, never fabricate synthetic branch cruisers (`br1`/`br2`), and never add synthetic `traffic` filler cars on top of measured `replay` vehicles.

## 4. Surroundings = Road Geometry Only
- **Focus exclusively on drivable road geometry**:
  - Accurate lane counts, lane-count transitions (drops/additions), and diverging forks/flyovers.
  - Measured lane widths, road shape and smooth curvature transitions, elevation and vertical grade profiles (correctly oriented across two-way carriageways and composed with fork ramps), shoulders, physical roadside barriers/guardrails, and intersection layout.
- **No decorative scenery**: Do NOT spawn decorative buildings, cities, trees, bushes, rocks, poles, fences, or off-road parked-lot props that do not change driving or perception dynamics.
- **Essential occlusion structures only**: A static non-vehicle structure (e.g., a building or wall) may be spawned **only** when explicitly designated as an essential sightline occluder for the scenario event AND verified via real UE5 `bounding_box` inspection in CARLA to stay strictly outside all drivable lanes, shoulders, fork branches, and intersection boxes (`>= 2.5 m` clearance).
