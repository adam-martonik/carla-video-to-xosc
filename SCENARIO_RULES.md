# Scenario Generation & Simulation Rules

These rules are mandatory invariants for the `carla-video-to-xosc` pipeline (`agents/stages/`, `agents/vehicle_tracks.py`, `agents/local_pipeline/`, `agents/scene_builder/`, `agents/map_builder.py`, `agents/scenery_builder.py`, `agents/motion_runner/`, `agents/carla_env.py`, and `agents/scenario_check.py`).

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

## 5. No GPS
- **Never use GPS**: No stage may read, estimate or use GPS coordinates, whether from a dashcam overlay, video metadata or any other source.
- **No location lookups**: Do NOT identify the real place or fetch its road from a map service (e.g. OpenStreetMap). Road geometry comes from what is visible in the video, or from a map the user supplies for stage 3.
- **Overlay speed is allowed**: The speed printed in the overlay may be read. GPS digits next to it must be discarded.

## 6. Sequential and Independent Stages
- **Sequential**: The stages in `agents/stages/` run in one fixed order: perception, corner case, map, imprint, simulation. A stage MUST NOT need the output of a later stage, and each stage can be run on its own once its input files exist.
- **Independent**: A stage MUST NOT import code from another stage or from the repository outside its own folder. A code change in one stage must not require a change in another.
- **Files are the only contract**: Stages exchange data only through the files described in `agents/stages/README.md`. If a file format has to change, update its writer, its readers and that README together.
- **Imprinting stays its own stage**: Placing the corner case onto the map MUST remain separate from generating the map, so that other maps can be used.
- `tests/test_stage_independence.py` checks independence and must pass.

## 7. No Assumptions About the Corner Case
- **Evidence only**: Everything the pipeline states about the corner case MUST come from evidence in the video (or from a scene description the user supplies). What the evidence does not show is recorded as `unknown`, never filled in with a likely value.
- **No assumed crash**: Do NOT assume that a collision happens. A near miss, a miss and no event at all are equally valid results.
- **No assumed aggressor**: Do NOT assume that there is an aggressor, which vehicle it is, or that the camera car is involved.
- **No default crash type**: Do NOT fall back to a type of crash (cut-in, rear-end, crossing, ...) or to typical impact zones when the type is unclear.
- **No bending to fit**: Do NOT change the road, the actors or their manoeuvres so that the scene fits a known type of corner case.
