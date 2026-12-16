# Pipeline stages

```
video -> 1 perception -> 2 corner case -> 3 map -> 4 imprint -> 5 simulation -> .xosc
```

| # | Folder | Reads | Writes |
|---|---|---|---|
| 1 | `stage1_perception` | the video | `<scene>_spec.json` |
| 2 | `stage2_corner_case` | `_spec.json` | `_case.json` |
| 3 | `stage3_map` | `_case.json` | `.net.xml`, `_map.json` |
| 4 | `stage4_imprint` | `_case.json`, `_map.json` | `_scene_obj.txt`, `_motion.json`, `_spec.json` (as built) |
| 5 | `stage5_simulation` | `.net.xml`, `_scene_obj.txt`, `_motion.json` | `_motion_result.json`, `_trajectories.json`, `_ready.json`, `.xosc` |

All files are in the `--out` folder and start with the scene id (`video_interpreter_0000_split` unless `--scene-id` is given).

```sh
python -m agents.stages.stage1_perception video.mp4 --out results/1
python -m agents.stages.stage2_corner_case --out results/1      # --spec my_spec.json: start here without a video
python -m agents.stages.stage3_map --out results/1
python -m agents.stages.stage4_imprint --out results/1
python -m agents.stages.stage5_simulation --out results/1       # needs CARLA
```

`python -m agents.local_pipeline` runs all five. It also does what takes more than one stage: the variants.
A road that CARLA rejects is an error; it is never replaced by another one.

## Rules

- A stage imports nothing from the repository outside its own folder. Helpers that two stages need exist in both
  (`road_frame.py`, `vehicle_types.py`, ...), so editing one stage never reaches another.
- The files below are the only contract. Any change inside a stage that keeps its files in this form needs no change elsewhere.
  If the form itself has to change, raise `version` in the writer and the reader.
- `tests/test_stage_independence.py` checks this: it also imports every stage with the other four absent.

## The road in `_spec.json`

There are no road types. `road` describes the road the ego car drives on (lanes, curve, lane profile, edges), and `road.features` lists
what joins, leaves or crosses it, in any number and combination. Nothing is built that is not listed.

| `kind` | Keys |
|---|---|
| `junction` | `arms` (the other roads), `through` (the ego road goes on behind it; `false` at the end of a T), `signals` |
| `roundabout` | the same, plus `radius_m` (inner edge) and `lanes` (in the ring) |
| `on_ramp`, `exit` | `side`, `lanes`, `length_m` (of the extra lane), `rise_m` (height of the far end) |
| `crossing_road` | a bridge: `angle_deg`, `height_m` (above the ego road; negative: the ego car is on the bridge), `lanes`, `lanes_opposite`, and `crosses`: `left` or `right` when it only crosses the road that runs on that side of the ego road (missing: it crosses the ego road) |

When the road splits, the section of `road.lane_profile` that begins there has `branch: {"side", "rise_m"}`: the lanes that **leave the
ego road**. If the ego car takes a ramp on the right, the highway is the `left` branch, and a ramp that climbs shows as a rising
`elevation_profile` with a negative `rise_m`. Oncoming lanes stay with the road on the left.

`ego.lane_changes: [{"at_m", "lanes"}]` lists the lanes the ego car changes to (+ = left); it is missing when the car keeps its lane.

- `at_m`: distance from where the ego car starts. `null`: not known, or the event happens there and fixes it.
- An arm is `{"angle_deg", "lanes", "lanes_opposite"}`: 0 is straight on, 90 left, -90 right; `lanes` lead to the junction, `lanes_opposite` away.
- `evidence`: `measured` (from the paths of other cars), `seen` (recognised, size estimated) or `unknown`.
- `replay[].path` is measured along the ego car's road. When it drives into a roundabout: along the road in front of it and straight on.
- `offset_m`, on a roundabout: how far its middle lies to the left of the ego road; on one of its arms: to the left of that road, looking away
  from the ring. Missing: the road points at the middle. `ego_exit_deg`: the arm the ego car takes.
- `assumed`, on a feature or an arm, names the sizes nothing in the video tells (`at_m`, `angle_deg`, `height_m`, `lanes`, `gap_m`): a usual value was used.
- `road.opposite: {"lanes", "gap_m"}`: a carriageway for the oncoming traffic, behind a wall on the left of a one-way road, `gap_m` from its lanes.
  Missing when no such road was seen.
- `duration_s` (not in `road`): how long a drive without an event is simulated.
- `road.unknown` lists what stayed unclear in the video and was not built, every size that was assumed, and doubts about the lane count.
- `road.graph` replaces all of this by a network written out by hand: `{"nodes": [{"id", "x", "y", "z"}], "roads": [{"id", "from", "to",
  "line", "lanes", "lanes_opposite"}], "ego_road"}` (`stage3_map/graph.py`).

Descriptions from before this form existed (`"type": "crossroad"`) are converted when they are read.

## The weather in `_spec.json`

`environment` is what the vision model sees in 3 frames of the drive. Each value is `unknown` when the model cannot tell, and all of them are
after an error.

| Key | Values |
|---|---|
| `time_of_day` | `day`, `dusk`, `night` (`dawn` only by hand: stage 1 calls both twilights `dusk`) |
| `weather` | what is in the air: `clear`, `cloudy`, `rain`, `storm`, `snow`, `fog` |
| `road_surface` | `dry`, `wet`, `snow`; independent of `weather`, so a road can be wet after the rain |
| `sun_direction` | optional: `high_noon`, `front_low`, `side`, `overcast_night` |

Stage 5 turns this into CARLA's weather parameters (`environment.py`): sun height from `time_of_day` and `sun_direction`; clouds, rain and fog
from `weather`; wetness and puddles from `road_surface`. `unknown` is simulated as a clear day. CARLA has no snow: it is shown as an overcast,
hazy day without rain. The `.xosc` does say `snow`, with a lower road friction.

## `_case.json`: what happens, independent of any map

`version` (2), `spec` (the scene description), `event_actor_id` / `event_actor2_id` (ids in `spec.actors`, or null), `third_party`
(the crash is between those two, not with the ego car), `ego_speed_ms`, `event_time_s`, `ego_start_s` (distance along the road where
the ego car starts), `aggressor_time_offset_s`, `aggressor_long_offset_m`, `time_shift_s`. It says nothing about the road the case needs.

## Your own map

```sh
python -m agents.stages.stage3_map --out results/1 --net my.net.xml      # or --xodr my.xodr; --ego-road <road id> to choose the road
```

The lanes are read from the file, so any map works: stage 4 looks for a way through it that has what the case needs and imprints the
case there.

## `_map.json`: the road as built

Coordinates are those of the SUMO net (x east, y north, z up, metres). Lanes are counted from the right, 0 = right-most.

| Key | Meaning |
|---|---|
| `version` | 2 |
| `lanes` | every lane: `{"id", "road", "index", "width_m", "line": [[x, y, z]], "from", "to", "ring", "next": [{"to", "turn", "via"}]}`. `via` is the line through the junction |
| `axis` | the way of the ego car, the line that distances `s` and offsets `d` are measured on: `centerline`, `length_m`, `end_s`, `lanes`, `lanes_opposite`, `lane_width_m`, `one_way`, `sections` (`[{"s0", "s1", "n", "m"}]`, `n` lanes, `m` lanes missing on the left), `split` and `branch_shape` (a measured fork), `roads`, `start_s` (null: stage 4 chooses), `bent` (the ego car turns off or drives round) |
| `junctions` | on that way: `{"id", "s0", "s1", "s", "signals", "crossing", "arms": [{"angle_deg", "in", "out"}]}`, `in` / `out` are lane ids |
| `ego_lane`, `shoulder_m` | lane the ego car starts in; paved shoulder |
| `road_plan` | for stage 5: centre line, shoulders, barriers, heights, junctions, `lane_lines`. Stage 4 only reads `edge_left`/`edge_right` (a crossing car starts on the road side of a wall) |
| `notes` | optional, shown in the report |

## `_motion.json`: `incomplete`

Roads and manoeuvres are never changed to make a crash possible. When the two vehicles cannot meet on the road that was seen, or no side
road was seen where a vehicle came from, the reason is listed in `incomplete` and shown in the report.
