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

`python -m agents.local_pipeline` runs all five. It also does what takes more than one stage: rebuilding a curved road that CARLA
rejects as a straight one, and the variants.

## Rules

- A stage imports nothing from the repository outside its own folder. Helpers that two stages need exist in both
  (`road_frame.py`, `vehicle_types.py`, ...), so editing one stage never reaches another.
- The files below are the only contract. Any change inside a stage that keeps its files in this form needs no change elsewhere.
  If the form itself has to change, raise `version` in the writer and the reader.
- `tests/test_stage_independence.py` checks this: it also imports every stage with the other four absent.

## `_case.json`: what happens, independent of any map

`version` (1), `spec` (the scene description), `event_actor_id` / `event_actor2_id` (ids in `spec.actors`, or null), `third_party`
(the crash is between those two, not with the ego car), `needs_junction`, `straight_tp_cross`, `straight_tp_ltap`,
`crossroad_tp_straight` (kinds of third-party crash), `ego_speed_ms`, `event_time_s`, `ego_start_s` (distance along the road where
the ego car starts), `aggressor_time_offset_s`, `aggressor_long_offset_m`, `time_shift_s`.

## `_map.json`: the road, and how to use your own

Skip stage 3 and put your own `<scene>_map.json` and `<scene>.net.xml` into the folder; stage 4 imprints the corner case on it.
From Python: `scene_builder.build(spec, out, scene_id, map_stage=my_function)`.

Coordinates are those of the SUMO net (x east, y north, metres). Lanes are counted from the right, 0 = right-most.

| Key | Meaning |
|---|---|
| `version` | 1 |
| `kind` | `"straight"` (any single road, also curved) or `"crossroad"` (4-way) |
| `lanes`, `lanes_opposite`, `lane_width_m`, `one_way` | `lanes` = the widest extent in the ego direction |
| `ego_lane` | lane the ego car starts in |
| `shoulder_m` | paved shoulder; crossing cars start and end on it |
| `centerline`, `length_m`, `end_s` | straight only: points of the line between the two directions, its length, last usable distance |
| `sections` | straight only: `[{"s0", "s1", "n", "m"}]`, `n` lanes from `s0` to `s1`, `m` lanes missing on the left; one entry if constant. A section where a branch leaves also has `"branch": {"side", "rise_m"}` |
| `split`, `branch_shape` | index of the section with the branch, or null; how it pulls away and climbs (`diverge_d_m`, `diverge_len_m`, `rise_start_m`, `rise_len_m`) |
| `center`, `half_junction_m` | crossroad only: centre and half size of the junction box |
| `road_plan` | handed to stage 5 unread: `centerline`, `lanes`, `one_way`, `shoulder_m`, `edge_left` / `edge_right`, barriers, elevation, ... |
| `notes` | optional, shown in the report |

The road has to be long enough for the case (`ego_start_s` plus the drive until the event and after it), and a case with
`needs_junction` needs a crossroad. Stage 4 does not check either.
