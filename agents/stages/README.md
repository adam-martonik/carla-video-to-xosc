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
| `crossing_road` | a bridge: `angle_deg`, `height_m` (above the ego road; negative: the ego car is on the bridge), `lanes`, `lanes_opposite`, and `crosses`: `left` or `right` when it only crosses the road that runs on that side of the ego road; `height_m` is then above that road, and where the ego road climbs to the same height near the bridge stage 3 lets the two meet; `reach_m`, when it was seen, is how far from the ego road the bridge ends on that side (missing: it crosses the ego road) |

When the road splits, the section of `road.lane_profile` that begins there has `branch: {"side", "rise_m"}`: the lanes that **leave the
ego road**. If the ego car takes a ramp on the right, the highway is the `left` branch, and a ramp that climbs shows as a rising
`elevation_profile` with a negative `rise_m`. Oncoming lanes stay with the road on the left.

`event.with` says who the other one is: `ego`, `vehicle` (then `actor_id` and `actor2_id` are two other vehicles) or `roadside` (`actor_id` hits
a barrier, alone). `event.type` is `none` when nothing happened, or when nothing that was followed explains what was seen. Stage 1 decides
this from what the model sees and from what the detections allow, and writes both to `event_evidence.json`. It is a report: no stage reads it.

`ego.lane_changes: [{"at_m", "lanes"}]` lists the lanes the ego car changes to (+ = left); it is missing when the car keeps its lane.

- `at_m`: distance from where the ego car starts. `null`: not known, or the event happens there and fixes it.
- An arm is `{"angle_deg", "lanes", "lanes_opposite"}`: 0 is straight on, 90 left, -90 right; `lanes` lead to the junction, `lanes_opposite` away.
- `evidence`: `measured` (from the paths of other cars), `seen` (recognised, size estimated) or `unknown`.
- `replay[].path` is measured along the ego car's road. When it drives into a roundabout: along the road in front of it and straight on.
- `actors[].measured.path` (crash vehicles) has the same form, `[[t, s, d]]`: seconds, metres along the road from where the ego car starts,
  metres left of the middle of its first lane. It is kept as it was measured, also on the grass, across lanes or backwards.
- `path_error_m` (in `actors[].measured` and `replay[]`): how far the path is from the single detections. Without it, stage 4 places the
  vehicle by its lane. `reversing: [[t0, t1]]`: when it drove backwards. `wrong_way` (`replay[]`): it drove against the traffic.
- `may_stand` (`replay[]`): `[[t, s_camera, s, d]]`, from where and where a vehicle was seen, when one fixed place explains all of it. Its
  direction is measured well, its distance is not, so the path of a standing car seems to move. Stage 4 lets it stand when it was seen on a
  side road of a junction and did not clearly drive along that road: in the lane towards the junction, where the lines of sight cross it.
- `track_ids` (in `actors[]`): every id the tracker gave this vehicle, in order of time.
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
| `road_plan` | for stage 5: centre line, shoulders, barriers, heights, junctions, `lane_lines`, `open_spans` (`[{"road", "half_m", "line"}]`: where a bridge goes on over open ground, so that stage 5 builds the deck on piers there and keeps the ground low). Stage 4 only reads `edge_left`/`edge_right` and `fork` (a crossing car starts on the road side of a wall, a measured path does not enter it by less than its own error, and a vehicle that hit the roadside hits one of them) |
| `notes` | optional, shown in the report |

## `_motion.json`: vehicles on their measured paths

- `agents.<id>.kinematic_track`: `[[t, x, y, heading_deg, speed]]`, every 0.2 s, in the coordinates of the net. The speed is negative while
  the vehicle reverses. Crash vehicles have one too; they are handed to the physics when they touch. Where a track crosses the line of a
  barrier, stage 5 leaves the barrier out. Vehicles drive these tracks like vehicles (`drivable.py`): the rear wheels roll, the front wheels
  steer, and the speed changes evenly. They stay as close to the measured points as that allows, a few centimetres around the event; from a
  contact on the track is the measured one. Where the contact would change or another vehicle be in the way, the track stays as measured and
  `notes` says so. Stage 5 takes a smooth curve through the rows, not straight lines.
- `agents.v1.timeline`: `[[t, m]]`, how far along the road the ego car is at every time. The other paths were measured from it, so stage 5
  keeps it there.
- A crash vehicle is moved by no more than the error of its measurement (so that it touches, and at the part that was seen to be hit), and
  `notes` says by how much. Among the places within that error it gets the one from which it touches when the event was seen.
- `agents.<id>.measured_until`: time up to which a crash vehicle was seen. After the contact stage 5 drives it on (with physics) to where it
  was measured until then; after that, and without the field, it brakes. Stage 5 does not shift vehicles in time or place until they collide when they are on a measured path.

- What nobody saw of a vehicle is a guess, and stage 4 picks one that agrees with what was seen: before its first detection it was not in the
  middle of the picture, and a crash vehicle that was first seen standing at the crash had braked hard. A vehicle that leaves the picture beside the
  lanes stops there, except next to a roundabout or junction, where it goes on to the nearest lane that leads its way. Where another
  one stands in front of it after it was last seen, it stops behind that one.

## Where the barriers stand

On an edge that is `barrier`: 0.3 m outside the paved shoulder. Between the ego road and a road that leaves it: 0.7 m beside the ego road, from where
the two are 3.2 m apart. Stage 5 puts them there, and stage 4 works with the same places (`MapRoad.barriers_at`).

## `_motion.json`: `expect` with a barrier

`{"type": "collision", "with": "roadside", "actors": [id], "time_s", "window_s", "at": [x, y]}`: one vehicle and no second one. It is the barrier that
its measured path reaches when the contact was seen; the path is moved by no more than its own error. Stage 5 leaves the barrier there, moves the
vehicle on along its path, and checks that the two bodies touch. Without `with`, `actors` are the two that touch.

## `_motion.json`: `incomplete`

Roads and manoeuvres are never changed to make a crash possible. When the two vehicles cannot meet on the road that was seen, or no side
road was seen where a vehicle came from, or the measured paths stay further apart than the measurement can be wrong, the reason is listed in `incomplete` and shown in the report.
