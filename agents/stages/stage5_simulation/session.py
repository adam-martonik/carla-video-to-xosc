"""A single CARLA run of a motion plan, as an object with explicit phases.

SimSession holds everything the former 1270-line run_motion() function kept in local variables and closures:

  setup()    connect, load the map, clean up the previous run, spawn every actor at t = 0, statics, barriers,
             scenery, collision sensors, followers / controller, traffic signals, cameras and sensor rigs
  simulate() the fixed-step loop (while tick * DT < t_end + 3): triggers, background traffic and physics
             handover, followers, controller, walkers, cameras, contact bookkeeping
  finish()   collect the result dict and hold the final view for hold_sec

run() wraps setup/simulate/finish in the same try/finally as before: teardown() (writers, sensors, freezing actors,
asynchronous mode) runs once actors may exist, and write_outputs() (result JSON + trajectory export, which has its
own try) only runs after a clean finish. A custom map can later be loaded in setup() (see _open_world).
"""
import json
import math
import os
import time

from agents.stages.stage5_simulation.intercept import CutInConfig, CutInController
from agents.stages.stage5_simulation.road_frame import RoadFrame
from agents.stages.stage5_simulation.road_plan import crossings, lane_width, single_road
from agents.stages.stage5_simulation.vehicle_types import resolve_carla_blueprint
from agents.stages.stage5_simulation.xosc_export import TRAJ_SUFFIX, TrajectoryRecorder
from agents.stages.stage5_simulation.barriers import spawn_barriers
from agents.stages.stage5_simulation.bridges import spawn_bridges
from agents.stages.stage5_simulation.camera import _is_vehicle_actor, bgra_bytes_to_bgr, crash_focus_transform, dashcam_mount_transform, predict_dashcam_pose, resolve_dashcam_actors, should_use_first_person_spectator, smooth_camera_pose
from agents.stages.stage5_simulation.constants import CAR_LENGTH, DT, MAX_CONTACTS, OFF_ROAD_M
from agents.stages.stage5_simulation.contacts import BACK_S, SteeredWheels, _cleanup, back_on_track, contact_normal, detect_obb_contact, freeze_actors_for_exit, ground_height, imminent_kinematic_contact, release_kinematic_to_physics, sample_kinematic_track, track_velocity
from agents.stages.stage5_simulation.environment import _apply_vehicle_lights, compute_dynamic_light_state, weather_for
from agents.stages.stage5_simulation.followers import IDMBackgroundFollower, InterceptFollower, RouteFollower
from agents.stages.stage5_simulation.kinematics import _fork_disp, _has_delayed_start, _launch_velocity_vec, angular_rate_pyr, profile_speed, rel_in_frame, ttc
from agents.stages.stage5_simulation.routes import _RoutePoint, _to_carla, build_route, polyline_shift, read_objects, sanitize_straight_route


TEXTURES_S = 30.0         # time the textures of a new map get before a recording starts
_DRAWN = set()            # maps (world ids) that have had that time


class SimSession:
    """One motion-plan run in CARLA. Arguments are those of agents.motion_runner.run_motion()."""

    def __init__(self, out_dir, scene_id, load_map=True, hold_sec=5.0, host="localhost", port=2000, seed=0, record_video=None,
                 real_time=True, camera="chase", dashcam=False, dashcam_mode="colliders",
                 sensors=None, sensor_res=(320, 180), save_sensors=False, sensor_video=None,
                 control_mode="auto", control_actor=None, action_space="continuous", controller=None,
                 adversarial_cutter=False):
        self.out_dir = out_dir
        self.scene_id = scene_id
        self.load_map = load_map
        self.hold_sec = hold_sec
        self.host = host
        self.port = port
        self.seed = seed
        self.record_video = record_video
        self.real_time = real_time
        self.camera = camera
        self.dashcam = dashcam
        self.dashcam_mode = dashcam_mode
        self.sensor_res = sensor_res
        self.save_sensors = save_sensors
        self.sensor_video = sensor_video
        self.control_mode = control_mode
        self.control_actor = control_actor
        self.action_space = action_space
        self.controller = controller
        self.adversarial_cutter = adversarial_cutter
        self.sensors_opt = sensors          # the `sensors` argument; self.sensors is the list of sensor actors
        self.world_open = False            # True once teardown() is needed (the old `try:` was entered)

    # ------------------------------------------------------------------ driver
    def run(self):
        try:
            self.setup()
            self.simulate()
            self.finish()
        finally:
            if self.world_open:
                self.teardown()
        return self.write_outputs()

    # ------------------------------------------------------------------ phase 1: setup
    def setup(self):
        self._open_world()
        self.world_open = True
        self._spawn_actors()
        self._build_followers()
        self._setup_view()
        self._launch_moving()

    def _open_world(self):
        """Resolve options, connect, load the map (or clean up the previous run), weather, synchronous mode, empty state."""
        import carla
        from agents.stages.stage5_simulation import sensor_suite
        from agents.stages.stage5_simulation.map_builder import build_and_load_map
        self.ctrl_mode = str(self.control_mode or "auto").strip().lower()
        if self.ctrl_mode == "manual":
            self.ctrl_mode = "keyboard"
        if self.ctrl_mode not in ("auto", "keyboard", "external"):
            raise ValueError("unknown control_mode %r (expected auto, keyboard, or external)" % (self.control_mode,))
        self.is_controlled = self.ctrl_mode != "auto"
        self.sensor_spec = "front_lidar" if (self.ctrl_mode == "keyboard" and self.sensors_opt is None) else self.sensors_opt
        self.sensor_cfgs = sensor_suite.resolve_sensor_spec(self.sensor_spec)
        self.want_sensors = bool(self.sensor_cfgs)
        self.sensor_res_xy = sensor_suite.parse_resolution(self.sensor_res, default=(320, 180))
        self.use_tesla_bp = sensor_suite.wants_tesla_blueprint(self.sensor_spec)

        self.pace = {"last": None}

        if self.record_video is None:
            env_rec = os.getenv("AS_RECORD_VIDEO")
            self.record_video = bool(env_rec and env_rec != "0")
        if self.dashcam and not self.record_video:
            self.record_video = True
            if self.camera == "chase":
                self.camera = "dashcam"
        if self.record_video is True:
            self.record_path = os.path.join(self.out_dir, f"{self.scene_id}_carla.mp4")
        elif isinstance(self.record_video, str) and self.record_video:
            self.record_path = self.record_video
        else:
            self.record_path = None
        self.want_dashcam = bool(self.dashcam) or (bool(self.record_path) and self.camera in ("dashcam", "both", "dashcam_all"))

        self.obj_fn = os.path.join(self.out_dir, f"{self.scene_id}_scene_obj.txt")
        self.plan_fn = os.path.join(self.out_dir, f"{self.scene_id}_motion.json")
        self.net_fn = os.path.join(self.out_dir, f"{self.scene_id}.net.xml")
        self.ids_fn = os.path.join(self.out_dir, f"{self.scene_id}_motion_ids.json")
        self.agents, self.statics = read_objects(self.obj_fn)
        self.plan = json.load(open(self.plan_fn))

        self.client = carla.Client(self.host, self.port)
        self.client.set_timeout(120.0)
        try:
            self.client.get_world()
        except RuntimeError as e:
            raise RuntimeError("CARLA server not reachable on %s:%s (start the editor and press Play)" % (self.host, self.port)) from e

        self.world = self.client.get_world()
        if self.load_map:
            self.world = build_and_load_map(self.client, self.net_fn, self.out_dir, self.plan.get("road"))
        else:
            _cleanup(self.client, self.ids_fn, self.world)
        if isinstance(self.plan.get("environment"), dict):
            try:
                self.world.set_weather(carla.WeatherParameters(**weather_for(self.plan["environment"])))
            except Exception:
                try:
                    wp_dict = weather_for(self.plan["environment"])
                    wp_dict.pop("fog_distance", None)
                    wp_dict.pop("wind_intensity", None)
                    self.world.set_weather(carla.WeatherParameters(**wp_dict))
                except Exception:
                    pass
        self.bp_lib = self.world.get_blueprint_library()
        self.tm = self.client.get_trafficmanager()

        try:
            self.world.apply_settings(carla.WorldSettings(synchronous_mode=True, fixed_delta_seconds=DT, substepping=True,
                                                     max_substep_delta_time=0.01, max_substeps=10))
        except TypeError:
            self.world.apply_settings(carla.WorldSettings(synchronous_mode=True, fixed_delta_seconds=DT))
        self.tm.set_synchronous_mode(True)
        self.tm.set_random_device_seed(self.seed)

        self.actors, self.sensors, self.spawned_ids = {}, [], []
        self.has_bridges = False
        self.collisions, self.overflow, self.t0_abs = [], [0], [None]

        self.result = {"scene_id": self.scene_id, "outcome": "no_collision", "events": [], "plan_note": self.plan.get("note")}
        self.cam_sensor, self.cam_q, self.cam_writer, self.last_frame = None, None, None, [None]
        self.dash_targets = []
        self.dash_streams = []          # list of {"aid", "sensor", "q", "last", "writer", "path"}
        self.first_person_spectator = should_use_first_person_spectator(self.camera, dashcam=self.dashcam) or (self.ctrl_mode == "keyboard" and self.camera == "chase")
        self.fp_sync_fn = [None]
        self.smart_rig = None
        self.smart_target_id = None
        self.sensor_video_path = None
        self.sensor_save_dir = None
        self.ctrl_policy = None
        self.ctrl_adapter = None
        self.ctrl_route_xy = []
        self.ctrl_target_speed_ms = 14.0
        self.ctrl_prev_yaw = None
        self.ctrl_last_obs = None
        self.ctrl_last_raw_sensor = {}
        self.ctrl_quit = False

    def paced_tick(self):
        self.world.tick()
        if self.real_time:
            now = time.perf_counter()
            if self.pace["last"] is not None:
                wait = DT - (now - self.pace["last"])
                if wait > 0:
                    time.sleep(wait)
            self.pace["last"] = time.perf_counter()

    def record_contact(self, ev, aid):
        """Collision callback: one record per contact with the geometry the checker needs (all contacts, not just the first)."""
        t = self.world.get_snapshot().timestamp.elapsed_seconds
        rec = {"t": round(t, 2), "t_sim": round(t - self.t0_abs[0], 2) if self.t0_abs[0] is not None else 0.0, "actor": aid,
               "other": ev.other_actor.type_id, "other_id": ev.other_actor.id, "impulse": round(ev.normal_impulse.length(), 1),
               "impulse_vec": [round(ev.normal_impulse.x, 1), round(ev.normal_impulse.y, 1), round(ev.normal_impulse.z, 1)],
               "ego_yaw": round(ev.transform.rotation.yaw, 1)}
        try:
            me, ot = ev.transform.location, ev.other_actor.get_location()
            rec["rel"] = [round(v, 2) for v in rel_in_frame(ot.x - me.x, ot.y - me.y, ev.transform.rotation.yaw)]
            ot_yaw = ev.other_actor.get_transform().rotation.yaw
            rec["other_yaw"] = round(ot_yaw, 1)
            rec["other_rel"] = [round(v, 2) for v in rel_in_frame(me.x - ot.x, me.y - ot.y, ot_yaw)]
        except Exception:
            rec.setdefault("rel", None)
            rec.setdefault("other_yaw", None)
            rec.setdefault("other_rel", None)
        if len(self.collisions) < MAX_CONTACTS:
            self.collisions.append(rec)
        else:
            self.overflow[0] += 1

    def _capture_tick(self):
        if self.cam_writer is None and not self.dash_streams:
            return
        import queue
        import numpy as np

        def _drain(q, slot):
            if q is None:
                return
            frame = None
            while not q.empty():
                frame = q.get_nowait()
            if frame is None:
                try:
                    frame = q.get(timeout=0.5)
                except queue.Empty:
                    frame = None
            if frame is not None:
                slot[0] = bgra_bytes_to_bgr(frame.raw_data, frame.width, frame.height)

        _drain(self.cam_q, self.last_frame)
        for ds in self.dash_streams:
            _drain(ds["q"], ds["last"])
            if ds["writer"] is not None and ds["last"][0] is not None:
                ds["writer"].write(ds["last"][0])
        if self.cam_writer is None:
            return
        primary_dash = self.dash_streams[0]["last"][0] if self.dash_streams else None
        if self.camera == "both":
            if self.last_frame[0] is not None and primary_dash is not None:
                self.cam_writer.write(np.hstack([primary_dash, self.last_frame[0]]))
        elif self.camera == "dashcam_all":
            frames = [ds["last"][0] for ds in self.dash_streams if ds["last"][0] is not None]
            if len(frames) == len(self.dash_streams) and frames:
                self.cam_writer.write(np.hstack(frames) if len(frames) > 1 else frames[0])
        elif self.camera == "dashcam":
            if primary_dash is not None:
                self.cam_writer.write(primary_dash)
        else:
            if self.last_frame[0] is not None:
                self.cam_writer.write(self.last_frame[0])

    def _spawn_actors(self):
        """Rule 1: every active actor spawns at t = 0; then statics, barriers, scenery, lights and collision sensors."""
        import carla
        self.provisional_smart_id = None
        if self.want_sensors or self.is_controlled:
            pa_pre = self.plan.get("agents") or {}
            prov_stub = {
                aid: type("_Stub", (), {"type_id": "walker.pedestrian" if a.get("type") == "pedestrian" else "vehicle.car", "is_alive": True})()
                for aid, a in self.agents.items()
                if (pa_pre.get(aid) or {}).get("mode") != "skip" and float((pa_pre.get(aid) or {}).get("spawn_at_s") or 0.0) <= 0.0
            }
            if self.control_actor and self.control_actor in prov_stub:
                self.provisional_smart_id = self.control_actor
            else:
                cands_p = resolve_dashcam_actors(self.plan, prov_stub, self.agents, mode="primary")
                self.provisional_smart_id = cands_p[0] if cands_p else self.plan.get("ego", "v1")

        self.pending_spawns = {}
        self.kin_z, self.kin_spd, self.wheels = {}, {}, {}
        self.kin_released = {}     # aid -> t_sim when kinematic vehicle was released to live physics on collision
        self.barrier_ids, self.barriers, self.at_barrier = [], None, False      # spawned barriers, and whether the crash vehicle touches one
        self.static_hit = {}       # aid -> t_sim when static parked/stopped vehicle was struck by another vehicle
        # ---- spawn (Rule 1: every active actor spawns at t = 0.0; mid-sim pop-in spawning is prohibited)
        for aid, a in self.agents.items():
            pspec = self.plan["agents"].get(aid, {})
            if pspec.get("mode") == "skip":      # a replayed vehicle the checker took out
                continue
            spawn_at_s = float(pspec.get("spawn_at_s") or 0.0)
            if spawn_at_s > 0.0:
                print(f"[motion] warning: ignoring legacy spawn_at_s={spawn_at_s} for {aid}; spawning at t=0.0")
            actor = self._spawn_one(aid, a)
            if actor is None:
                print(f"[motion] spawn failed for {aid}")
                continue
            if self.is_kinematic(aid):
                try:
                    actor.set_simulate_physics(False)
                except Exception:
                    pass
                self.kin_z[aid] = actor.get_location().z
                self.kin_spd[aid] = float(pspec["kinematic_track"][0][4])
            self.actors[aid] = actor
            self.spawned_ids.append(actor.id)
        for oid, o in self.statics.items():
            bps = self.bp_lib.filter("static.prop." + o["type"])
            if bps:
                x, y, z = o["location"]
                p = self.world.try_spawn_actor(bps[0], carla.Transform(carla.Location(x, y, z), carla.Rotation(yaw=o["rotation"][1])))
                if p is not None:
                    self.spawned_ids.append(p.id)
        n_before = len(self.spawned_ids)
        n_bar, n_bar_failed = spawn_barriers(
            self.world, self.bp_lib, self.plan.get("road"), self.spawned_ids, tracks=self._measured_tracks())
        if n_bar or n_bar_failed:
            print(f"[motion] barrier props: {n_bar} placed, {n_bar_failed} could not be spawned")
        self.barrier_ids = list(self.spawned_ids[n_before:])
        n_br, n_br_failed = spawn_bridges(self.world, self.bp_lib, self.plan.get("road"), self.spawned_ids)
        self.has_bridges = n_br > 0
        if n_br or n_br_failed:
            print(f"[motion] bridges: {n_br} blocks placed, {n_br_failed} could not be spawned")
        try:
            from agents.stages.stage5_simulation import scenery_builder
            n_sc, n_sc_fail = scenery_builder.spawn_scenery(self.world, self.bp_lib, self.plan.get("road"), self.spawned_ids)
            if n_sc:
                print(f"[motion] biome scenery ({(self.plan.get('road') or {}).get('biome', 'default')}): {n_sc} props placed")
        except Exception:
            pass
        for aid, actor in self.actors.items():
            _apply_vehicle_lights(actor, self.plan.get("environment"))
            if actor.type_id.startswith("vehicle") and not self.is_kinematic(aid):
                is_static_v = (self.plan["agents"].get(aid) or {}).get("mode") == "static"
                # Keep static parked/stopped cars stationary with gentle service brake (no locked handbrake)
                # so they realistically jolt/move if struck by a colliding vehicle.
                actor.apply_control(carla.VehicleControl(brake=0.25 if is_static_v else 1.0, hand_brake=not is_static_v))
                s = self.world.spawn_actor(self.bp_lib.find("sensor.other.collision"), carla.Transform(), attach_to=actor)
                s.listen(lambda ev, aid=aid: self.record_contact(ev, aid))
                self.sensors.append(s)
                self.spawned_ids.append(s.id)
        json.dump(self.spawned_ids, open(self.ids_fn, "w"))
        self.id_of = {a.id: k for k, a in self.actors.items()}

        for _ in range(10):          # in synchronous mode new actors report (0, 0) until the world has ticked
            self.world.tick()
        self.t0_abs[0] = self.world.get_snapshot().timestamp.elapsed_seconds      # scenario time zero for the contact records

    def _spawn_one(self, aid, a):
        import carla
        x, y, z = a["location"]
        yaw = a["rotation"][1]
        if a["type"] == "pedestrian":
            bp = resolve_carla_blueprint(self.bp_lib, "pedestrian")
        else:
            bp = resolve_carla_blueprint(
                self.bp_lib,
                a["type"],
                prefer_tesla=bool(self.use_tesla_bp and aid == self.provisional_smart_id),
            )
            color = self.plan["agents"].get(aid, {}).get("color")
            if color and bp.has_attribute("color"):
                bp.set_attribute("color", color)
        pspec = self.plan["agents"].get(aid, {})
        off = float(pspec.get("offset_m", 0.0))
        if pspec.get("polyline") and off:
            sx, sy = polyline_shift(pspec)
            x, y = x + sx, y - sy                         # obj coordinates are CARLA frame (y negated)
            off = 0.0
        if off:                                          # timing search: move the spawn point along the lane
            wp0 = self.world.get_map().get_waypoint(carla.Location(x, y, z - 2.0), project_to_road=True)
            cand = wp0.next(off) if off > 0 else wp0.previous(-off)
            if cand:
                x, y = cand[0].transform.location.x, cand[0].transform.location.y
        heights = (z, 1.0, 0.5)
        if a["type"] != "pedestrian":
            # just above the road surface under the spawn point, so that the car does not drop onto it (and is not put
            # under a road that climbs)
            wp_z = self.world.get_map().get_waypoint(carla.Location(x, y, z - 2.0), project_to_road=True)
            if wp_z is not None and math.hypot(wp_z.transform.location.x - x, wp_z.transform.location.y - y) < 4.0:
                gz = wp_z.transform.location.z
                heights = (gz + 0.25, gz + 0.5, gz + 1.0, z)
        for zz in heights:                              # big vehicles may not fit at the first height
            actor = self.world.try_spawn_actor(bp, carla.Transform(carla.Location(x, y, zz), carla.Rotation(yaw=yaw)))
            if actor is not None:
                return actor
        return None

    def is_kinematic(self, aid_):
        return bool((self.plan["agents"].get(aid_) or {}).get("kinematic_track")) and aid_ not in self.kin_released

    def _drive(self, aid, fol, now_abs, now):
        """One step of a follower. A car that is moved without physics has no speed in CARLA, the follower gets it from here."""
        others = {k: a for k, a in self.actors.items() if k != aid and a.is_alive}
        fol.moved = {a.id: self.kin_spd[k] for k, a in others.items() if self.is_kinematic(k) and k in self.kin_spd}
        fol.v.apply_control(fol.control(list(others.values()), DT, now_abs, now))

    def _build_followers(self):
        """Pick the ego / smart-car target, the controllable vehicle and a follower per driving actor."""
        from agents.stages.stage5_simulation import ego_control
        # ---- behaviour
        self.pa = self.plan["agents"]
        self.ego = self.plan.get("ego") if self.plan.get("ego") in self.actors else next(iter(self.actors))
        self.followers = {}
        self.road_pl = self.plan.get("road") or {}
        self.road_frame = RoadFrame(self.road_pl["centerline"]) if self.road_pl.get("centerline") else RoadFrame.straight()

        if self.want_sensors or self.is_controlled:
            if self.control_actor and self.control_actor in self.actors and _is_vehicle_actor(self.control_actor, self.actors[self.control_actor], self.agents):
                self.smart_target_id = self.control_actor
            else:
                scands = resolve_dashcam_actors(self.plan, self.actors, self.agents, mode="primary")
                self.smart_target_id = scands[0] if scands else self.ego

        self.nominal_targets = {}
        self.ctrl_ref_fol = None

        if self.is_controlled and self.smart_target_id in self.actors:
            cspec = self.pa.get(self.smart_target_id) or {}
            cactor = self.actors[self.smart_target_id]
            self.ctrl_target_speed_ms = max(float(cspec.get("speed_kmh", 50.0)) / 3.6, 4.0)
            self.ctrl_ref_fol = self.make_follower(self.smart_target_id, cactor, cspec)
            self.ctrl_route_xy = [(wp.transform.location.x, wp.transform.location.y) for wp in self.ctrl_ref_fol.route]
            self.ctrl_prev_yaw = float(cactor.get_transform().rotation.yaw)
            if not self.adversarial_cutter:
                cloc = cactor.get_location()
                s_c0, d_c0 = self.road_frame.to_sd(cloc.x, -cloc.y)
                self.nominal_targets[self.smart_target_id] = ego_control.NominalTargetTrack(
                    s0=s_c0, d0=d_c0,
                    speed_kmh=float(cspec.get("speed_kmh", 50.0)),
                    speed_profile=cspec.get("speed_profile"),
                )
            self.ctrl_adapter = ego_control.ControlAdapter(action_space=self.action_space, dt=DT)
            ctrl_spec = "keyboard" if self.ctrl_mode == "keyboard" else self.controller
            self.ctrl_policy = ego_control.load_controller(ctrl_spec)
            self.ctrl_policy.reset({"scene_id": self.scene_id, "control_actor": self.smart_target_id, "action_space": self.action_space})
            print(f"[motion] controllable vehicle: {self.smart_target_id} (mode={self.ctrl_mode}, action_space={self.action_space})")

        for aid, spec in self.pa.items():
            if self.is_controlled and aid == self.smart_target_id:
                continue
            if aid in self.actors and spec["mode"] == "drive" and not self.is_kinematic(aid):
                self.followers[aid] = self.make_follower(aid, self.actors[aid], spec)
                self.followers[aid].stop_at = spec.get("stop_at_s")
                self.followers[aid].timeline, self.followers[aid].timeline_frame = spec.get("timeline"), self.road_frame
                if spec.get("speed_profile") and not spec.get("intercept"):
                    self.followers[aid].profile = spec["speed_profile"]
                print(f"[motion] {aid}: route of {len(self.followers[aid].route)} waypoints" + (" (closed-loop cut-in)" if spec.get("intercept") else ""))

    def make_follower(self, aid, v, spec):
        import carla
        speed = float(spec.get("speed_kmh", 40))
        ic = spec.get("intercept")
        target_id = ic.get("target", self.ego) if ic else None
        target = self.actors.get(target_id) if target_id else None
        if ic and target is not None:
            vl = v.get_location()
            s0 = self.road_frame.to_sd(vl.x, -vl.y)[0]
            route = []
            s_ = s0
            while s_ < self.road_frame.length - 2.0:
                x, y = self.road_frame.to_xy(s_, ic["lane_src_d"])
                route.append(_RoutePoint(carla.Location(x, -y, 0.0)))
                s_ += 2.0
            cfg = CutInConfig(lane_src_d=float(ic["lane_src_d"]), lane_dst_d=float(ic["lane_dst_d"]), t_event_s=float(ic["t_event_s"]),
                              lead_s=float(ic.get("lead_s", 1.4)), aim_offset_m=float(ic.get("aim_offset_m", 0.0)),
                              max_lateral_speed_ms=float(ic.get("max_lateral_speed_ms", 1.5)),
                              cruise_speed_ms=float(ic["cruise_speed_ms"]) if ic.get("cruise_speed_ms") is not None else None,
                              long_offset_m=float(ic.get("long_offset_m", 1.0)),
                              side_strike=bool(ic.get("side_strike", False)))
            return InterceptFollower(
                v, route, speed, target, self.road_frame, CutInController(cfg),
                nominal_target=self.nominal_targets.get(target_id),
            )
        if spec.get("polyline"):
            sx, sy = polyline_shift(spec)
            route = [_RoutePoint(carla.Location(p_[0] + sx, -(p_[1] + sy), 0.0)) for p_ in spec["polyline"]]
        elif spec.get("path"):
            tgt_carla = [_to_carla(pt) for pt in spec["path"]]
            v_loc = v.get_location()
            route = build_route(self.world.get_map(), v_loc, tgt_carla,
                                max_len=max(250.0, self.road_frame.length + 50.0))
            if single_road(self.road_pl) and tgt_carla:
                route = sanitize_straight_route(route, (v_loc.x, v_loc.y), tgt_carla[-1], self.road_frame, _RoutePoint, carla.Location,
                                                road_plan=self.road_pl)
        else:
            route = [_RoutePoint(v.get_location())]
        return RouteFollower(v, route, speed, bool(spec.get("avoid", False)),
                             road_frame=(self.road_frame if single_road(self.road_pl) else None))

    def _setup_view(self):
        """Camera state, traffic signals, spectator pose, sensor rig, recording cameras and dashcams."""
        import carla
        from agents.stages.stage5_simulation import sensor_suite
        # focus spectator camera smoothly along the approach and glide onto the impact site
        self.ego_yaw = 0.0
        self.cur_cam_pose = None
        self.locked_cam_target = None
        exp = self.plan.get("expect") or {}
        self.exp_actors = exp.get("actors") or []

        self.fp_actor_id = None
        self.fp_prev_rot = {}
        self.pending_launch_vel = {}

        self.fp_sync_fn[0] = self._sync_first_person_spectator

        # At junctions, align traffic signals with VLM-detected ego signal state (default Green)
        if crossings(self.road_pl) and self.ego in self.actors and self.actors[self.ego].is_alive:
            try:
                el = self.actors[self.ego].get_location()
                ey_rad = math.radians(self.actors[self.ego].get_transform().rotation.yaw)
                efx, efy = math.cos(ey_rad), math.sin(ey_rad)
                tls = list(self.world.get_actors().filter("traffic.traffic_light*"))
                ego_tl = self.actors[self.ego].get_traffic_light() if hasattr(self.actors[self.ego], "get_traffic_light") else None
                tl_hint = str(self.road_pl.get("traffic_light_ego") or "green").strip().lower()
                ego_st = {"red": carla.TrafficLightState.Red, "yellow": carla.TrafficLightState.Yellow}.get(
                    tl_hint, carla.TrafficLightState.Green
                )
                cross_st = carla.TrafficLightState.Green if ego_st == carla.TrafficLightState.Red else carla.TrafficLightState.Red
                for tl in tls:
                    tl.freeze(True)
                    tl_loc = tl.get_location()
                    ahead = (tl_loc.x - el.x) * efx + (tl_loc.y - el.y) * efy
                    same_dir = (tl == ego_tl) or (ahead > 0.0 and abs(math.cos(math.radians(tl.get_transform().rotation.yaw)) * efx +
                                                                      math.sin(math.radians(tl.get_transform().rotation.yaw)) * efy) < 0.5)
                    tl.set_state(ego_st if same_dir else cross_st)
            except Exception:
                pass

        try:
            self.ego_yaw = self.actors[self.ego].get_transform().rotation.yaw
            if self.want_dashcam or self.first_person_spectator:
                self.dash_targets = resolve_dashcam_actors(self.plan, self.actors, self.agents, mode=self.dashcam_mode)
                self.fp_actor_id = self.smart_target_id if (self.is_controlled and self.smart_target_id in self.actors) else (self.dash_targets[0] if self.dash_targets else None)
            self.cur_cam_pose = self._chase_target_pose()
            spec_tf = (
                carla.Transform(
                    carla.Location(self.cur_cam_pose[0], self.cur_cam_pose[1], self.cur_cam_pose[2]),
                    carla.Rotation(pitch=self.cur_cam_pose[3], yaw=self.cur_cam_pose[4]),
                )
                if self.cur_cam_pose is not None else None
            )
            if self.first_person_spectator:
                fp_tf = self._first_person_tf(lead_s=0.0)
                if fp_tf is not None:
                    self.world.get_spectator().set_transform(fp_tf)
                elif spec_tf is not None:
                    self.world.get_spectator().set_transform(spec_tf)
            elif spec_tf is not None:
                self.world.get_spectator().set_transform(spec_tf)
            if self.want_sensors and self.smart_target_id in self.actors and self.actors[self.smart_target_id].is_alive:
                if self.sensor_video is True:
                    self.sensor_video_path = os.path.join(self.out_dir, f"{self.scene_id}_sensors_{self.smart_target_id}.mp4")
                elif isinstance(self.sensor_video, str) and self.sensor_video:
                    self.sensor_video_path = self.sensor_video
                elif self.sensor_video is None and (self.record_path or self.save_sensors):
                    self.sensor_video_path = os.path.join(self.out_dir, f"{self.scene_id}_sensors_{self.smart_target_id}.mp4")
                if self.save_sensors is True:
                    self.sensor_save_dir = os.path.join(self.out_dir, "sensor_data", f"{self.scene_id}_{self.smart_target_id}")
                elif isinstance(self.save_sensors, str) and self.save_sensors:
                    self.sensor_save_dir = self.save_sensors
                vtype_s = (self.agents.get(self.smart_target_id) or {}).get("type", "car")
                self.smart_rig = sensor_suite.SmartCarSensorRig(
                    self.world, self.bp_lib, self.actors[self.smart_target_id], self.sensor_spec, vtype=vtype_s, dt=DT,
                    image_size=self.sensor_res_xy, video_path=self.sensor_video_path, save_dir=self.sensor_save_dir,
                    spawned_ids=self.spawned_ids,
                )
                self.sensors.extend(self.smart_rig.sensor_actors)
                print("[motion] smart-car sensors on %s (%s): %s" % (
                    self.smart_target_id, self.sensor_spec if isinstance(self.sensor_spec, str) else ",".join(self.sensor_spec),
                    ", ".join(self.smart_rig.active_names),
                ))
            if self.record_path or self.want_dashcam or self.smart_rig is not None:
                import queue, cv2
                split_main = (self.camera == "both") or (self.camera == "dashcam_all" and len(self.dash_targets) >= 2)
                cam_w, cam_h = (640, 360) if split_main else (1280, 720)
                if self.record_path or self.want_dashcam:
                    cam_bp = self.bp_lib.find("sensor.camera.rgb")
                    cam_bp.set_attribute("image_size_x", str(cam_w))
                    cam_bp.set_attribute("image_size_y", str(cam_h))
                    cam_bp.set_attribute("fov", "90")
                    if self.record_path and self.camera in ("chase", "both") and spec_tf is not None:
                        self.cam_sensor = self.world.try_spawn_actor(cam_bp, spec_tf)
                        if self.cam_sensor is not None:
                            self.cam_q = queue.Queue()
                            self.cam_sensor.listen(self.cam_q.put)
                            self.sensors.append(self.cam_sensor)
                            self.spawned_ids.append(self.cam_sensor.id)
                    if self.want_dashcam:
                        rigid_att = getattr(getattr(carla, "AttachmentType", None), "Rigid", None)
                        for daid in self.dash_targets:
                            dactor = self.actors.get(daid)
                            if dactor is None or not dactor.is_alive:
                                continue
                            dash_bp = self.bp_lib.find("sensor.camera.rgb")
                            dash_bp.set_attribute("image_size_x", str(cam_w))
                            dash_bp.set_attribute("image_size_y", str(cam_h))
                            dash_bp.set_attribute("fov", "100")
                            vtype_d = (self.agents.get(daid) or {}).get("type", "car")
                            bbox_ext = getattr(getattr(dactor, "bounding_box", None), "extent", None)
                            mx, my, mz, mpitch = dashcam_mount_transform(vtype_d, bbox_ext)
                            dash_tf = carla.Transform(carla.Location(x=mx, y=my, z=mz), carla.Rotation(pitch=mpitch))
                            if rigid_att is not None:
                                dsensor = self.world.try_spawn_actor(dash_bp, dash_tf, attach_to=dactor, attachment_type=rigid_att)
                            else:
                                dsensor = self.world.try_spawn_actor(dash_bp, dash_tf, attach_to=dactor)
                            if dsensor is not None:
                                dq = queue.Queue()
                                dsensor.listen(dq.put)
                                self.sensors.append(dsensor)
                                self.spawned_ids.append(dsensor.id)
                                dpath = os.path.join(self.out_dir, f"{self.scene_id}_dashcam_{daid}.mp4")
                                dwriter = cv2.VideoWriter(dpath, cv2.VideoWriter_fourcc(*"mp4v"), round(1.0 / DT, 1), (cam_w, cam_h))
                                self.dash_streams.append({"aid": daid, "sensor": dsensor, "q": dq, "last": [None],
                                                     "writer": dwriter, "path": dpath})
                if self.cam_sensor is not None or self.dash_streams or self.smart_rig is not None:
                    json.dump(self.spawned_ids, open(self.ids_fn, "w"))
                    # Warm up camera post-processing / auto-exposure while vehicles are still braked so frame 0 is clean
                    n_warm = 5 if self.smart_rig is not None else 2
                    if self.record_path and self.world.id not in _DRAWN:
                        _DRAWN.add(self.world.id)
                        # a map that was just loaded is drawn as a grey checkerboard until its textures are there
                        t_ready = time.time() + TEXTURES_S
                        while time.time() < t_ready:
                            self.world.tick()
                            time.sleep(0.2)
                    for warm_i in range(n_warm):
                        self.world.tick()
                        for q_w in [self.cam_q] + [ds["q"] for ds in self.dash_streams]:
                            if q_w is None:
                                continue
                            try:
                                q_w.get(timeout=0.5)
                            except queue.Empty:
                                pass
                            while not q_w.empty():
                                q_w.get_nowait()
                        if self.smart_rig is not None:
                            if warm_i == n_warm - 1:
                                self.ctrl_last_raw_sensor = self.smart_rig.read_tick(timeout=0.25, record_frame=False)
                            else:
                                self.smart_rig.flush_queues(timeout=0.25)
                    self.t0_abs[0] = self.world.get_snapshot().timestamp.elapsed_seconds
                    if self.record_path:
                        if self.camera == "both" and self.cam_sensor is not None and self.dash_streams:
                            out_w = cam_w * 2
                        elif self.camera == "dashcam_all" and len(self.dash_streams) >= 2:
                            out_w = cam_w * len(self.dash_streams)
                        else:
                            out_w = cam_w
                        self.cam_writer = cv2.VideoWriter(self.record_path, cv2.VideoWriter_fourcc(*"mp4v"), round(1.0 / DT, 1), (out_w, cam_h))
                        print(f"[motion] recording CARLA {self.camera} video -> {self.record_path}")
                    if self.dash_streams:
                        print("[motion] dashcam mounted on colliding vehicle(s): " + ", ".join(
                            "%s (%s)" % (ds["aid"], os.path.basename(ds["path"])) for ds in self.dash_streams))
        except Exception as e:
            print(f"[motion] camera/sensor setup warning: {e}")

    def _crash_cam(self, cx, cy, yaw, **kw):
        """Chase camera pose: measured from the road the ego car is on, and low enough to pass under the bridges of the scene."""
        z = self.actors[self.ego].get_location().z if self.ego in self.actors and self.actors[self.ego].is_alive else 0.0
        x, y, h, pitch, yaw = crash_focus_transform(cx, cy, yaw, height_m=3.6 if self.has_bridges else 7.5, **kw)
        return x, y, round(h + max(z, 0.0), 3), pitch, yaw

    def _chase_target_pose(self):
        if self.locked_cam_target is not None:
            # after the contact: follow the crash pair (the cars keep moving while they brake), looking the way the ego
            # car looked at the moment of contact so that the framing stays steady
            ha, hb, yaw0 = self.locked_cam_target
            if ha in self.actors and hb in self.actors and self.actors[ha].is_alive and self.actors[hb].is_alive:
                la, lb = self.actors[ha].get_location(), self.actors[hb].get_location()
                return self._crash_cam(0.5 * (la.x + lb.x), 0.5 * (la.y + lb.y), yaw0, back_m=16.0, side_m=0.0)
            return self.cur_cam_pose
        if self.ego in self.actors and self.actors[self.ego].is_alive:
            el = self.actors[self.ego].get_location()
            ey = self.actors[self.ego].get_transform().rotation.yaw
            if len(self.exp_actors) >= 2 and self.ego not in self.exp_actors and self.exp_actors[0] in self.actors and self.exp_actors[1] in self.actors:
                la, lb = self.actors[self.exp_actors[0]].get_location(), self.actors[self.exp_actors[1]].get_location()
                return self._crash_cam(0.5 * (la.x + lb.x), 0.5 * (la.y + lb.y), ey,
                                             back_m=16.0, side_m=0.0)
            spd_ego = float(self.pa.get(self.ego, {}).get("speed_kmh", 0.0))
            if spd_ego >= 5.0:
                # Look slightly ahead of moving ego so crossing/cut-in vehicles stay centered
                rad = math.radians(ey)
                return self._crash_cam(el.x + 8.0 * math.cos(rad), el.y + 8.0 * math.sin(rad), ey,
                                             back_m=16.0, side_m=0.0)
            if len(self.exp_actors) >= 2 and self.exp_actors[0] in self.actors and self.exp_actors[1] in self.actors:
                la, lb = self.actors[self.exp_actors[0]].get_location(), self.actors[self.exp_actors[1]].get_location()
                return self._crash_cam(0.5 * (la.x + lb.x), 0.5 * (la.y + lb.y), ey,
                                             back_m=16.0, side_m=0.0)
            if len(self.exp_actors) == 1 and self.exp_actors[0] != self.ego and self.exp_actors[0] in self.actors and self.actors[self.exp_actors[0]].is_alive:
                tl_a = self.actors[self.exp_actors[0]].get_location()
                ty_a = self.actors[self.exp_actors[0]].get_transform().rotation.yaw
                rad = math.radians(ty_a)
                return self._crash_cam(tl_a.x + 8.0 * math.cos(rad), tl_a.y + 8.0 * math.sin(rad), ty_a,
                                             back_m=16.0, side_m=0.0)
            rad = math.radians(ey)
            return self._crash_cam(el.x + 12.0 * math.cos(rad), el.y + 12.0 * math.sin(rad), ey,
                                         back_m=16.0, side_m=0.0)
        return None

    def _first_person_tf(self, lead_s=DT, update_history=False):
        import carla
        if self.fp_actor_id and self.fp_actor_id in self.actors and self.actors[self.fp_actor_id].is_alive:
            da = self.actors[self.fp_actor_id]
            vtype_d = (self.agents.get(self.fp_actor_id) or {}).get("type", "car")
            bbox_ext = getattr(getattr(da, "bounding_box", None), "extent", None)
            mount = dashcam_mount_transform(vtype_d, bbox_ext)
            tf = da.get_transform()
            loc = (tf.location.x, tf.location.y, tf.location.z)
            rot = (tf.rotation.pitch, tf.rotation.yaw, tf.rotation.roll)
            eff_lead = 0.0 if (lead_s <= 0.0 or self.is_kinematic(self.fp_actor_id)) else float(lead_s)
            if eff_lead > 0.0:
                pvel = self.pending_launch_vel.get(self.fp_actor_id)
                if pvel is not None:
                    vel = pvel
                    acc = (0.0, 0.0, 0.0)
                else:
                    v_obj = da.get_velocity()
                    vel = (v_obj.x, v_obj.y, v_obj.z)
                    try:
                        a_obj = da.get_acceleration()
                        acc = (a_obj.x, a_obj.y, a_obj.z)
                    except Exception:
                        acc = (0.0, 0.0, 0.0)
                prev_r = self.fp_prev_rot.get(self.fp_actor_id)
                rot_rate = angular_rate_pyr(prev_r, rot, DT) if prev_r is not None else (0.0, 0.0, 0.0)
            else:
                vel = (0.0, 0.0, 0.0)
                acc = (0.0, 0.0, 0.0)
                rot_rate = (0.0, 0.0, 0.0)
            if update_history:
                self.fp_prev_rot[self.fp_actor_id] = rot
            wx, wy, wz, wp, wyaw, wroll = predict_dashcam_pose(
                loc, rot, mount, vel_xyz=vel, acc_xyz=acc, rot_rate_pyr=rot_rate, lead_s=eff_lead,
            )
            return carla.Transform(carla.Location(wx, wy, wz), carla.Rotation(pitch=wp, yaw=wyaw, roll=wroll))
        if self.dash_streams and self.dash_streams[0]["sensor"] is not None and self.dash_streams[0]["sensor"].is_alive:
            return self.dash_streams[0]["sensor"].get_transform()
        return None

    def _sync_first_person_spectator(self, lead_s=DT, update_history=False):
        if not self.first_person_spectator:
            return
        fp_tf = self._first_person_tf(lead_s=lead_s, update_history=update_history)
        if fp_tf is not None:
            self.world.get_spectator().set_transform(fp_tf)

    def _apply_cam_pose(self, pose):
        import carla
        if self.first_person_spectator:
            if self.cam_sensor is not None and self.cam_sensor.is_alive and pose is not None:
                tf = carla.Transform(carla.Location(pose[0], pose[1], pose[2]), carla.Rotation(pitch=pose[3], yaw=pose[4]))
                self.cam_sensor.set_transform(tf)
            return
        tf = carla.Transform(carla.Location(pose[0], pose[1], pose[2]), carla.Rotation(pitch=pose[3], yaw=pose[4]))
        self.world.get_spectator().set_transform(tf)
        if self.cam_sensor is not None and self.cam_sensor.is_alive:
            self.cam_sensor.set_transform(tf)

    def _launch_moving(self):
        """Bookkeeping for the loop; vehicles already moving at t = 0 get their planned velocity."""
        import carla
        self.started, self.wp_idx, self.start_time, self.trace = {}, {}, {}, []
        self.walker_speed, self.peak = {}, {aid: {"long": 0.0, "lat": 0.0} for aid in self.followers}
        self.min_pair = {}                                    # closest approach (centre to centre) of every pair of actors
        # vehicles that are already driving when the scene begins start with their planned speed along the route
        # (unless they carry a delayed start trigger); all others pull away from rest with the controller's accel limit
        for aid, fol in self.followers.items():
            if self.pa[aid].get("already_moving", False) and not _has_delayed_start(self.pa[aid]):
                v = self.actors[aid]
                v.apply_control(carla.VehicleControl(brake=0.0, hand_brake=False))
                vx, vy = _launch_velocity_vec(v, fol, self.pa[aid], now=0.0)
                v.set_target_velocity(carla.Vector3D(vx, vy, 0.0))
                self.pending_launch_vel[aid] = (vx, vy, 0.0)
                self.started[aid], self.start_time[aid] = True, 0.0
        if self.is_controlled and self.smart_target_id in self.actors and self.ctrl_ref_fol is not None:
            cspec = self.pa.get(self.smart_target_id) or {}
            cv = self.actors[self.smart_target_id]
            cv.apply_control(carla.VehicleControl(brake=0.0, hand_brake=False))
            if cspec.get("already_moving", False) and not _has_delayed_start(cspec):
                vx, vy = _launch_velocity_vec(cv, self.ctrl_ref_fol, cspec, now=0.0)
                cv.set_target_velocity(carla.Vector3D(vx, vy, 0.0))
                self.pending_launch_vel[self.smart_target_id] = (vx, vy, 0.0)
            self.started[self.smart_target_id], self.start_time[self.smart_target_id] = True, 0.0
            self.peak[self.smart_target_id] = {"long": 0.0, "lat": 0.0}

        self.bg_physics_mode = str(os.environ.get("AS_BG_PHYSICS", "hybrid") or "hybrid").strip().lower()
        self.idm_active = set()
        self.prev_spd_light = {}
        self.last_light_key = {}

    def ref_ttc(self, trig):
        ref = self.actors.get(trig.get("who", self.ego))
        if ref is None:
            return 1e9
        px, py = _to_carla(trig["point"])
        loc = ref.get_location()
        spd = ref.get_velocity().length()
        if spd < 1.0:
            spd = max(float(self.pa.get(trig.get("who", self.ego), {}).get("speed_kmh", 30)) / 3.6, 1.0)
        return math.hypot(loc.x - px, loc.y - py) / spd

    def _nearest_to_smart(self):
        if not self.smart_target_id or self.smart_target_id not in self.actors or not self.actors[self.smart_target_id].is_alive:
            return math.inf, None
        me_a = self.actors[self.smart_target_id]
        mloc = me_a.get_location()
        myaw = me_a.get_transform().rotation.yaw
        best_d, best_rel = math.inf, None
        for k_o, a_o in self.actors.items():
            if k_o == self.smart_target_id or not a_o.is_alive:
                continue
            ol = a_o.get_location()
            if abs(getattr(ol, "z", 0.0) - getattr(mloc, "z", 0.0)) > 3.0:
                continue
            d_o = math.hypot(ol.x - mloc.x, ol.y - mloc.y)
            if d_o < best_d:
                best_d = d_o
                best_rel = rel_in_frame(ol.x - mloc.x, ol.y - mloc.y, myaw)
        return best_d, best_rel

    def _smart_telemetry(self, t_now, st_vec=None, st_meta=None, min_d=None):
        aid_s = self.smart_target_id
        if not aid_s or aid_s not in self.actors or not self.actors[aid_s].is_alive:
            return None
        a_s = self.actors[aid_s]
        spd = st_meta["speed_ms"] if st_meta else a_s.get_velocity().length()
        if self.is_controlled and self.ctrl_adapter is not None:
            st_c, th_c, br_c = self.ctrl_adapter.prev_steer, self.ctrl_adapter.prev_throttle, self.ctrl_adapter.prev_brake
        elif aid_s in self.followers:
            st_c, th_c, br_c = self.followers[aid_s].str, self.followers[aid_s].thr, self.followers[aid_s].brk
        else:
            st_c = th_c = br_c = 0.0
        coll_s = any(
            (c["actor"] == aid_s or self.id_of.get(c["other_id"]) == aid_s) and c["other"] != "static.road"
            for c in self.collisions
        )
        tel = {
            "t_sim": round(float(t_now), 3),
            "control_mode": self.ctrl_mode,
            "speed_ms": round(float(spd), 3),
            "steer": round(float(st_c), 4),
            "throttle": round(float(th_c), 4),
            "brake": round(float(br_c), 4),
            "min_obstacle_dist_m": round(float(min_d), 3) if (min_d is not None and math.isfinite(min_d)) else None,
            "collided": coll_s,
        }
        if st_meta:
            tel["lane_offset_m"] = st_meta["lane_offset_m"]
            tel["heading_err_rad"] = st_meta["heading_err_rad"]
        if st_vec is not None:
            tel["ego_state"] = [round(float(x), 4) for x in st_vec]
        return tel

    def _measured_tracks(self):
        """Kinematic tracks, those of the crash vehicles up to the crash. Who hits a barrier does not take it away."""
        ex = self.plan.get("expect") or {}
        if ex.get("with") == "roadside":
            return [a["kinematic_track"] for k, a in self.plan["agents"].items() if a.get("kinematic_track") and k not in ex["actors"]]
        t_x = float(ex["time_s"]) if ex.get("type") == "collision" and ex.get("time_s") is not None else None
        return [[q for q in a["kinematic_track"] if t_x is None or k not in (ex.get("actors") or []) or q[0] <= t_x]
                for k, a in self.plan["agents"].items() if a.get("kinematic_track")]

    def _check_barrier_contact(self, now, now_abs):
        """The vehicle that is expected to hit a barrier is moved along its measured path, without a collision sensor: compare the bodies."""
        ex = self.plan.get("expect") or {}
        who = (ex.get("actors") or [None])[0]
        if ex.get("with") != "roadside" or who not in self.actors or not self.actors[who].is_alive or now < 0.4:
            return
        if self.barriers is None:
            self.barriers = [(b, b.get_location()) for b in self.world.get_actors(self.barrier_ids)]
        car = self.actors[who]
        at = car.get_location()
        hit = next((b for b, p in self.barriers if math.hypot(p.x - at.x, p.y - at.y) < 7.0 and detect_obb_contact(car, b, margin=0.06)), None)
        if hit is not None and not self.at_barrier:
            yaw = car.get_transform().rotation.yaw
            p = hit.get_location()
            self.collisions.append({"t": round(now_abs, 2), "t_sim": round(now_abs - self.t0_abs[0], 2) if self.t0_abs[0] is not None else round(now, 2),
                                    "actor": who, "other": "static.prop.barrier", "other_id": hit.id, "impulse": 250.0, "impulse_vec": None,
                                    "ego_yaw": round(yaw, 1), "rel": [round(v, 2) for v in rel_in_frame(p.x - at.x, p.y - at.y, yaw)]})
        self.at_barrier = hit is not None

    def _promote_kin_to_idm(self, k_aid, t_sim_cur, hazard=False):
        """Hand a kinematic background vehicle cleanly over to live CARLA IDM physics so it yields
        and stops smoothly behind an upstream crash or traffic hazard."""
        import carla
        k_act = self.actors.get(k_aid)
        if k_act is None or not getattr(k_act, "is_alive", False):
            return False
        kt_r = (self.pa.get(k_aid) or {}).get("kinematic_track") or []
        pose_r = sample_kinematic_track(kt_r, t_sim_cur)
        if pose_r is None or pose_r[3] < -0.1:              # whoever reverses does not drive into what is in front
            return False
        wp = self.world.get_map().get_waypoint(carla.Location(pose_r[0], -pose_r[1], k_act.get_location().z), project_to_road=True)
        if wp is not None and wp.transform.location.distance_2d(carla.Location(pose_r[0], -pose_r[1], 0.0)) > 0.5 * wp.lane_width + 0.5:
            return False                                    # beside the lanes it does not follow them: it stays where it was measured
        try:
            k_act.set_simulate_physics(True)
            _, _, kh_d, ksp = pose_r
            y_rad = math.radians(-float(kh_d))
            k_act.set_target_velocity(carla.Vector3D(ksp * math.cos(y_rad), ksp * math.sin(y_rad), 0.0))
            k_act.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.0, hand_brake=False))
        except Exception:
            return False
        rem_pts = [_RoutePoint(carla.Location(r[1], -r[2], 0.0)) for r in kt_r if r[0] >= t_sim_cur - 0.1]
        if len(rem_pts) < 2:
            rem_pts = [_RoutePoint(k_act.get_location())]
        fol_idm = IDMBackgroundFollower(
            k_act, rem_pts, max(float(ksp) * 3.6, 15.0),
            road_frame=(self.road_frame if single_road(self.road_pl) else None),
        )
        fol_idm.hazard_stop = bool(hazard)
        self.followers[k_aid] = fol_idm
        self.started[k_aid] = True
        self.kin_released[k_aid] = t_sim_cur
        self.idm_active.add(k_aid)
        return True

    def _sync_all_vehicle_lights(self, t_sim_cur):
        env_pl = self.plan.get("environment")
        for aid_l, act_l in list(self.actors.items()):
            if not getattr(act_l, "is_alive", False) or not str(getattr(act_l, "type_id", "")).startswith("vehicle."):
                continue
            spd_l = abs(self.kin_spd.get(aid_l, 0.0)) if self.is_kinematic(aid_l) else act_l.get_velocity().length()
            fol_l = self.followers.get(aid_l)
            brk_cmd = fol_l.brk if fol_l is not None else 0.0
            str_cmd = fol_l.str if fol_l is not None else 0.0
            crashed_l = bool(fol_l is not None and fol_l.crash_time is not None)
            is_brk, blnk = compute_dynamic_light_state(
                self.pa.get(aid_l), spd_l, self.prev_spd_light.get(aid_l), DT, t_sim_cur,
                brake_cmd=brk_cmd, steer_cmd=str_cmd, crashed=crashed_l,
            )
            self.prev_spd_light[aid_l] = spd_l
            lkey = (is_brk, blnk)
            if self.last_light_key.get(aid_l) != lkey:
                self.last_light_key[aid_l] = lkey
                _apply_vehicle_lights(act_l, env_pl, braking=is_brk, blinker=blnk)

    def _step_bg_and_handover(self, t_sim_cur, new_colls_slice):
        """Keep background kinematic traffic moving smoothly, promote approaching background cars
        to live IDM physics behind upstream crashes (hybrid mode), run pre/post-contact physics
        handover, and sync dynamic brake/blinker lights."""
        import carla
        dyn_vids = [k for k in self.actors if not self.is_kinematic(k) and getattr(self.actors[k], "is_alive", False)
                    and ((self.pa.get(k) or {}).get("mode") == "drive" or k in self.kin_released or k in self.static_hit)]
        # Hybrid kinematic -> IDM transition: after a crash, approaching background vehicles 6..45 m behind
        # the crash site switch to live IDM physics so they smoothly brake and queue instead of driving on rails.
        if self.bg_physics_mode in ("hybrid", "idm") and self.first_hit is not None:
            crashed_locs = [
                self.actors[k].get_location() for k in self.actors
                if (k in self.kin_released and k not in self.idm_active or k in self.followers and self.followers[k].crash_time is not None)
                and self.actors[k].is_alive
            ]
            for k_aid in [k for k in list(self.actors) if self.is_kinematic(k)]:
                k_act = self.actors[k_aid]
                if not k_act.is_alive:
                    continue
                kl = k_act.get_location()
                ky = math.radians(k_act.get_transform().rotation.yaw)
                fx_k, fy_k = math.cos(ky), math.sin(ky)
                for cl_ in crashed_locs:
                    rx, ry = cl_.x - kl.x, cl_.y - kl.y
                    ahead_k = rx * fx_k + ry * fy_k
                    lat_k = abs(-rx * fy_k + ry * fx_k)
                    if 6.0 <= ahead_k <= 45.0 and lat_k <= 4.5:
                        if self._promote_kin_to_idm(k_aid, t_sim_cur, hazard=(ahead_k <= 22.0 and lat_k <= 2.6)):
                            print(f"[motion] IDM handover: {k_aid} switched to live IDM physics behind crash at {t_sim_cur:.2f} s")
                        break
        for c_ev in new_colls_slice:
            hit_a = c_ev.get("actor")
            hit_b = self.id_of.get(c_ev.get("other_id"))
            on_rails = {k: track_velocity(sample_kinematic_track(self.pa[k]["kinematic_track"], t_sim_cur) or (0.0, 0.0, 0.0, 0.0))
                        for k in (hit_a, hit_b) if k and k in self.actors and self.is_kinematic(k)}
            for tgt_id, src_id in ((hit_b, hit_a), (hit_a, hit_b)):
                if not tgt_id or tgt_id not in self.actors:
                    continue
                if self.is_kinematic(tgt_id):
                    kt_h = self.pa[tgt_id]["kinematic_track"]
                    pose_h = sample_kinematic_track(kt_h, t_sim_cur) or (0.0, 0.0, 0.0, self.kin_spd.get(tgt_id, 0.0))
                    if release_kinematic_to_physics(self.actors[tgt_id], pose_h, hitter_actor=self.actors.get(src_id),
                                                    impulse_vec=c_ev.get("impulse_vec"), carla_mod=carla,
                                                    hitter_vel=on_rails.get(src_id)):
                        self.kin_released[tgt_id] = t_sim_cur
                        print(f"[motion] physics handover: {tgt_id} released on contact with {src_id} at {t_sim_cur:.2f} s")
                elif (self.pa.get(tgt_id) or {}).get("mode") == "static" and tgt_id not in self.static_hit and c_ev.get("other", "").startswith("vehicle"):
                    self.static_hit[tgt_id] = t_sim_cur
                    try:
                        self.actors[tgt_id].apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.0, hand_brake=False))
                    except Exception:
                        pass
        for k_aid in [k for k in list(self.actors) if self.is_kinematic(k)]:
            k_act = self.actors[k_aid]
            if not k_act.is_alive:
                continue
            for d_aid in dyn_vids:
                if d_aid == k_aid:
                    continue
                d_fol = self.followers.get(d_aid)
                d_crashed = bool((d_fol is not None and d_fol.crash_time is not None) or d_aid in self.kin_released or d_aid in self.static_hit)
                if imminent_kinematic_contact(self.actors[d_aid], k_act, self.kin_spd.get(k_aid, 0.0), dyn_crashed=d_crashed):
                    kt_h = self.pa[k_aid]["kinematic_track"]
                    pose_h = sample_kinematic_track(kt_h, t_sim_cur) or (0.0, 0.0, 0.0, self.kin_spd.get(k_aid, 0.0))
                    if release_kinematic_to_physics(k_act, pose_h, hitter_actor=None, carla_mod=carla):
                        self.kin_released[k_aid] = t_sim_cur
                        print(f"[motion] physics handover: {k_aid} released before impact with {d_aid} at {t_sim_cur:.2f} s")
                    break
        for s_aid in [k for k in list(self.actors) if (self.pa.get(k) or {}).get("mode") == "static" and k not in self.static_hit]:
            s_act = self.actors[s_aid]
            if not s_act.is_alive or not s_act.type_id.startswith("vehicle"):
                continue
            for d_aid in dyn_vids:
                if d_aid == s_aid:
                    continue
                d_fol = self.followers.get(d_aid)
                d_crashed = bool((d_fol is not None and d_fol.crash_time is not None) or d_aid in self.kin_released or d_aid in self.static_hit)
                if imminent_kinematic_contact(self.actors[d_aid], s_act, 0.0, dyn_crashed=d_crashed):
                    self.static_hit[s_aid] = t_sim_cur
                    try:
                        s_act.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.0, hand_brake=False))
                    except Exception:
                        pass
                    break
        for r_aid, t_rel in list(self.kin_released.items()):
            if r_aid in self.idm_active:
                continue
            r_act = self.actors.get(r_aid)
            if r_act is not None and r_act.is_alive:
                try:
                    self.kin_spd[r_aid] = r_act.get_velocity().length()
                    plan_r, go_on = self.pa.get(r_aid) or {}, None
                    if t_sim_cur - t_rel >= 0.1 and t_sim_cur + BACK_S <= float(plan_r.get("measured_until") or -1.0):
                        go_on = back_on_track(r_act, plan_r["kinematic_track"], t_sim_cur, carla)      # it was seen to drive on
                    if go_on is not None:
                        r_act.apply_control(go_on)
                    elif t_sim_cur - t_rel >= 0.65:
                        r_act.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.55, hand_brake=False))
                except Exception:
                    pass
        for s_aid, t_sh in list(self.static_hit.items()):
            s_act = self.actors.get(s_aid)
            if s_act is not None and s_act.is_alive and t_sim_cur - t_sh >= 0.8:
                try:
                    s_act.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.55, hand_brake=False))
                except Exception:
                    pass
        for aid in [k for k in self.wheels if not self.is_kinematic(k)]:
            self.wheels.pop(aid).release()                      # the physics has them now
        for aid in [k for k in list(self.actors) if self.is_kinematic(k)]:
            actor = self.actors[aid]
            if not actor.is_alive:
                continue
            kt = self.pa[aid]["kinematic_track"]
            if aid not in self.wheels:
                self.wheels[aid] = SteeredWheels(actor, carla)
            self.wheels[aid].update(kt, t_sim_cur, DT)
            pose = sample_kinematic_track(kt, t_sim_cur)
            if pose is None:
                # Rule 1: never despawn vehicles mid-scenario; clamp smoothly to start/end pose with zero speed
                ref_row = kt[0] if t_sim_cur < kt[0][0] else kt[-1]
                pose = (float(ref_row[1]), float(ref_row[2]), float(ref_row[3]), 0.0)
            kx, ky, kh_deg, kspd = pose
            z_hint = self.kin_z.get(aid, 0.0)
            fk = self.road_pl.get("fork")
            if fk and self.road_pl.get("centerline"):
                ks_f, kd_f = self.road_frame.to_sd(kx, ky)
                if ks_f >= float(fk.get("s_b", 1e9)):
                    secs_f = self.road_pl.get("sections") or []
                    sc_f = next((x for x in secs_f if ks_f < float(x["s1"])), secs_f[-1]) if secs_f else {"m": 0, "n": int(self.road_pl.get("lanes", 2))}
                    on_br = (kd_f > -int(sc_f["m"]) * lane_width(self.road_pl)) if fk.get("side") == "left" else (kd_f < -(int(sc_f["m"]) + int(sc_f["n"])) * lane_width(self.road_pl))
                    if on_br:
                        _, z_br = _fork_disp(fk, ks_f)
                        z_hint = z_br
            wp = self.world.get_map().get_waypoint(carla.Location(kx, -ky, z_hint), project_to_road=True)
            z_road = (wp.transform.location.z + 0.05) if wp is not None else max(z_hint, self.kin_z.get(aid, 0.2))
            pitch = wp.transform.rotation.pitch if wp is not None else 0.0
            if wp is not None and wp.transform.location.distance_2d(carla.Location(kx, -ky, 0.0)) > 0.5 * wp.lane_width + OFF_ROAD_M:
                z_road, pitch = ground_height(self.world, kx, -ky, wp.transform.location.z, carla) + 0.05, 0.0      # on the grass
            if wp is not None:
                w_rad = math.radians(wp.transform.rotation.yaw)
                c_rad = math.radians(-kh_deg)
                if math.cos(w_rad) * math.cos(c_rad) + math.sin(w_rad) * math.sin(c_rad) < 0.0:
                    pitch = -pitch
            self.kin_z[aid], self.kin_spd[aid] = z_road, kspd
            actor.set_transform(carla.Transform(carla.Location(kx, -ky, z_road), carla.Rotation(pitch=pitch, yaw=-kh_deg, roll=0.0)))
        self._sync_all_vehicle_lights(t_sim_cur)

    # ------------------------------------------------------------------ phase 2: simulate
    def simulate(self):
        import carla
        from agents.stages.stage5_simulation import ego_control
        self.t_end, self.first_hit = float(self.plan.get("duration_s", 15)), None
        self.tick, self.printed = 0, 0
        self.recorder = TrajectoryRecorder()                 # raw poses of every actor, every tick -> <scene>_trajectories.json
        while self.tick * DT < self.t_end + 3.0:
            now = self.tick * DT
            for aid in list(self.pending_spawns):
                if now < self.pending_spawns[aid]:
                    continue
                self.pending_spawns.pop(aid)
                actor = self._spawn_one(aid, self.agents[aid])
                if actor is None:
                    continue
                self.actors[aid] = actor
                _apply_vehicle_lights(actor, self.plan.get("environment"))
                self.spawned_ids.append(actor.id)
                self.id_of[actor.id] = aid
                spec_d = self.pa[aid]
                if self.is_kinematic(aid):
                    try:
                        actor.set_simulate_physics(False)
                    except Exception:
                        pass
                    self.kin_z[aid] = actor.get_location().z
                    self.kin_spd[aid] = float(spec_d["kinematic_track"][0][4])
                    json.dump(self.spawned_ids, open(self.ids_fn, "w"))
                else:
                    if actor.type_id.startswith("vehicle"):
                        s = self.world.spawn_actor(self.bp_lib.find("sensor.other.collision"), carla.Transform(), attach_to=actor)
                        s.listen(lambda ev, aid=aid: self.record_contact(ev, aid))
                        self.sensors.append(s)
                        self.spawned_ids.append(s.id)
                        actor.apply_control(carla.VehicleControl(brake=0.0, hand_brake=False))
                    json.dump(self.spawned_ids, open(self.ids_fn, "w"))
                    if spec_d["mode"] == "drive":
                        fol = self.make_follower(aid, actor, spec_d)
                        fol.stop_at = spec_d.get("stop_at_s")
                        if spec_d.get("speed_profile") and not spec_d.get("intercept"):
                            fol.profile = spec_d["speed_profile"]
                        self.followers[aid] = fol
                        self.peak[aid] = {"long": 0.0, "lat": 0.0}
                        if spec_d.get("already_moving", False):
                            tl = fol.route[min(fol.i + 3, len(fol.route) - 1)].transform.location
                            vl_x, vl_y = self.agents[aid]["location"][0], self.agents[aid]["location"][1]
                            dd = max(math.hypot(tl.x - vl_x, tl.y - vl_y), 1e-3)
                            prof = spec_d.get("speed_profile")
                            sp = (profile_speed(prof, now) if prof and not spec_d.get("intercept") else float(spec_d.get("speed_kmh", 40))) / 3.6
                            lvx, lvy = (tl.x - vl_x) / dd * sp, (tl.y - vl_y) / dd * sp
                            actor.set_target_velocity(carla.Vector3D(lvx, lvy, 0.0))
                            self.pending_launch_vel[aid] = (lvx, lvy, 0.0)
                self.started[aid], self.start_time[aid] = True, round(now, 2)
            self._step_bg_and_handover(now, self.collisions[self.printed:])
            for aid, spec in self.pa.items():
                if aid not in self.actors or spec["mode"] == "static" or aid in self.started:
                    continue
                trig = spec.get("start") or {"type": "time", "t": 0.0}
                go = (now >= float(trig.get("t", 0))) if trig["type"] == "time" else (self.ref_ttc(trig) <= float(trig.get("seconds", 2)))
                if go:
                    self.started[aid] = True
                    self.start_time[aid] = round(now, 2)
                    if spec["mode"] == "drive":
                        self.actors[aid].apply_control(carla.VehicleControl(brake=0.0, hand_brake=False))
                        if spec.get("already_moving", False) and aid in self.followers:
                            vx, vy = _launch_velocity_vec(self.actors[aid], self.followers[aid], spec, now=now)
                            self.actors[aid].set_target_velocity(carla.Vector3D(vx, vy, 0.0))
                            self.pending_launch_vel[aid] = (vx, vy, 0.0)
            now_abs = self.world.get_snapshot().timestamp.elapsed_seconds
            for c in self.collisions[self.printed:]:
                if c["actor"] == self.ego and not c["other"].startswith(("vehicle", "walker")):
                    print(f"[motion] the ego car touched {c['other']} at {c['t_sim']} s")
            self.printed = len(self.collisions)
            for aid, fol in self.followers.items():            # a lead car that brakes when the ego car is about ttc_s away
                bt = self.pa[aid].get("brake_trigger")
                ref = self.actors.get(bt.get("who", self.ego)) if bt else None
                if ref is not None and aid in self.started and fol.v.is_alive and ref.is_alive and (fol.stop_at is None or fol.stop_at > now):
                    rl, ll, tf = ref.get_location(), fol.v.get_location(), ref.get_transform().get_forward_vector()
                    ahead = (ll.x - rl.x) * tf.x + (ll.y - rl.y) * tf.y
                    if ahead > 0.0:
                        vr, vl = ref.get_velocity(), fol.v.get_velocity()
                        closing = (vr.x - vl.x) * tf.x + (vr.y - vl.y) * tf.y
                        if ttc(ahead - CAR_LENGTH, closing) <= float(bt.get("ttc_s", 2.0)):
                            fol.stop_at = now
            self._check_barrier_contact(now, now_abs)
            # Catch physical bumper contact between the expected collision pair on the exact tick it occurs
            # (UE5 Chaos physics can impart a glancing PIT torque 0.5+ s before sensor.other.collision fires).
            exp_chk = self.plan.get("expect") or {}
            exp_pair_chk = exp_chk.get("actors") or []
            if exp_chk.get("type") == "collision" and len(exp_pair_chk) == 2 and now > 0.4:
                ea_id, eb_id = exp_pair_chk[0], exp_pair_chk[1]
                has_pair_rec = any({c["actor"], self.id_of.get(c["other_id"])} == {ea_id, eb_id} for c in self.collisions)
                if not has_pair_rec and ea_id in self.actors and eb_id in self.actors and detect_obb_contact(self.actors[ea_id], self.actors[eb_id], margin=0.06):
                    for a_k, b_k in ((ea_id, eb_id), (eb_id, ea_id)):
                        aa, ab = self.actors[a_k], self.actors[b_k]
                        la, lb = aa.get_location(), ab.get_location()
                        ya, yb = aa.get_transform().rotation.yaw, ab.get_transform().rotation.yaw
                        ea, eb = aa.bounding_box.extent, ab.bounding_box.extent
                        nx, ny = contact_normal((la.x, la.y), ya, (ea.x, ea.y), (lb.x, lb.y), yb, (eb.x, eb.y))
                        self.collisions.append({
                            "t": round(now_abs, 2),
                            "t_sim": round(now_abs - self.t0_abs[0], 2) if self.t0_abs[0] is not None else round(now, 2),
                            "actor": a_k,
                            "other": getattr(ab, "type_id", "vehicle.car"),
                            "other_id": ab.id,
                            "impulse": 250.0,
                            "impulse_vec": [round(250.0 * nx, 1), round(250.0 * ny, 1), 0.0],
                            "ego_yaw": round(ya, 1),
                            "rel": [round(v, 2) for v in rel_in_frame(lb.x - la.x, lb.y - la.y, ya)],
                            "other_yaw": round(yb, 1),
                            "other_rel": [round(v, 2) for v in rel_in_frame(la.x - lb.x, la.y - lb.y, yb)],
                        })
            for c in self.collisions:                          # both vehicles involved in a collision start braking immediately
                if c["other"].startswith(("vehicle", "walker")):
                    for cid_ in (c["actor"], self.id_of.get(c["other_id"])):
                        f_ = self.followers.get(cid_)
                        if f_ is not None and f_.crash_time is None:
                            f_.crash_time = c["t"]
            for aid, fol in self.followers.items():
                if aid in self.started and fol.v.is_alive:
                    self._drive(aid, fol, now_abs, now)
            if self.is_controlled and self.smart_target_id in self.actors and self.actors[self.smart_target_id].is_alive and self.ctrl_policy is not None:
                c_actor = self.actors[self.smart_target_id]
                prev_c = (self.ctrl_adapter.prev_steer, self.ctrl_adapter.prev_throttle, self.ctrl_adapter.prev_brake)
                st_vec, st_meta = ego_control.extract_ego_state(
                    c_actor, target_speed_ms=self.ctrl_target_speed_ms, route_xy=self.ctrl_route_xy,
                    prev_control=prev_c, prev_yaw_deg=self.ctrl_prev_yaw, dt=DT,
                )
                self.ctrl_prev_yaw = st_meta["yaw_deg"]
                min_d_c, near_rel_c = self._nearest_to_smart()
                obs_c = {"state": st_vec}
                if self.ctrl_last_raw_sensor:
                    if self.ctrl_last_raw_sensor.get("cameras"):
                        obs_c["cameras"] = self.ctrl_last_raw_sensor["cameras"]
                    for k_s in ("lidar", "lidar_bev", "lidar_sectors", "semantic_lidar", "radar_front"):
                        if k_s in self.ctrl_last_raw_sensor:
                            obs_c[k_s] = self.ctrl_last_raw_sensor[k_s]
                info_c = {
                    "t_sim": round(now, 3), "ego": st_meta, "control_actor": self.smart_target_id,
                    "min_obstacle_dist_m": round(min_d_c, 3) if math.isfinite(min_d_c) else None,
                    "nearest_obstacle_rel": near_rel_c,
                }
                raw_act = self.ctrl_policy.act(obs_c, info_c)
                if getattr(self.ctrl_policy, "quit_requested", False):
                    self.ctrl_quit = True
                    break
                c_actor.apply_control(self.ctrl_adapter.to_carla_control(raw_act, carla, speed_ms=st_meta["speed_ms"]))
                self.ctrl_last_obs = (st_vec, st_meta, min_d_c)
            for aid, spec in self.pa.items():
                if aid in self.actors and spec["mode"] == "walk" and aid in self.started:
                    w = self.actors[aid]
                    i = self.wp_idx.get(aid, 0)
                    if i < len(spec["path"]):
                        tx, ty = _to_carla(spec["path"][i])
                        loc = w.get_location()
                        dx, dy = tx - loc.x, ty - loc.y
                        d = math.hypot(dx, dy)
                        if d < 0.4:
                            self.wp_idx[aid] = i + 1
                        else:
                            cur = self.walker_speed.get(aid, 0.0)           # pedestrians accelerate at about 1.5 m/s^2
                            cur = min(float(spec.get("speed_ms", 1.4)), cur + 1.5 * DT)
                            self.walker_speed[aid] = cur
                            w.apply_control(carla.WalkerControl(direction=carla.Vector3D(dx / d, dy / d, 0.0), speed=cur))
                    else:
                        w.apply_control(carla.WalkerControl(speed=0.0))
            if self.first_person_spectator:
                try:
                    self._sync_first_person_spectator(lead_s=DT, update_history=True)
                except Exception:
                    pass
            self.paced_tick()
            self.pending_launch_vel.clear()
            self._capture_tick()
            if self.smart_rig is not None:
                if self.is_controlled and self.ctrl_last_obs is not None:
                    tel_s = self._smart_telemetry(now + DT, st_vec=self.ctrl_last_obs[0], st_meta=self.ctrl_last_obs[1], min_d=self.ctrl_last_obs[2])
                else:
                    md_s, _ = self._nearest_to_smart()
                    tel_s = self._smart_telemetry(now + DT, min_d=md_s)
                self.ctrl_last_raw_sensor = self.smart_rig.read_tick(timeout=0.5, telemetry=tel_s, record_frame=True)
                if self.ctrl_mode == "keyboard" and self.ctrl_policy is not None and hasattr(self.ctrl_policy, "update_hud"):
                    try:
                        self.ctrl_policy.update_hud(self.smart_rig.render_mosaic(self.ctrl_last_raw_sensor, telemetry=tel_s))
                    except Exception:
                        pass
            self.tick += 1
            self.recorder.record(self.tick * DT, self.actors, speed_overrides={k: abs(v) for k, v in self.kin_spd.items()})
            alive = {k: a.get_location() for k, a in self.actors.items() if a.is_alive}
            ks = sorted(alive)
            for ia in range(len(ks)):
                for ib in range(ia + 1, len(ks)):
                    d_ = alive[ks[ia]].distance(alive[ks[ib]])
                    key = ks[ia] + "-" + ks[ib]
                    if d_ < self.min_pair.get(key, 1e9):
                        self.min_pair[key] = d_
            if self.tick % 10 == 0:                              # trace every 0.5 s: position and speed, None once destroyed
                self.trace.append({"t": round(self.tick * DT, 2), **{k: ([round(a.get_location().x, 1), round(a.get_location().y, 1),
                              round(self.kin_spd[k] if self.is_kinematic(k) else a.get_velocity().length(), 1)] if a.is_alive else None)
                              for k, a in self.actors.items()}})
            hits = [c for c in self.collisions if not c["other"].startswith("static")
                    or c["other"].startswith("static.prop")]
            exp = self.plan.get("expect") or {}
            exp_pair = set(exp.get("actors", [])) if exp.get("type") in ("collision", "near_miss") and len(exp.get("actors", [])) == 2 else None
            if exp.get("with") == "roadside":
                hits = []                                       # it goes on: what the vehicle does after the barrier was measured too
            if exp_pair is not None:
                # the run ends 1.5 s after the expected event; other collisions are recorded but do not end it
                hits = [c for c in self.collisions if {c["actor"], self.id_of.get(c["other_id"])} == exp_pair]
            if hits and self.first_hit is None:
                self.first_hit = now
                try:
                    c0 = hits[0]
                    ha, hb = c0["actor"], self.id_of.get(c0["other_id"])
                    if ha in self.actors and hb in self.actors and self.actors[ha].is_alive and self.actors[hb].is_alive:
                        cur_yaw = self.actors[self.ego].get_transform().rotation.yaw if self.ego in self.actors and self.actors[self.ego].is_alive else self.ego_yaw
                        self.locked_cam_target = (ha, hb, cur_yaw)
                except Exception:
                    pass
            try:
                tgt_pose = self._chase_target_pose()
                if tgt_pose is not None:
                    self.cur_cam_pose = tgt_pose if self.cur_cam_pose is None else smooth_camera_pose(self.cur_cam_pose, tgt_pose, alpha=0.14)
                    self._apply_cam_pose(self.cur_cam_pose)
            except Exception:
                pass
            if not hits and now > 0.5:      # skip the start-up jump caused by the initial velocity
                for aid, fol in self.followers.items():
                    if aid in self.started and fol.v.is_alive:
                        acc, tf = fol.v.get_acceleration(), fol.v.get_transform()
                        fw, rt = tf.get_forward_vector(), tf.get_right_vector()
                        self.peak[aid]["long"] = max(self.peak[aid]["long"], abs(acc.x * fw.x + acc.y * fw.y))
                        self.peak[aid]["lat"] = max(self.peak[aid]["lat"], abs(acc.x * rt.x + acc.y * rt.y))
            if self.first_hit is not None and now > self.first_hit + 1.5:
                break

    # ------------------------------------------------------------------ phase 3: finish
    def finish(self):
        self.collect_results()
        self.hold_view()

    def collect_results(self):
        for c in self.collisions:
            c["other_actor"] = self.id_of.get(c["other_id"], c["other"])
        self.result["peak_accel_before_first_collision_ms2"] = {k: {a: round(b, 1) for a, b in v_.items()} for k, v_ in self.peak.items()}
        self.result["min_pair_dist_m"] = {k: round(v, 2) for k, v in sorted(self.min_pair.items(), key=lambda kv: kv[1])[:12]}
        self.result.update({"trace": self.trace, "events": self.collisions[:MAX_CONTACTS], "contacts_total": len(self.collisions) + self.overflow[0], "started_at_s": self.start_time, "sim_time_s": round(self.tick * DT, 2),
                       "actors_spawned": sorted(self.actors), "ego": self.ego})
        pair = [c for c in self.collisions if c["other"].startswith(("vehicle", "walker"))]
        if pair:
            self.result["outcome"] = "collision"
            self.result["first_collision"] = pair[0]
        elif self.collisions:
            self.result["outcome"] = "contact_with_scenery"
        if self.is_controlled:
            ctrl_hits = [
                c for c in self.collisions
                if (c["actor"] == self.smart_target_id or c.get("other_actor") == self.smart_target_id)
                and c["other"] != "static.road"
            ]
            self.result["control_mode"] = self.ctrl_mode
            self.result["control_actor"] = self.smart_target_id
            self.result["action_space"] = self.action_space
            self.result["avoided_crash"] = len(ctrl_hits) == 0
        if self.smart_rig is not None:
            self.result["sensor_preset"] = self.sensor_spec if isinstance(self.sensor_spec, str) else ",".join(self.sensor_spec)
            self.result["sensors_active"] = list(self.smart_rig.active_names)
            self.result["sensor_actor"] = self.smart_target_id

    def hold_view(self):
        """Let the final scene stay visible while finishing any camera glide."""
        import carla
        hold_ticks = 0 if self.ctrl_quit else int(self.hold_sec / DT)
        hold_printed = len(self.collisions)
        for hold_i in range(hold_ticks):
            hold_now = (self.tick + hold_i) * DT
            hold_now_abs = self.world.get_snapshot().timestamp.elapsed_seconds
            self._step_bg_and_handover(hold_now, self.collisions[hold_printed:])
            hold_printed = len(self.collisions)
            for aid, fol in self.followers.items():
                if aid in self.started and fol.v.is_alive:
                    self._drive(aid, fol, hold_now_abs, hold_now)
            if self.is_controlled and self.smart_target_id in self.actors and self.actors[self.smart_target_id].is_alive:
                self.actors[self.smart_target_id].apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.6))
            try:
                tgt_pose = self._chase_target_pose()
                if tgt_pose is not None and self.cur_cam_pose is not None:
                    self.cur_cam_pose = smooth_camera_pose(self.cur_cam_pose, tgt_pose, alpha=0.12)
                    self._apply_cam_pose(self.cur_cam_pose)
            except Exception:
                pass
            if self.first_person_spectator:
                try:
                    self._sync_first_person_spectator(lead_s=DT, update_history=True)
                except Exception:
                    pass
            self.paced_tick()
            self.pending_launch_vel.clear()
            self._capture_tick()
            if self.smart_rig is not None:
                md_h, _ = self._nearest_to_smart()
                self.smart_rig.read_tick(timeout=0.5, telemetry=self._smart_telemetry(hold_now + DT, min_d=md_h), record_frame=True)
        self.result["actors_alive_at_end"] = sorted(k for k, a in self.actors.items() if a.is_alive)

    def teardown(self):
        """The former `finally:` block: release writers / sensors, freeze actors, restore asynchronous mode."""
        import carla
        try:
            if self.spawned_ids:
                json.dump(self.spawned_ids, open(self.ids_fn, "w"))
        except Exception:
            pass
        if self.cam_writer is not None:
            try:
                self.cam_writer.release()
                if self.record_path and os.path.exists(self.record_path):
                    self.result["video_path"] = self.record_path
            except Exception:
                pass
        if self.smart_rig is not None:
            try:
                self.smart_rig.close()
                if self.sensor_video_path and os.path.exists(self.sensor_video_path):
                    self.result["sensor_video_path"] = self.sensor_video_path
                if self.sensor_save_dir and os.path.exists(self.sensor_save_dir):
                    self.result["sensor_data_dir"] = self.sensor_save_dir
            except Exception:
                pass
        if self.ctrl_policy is not None:
            try:
                self.ctrl_policy.close()
            except Exception:
                pass
        if self.dash_streams:
            dash_vids = {}
            for ds in self.dash_streams:
                try:
                    if ds["writer"] is not None:
                        ds["writer"].release()
                    if ds["path"] and os.path.exists(ds["path"]):
                        dash_vids[ds["aid"]] = ds["path"]
                except Exception:
                    pass
            self.result["dashcam_actors"] = [ds["aid"] for ds in self.dash_streams]
            if dash_vids:
                self.result["dashcam_videos"] = dash_vids
        for s in self.sensors:
            try:
                s.stop()
            except Exception:
                pass
        # Halt all live vehicles/walkers and lock the first-person spectator to the stationary vehicle BEFORE
        # restoring asynchronous mode so the car never coasts away from the camera at the end of a scenario.
        try:
            freeze_actors_for_exit(self.actors, carla)
            if self.first_person_spectator and self.fp_sync_fn[0] is not None:
                self.fp_sync_fn[0](lead_s=0.0, update_history=False)
            self.world.tick()
            if self.first_person_spectator and self.fp_sync_fn[0] is not None:
                self.fp_sync_fn[0](lead_s=0.0, update_history=False)
                self.world.tick()
        except Exception:
            pass
        try:
            self.world.apply_settings(carla.WorldSettings(synchronous_mode=False, fixed_delta_seconds=0.0))
            self.tm.set_synchronous_mode(False)
        except Exception as e:
            print("[motion] could not restore asynchronous mode:", e)

    def write_outputs(self):
        """Result JSON, then the trajectory export in its own try (a failed export never loses the result)."""
        res_fn = os.path.join(self.out_dir, f"{self.scene_id}_motion_result.json")
        json.dump(self.result, open(res_fn, "w"), indent=1)
        try:                                                # a failed export must never lose the run result
            meta = {aid: {"type": a["type"], "blueprint": self.actors[aid].type_id if aid in self.actors else None,
                          "color": self.plan["agents"].get(aid, {}).get("color")} for aid, a in self.agents.items()}
            self.recorder.save(os.path.join(self.out_dir, self.scene_id + TRAJ_SUFFIX), meta, DT)
            print(f"[motion] trajectories -> {self.scene_id}{TRAJ_SUFFIX}  (python -m agents.xosc_export {self.out_dir} {self.scene_id})")
        except Exception as e:
            print("[motion] could not save trajectories:", e)
        print(f"[motion] outcome: {self.result['outcome']}  ({res_fn})")
        return self.result
