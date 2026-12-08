"""Unit and regression tests for the unified vehicle taxonomy, CARLA blueprint fallback resolver,
and type-preservation invariants across local_pipeline, scene_spec, scene_builder, motion_runner,
xosc_writer, traj_smoothing, and sensor_suite."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents import local_pipeline, motion_runner, scene_builder
from agents.stages.stage04_actor_interpretation import stage04_scene_spec as scene_spec
from agents.stages.stage10_simulation import stage10_sensor_suite as sensor_suite
from agents.stages.stage11_check_export import stage11_traj_smoothing as traj_smoothing
from agents.stages.stage10_simulation import stage10_vehicle_types as vehicle_types
from agents.stages.stage11_check_export import xosc_writer

XSD = Path(__file__).resolve().parent / "fixtures" / "OpenSCENARIO.xsd"


class _FakeBP:
    def __init__(self, bp_id):
        self.id = bp_id
        self.attrs = {}

    def has_attribute(self, k):
        return k == "color"

    def set_attribute(self, k, v):
        self.attrs[k] = v


class _FakeBPLib:
    def __init__(self, available_ids):
        self._bps = {bid: _FakeBP(bid) for bid in available_ids}

    def filter(self, pattern):
        if pattern.endswith("*"):
            pref = pattern[:-1]
            return [bp for bid, bp in self._bps.items() if bid.startswith(pref)]
        return [self._bps[pattern]] if pattern in self._bps else []

    def find(self, bp_id):
        if bp_id not in self._bps:
            raise RuntimeError("blueprint %s not found" % bp_id)
        return self._bps[bp_id]


class TestVehicleTypesRegistry(unittest.TestCase):
    def test_all_12_vehicle_types_present_in_all_downstream_tables(self):
        expected = {
            "car", "hatchback", "suv", "pickup", "van", "truck",
            "bus", "motorcycle", "bike", "police", "ambulance", "firetruck",
        }
        self.assertEqual(set(vehicle_types.VEHICLE_TYPES), expected)
        for vt in expected:
            self.assertIn(vt, scene_spec.ACTOR_TYPES)
            self.assertIn(vt, scene_builder.VEHICLE_TYPES)
            self.assertIn(vt, scene_builder.VEHICLE_HALF_LEN)
            self.assertIn(vt, motion_runner.VEHICLE_BLUEPRINTS)
            self.assertIn(vt, motion_runner.DASHCAM_MOUNTS)
            self.assertIn(vt, sensor_suite.VEHICLE_DIMENSIONS)
            self.assertIn(vt, traj_smoothing.LIMITS)
            self.assertIn(vt, xosc_writer.SPECS)
            self.assertGreater(vehicle_types.spec_for(vt)["height_m"], 0.8)

    def test_resolve_carla_blueprint_uses_fallback_chain_without_crashing(self):
        # Simulate a CARLA library missing f150 and fusorosa but having cybertruck and carlacola.actors
        lib = _FakeBPLib([
            "vehicle.dodge.charger",
            "vehicle.tesla.model3",
            "vehicle.tesla.cybertruck",
            "vehicle.carlacola.actors",
            "vehicle.sprinter.mercedes",
            "walker.pedestrian.0001",
        ])
        self.assertEqual(vehicle_types.resolve_carla_blueprint(lib, "pickup").id, "vehicle.tesla.cybertruck")
        self.assertEqual(vehicle_types.resolve_carla_blueprint(lib, "bus").id, "vehicle.carlacola.actors")
        self.assertEqual(vehicle_types.resolve_carla_blueprint(lib, "ambulance").id, "vehicle.sprinter.mercedes")
        self.assertEqual(vehicle_types.resolve_carla_blueprint(lib, "police").id, "vehicle.dodge.charger")
        self.assertEqual(vehicle_types.resolve_carla_blueprint(lib, "car", prefer_tesla=True).id, "vehicle.tesla.model3")
        self.assertEqual(vehicle_types.resolve_carla_blueprint(lib, "pedestrian").id, "walker.pedestrian.0001")

    def test_merge_vehicle_type_never_downgrades_fine_subtype_to_coarse_coco(self):
        self.assertEqual(vehicle_types.merge_vehicle_type("suv", "car", 0.70, 0.80), "suv")
        self.assertEqual(vehicle_types.merge_vehicle_type("van", "car", 0.65, 0.90), "van")
        self.assertEqual(vehicle_types.merge_vehicle_type("pickup", "truck", 0.60, 0.75), "pickup")
        self.assertEqual(vehicle_types.merge_vehicle_type("bus", "truck", 0.70, 0.80), "bus")
        self.assertEqual(vehicle_types.merge_vehicle_type("car", "suv", 0.60, 0.72), "suv")
        self.assertEqual(vehicle_types.merge_vehicle_type("truck", "pickup", 0.55, 0.68), "pickup")
        self.assertEqual(vehicle_types.merge_vehicle_type("car", "hatchback", 0.50, 0.60), "hatchback")

    def test_apply_replay_regression_does_not_overwrite_suv_c1_back_to_coarse_car(self):
        # Regression for d3_fast_1: when c1 (track_id=65) was classified as 'suv', a coarse COCO 'car' track
        # for the same vehicle must NOT downgrade it back to 'car'; and when tr_crash IS fine-classified ('suv'),
        # even a shifted impact adopts 'suv'.
        spec, _ = scene_spec.normalize({
            "road": {"type": "straight", "lanes_per_direction": 3, "one_way": True},
            "ego": {"lane": "right", "speed_kmh": 65.0, "behavior": "cruise"},
            "actors": [{"id": "c1", "type": "suv", "relation": "beside", "lane": "left",
                        "behavior": "cutting_in", "speed_kmh": 40.0, "color": "black"}],
            "event": {"type": "collision", "actor_id": "c1", "time_s": 8.2},
        })
        spec["actors"][0]["track_id"] = 65
        cut_tr = {
            "id": 65, "type": "car", "type_confidence": 0.50, "color": "white", "kind": "same",
            "t": [9.0, 9.2, 9.4, 9.6, 9.8],
            "s": [130.0, 132.0, 134.0, 136.0, 138.0],
            "z": [10.0, 9.0, 8.0, 7.0, 6.0],
            "d": [6.8, 5.9, 5.0, 4.1, 3.2],
            "v": [10.0] * 5, "first_t": 9.0, "last_t": 9.8,
        }
        scene = {"tracks": [cut_tr], "lane_samples": [], "t_v0": 0.2}
        local_pipeline.apply_replay(spec, scene, 8.2, log_fn=lambda m: None)
        c1 = next(a for a in spec["actors"] if a["id"] == "c1")
        self.assertEqual(c1["type"], "suv")

    def test_scene_spec_preserves_new_types_turning_kind_and_higher_caps(self):
        actors = [{"id": "a%d" % i, "type": vt, "relation": "ahead", "distance_m": 10 + 5 * i}
                  for i, vt in enumerate(("pickup", "bus", "hatchback", "police", "ambulance", "firetruck", "suv", "van"))]
        replay = [{"id": "r%d" % i, "type": "bus" if i % 2 else "pickup", "kind": "turning",
                   "type_confidence": 0.88, "orientation": "oblique",
                   "path": [[0.0, 10.0 + i, 3.5], [1.0, 15.0 + i, 1.0]], "speed": [[0.0, 20.0], [1.0, 18.0]]}
                  for i in range(40)]
        spec, err = scene_spec.normalize({"ego": {"type": "suv"}, "actors": actors, "replay": replay})
        self.assertIsNone(err)
        self.assertEqual(spec["ego"]["type"], "suv")
        self.assertEqual([a["type"] for a in spec["actors"]],
                         ["pickup", "bus", "hatchback", "police", "ambulance", "firetruck", "suv", "van"])
        self.assertEqual(len(spec["replay"]), 40)
        self.assertEqual(spec["replay"][0]["kind"], "turning")
        self.assertAlmostEqual(spec["replay"][0]["type_confidence"], 0.88)
        self.assertEqual(spec["replay"][0]["orientation"], "oblique")

    def test_all_12_vehicle_types_build_valid_xosc(self):
        ts = [0.1 * i for i in range(6)]
        entities = []
        for idx, vt in enumerate(vehicle_types.VEHICLE_TYPES):
            entities.append({
                "name": "v%d" % (idx + 1), "ego": (idx == 0), "kind": "vehicle", "vtype": vt,
                "blueprint": vehicle_types.VEHICLE_BLUEPRINTS[vt], "color": "200,200,200",
                "times": ts, "x": [idx * 12.0 + 5.0 * ti for ti in ts], "y": [-1.75] * 6, "h": [0.0] * 6, "v": [5.0] * 6,
            })
        sc = {"scene_id": "all_types", "duration": 1.0, "xodr": "all_types.xodr", "entities": entities}
        root = xosc_writer.build_xosc(sc)
        self.assertEqual(len(root.findall("Entities/ScenarioObject")), len(vehicle_types.VEHICLE_TYPES))
        try:
            import xmlschema  # noqa: F401
            has_xsd = XSD.exists()
        except ImportError:
            has_xsd = False
        if has_xsd:
            with tempfile.TemporaryDirectory() as tmp:
                xosc_writer.write_openscenario_xosc(sc, Path(tmp) / "all_types.xosc", xsd_path=XSD)


if __name__ == "__main__":
    unittest.main()
