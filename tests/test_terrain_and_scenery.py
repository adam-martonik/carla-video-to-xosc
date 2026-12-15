"""Regression tests for HUD speed despiker, OpenDRIVE elevationProfile, and UE5 biome scenery."""
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET

from agents.stages.stage1_perception import hud_ocr
from agents.stages.stage5_simulation import map_builder
from agents.stages.stage5_simulation import scenery_builder


class TestTerrainAndScenery(unittest.TestCase):
    def test_hud_speed_despiker(self):
        # Despiker flattens single-frame OCR misread (41 MPH -> 66 km/h spike inside 53 km/h readings)
        rows = [
            {"t": 5.5, "speed_kmh": 56.0},
            {"t": 6.0, "speed_kmh": 55.0},
            {"t": 7.0, "speed_kmh": 74.0},   # bad OCR spike
            {"t": 8.0, "speed_kmh": 53.0},
            {"t": 8.5, "speed_kmh": 52.0},
        ]
        clean = hud_ocr.despike_speeds(rows)
        self.assertAlmostEqual(clean[2]["speed_kmh"], 55.0, delta=1.0)

    def test_xodr_elevation_profile_writer(self):
        xodr_xml = """<?xml version="1.0" encoding="utf-8"?>
<OpenDRIVE>
  <road name="r1" length="120.0" id="1" junction="-1">
    <planView><geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="120.0"><line/></geometry></planView>
    <lanes><laneSection s="0.0"><center><lane id="0" type="none"/></center></laneSection></lanes>
  </road>
</OpenDRIVE>"""
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "test.xodr")
            with open(p, "w", encoding="utf-8") as f:
                f.write(xodr_xml)
            n = map_builder.apply_elevation_profile(p, [[0.0, 0.0], [40.0, 1.6], [80.0, 3.2], [120.0, 4.0]])
            self.assertEqual(n, 1)
            tree = ET.parse(p)
            elevs = tree.getroot().findall(".//elevationProfile/elevation")
            self.assertEqual(len(elevs), 3)
            self.assertAlmostEqual(float(elevs[1].get("a")), 1.6, places=2)

    def test_decorative_scenery_disabled_by_default_and_occluder_aabb_guard_enforced(self):
        # Rule 4: Decorative cities, buildings, poles, and foliage are NEVER spawned by default
        # (even if legacy biome / roadside_features fields are supplied).
        rp_hw = {
            "centerline": [[0.0, 0.0], [200.0, 0.0]],
            "lanes": 4, "one_way": True, "shoulder_m": 3.0,
            "biome": "desert_highway", "roadside_features": "streetlights_gantry",
        }
        self.assertEqual(scenery_builder.plan_scenery_placements(rp_hw), [])

        rp_cr = {"centerline": None, "lanes": 3, "one_way": False, "shoulder_m": 3.0, "biome": "urban_downtown"}
        self.assertEqual(scenery_builder.plan_scenery_placements(rp_cr), [])

        # Explicit occlusion_structures: off-road corner wall is allowed, while any building encroaching the
        # crossroad carriageway (Video 3 apartment-in-road regression) is rejected both pre-spawn and via UE5 AABB.
        rp_occ = {
            "centerline": [[100.0, 0.0], [100.0, 200.0]], "lane_lines": [{"width_m": 21.0, "line": [[0.0, 100.0, 0.0], [200.0, 100.0, 0.0]]}], "lanes": 3, "one_way": False, "shoulder_m": 3.0,
            "occlusion_structures": [
                {"x": 100.0, "y": -100.0, "yaw": 0.0, "extent": [6.0, 6.0, 6.0], "kind": "wall"},      # IN junction -> rejected!
                {"x": 60.0, "y": -108.0, "yaw": 0.0, "extent": [2.0, 2.0, 3.0], "kind": "wall"},       # ON the side road -> rejected!
                {"x": 75.0, "y": -75.0, "yaw": 0.0, "extent": [2.0, 2.0, 3.0], "kind": "wall"},        # corner clear -> allowed
            ],
        }
        items_occ = scenery_builder.plan_scenery_placements(rp_occ)
        self.assertEqual(len(items_occ), 1)
        self.assertAlmostEqual(items_occ[0]["x"], 75.0)
        self.assertTrue(scenery_builder.box_clears_road(rp_occ, 75.0, -75.0, 2.0, 2.0, 0.0))
        self.assertFalse(scenery_builder.box_clears_road(rp_occ, 100.0, -100.0, 6.0, 6.0, 0.0))

        # UE5 post-spawn bounding_box guard: a mesh whose actual UE5 AABB/pivot extends onto the road is destroyed
        import types
        destroyed = []

        class _FakeActor:
            def __init__(self, aid, loc_xy, ext_xy, offset_xy=(0.0, 0.0)):
                self.id = aid
                self._loc = types.SimpleNamespace(x=loc_xy[0], y=loc_xy[1], z=0.0)
                self._rot = types.SimpleNamespace(pitch=0.0, yaw=0.0, roll=0.0)
                self.bounding_box = types.SimpleNamespace(
                    location=types.SimpleNamespace(x=offset_xy[0], y=offset_xy[1], z=4.0),
                    extent=types.SimpleNamespace(x=ext_xy[0], y=ext_xy[1], z=4.0),
                )
            def get_transform(self):
                return types.SimpleNamespace(location=self._loc, rotation=self._rot)
            def destroy(self):
                destroyed.append(self.id)

        class _FakeBP:
            def has_attribute(self, k):
                return k in ("mesh_path", "role_name")
            def set_attribute(self, k, v):
                pass

        class _FakeLib:
            def filter(self, pat):
                return [_FakeBP()]

        class _FakeWorld:
            def get_map(self):
                return None
            def try_spawn_actor(self, bp, tf):
                # Huge apartment mesh (14 m half-extent) placed at (75, -75) overflows into the crossroad arm (x=86.5)!
                return _FakeActor(999, (tf.location.x, tf.location.y), (14.0, 14.0))

        fake_carla = types.SimpleNamespace(
            Location=lambda x=0, y=0, z=0: types.SimpleNamespace(x=x, y=y, z=z),
            Rotation=lambda pitch=0, yaw=0, roll=0: types.SimpleNamespace(pitch=pitch, yaw=yaw, roll=roll),
            Transform=lambda loc, rot: types.SimpleNamespace(location=loc, rotation=rot),
        )
        import sys
        from unittest import mock
        spawned_ids = []
        with mock.patch.dict(sys.modules, {"carla": fake_carla}):
            n_ok, n_fail = scenery_builder.spawn_scenery(_FakeWorld(), _FakeLib(), rp_occ, spawned_ids)
        self.assertEqual(n_ok, 0)
        self.assertEqual(n_fail, 1)
        self.assertEqual(destroyed, [999])
        self.assertEqual(spawned_ids, [])


if __name__ == "__main__":
    unittest.main()
