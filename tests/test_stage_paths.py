"""Regression test: stage-nested modules resolve repo-root model/fixture paths (not agents/stages/...)."""
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class TestStageRepoRootPaths(unittest.TestCase):
    def test_stage_model_paths_resolve_to_repo_root(self):
        from agents.stages.stage1_perception import depth_geom, lane_lines, vehicle_tracks

        for mod in (depth_geom, vehicle_tracks):
            self.assertEqual(os.path.normcase(mod.ROOT), os.path.normcase(str(ROOT)))
        self.assertEqual(os.path.normcase(lane_lines.MODEL_DIR), os.path.normcase(str(ROOT / "models" / "twinlitenet")))

    def test_simulation_xsd_path_exists(self):
        from agents.stages.stage5_simulation import scene
        xsd = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(scene.__file__))))),
            "tests", "fixtures", "OpenSCENARIO.xsd",
        )
        self.assertTrue(os.path.isfile(xsd), f"OpenSCENARIO.xsd not found at {xsd}")


if __name__ == "__main__":
    unittest.main()
