"""Regression test: stage-nested modules resolve repo-root model/fixture paths (not agents/stages/...)."""
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class TestStageRepoRootPaths(unittest.TestCase):
    def test_stage_model_paths_resolve_to_repo_root(self):
        from agents.stages.stage01_video_analysis import stage01_depth_geom, stage01_lane_lines, stage01_vehicle_tracks
        from agents.stages.stage02_crash_analysis import stage02_depth_geom, stage02_lane_lines, stage02_vehicle_tracks
        from agents.stages.stage03_road_interpretation import stage03_depth_geom, stage03_lane_lines, stage03_vehicle_tracks
        from agents.stages.stage04_actor_interpretation import stage04_depth_geom, stage04_lane_lines, stage04_vehicle_tracks

        expected_root = str(ROOT)
        expected_twinlitenet = os.path.join(expected_root, "models", "twinlitenet")

        for mod in (stage01_depth_geom, stage02_depth_geom, stage03_depth_geom, stage04_depth_geom,
                    stage01_vehicle_tracks, stage02_vehicle_tracks, stage03_vehicle_tracks, stage04_vehicle_tracks):
            self.assertEqual(os.path.normcase(mod.ROOT), os.path.normcase(expected_root))

        for mod in (stage01_lane_lines, stage02_lane_lines, stage03_lane_lines, stage04_lane_lines):
            self.assertEqual(os.path.normcase(mod.MODEL_DIR), os.path.normcase(expected_twinlitenet))

    def test_stage11_xsd_path_exists(self):
        import importlib
        mod = importlib.import_module("agents.stages.stage11_check_export.phase2")
        xsd = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(mod.__file__))))),
            "tests", "fixtures", "OpenSCENARIO.xsd",
        )
        self.assertTrue(os.path.isfile(xsd), f"OpenSCENARIO.xsd not found at {xsd}")


if __name__ == "__main__":
    unittest.main()
