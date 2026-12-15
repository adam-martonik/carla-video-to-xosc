"""The five stages know each other only through files (agents/stages/README.md): no stage imports anything outside its own
folder, each one works with the others absent, and they run one after the other as separate processes."""
import ast
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents import local_pipeline, scene_builder
from agents.stages.stage4_imprint.run import imprint

STAGES = ROOT / "agents" / "stages"
NAMES = ("stage1_perception", "stage2_corner_case", "stage3_map", "stage4_imprint", "stage5_simulation")
FIXTURES = ROOT / "tests" / "fixtures"


def fixture(name):
    return json.loads((FIXTURES / (name + ".json")).read_text(encoding="utf-8"))


def run(args, cwd=ROOT):
    res = subprocess.run([sys.executable] + args, cwd=cwd, capture_output=True, text=True)
    if res.returncode:
        raise AssertionError(res.stdout + res.stderr)
    return res.stdout


class TestStageIsolation(unittest.TestCase):
    def test_stage_folders(self):
        self.assertEqual(sorted(p.name for p in STAGES.iterdir() if p.is_dir() and p.name != "__pycache__"), sorted(NAMES))

    def test_no_stage_imports_outside_its_folder(self):
        for name in NAMES:
            own = "agents.stages." + name
            for path in (STAGES / name).rglob("*.py"):
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                    if isinstance(node, ast.ImportFrom):
                        self.assertEqual(node.level, 0, "%s:%d relative import" % (path, node.lineno))
                        mods = [node.module]
                    elif isinstance(node, ast.Import):
                        mods = [a.name for a in node.names]
                    else:
                        continue
                    for m in mods:
                        if m.split(".")[0] in ("agents", "tests", "tools", "scripts", "experiments"):
                            self.assertTrue(m == own or m.startswith(own + "."), "%s:%d imports %s" % (path, node.lineno, m))

    def test_each_stage_imports_with_the_others_absent(self):
        for name in NAMES:
            with self.subTest(stage=name), tempfile.TemporaryDirectory() as tmp:
                dst = Path(tmp) / "agents" / "stages"
                shutil.copytree(STAGES / name, dst / name, ignore=shutil.ignore_patterns("__pycache__"))
                (dst / "__init__.py").write_text("")
                (dst.parent / "__init__.py").write_text("")
                mods = ["agents.stages.%s.%s" % (name, p.stem) for p in (dst / name).glob("*.py") if p.stem not in ("__init__", "__main__")]
                run(["-c", "import sys, importlib; sys.path.insert(0, sys.argv[1]); [importlib.import_module(m) for m in sys.argv[2:]]", tmp] + mods, cwd=tmp)
                run(["-m", "agents.stages." + name, "--help"], cwd=tmp)


class TestStagesInSequence(unittest.TestCase):
    def test_separate_processes_give_the_same_scene_as_build(self):
        for name in ("v1", "crash1", "v3"):
            with self.subTest(scene=name), tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
                scene_builder.build(fixture(name), a, "s")
                (Path(b) / "s_spec.json").write_text(json.dumps(fixture(name)), encoding="utf-8")
                for stage in NAMES[1:4]:
                    run(["-m", "agents.stages." + stage, "--out", b, "--scene-id", "s"])
                for suffix in ("_case.json", "_map.json", "_scene_obj.txt", "_motion.json", "_spec.json", ".nod.xml", ".edg.xml"):
                    self.assertEqual((Path(a) / ("s" + suffix)).read_text(encoding="utf-8"),
                                     (Path(b) / ("s" + suffix)).read_text(encoding="utf-8"), suffix)
                self.assertTrue((Path(b) / "s.net.xml").exists())

    def test_imprint_on_a_hand_written_map(self):
        """The imprint stage needs nothing from stage 3's code: a map described by hand (4 lanes of 3.5 m, one-way, heading
        north) takes the corner case of v1."""
        def own_map(out_dir, scene_id):
            lanes = [{"id": "r_%d" % i, "road": "r", "index": i, "width_m": 3.5, "from": "a", "to": "b", "ring": False, "next": [],
                      "line": [[50.0 + 3.5 * (3.5 - i), 0.0, 0.0], [50.0 + 3.5 * (3.5 - i), 800.0, 0.0]]} for i in range(4)]
            road = {"version": 2, "ego_lane": 1, "shoulder_m": 3.0, "lanes": lanes, "junctions": [],
                    "axis": {"lanes": 4, "lanes_opposite": 4, "lane_width_m": 3.5, "one_way": True, "centerline": [[50.0, 0.0], [50.0, 800.0]],
                             "length_m": 800.0, "end_s": 790.0, "sections": [{"s0": 0.0, "s1": 800.0, "n": 4, "m": 0}], "split": None, "roads": ["r"],
                             "start_s": 15.0, "branch_shape": {"diverge_d_m": 10.0, "diverge_len_m": 100.0, "rise_start_m": 55.0, "rise_len_m": 100.0}},
                    "road_plan": {"lanes": 4, "one_way": True, "my_own_key": 7}}
            Path(out_dir, scene_id + "_map.json").write_text(json.dumps(road), encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            plan = scene_builder.build(fixture("v1"), tmp, "s", map_stage=own_map)
            scene = ast.literal_eval(Path(tmp, "s_scene_obj.txt").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(plan["road"]["my_own_key"], 7)
            self.assertEqual(plan["expect"]["type"], fixture("v1")["event"]["type"])
            self.assertEqual(scene["v1"]["location"][0], 58.75)              # lane 1 from the right of 4: 2.5 lanes right of x = 50
            for vid, a in scene.items():
                self.assertTrue(50.0 <= a["location"][0] <= 64.0, (vid, a))  # on the carriageway
            self.assertFalse(Path(tmp, "s.net.xml").exists())

    def test_unknown_contract_version_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene_builder.build(fixture("v1"), tmp, "s")
            for suffix in ("_case.json", "_map.json"):
                fn = Path(tmp, "s" + suffix)
                good = fn.read_text(encoding="utf-8")
                fn.write_text(json.dumps({**json.loads(good), "version": 99}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "version 99"):
                    imprint(tmp, "s")
                fn.write_text(good, encoding="utf-8")

    def test_a_map_that_carla_rejects_is_an_error_and_not_another_road(self):
        spec = copy.deepcopy(fixture("v1"))
        spec["road"]["centerline"] = [[0.0, 0.0], [100.0, 0.0], [200.0, 10.0], [300.0, 30.0]]
        with tempfile.TemporaryDirectory() as tmp:
            scene_builder.build(spec, tmp, local_pipeline.SCENE_ID)
            before = Path(tmp, local_pipeline.SCENE_ID + "_spec.json").read_text(encoding="utf-8")
            with mock.patch("agents.stages.stage5_simulation.map_builder.build_and_load_map", side_effect=RuntimeError("bad map")):
                with self.assertRaisesRegex(RuntimeError, "bad map"):
                    local_pipeline.phase2(tmp, client=object())
            self.assertEqual(before, Path(tmp, local_pipeline.SCENE_ID + "_spec.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
