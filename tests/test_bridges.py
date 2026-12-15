"""Stage 5: a road that runs over another one gets a deck and walls; other roads do not."""
import unittest

from agents.stages.stage5_simulation.bridges import BLOCK_M, plan_bridges
from agents.stages.stage5_simulation.map_builder import _shoulder_lane


def lane(x0, y0, x1, y1, z):
    return {"width_m": 3.5, "line": [[x0, y0, z], [x1, y1, z]]}


def plan(height):
    low = [lane(0.0, -100.0, 0.0, 100.0, 0.0), lane(3.5, -100.0, 3.5, 100.0, 0.0)]
    high = [lane(-100.0, 0.0, 100.0, 0.0, height), lane(100.0, 3.5, -100.0, 3.5, height)]
    return {"lane_lines": low + high, "edge_left": "open", "edge_right": "open"}


class Bridges(unittest.TestCase):
    def test_deck_only_where_the_roads_cross(self):
        blocks = plan_bridges(plan(6.0))
        self.assertEqual({b[4] for b in blocks}, {"deck", "wall"})
        for x, y, z, _, kind in blocks:
            self.assertTrue(-9.0 < x < 12.5 and -4.0 < y < 7.5, (x, y))
            self.assertGreater(z - 0.5 * BLOCK_M, 4.2)              # trucks fit under it
            if kind == "wall":                                      # beside the lanes, never on them
                self.assertTrue(y < -1.75 - 0.4 * BLOCK_M or y > 5.25 + 0.4 * BLOCK_M, y)
        deck = [(x, y) for x, y, _, _, k in blocks if k == "deck"]
        for x in (-4.0, 0.0, 3.5, 7.0):                             # no holes
            for y in (-1.0, 1.7, 4.5):
                self.assertLess(min(max(abs(x - a), abs(y - b)) for a, b in deck), BLOCK_M)

    def test_crossings_at_the_same_height_get_nothing(self):
        self.assertEqual(plan_bridges(plan(0.0)), [])
        self.assertEqual(plan_bridges({}), [])
        self.assertEqual(plan_bridges(None), [])

    def test_shoulders_beside_a_bridge_keep_the_ground_away(self):
        for kind, mark in (("shoulder", "none"), ("driving", "solid")):
            lane_el = _shoulder_lane(-3, 3.0, kind)
            self.assertEqual((lane_el.get("type"), lane_el.find("roadMark").get("type")), (kind, mark))


if __name__ == "__main__":
    unittest.main()
