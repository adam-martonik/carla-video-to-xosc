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
        self.assertEqual({b[4] for b in blocks}, {"deck", "wall", "abutment"})
        for x, y, z, _, kind, size in blocks:
            if kind == "abutment":
                continue
            if kind == "deck":
                self.assertTrue(-9.0 < x < 12.5 and -4.0 < y < 7.5, (x, y))
            self.assertGreater(z - 0.5 * size, 4.2)                 # trucks fit under it
            if kind == "wall":                                      # beside the lanes, never on them
                self.assertTrue(y < -1.75 - 0.4 * BLOCK_M or y > 5.25 + 0.4 * BLOCK_M, y)
        deck = [(x, y) for x, y, _, _, k, _ in blocks if k == "deck"]
        for x in (-4.0, 0.0, 3.5, 7.0):                             # no holes
            for y in (-1.0, 1.7, 4.5):
                self.assertLess(min(max(abs(x - a), abs(y - b)) for a, b in deck), BLOCK_M)

    def test_the_ends_of_the_deck_stand_on_the_ground(self):
        blocks = plan_bridges(plan(6.0))
        for sign, edge in ((-1.0, -1.75), (1.0, 5.25)):             # the outer edges of the lanes below
            end = [b for b in blocks if b[4] == "abutment" and sign * b[0] > 0.0]
            for y in (-1.7, 0.0, 1.75, 3.5, 5.2):                   # under the whole width of the road, without a hole
                here = [b for b in end if abs(b[1] - y) <= 0.5 * b[5]]
                self.assertTrue(here, y)
                self.assertLess(min(b[2] - 0.5 * b[5] for b in here), 0.0)              # in the ground
                self.assertGreater(max(b[2] + 0.5 * b[5] for b in here), 5.8)           # up to the road
                face = min(sign * (b[0] - edge) - 0.5 * b[5] for b in here)
                deck = max(sign * (b[0] - edge) + 0.5 * BLOCK_M for b in blocks if b[4] == "deck")
                self.assertGreater(face, 3.5)                       # clear of the lanes and the shoulder
                self.assertLessEqual(face, deck + 0.1)              # no gap to the deck

    def test_the_deck_goes_on_over_open_ground_on_piers(self):
        p = plan(6.0)
        p["open_spans"] = [{"road": "over", "half_m": 6.0, "line": [[-float(x), 1.75, 6.0] for x in range(8, 61, 2)]}]
        blocks = plan_bridges(p)
        deck = [b[0] for b in blocks if b[4] == "deck"]
        self.assertLess(min(deck), -60.0)
        self.assertLess(max(deck), 12.5)                            # as before on the other side
        self.assertTrue(all(any(abs(x - d) < BLOCK_M for d in deck) for x in range(-60, 0, 2)))
        piers = sorted({round(b[0]) for b in blocks if b[4] == "pier"})
        self.assertGreaterEqual(len(piers), 2)
        self.assertLess(min(b[2] - 0.5 * b[5] for b in blocks if b[4] == "pier"), 0.0)
        self.assertLess(max(piers), -4)                             # not on the lanes below
        end = [b[0] for b in blocks if b[4] == "abutment" and b[0] < 0.0]
        self.assertLess(max(end), -60.0)                            # the abutment stands where the open ground ends

    def test_carla_draws_no_surface_over_open_ground(self):
        import os
        import tempfile
        import xml.etree.ElementTree as ET
        from agents.stages.stage5_simulation.roadside import open_below
        road = ('<road id="%d" junction="-1" length="200"><planView><geometry s="0" x="-100" y="%d" hdg="0" length="200"><line/></geometry></planView><lanes>'
                '<laneSection s="0"><center><lane id="0" type="none"/></center><right><lane id="-1" type="driving"><link/><width sOffset="0" a="3.5" b="0" c="0" d="0"/>'
                '<roadMark sOffset="0" type="solid" width="0.13"/></lane></right></laneSection></lanes><userData value="%s"/></road>')
        with tempfile.TemporaryDirectory() as out:
            path = os.path.join(out, "a.xodr")
            before = "<OpenDRIVE>" + road % (1, 0, "-over") + road % (2, 0, "main1") + "</OpenDRIVE>"
            with open(path, "w", encoding="utf-8") as f:
                f.write(before)
            got = ET.fromstring(open_below(path, [{"road": "over", "half_m": 6.0, "line": [[float(x), 0.0, 6.0] for x in range(-50, 1, 2)]}]))
            with open(path, encoding="utf-8") as f:
                self.assertEqual(f.read(), before)                  # the file keeps the road
        wide = {r.get("id"): [(float(q.get("s")), float(q.find("right/lane/width").get("a"))) for q in r.iter("laneSection")] for r in got.iter("road")}
        self.assertEqual([w for _, w in wide["1"]], [3.5, 0.0, 3.5])
        self.assertAlmostEqual(wide["1"][1][0], 46.0, delta=3.0)
        self.assertAlmostEqual(wide["1"][2][0], 106.0, delta=3.0)
        self.assertEqual(wide["2"], [(0.0, 3.5)])                   # the road below is not touched
        self.assertEqual({m.get("type") for m in got.iter("roadMark")}, {"solid"})

    def test_a_road_that_stops_beside_the_lanes_gets_a_pier(self):
        p = plan(6.0)
        for ln in p["lane_lines"][2:]:                              # it ends just beyond the lanes below; another lane lies 8 m further
            ln["line"] = [[max(q[0], -2.0), q[1], q[2]] for q in ln["line"]]
        p["lane_lines"].append(lane(-11.5, -100.0, -11.5, 100.0, 0.0))
        blocks = plan_bridges(p)
        pier = [b for b in blocks if b[4] == "pier"]
        self.assertTrue(pier)
        self.assertLess(min(b[2] - 0.5 * b[5] for b in pier), 0.0)
        self.assertGreater(max(b[2] + 0.5 * b[5] for b in pier), 4.4)
        for x, *_ in pier:
            self.assertTrue(-9.75 + 1.0 <= x - 0.5 * BLOCK_M and x + 0.5 * BLOCK_M <= -1.75 - 1.0, x)
        self.assertFalse([b for b in blocks if b[4] == "abutment" and b[0] < 0.0])
        self.assertLessEqual(min(b[0] for b in blocks if b[4] == "deck"), max(b[0] for b in pier))

    def test_no_wall_across_a_road_the_bridge_leads_into(self):
        lanes = [lane(0, 0, 100, 0, 0), lane(0, 3.5, 100, 3.5, 0), lane(50, 60, 50, -9, 6), lane(0, -11, 100, -11, 6)]
        for b in plan_bridges({"lane_lines": lanes, "shoulder_m": 2.0, "edge_left": "barrier", "edge_right": "barrier"}):
            if b[4] == "wall" and b[0] > 0:
                self.assertGreater(abs(b[1] + 11), 1.75 + 0.6)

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
