"""Stage 5: CARLA gets no place for lamps and trees where they would stand on another road."""
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from agents.stages.stage5_simulation.roadside import _cubic, keep_roads_free


def road(rid, x, y, hdg, length, widths=(3.5, 3.5), extra=""):
    lanes = "".join('<lane id="%d" type="driving"><link/><width sOffset="0" a="%s" b="0" c="0" d="0"/>%s</lane>' % (-i - 1, w, extra) for i, w in enumerate(widths))
    return ('<road id="%s" junction="-1" length="%s"><planView><geometry s="0" x="%s" y="%s" hdg="%s" length="%s"><line/></geometry></planView><lanes>'
            '<laneSection s="0"><center><lane id="0" type="none"/></center><right>%s</right></laneSection></lanes><userData value="%s"/></road>'
            % (rid, length, x, y, hdg, length, lanes, rid))


def cleared(*roads, inner=()):
    """{road id: [(s0, s1)] without lamps and trees}"""
    with tempfile.TemporaryDirectory() as d:
        fn = Path(d) / "m.xodr"
        fn.write_text("<OpenDRIVE>%s</OpenDRIVE>" % "".join(roads), encoding="utf-8")
        keep_roads_free(str(fn), inner)
        out = {}
        for r in ET.parse(fn).getroot().iter("road"):
            secs = r.findall("lanes/laneSection")
            ends = [float(s.get("s")) for s in secs[1:]] + [float(r.get("length"))]
            out[r.get("id")] = [(float(s.get("s")), e) for s, e in zip(secs, ends)
                                if float(s.findall("right/lane")[-1].find("width").get("a")) == 0.0]
            for s in secs:                                      # lanes stay numbered from the middle outwards
                ids = [int(ln.get("id")) for ln in s.findall("right/lane")]
                assert ids == [-i - 1 for i in range(len(ids))], ids
        return out


class Roadside(unittest.TestCase):
    def test_both_roads_are_cleared_where_they_cross(self):
        got = cleared(road("low", 0.0, 0.0, 0.0, 200.0), road("high", 100.0, -100.0, 1.5707963, 200.0))
        for rid in ("low", "high"):
            self.assertEqual(len(got[rid]), 1)
            a, b = got[rid][0]
            self.assertTrue(80.0 < a < 97.0 and 104.0 < b < 120.0, (rid, a, b))

    def test_a_road_on_its_own_keeps_its_lamps(self):
        self.assertEqual(cleared(road("a", 0.0, 0.0, 0.0, 200.0), road("b", 0.0, 60.0, 0.0, 200.0)), {"a": [], "b": []})

    def test_the_inner_side_of_a_fork_is_cleared_all_along(self):
        self.assertEqual(cleared(road("branch", 0.0, 0.0, 0.0, 200.0), inner=("branch",)), {"branch": [(0.0, 200.0)]})

    def test_lanes_keep_their_width_where_a_section_is_cut(self):
        taper = road("low", 0.0, 0.0, 0.0, 200.0).replace('a="3.5" b="0" c="0" d="0"/></lane></right>', 'a="3.5" b="-0.02" c="0.0001" d="0.0000002"/></lane></right>')
        want = lambda s: 3.5 - 0.02 * s + 0.0001 * s * s + 0.0000002 * s ** 3
        with tempfile.TemporaryDirectory() as d:
            fn = Path(d) / "m.xodr"
            fn.write_text("<OpenDRIVE>%s%s</OpenDRIVE>" % (taper, road("high", 100.0, -100.0, 1.5707963, 200.0)), encoding="utf-8")
            keep_roads_free(str(fn))
            secs = ET.parse(fn).getroot().find("road").findall("lanes/laneSection")
        self.assertEqual(len(secs), 3)
        for s in (10.0, 100.0, 150.0, 199.0):
            sec = [q for q in secs if float(q.get("s")) <= s][-1]
            lane = next(ln for ln in sec.findall("right/lane") if ln.get("id") == "-2")
            self.assertAlmostEqual(_cubic(lane.findall("width"), s - float(sec.get("s")), "sOffset"), want(s), places=3)


if __name__ == "__main__":
    unittest.main()
