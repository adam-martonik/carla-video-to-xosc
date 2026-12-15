"""Stage 1: where a bridge is, at which angle it crosses and how high it is, from its edges in the picture."""
import math
import unittest

from agents.stages.stage1_perception.bridge_view import DECK_M, interpret

F, CAM_H, V = 600.0, 1.3, 20.0


def edge(t_under, height, angle=90.0, until=2.6, noise=0.0):
    """What the camera sees of one lower edge: a straight line at `height` m that the car passes below at t_under. It runs to the left
    and, below 90 deg, away from the car: its left end is then lower in the picture (image slope: down is positive)."""
    out, i = [], 0
    while 0.1 * i <= until:
        t = 0.1 * i
        y = F * (height - CAM_H) / (V * (t_under - t)) + noise * (-1) ** i
        out.append((round(t, 2), y, math.tan(math.radians(angle - 90.0)) * y / F, 200.0))
        i += 1
    return out


class BridgeView(unittest.TestCase):
    def test_place_angle_and_height(self):
        got = interpret(edge(3.5, 5.5, noise=0.5), 2.8, F, V, CAM_H)
        self.assertAlmostEqual(got["t_under"], 3.5, delta=0.1)             # the edge left the picture long before
        self.assertAlmostEqual(got["angle_deg"], 90.0, delta=3.0)
        self.assertAlmostEqual(got["height_m"], 5.5 + DECK_M, delta=0.3)

    def test_an_oblique_bridge(self):
        for angle in (60.0, 120.0):
            self.assertAlmostEqual(interpret(edge(3.5, 5.5, angle), 2.8, F)["angle_deg"], angle, delta=3.0)

    def test_without_a_measured_speed_the_height_stays_open(self):
        self.assertIsNone(interpret(edge(3.5, 5.5), 2.8, F)["height_m"])

    def test_edges_that_do_not_come_closer_are_no_bridge(self):
        self.assertIsNone(interpret([(round(0.1 * i, 2), 60.0, 0.0, 200.0) for i in range(27)], 2.8, F))
        self.assertIsNone(interpret([], 2.8, F))


if __name__ == "__main__":
    unittest.main()
