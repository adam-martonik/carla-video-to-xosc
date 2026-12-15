"""The speed limit in curves (agents/stages/stage5_simulation/followers.py)."""
import math
import unittest
from types import SimpleNamespace as NS

from agents.stages.stage5_simulation.followers import RouteFollower


def follower(points):
    f = RouteFollower.__new__(RouteFollower)
    f.i, f.route = 0, [NS(transform=NS(location=NS(x=x, y=y, z=0.0))) for x, y in points]
    return f


def arc(radius, length, digits=2):
    return [(round(radius * math.sin(s / radius), digits), round(radius * (1 - math.cos(s / radius)), digits)) for s in range(0, length, 2)]


class TestCurveSpeed(unittest.TestCase):
    def test_rounded_points_are_no_bend(self):
        pts = [(round(s * math.cos(0.3), 2), round(s * math.sin(0.3), 2)) for s in range(0, 80, 2)]
        self.assertGreater(follower(pts).curve_speed() * 3.6, 130.0)
        v = math.sqrt(3.0 * 260.0)                                   # a wide motorway curve
        self.assertGreater(follower(arc(260.0, 80)).curve_speed(), 0.96 * v)

    def test_a_tight_turn_still_slows_the_car(self):
        for r in (8.0, 15.0, 30.0):
            v = follower(arc(r, int(min(r * 1.5, 60)))).curve_speed()
            self.assertLess(abs(v - math.sqrt(3.0 * r)), 0.12 * math.sqrt(3.0 * r), r)

    def test_short_routes(self):
        for n in (0, 1, 2, 3):
            self.assertGreater(follower([(2.0 * k, 0.0) for k in range(n)]).curve_speed(), 100.0)


if __name__ == "__main__":
    unittest.main()
