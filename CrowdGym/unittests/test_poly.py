import unittest

from crowd_gym.common.poly import BasePolygon


class TestBasePolygon(unittest.TestCase):

    def test_requires_at_least_three_points(self):
        with self.assertRaises(AssertionError):
            BasePolygon([(0, 0), (1, 0)])

    def test_points_are_ccw_preserved(self):
        # CCW square
        points = [(0,0), (1,0), (1,1), (0,1)]
        poly = BasePolygon(points)

        self.assertEqual(poly.get_points(), points)

    def test_points_are_reversed_if_cw(self):
        # CW square
        points = [(0,0), (0,1), (1,1), (1,0)]
        poly = BasePolygon(points)

        self.assertEqual(poly.get_points(), list(reversed(points)))

    def test_convex_polygon_all_true(self):
        square = [(0,0), (2,0), (2,2), (0,2)]
        poly = BasePolygon(square)

        convex = poly.get_is_convex()

        self.assertEqual(len(convex), len(square))
        self.assertTrue(all(convex))

    def test_concave_polygon_has_false_only_at_dent(self):
        concave = [
            (0,0),
            (4,0),
            (4,4),
            (2,2),  # inward dent
            (0,4)
        ]

        poly = BasePolygon(concave)
        points = poly.get_points()
        convex = poly.get_is_convex()

        self.assertEqual(len(points), len(convex))

        for (x, y), is_convex in zip(points, convex):
            if (x, y) == (2, 2):
                self.assertFalse(
                    is_convex,
                    msg="Dent vertex should be concave"
                )
            else:
                self.assertTrue(
                    is_convex,
                    msg=f"Vertex {(x, y)} should be convex"
                )

    def test_convex_state_deterministic(self):
        points = [(0,0), (3,0), (3,1), (1,0.5), (0,1)]
        poly1 = BasePolygon(points)
        poly2 = BasePolygon(points)

        self.assertEqual(
            poly1.get_is_convex(),
            poly2.get_is_convex()
        )

    def test_convex_state_matches_points_length(self):
        points = [(0,0), (2,0), (2,2), (1,1), (0,2)]
        poly = BasePolygon(points)

        self.assertEqual(
            len(poly.get_points()),
            len(poly.get_is_convex())
        )

if __name__ == '__main__':
    unittest.main()
