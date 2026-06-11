import unittest
import shapely.geometry as shapely

from crowd_gym.common.poly import BasePolygon
from crowd_gym.env.map.obstacle import BaseObstacle


class ExtendedObstacle(BaseObstacle):
    pass


class TestBaseObstacle(unittest.TestCase):

    def setUp(self):
        self.poly = BasePolygon([
            (0, 0),
            (4, 0),
            (4, 3),
            (0, 3)
        ])
        self.obstacle = ExtendedObstacle(self.poly)

    # ====================
    # Construction
    # ====================

    def test_obstacle_initialization(self):
        self.assertIs(self.obstacle.get_poly(), self.poly)
        self.assertIsNotNone(self.obstacle.get_hitbox())

    # ====================
    # Polygon access
    # ====================

    def test_get_poly_points(self):
        self.assertEqual(
            self.obstacle.get_poly_points(),
            self.poly.get_points()
        )

    def test_get_point_convexes(self):
        convexes = self.obstacle.get_point_convexes()

        self.assertEqual(len(convexes), len(self.poly.get_points()))
        self.assertTrue(all(bool(v) in (True, False) for v in convexes))

    # ====================
    # Segments
    # ====================

    def test_get_segments(self):
        segments = self.obstacle.get_segments()

        # Rectangle -> 4 edges
        self.assertEqual(len(segments), 4)

        # Check wrapping last -> first
        self.assertEqual(
            segments[-1],
            (self.poly.get_points()[-1], self.poly.get_points()[0])
        )

    # ====================
    # Collision tests
    # ====================

    def test_collides_with_point_inside(self):
        self.assertTrue(
            self.obstacle.collides_with_point(2, 1.5, radius=0.1)
        )

    def test_collides_with_point_outside(self):
        self.assertFalse(
            self.obstacle.collides_with_point(10, 10, radius=0.1)
        )

    def test_collides_with_hitbox(self):
        other_poly = BasePolygon([
            (3, 1),
            (6, 1),
            (6, 4),
            (3, 4)
        ])
        other_obstacle = ExtendedObstacle(other_poly)

        self.assertTrue(
            self.obstacle.collides_with_hitbox(other_obstacle.get_hitbox())
        )

    def test_no_collision_with_hitbox(self):
        other_poly = BasePolygon([
            (10, 10),
            (12, 10),
            (12, 12),
            (10, 12)
        ])
        other_obstacle = ExtendedObstacle(other_poly)

        self.assertFalse(
            self.obstacle.collides_with_hitbox(other_obstacle.get_hitbox())
        )


if __name__ == "__main__":
    unittest.main()
