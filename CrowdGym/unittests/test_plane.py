import unittest

from crowd_gym.common.poly import BasePolygon
from crowd_gym.env.map.path_gen_types import PathGenType_MESH
from crowd_gym.env.map.plane import BasePlane


class DummyObstacle: pass
class DummyZone: pass
class DummyPoint: pass


class TestBasePlane(unittest.TestCase):

    def test_default_plane_construction(self):
        plane = BasePlane(hor_size=10, vert_size=5)

        self.assertEqual(plane.hor_size, 10)
        self.assertEqual(plane.vert_size, 5)

        # Default polygon should be a rectangle from (0,0)
        self.assertEqual(
            plane.get_plane_poly_points(),
            [(0, 0), (10, 0), (10, 5), (0, 5)]
        )

        self.assertEqual(plane.obstacles, [])
        self.assertEqual(plane.zones, [])
        self.assertEqual(plane.points, [])

        self.assertEqual(plane.pathing_gen_type, PathGenType_MESH)

    def test_plane_construction_from_polygon(self):
        poly = BasePolygon([
            (0, 0),
            (8, 0),
            (8, 6),
            (0, 6)
        ])

        plane = BasePlane(poly=poly)

        self.assertEqual(plane.hor_size, 8)
        self.assertEqual(plane.vert_size, 6)
        self.assertEqual(plane.get_plane_poly_points(), poly.get_points())

    def test_polygon_must_start_at_origin(self):
        bad_poly = BasePolygon([
            (1, 1),
            (5, 1),
            (5, 5),
            (1, 5)
        ])

        with self.assertRaises(AssertionError):
            BasePlane(poly=bad_poly)

    # ------------------
    # Obstacles
    # ------------------

    def test_add_and_remove_obstacle(self):
        plane = BasePlane()
        obs = DummyObstacle()

        plane.add_obstacle(obs)
        self.assertIn(obs, plane.get_obstacles())

        plane.remove_obstacle(obs)
        self.assertNotIn(obs, plane.get_obstacles())

    # ------------------
    # Zones
    # ------------------

    def test_add_and_remove_zone(self):
        plane = BasePlane()
        zone = DummyZone()

        plane.add_zone(zone)
        self.assertIn(zone, plane.get_zones())

        plane.remove_zone(zone)
        self.assertNotIn(zone, plane.get_zones())

    # ------------------
    # Points
    # ------------------

    def test_add_and_remove_point(self):
        plane = BasePlane()
        point = DummyPoint()

        plane.add_point(point)
        self.assertIn(point, plane.get_points())

        plane.remove_point(point)
        self.assertNotIn(point, plane.get_points())

    # ------------------
    # Pathing properties
    # ------------------

    def test_pathing_resolution_validation(self):
        plane = BasePlane()

        plane.pathing_resolution = 0.5
        self.assertEqual(plane.pathing_resolution, 0.5)

        with self.assertRaises(ValueError):
            plane.pathing_resolution = 0

        with self.assertRaises(ValueError):
            plane.pathing_resolution = -1

    def test_pathing_wall_buffer_size_validation(self):
        plane = BasePlane()

        plane.pathing_wall_buffer_size = 0
        plane.pathing_wall_buffer_size = 0.3

        with self.assertRaises(ValueError):
            plane.pathing_wall_buffer_size = -0.1

    def test_pathing_gen_type_validation(self):
        plane = BasePlane()

        plane.pathing_gen_type = PathGenType_MESH
        self.assertEqual(plane.pathing_gen_type, PathGenType_MESH)

        with self.assertRaises(TypeError):
            plane.pathing_gen_type = "mesh"


if __name__ == "__main__":
    unittest.main()