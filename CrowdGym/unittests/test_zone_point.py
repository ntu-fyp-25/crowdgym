import unittest
import shapely.geometry as shapely

from crowd_gym.common.poly import BasePolygon
from crowd_gym.env.map.zone_and_point import BasePoint, BaseZone, ExitPoint, ExitZone, GuidePoint, SpawnZone, StairZone, TransitionZone, ZoneName

class TestZoneName(unittest.TestCase):

    def test_zone_name(self):
        zn = ZoneName("test_zone")
        self.assertEqual(zn.get_name(), "test_zone")


class TestBaseZone(unittest.TestCase):

    def setUp(self):
        self.poly = BasePolygon([
            (0, 0),
            (4, 0),
            (4, 2),
            (0, 2)
        ])
        self.zone = BaseZone("zoneA", self.poly)

    def test_zone_basic_properties(self):
        self.assertEqual(self.zone.get_name(), "zoneA")
        self.assertEqual(self.zone.get_poly(), self.poly)
        self.assertEqual(self.zone.get_poly_points(), self.poly.get_points())

    def test_zone_center_calculation(self):
        # Rectangle center
        self.assertEqual(self.zone.get_center_point(), (2.0, 1.0))

    def test_zone_collides_with_point(self):
        # Inside
        self.assertTrue(self.zone.collides_with_point(2, 1, 0.1))

        # Outside
        self.assertFalse(self.zone.collides_with_point(10, 10, 0.1))

    def test_zone_collides_with_hitbox(self):
        other_poly = BasePolygon([
            (3, 1),
            (6, 1),
            (6, 3),
            (3, 3)
        ])
        other_zone = BaseZone("zoneB", other_poly)

        self.assertTrue(
            self.zone.collides_with_hitbox(other_zone.hitbox)
        )


class TestBasePoint(unittest.TestCase):

    def test_point_properties(self):
        p = BasePoint("pointA", 3.0, 4.0, 0.5)

        self.assertEqual(p.get_name(), "pointA")
        self.assertEqual(p.get_point(), (3.0, 4.0))
        self.assertEqual(p.get_center_point(), (3.0, 4.0))
        self.assertEqual(p.get_radius(), 0.5)


class TestSpawnZone(unittest.TestCase):

    def test_spawn_zone_inheritance(self):
        poly = BasePolygon([
            (0, 0),
            (2, 0),
            (2, 2),
            (0, 2)
        ])
        sz = SpawnZone("spawn", poly)

        self.assertIsInstance(sz, BaseZone)
        self.assertEqual(sz.get_name(), "spawn")


class TestGuidePoint(unittest.TestCase):

    def test_guide_point_default_radius(self):
        gp = GuidePoint("guide", 1.0, 2.0)
        self.assertEqual(gp.get_radius(), 0.25)

    def test_guide_point_custom_radius(self):
        gp = GuidePoint("guide", 1.0, 2.0, radius=0.6)
        self.assertEqual(gp.get_radius(), 0.6)


class TestTransitionZone(unittest.TestCase):

    def setUp(self):
        poly = BasePolygon([
            (0, 0),
            (2, 0),
            (2, 2),
            (0, 2)
        ])
        self.zone = TransitionZone("transition", poly, going_down=True)

    def test_transition_zone_direction(self):
        self.assertTrue(self.zone.is_going_down())

        self.zone.set_direction_down(False)
        self.assertFalse(self.zone.is_going_down())


class TestStairZone(unittest.TestCase):

    def test_stair_zone_defaults(self):
        poly = BasePolygon([
            (0, 0),
            (1, 0),
            (1, 1),
            (0, 1)
        ])
        sz = StairZone("stairs", poly)

        self.assertIsInstance(sz, TransitionZone)
        self.assertTrue(sz.is_going_down())


class TestExitZone(unittest.TestCase):

    def test_exit_zone(self):
        poly = BasePolygon([
            (0, 0),
            (3, 0),
            (3, 1),
            (0, 1)
        ])
        ez = ExitZone("exit_zone", poly)

        self.assertIsInstance(ez, BaseZone)
        self.assertEqual(ez.get_name(), "exit_zone")


class TestExitPoint(unittest.TestCase):

    def test_exit_point_default_radius(self):
        ep = ExitPoint("exit_point", 5.0, 6.0)
        self.assertEqual(ep.get_radius(), 0.25)

    def test_exit_point_custom_radius(self):
        ep = ExitPoint("exit_point", 5.0, 6.0, radius=0.9)
        self.assertEqual(ep.get_radius(), 0.9)


if __name__ == "__main__":
    unittest.main()
