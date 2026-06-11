import unittest
import math
from shapely.geometry import Polygon
from crowd_gym.common.hitbox import OvalHitbox, PolygonHitbox


class TestHitboxes(unittest.TestCase):

    def test_polygon_hitbox_get_hitbox(self):
        coords = [(0,0), (1,0), (1,1), (0,1)]
        poly_hit = PolygonHitbox(coords)
        self.assertIsInstance(poly_hit.get_hitbox(), Polygon)
        self.assertEqual(list(poly_hit.get_hitbox().exterior.coords)[:-1], coords)

    def test_polygon_hitbox_rotation_exception(self):
        coords = [(0,0), (1,0), (1,1), (0,1)]
        poly_hit = PolygonHitbox(coords)
        with self.assertRaises(Exception):
            poly_hit.set_rotation(math.pi/2)

    def test_oval_hitbox_creation(self):
        oval_hit = OvalHitbox(0,0,1,2,0)
        self.assertIsInstance(oval_hit.get_hitbox(), Polygon)
        # The "buffered" polygon has more than 4 points
        self.assertGreater(len(oval_hit.get_hitbox().exterior.coords), 4)

    def test_oval_hitbox_rotation(self):
        oval_hit = OvalHitbox(0,0,1,2,0)
        original_shape = oval_hit.get_hitbox()
        oval_hit.set_rotation(math.pi/2)
        rotated_shape = oval_hit.get_hitbox()
        self.assertNotEqual(list(original_shape.exterior.coords), list(rotated_shape.exterior.coords))

    def test_translate_hitbox(self):
        oval_hit = OvalHitbox(0,0,1,2,0)
        shape_before = oval_hit.get_hitbox()
        oval_hit.translate_hitbox(5, -3)
        shape_after = oval_hit.get_hitbox()
        dx = shape_after.centroid.x - shape_before.centroid.x
        dy = shape_after.centroid.y - shape_before.centroid.y
        self.assertAlmostEqual(dx, 5)
        self.assertAlmostEqual(dy, -3)

    def test_intersects_true(self):
        poly1 = PolygonHitbox([(0,0),(2,0),(2,2),(0,2)])
        poly2 = PolygonHitbox([(1,1),(3,1),(3,3),(1,3)])
        self.assertTrue(poly1.interesects(poly2))
        self.assertTrue(poly2.interesects(poly1))

    def test_intersects_false(self):
        poly1 = PolygonHitbox([(0,0),(1,0),(1,1),(0,1)])
        poly2 = PolygonHitbox([(2,2),(3,2),(3,3),(2,3)])
        self.assertFalse(poly1.interesects(poly2))
        self.assertFalse(poly2.interesects(poly1))

    def test_oval_polygon_intersection(self):
        oval = OvalHitbox(0,0,1,2,0)
        poly = PolygonHitbox([(-1,-1),(1,-1),(1,1),(-1,1)])
        self.assertTrue(oval.interesects(poly))
        self.assertTrue(poly.interesects(oval))


if __name__ == '__main__':
    unittest.main()
