import unittest
import numpy as np
import enum
from shapely.geometry import Point, Polygon
from crowd_gym.common.hashing import canonical, hash_object


class Color(enum.Enum):
    RED = 1
    BLUE = 2


class TestCanonicalHash(unittest.TestCase):

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------
    def assert_hash_consistent(self, obj):
        h1 = hash_object(obj)
        h2 = hash_object(obj)
        self.assertEqual(h1, h2)

    # ------------------------------------------------------------------
    # Python primitives
    # ------------------------------------------------------------------
    def test_primitives(self):
        for obj in [None, 123, 3.14, "hello", True, False]:
            self.assertEqual(canonical(obj), obj)
            self.assert_hash_consistent(obj)

    # ------------------------------------------------------------------
    # NumPy scalars
    # ------------------------------------------------------------------
    def test_numpy_scalars(self):
        for obj in [np.int32(42), np.float64(1.23), np.bool_(True)]:
            self.assertEqual(canonical(obj), obj.item())
            self.assert_hash_consistent(obj)

    # ------------------------------------------------------------------
    # NumPy arrays
    # ------------------------------------------------------------------
    def test_numpy_arrays(self):
        arr = np.array([[1, 2], [3, 4]], dtype=np.float32)
        can = canonical(arr)
        self.assertEqual(can[0], "__ndarray__")
        self.assertEqual(can[1], arr.shape)
        self.assertEqual(can[2], str(arr.dtype))
        self.assertEqual(can[3], tuple(arr.flatten()))
        self.assert_hash_consistent(arr)

    # ------------------------------------------------------------------
    # Enums
    # ------------------------------------------------------------------
    def test_enum(self):
        obj = Color.RED
        can = canonical(obj)
        self.assertEqual(can, ("Color", "RED"))
        self.assert_hash_consistent(obj)

    # ------------------------------------------------------------------
    # Lists, tuples, dicts
    # ------------------------------------------------------------------
    def test_containers(self):
        data = {
            "a": [1, 2, 3],
            "b": (np.array([1, 2]), Color.BLUE)
        }
        can = canonical(data)
        self.assertIsInstance(can, tuple)
        self.assert_hash_consistent(data)

    # ------------------------------------------------------------------
    # Shapely geometries
    # ------------------------------------------------------------------
    def test_shapely_point(self):
        pt = Point(1, 2)
        can = canonical(pt)
        self.assertEqual(can[0], "__shapely__")
        self.assertEqual(can[1], "Point")
        self.assertIsInstance(can[2], bytes)
        self.assert_hash_consistent(pt)

    def test_shapely_polygon(self):
        poly = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        can = canonical(poly)
        self.assertEqual(can[0], "__shapely__")
        self.assertEqual(can[1], "Polygon")
        self.assertIsInstance(can[2], bytes)
        self.assert_hash_consistent(poly)

    # ------------------------------------------------------------------
    # Nested objects
    # ------------------------------------------------------------------
    def test_nested_object(self):
        class Dummy:
            def __init__(self):
                self.x = 1
                self.y = np.array([1, 2])
        d = Dummy()
        can = canonical(d)
        self.assertEqual(can[0], "Dummy")
        self.assertIn("x", str(can))
        self.assert_hash_consistent(d)

    # ------------------------------------------------------------------
    # Unsupported type
    # ------------------------------------------------------------------
    def test_unsupported_type(self):
        class Foo:
            __slots__ = ["a"]       # slots prevents __dict__ creation
            def __init__(self):
                self.a = 123

        f = Foo()
        with self.assertRaises(TypeError):
            hash_object(f)

    # ------------------------------------------------------------------
    # Consistency across equivalent objects
    # ------------------------------------------------------------------
    def test_consistency(self):
        arr1 = np.array([1, 2, 3])
        arr2 = np.array([1, 2, 3])
        self.assertEqual(hash_object(arr1), hash_object(arr2))

        dict1 = {"x": 1, "y": 2}
        dict2 = {"y": 2, "x": 1}
        self.assertEqual(hash_object(dict1), hash_object(dict2))

        pt1 = Point(1, 2)
        pt2 = Point(1, 2)
        self.assertEqual(hash_object(pt1), hash_object(pt2))


if __name__ == '__main__':
    unittest.main()
