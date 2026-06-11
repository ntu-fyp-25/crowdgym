import unittest

from crowd_gym.common.plane_utils import PLANE_TRANSITION_STEP, is_same_plane_level, resolve_plane_number, round_to_half


class TestPlaneLevelUtils(unittest.TestCase):

    def test_is_same_plane_level_equal(self):
        self.assertTrue(is_same_plane_level(1.0, 1.0))

    def test_is_same_plane_level_within_step(self):
        self.assertTrue(is_same_plane_level(1.0, 1.0 + PLANE_TRANSITION_STEP))
        self.assertTrue(is_same_plane_level(1.0, 1.0 - PLANE_TRANSITION_STEP))

    def test_is_same_plane_level_just_outside_step(self):
        eps = 1e-5
        self.assertFalse(is_same_plane_level(
            1.0, 1.0 + PLANE_TRANSITION_STEP + eps
        ))

    def test_is_same_plane_level_symmetry(self):
        a, b = 2.25, 2.0
        self.assertEqual(
            is_same_plane_level(a, b),
            is_same_plane_level(b, a)
        )


class TestResolvePlaneNumber(unittest.TestCase):

    def test_resolve_plane_number_exact_int(self):
        self.assertEqual(resolve_plane_number(0.0), 0)
        self.assertEqual(resolve_plane_number(2.0), 2)

    def test_resolve_plane_number_rounding(self):
        self.assertEqual(resolve_plane_number(0.49), 0)
        self.assertEqual(resolve_plane_number(0.50), 0)
        self.assertEqual(resolve_plane_number(0.51), 1)
        self.assertEqual(resolve_plane_number(1.49), 1)
        self.assertEqual(resolve_plane_number(1.50), 1)
        self.assertEqual(resolve_plane_number(1.51), 2)

    def test_resolve_plane_number_negative(self):
        self.assertEqual(resolve_plane_number(-0.1), 0)
        self.assertEqual(resolve_plane_number(-10.0), 0)

    def test_resolve_plane_number_large(self):
        self.assertEqual(resolve_plane_number(10.2), 10)
        self.assertEqual(resolve_plane_number(10.8), 11)


class TestRoundToHalf(unittest.TestCase):

    def test_round_to_half_exact_int(self):
        self.assertEqual(round_to_half(1.0), 1)
        self.assertEqual(round_to_half(5), 5)

    def test_round_to_half_fractional(self):
        self.assertEqual(round_to_half(1.1), 1.5)
        self.assertEqual(round_to_half(1.9), 1.5)

    def test_round_to_half_boundary(self):
        self.assertEqual(round_to_half(2.0001), 2.5)

    def test_round_to_half_negative(self):
        # Documented behavior (important!)
        self.assertEqual(round_to_half(-1.2), -1)
        self.assertEqual(round_to_half(-1.0), -1)


class TestPlaneHelperConsistency(unittest.TestCase):

    def test_resolve_plane_consistent_with_same_level(self):
        a = 1.2
        b = 1.4  # within transition step

        if is_same_plane_level(a, b):
            self.assertEqual(
                resolve_plane_number(a),
                resolve_plane_number(b)
            )

            
if __name__ == '__main__':
    unittest.main()
