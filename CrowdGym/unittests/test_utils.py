import math
import unittest

import numpy as np

from crowd_gym.common.utils import closest_point_on_segment, direction_from_angle, util_make_fixed_rays, util_make_rays_by_facing, normalize_vec, rotation_from_vec, util_create_bounding_box, util_distribute_weighted, util_is_ccw, util_is_point_in_poly, utils_ensure_points_ccw


class TestUtilDistributeWeighted(unittest.TestCase):

    def assert_valid_distribution(self, weights, count, expected=None):
        """
        Helper to validate common distribution invariants.
        """
        result = util_distribute_weighted(weights, count)

        # basic invariants
        self.assertEqual(len(result), len(weights))
        self.assertEqual(sum(result), count)
        self.assertTrue(all(v >= 0 for v in result))

        if expected is not None:
            self.assertEqual(result, expected)

        return result

    def test_basic_weighted_distribution(self):
        weights = [1, 2, 3, 4]
        count = 1000

        total_weight = sum(weights)
        expected = [int(w / total_weight * count) for w in weights]

        self.assert_valid_distribution(weights, count, expected)

    def test_single_weight(self):
        self.assert_valid_distribution(
            weights=[5],
            count=123,
            expected=[123]
        )

    def test_equal_weights(self):
        result = self.assert_valid_distribution(
            weights=[1, 1, 1, 1],
            count=100
        )

        self.assertTrue(all(v == 25 for v in result))

    def test_remainder_distribution(self):
        result = self.assert_valid_distribution(
            weights=[1, 1, 1],
            count=10
        )

        # Base: [3, 3, 3], remainder = 1
        self.assertEqual(sorted(result), [3, 3, 4])

    def test_large_fraction_priority(self):
        result = self.assert_valid_distribution(
            weights=[1, 2],
            count=5
        )

        # raw = [1.66..., 3.33...] -> extra goes to index 0
        self.assertEqual(result, [2, 3])

    def test_float_weights(self):
        self.assert_valid_distribution(
            weights=[0.5, 1.5],
            count=20,
            expected=[5, 15]
        )

    def test_zero_count(self):
        self.assert_valid_distribution(
            weights=[1, 2, 3],
            count=0,
            expected=[0, 0, 0]
        )

    def test_proportional_ordering(self):
        result = self.assert_valid_distribution(
            weights=[1, 10, 100],
            count=111
        )

        self.assertGreater(result[2], result[1])
        self.assertGreater(result[1], result[0])


class TestUtilIsPointInPoly(unittest.TestCase):

    def assert_point(self, x, y, poly, expected):
        """
        Helper to assert point-in-polygon result.
        """
        result = util_is_point_in_poly(x, y, poly)
        self.assertEqual(
            result,
            expected,
            msg=f"Point ({x}, {y}) with poly={poly}"
        )

    def test_point_inside_square(self):
        square = [(0, 0), (10, 0), (10, 10), (0, 10)]
        self.assert_point(5, 5, square, True)

    def test_point_outside_square(self):
        square = [(0, 0), (10, 0), (10, 10), (0, 10)]
        self.assert_point(15, 5, square, False)

    def test_point_on_edge(self):
        square = [(0, 0), (10, 0), (10, 10), (0, 10)]
        self.assert_point(5, 0, square, True)

    def test_point_on_vertex(self):
        square = [(0, 0), (10, 0), (10, 10), (0, 10)]
        self.assert_point(0, 0, square, True)

    def test_triangle_inside(self):
        triangle = [(0, 0), (5, 10), (10, 0)]
        self.assert_point(5, 5, triangle, True)

    def test_triangle_outside(self):
        triangle = [(0, 0), (5, 10), (10, 0)]
        self.assert_point(5, -1, triangle, False)

    def test_concave_polygon_inside(self):
        concave = [(0, 0), (4, 0), (4, 4), (2, 2), (0, 4)]
        self.assert_point(3, 3, concave, True)

    def test_concave_polygon_outside(self):
        concave = [(0, 0), (4, 0), (4, 4), (2, 2), (0, 4)]
        self.assert_point(5, 5, concave, False)

    def test_point_far_away(self):
        poly = [(0, 0), (1, 0), (1, 1), (0, 1)]
        self.assert_point(1e6, 1e6, poly, False)

    def test_negative_coordinates(self):
        poly = [(-10, -10), (-5, -10), (-5, -5), (-10, -5)]
        self.assert_point(-7, -7, poly, True)
        self.assert_point(-3, -3, poly, False)

    def test_polygon_orientation_does_not_matter(self):
        poly_cw = [(0, 0), (10, 0), (10, 10), (0, 10)]
        poly_ccw = list(reversed(poly_cw))

        self.assert_point(5, 5, poly_cw, True)
        self.assert_point(5, 5, poly_ccw, True)


class TestUtilCreateBoundingBox(unittest.TestCase):

    def assert_bbox(self, points, expected):
        """
        Helper to assert bounding box correctness.
        """
        result = util_create_bounding_box(points)
        self.assertEqual(
            result,
            expected,
            msg=f"points={points}"
        )

    def test_square(self):
        points = [(0, 0), (10, 0), (10, 10), (0, 10)]
        self.assert_bbox(points, (0, 0, 10, 10))

    def test_rectangle(self):
        points = [(2, 3), (8, 3), (8, 5), (2, 5)]
        self.assert_bbox(points, (2, 3, 8, 5))

    def test_single_point(self):
        points = [(4, 7)]
        self.assert_bbox(points, (4, 7, 4, 7))

    def test_negative_coordinates(self):
        points = [(-10, -5), (-3, -12), (-7, -8)]
        self.assert_bbox(points, (-10, -12, -3, -5))

    def test_mixed_coordinates(self):
        points = [(-5, 2), (3, -4), (7, 1)]
        self.assert_bbox(points, (-5, -4, 7, 2))

    def test_float_coordinates(self):
        points = [(0.5, 1.2), (2.3, 3.8), (1.1, 0.4)]
        self.assert_bbox(points, (0.5, 0.4, 2.3, 3.8))

    def test_order_does_not_matter(self):
        points = [(5, 5), (0, 0), (10, 10), (3, 7)]
        self.assert_bbox(points, (0, 0, 10, 10))

    def test_collinear_points(self):
        points = [(0, 0), (5, 0), (10, 0)]
        self.assert_bbox(points, (0, 0, 10, 0))


class TestRayGeneration(unittest.TestCase):

    def assert_valid_rays(self, rays, num_rays):
        """
        Common invariants for ray arrays.
        """
        self.assertEqual(rays.shape, (num_rays, 2))

        # All rays should be unit length (within tolerance)
        norms = np.linalg.norm(rays, axis=1)
        np.testing.assert_allclose(norms, 1.0, rtol=1e-6, atol=1e-6)

    def assert_angles_equal(self, rays, expected_angles):
        """
        Assert rays match expected angles, modulo 2π.
        """
        actual = np.arctan2(rays[:, 1], rays[:, 0])

        # Wrap angle differences to [-π, π]
        diff = (actual - expected_angles + np.pi) % (2 * np.pi) - np.pi

        np.testing.assert_allclose(diff, 0.0, rtol=1e-6, atol=1e-6)

    # ------------------------------------------------------------------
    # make_rays_by_facing
    # ------------------------------------------------------------------

    def test_make_rays_by_facing_basic(self):
        cur_dir = np.array([1.0, 0.0])
        fov = math.pi / 2  # 90 degrees
        num_rays = 5

        rays = util_make_rays_by_facing(fov, num_rays, cur_dir)

        self.assert_valid_rays(rays, num_rays)

        expected_offsets = np.linspace(-fov / 2, fov / 2, num_rays)
        self.assert_angles_equal(rays, expected_offsets)

    def test_make_rays_by_facing_center_ray_matches_direction(self):
        cur_dir = np.array([0.0, 1.0])
        fov = math.pi
        num_rays = 7

        rays = util_make_rays_by_facing(fov, num_rays, cur_dir)

        self.assert_valid_rays(rays, num_rays)

        center_idx = num_rays // 2
        np.testing.assert_allclose(
            rays[center_idx],
            cur_dir,
            rtol=1e-6,
            atol=1e-6
        )

    def test_make_rays_by_facing_zero_fov(self):
        cur_dir = np.array([1.0, 0.0])
        fov = 0.0
        num_rays = 4

        rays = util_make_rays_by_facing(fov, num_rays, cur_dir)

        self.assert_valid_rays(rays, num_rays)

        for ray in rays:
            np.testing.assert_allclose(ray, cur_dir)

    def test_make_rays_by_facing_rotated_direction(self):
        cur_dir = np.array([0.0, -1.0])
        fov = math.pi / 2
        num_rays = 3

        rays = util_make_rays_by_facing(fov, num_rays, cur_dir)

        self.assert_valid_rays(rays, num_rays)

        # All rays should be centered around -90 degrees
        angles = np.arctan2(rays[:, 1], rays[:, 0])
        self.assertAlmostEqual(np.mean(angles), -math.pi / 2, places=6)

    # ------------------------------------------------------------------
    # make_fixed_rays
    # ------------------------------------------------------------------

    def test_make_fixed_rays_basic(self):
        num_rays = 4

        rays = util_make_fixed_rays(num_rays)

        self.assert_valid_rays(rays, num_rays)

        expected_angles = np.array([
            0.0,
            math.pi / 2,
            math.pi,
            3 * math.pi / 2
        ])
        self.assert_angles_equal(rays, expected_angles)

    def test_make_fixed_rays_with_start_angle(self):
        num_rays = 4
        start_angle = math.pi / 4

        rays = util_make_fixed_rays(num_rays, start_angle)

        self.assert_valid_rays(rays, num_rays)

        expected_angles = np.array([
            start_angle + i * (2 * math.pi / num_rays)
            for i in range(num_rays)
        ])
        self.assert_angles_equal(rays, expected_angles)

    def test_make_fixed_rays_even_spacing(self):
        num_rays = 8

        rays = util_make_fixed_rays(num_rays)

        self.assert_valid_rays(rays, num_rays)

        angles = np.unwrap(np.arctan2(rays[:, 1], rays[:, 0]))
        diffs = np.diff(angles)

        np.testing.assert_allclose(
            diffs,
            np.full(num_rays - 1, 2 * math.pi / num_rays),
            rtol=1e-6,
            atol=1e-6
        )

    def test_make_fixed_rays_rotation_invariance(self):
        num_rays = 16
        start_angle = 1.234

        rays1 = util_make_fixed_rays(num_rays)
        rays2 = util_make_fixed_rays(num_rays, start_angle)

        self.assert_valid_rays(rays1, num_rays)
        self.assert_valid_rays(rays2, num_rays)

        # Relative angles should match
        angles1 = np.unwrap(np.arctan2(rays1[:, 1], rays1[:, 0]))
        angles2 = np.unwrap(np.arctan2(rays2[:, 1], rays2[:, 0])) - start_angle

        np.testing.assert_allclose(angles1, angles2, rtol=1e-6, atol=1e-6)


class TestNormalizeVec(unittest.TestCase):

    def assert_normalized(self, v, expected=None):
        """
        Helper to validate normalization behavior.
        """
        result = normalize_vec(v)

        self.assertEqual(result.shape, (2,))

        if expected is not None:
            np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)
        else:
            norm = np.linalg.norm(result)
            np.testing.assert_allclose(norm, 1.0, rtol=1e-6, atol=1e-6)

        return result

    def test_unit_vector_unchanged(self):
        v = np.array([1.0, 0.0])
        self.assert_normalized(v, expected=v)

    def test_axis_vector(self):
        v = np.array([0.0, -5.0])
        self.assert_normalized(v, expected=np.array([0.0, -1.0]))

    def test_diagonal_vector(self):
        v = np.array([3.0, 4.0])
        expected = np.array([0.6, 0.8])
        self.assert_normalized(v, expected=expected)

    def test_negative_components(self):
        v = np.array([-3.0, -4.0])
        expected = np.array([-0.6, -0.8])
        self.assert_normalized(v, expected=expected)

    def test_small_vector_returns_zero(self):
        v = np.array([1e-8, -1e-8])
        result = normalize_vec(v)
        np.testing.assert_array_equal(result, np.zeros(2))

    def test_zero_vector_returns_zero(self):
        v = np.array([0.0, 0.0])
        result = normalize_vec(v)
        np.testing.assert_array_equal(result, np.zeros(2))

    def test_input_not_modified(self):
        v = np.array([3.0, 4.0])
        v_copy = v.copy()

        _ = normalize_vec(v)

        np.testing.assert_array_equal(v, v_copy)


class TestDirectionAngleConversion(unittest.TestCase):

    def assert_same_direction(self, v1, v2):
        """
        Assert two direction vectors point the same way.
        """
        v1 = v1 / (np.linalg.norm(v1) + 1e-12)
        v2 = v2 / (np.linalg.norm(v2) + 1e-12)
        np.testing.assert_allclose(v1, v2, rtol=1e-6, atol=1e-6)

    def assert_angles_equivalent(self, a, b):
        """
        Assert angles are equivalent modulo 2π.
        """
        diff = (a - b + math.pi) % (2 * math.pi) - math.pi
        self.assertAlmostEqual(diff, 0.0, places=6)

    # ------------------------------------------------------------------
    # direction_from_angle
    # ------------------------------------------------------------------

    def test_direction_from_angle_cardinals(self):
        self.assert_same_direction(
            direction_from_angle(0.0),
            np.array([1.0, 0.0])
        )
        self.assert_same_direction(
            direction_from_angle(math.pi / 2),
            np.array([0.0, 1.0])
        )
        self.assert_same_direction(
            direction_from_angle(math.pi),
            np.array([-1.0, 0.0])
        )
        self.assert_same_direction(
            direction_from_angle(3 * math.pi / 2),
            np.array([0.0, -1.0])
        )

    def test_direction_from_angle_unit_length(self):
        angles = np.linspace(-2 * math.pi, 2 * math.pi, 25)
        for theta in angles:
            v = direction_from_angle(theta)
            np.testing.assert_allclose(
                np.linalg.norm(v),
                1.0,
                rtol=1e-6,
                atol=1e-6
            )

    # ------------------------------------------------------------------
    # rotation_from_vec
    # ------------------------------------------------------------------

    def test_rotation_from_vec_cardinals(self):
        self.assert_angles_equivalent(
            rotation_from_vec(np.array([1.0, 0.0])),
            0.0
        )
        self.assert_angles_equivalent(
            rotation_from_vec(np.array([0.0, 1.0])),
            math.pi / 2
        )
        self.assert_angles_equivalent(
            rotation_from_vec(np.array([-1.0, 0.0])),
            math.pi
        )
        self.assert_angles_equivalent(
            rotation_from_vec(np.array([0.0, -1.0])),
            -math.pi / 2
        )

    def test_rotation_from_vec_scaled_vector(self):
        angle = 1.234
        v = 5.0 * direction_from_angle(angle)

        recovered = rotation_from_vec(v)

        self.assert_angles_equivalent(recovered, angle)

    # ------------------------------------------------------------------
    # Round-trip tests
    # ------------------------------------------------------------------

    def test_angle_round_trip(self):
        angles = np.linspace(-4 * math.pi, 4 * math.pi, 50)
        for theta in angles:
            v = direction_from_angle(theta)
            recovered = rotation_from_vec(v)
            self.assert_angles_equivalent(recovered, theta)

    def test_vector_round_trip(self):
        angles = np.linspace(0.0, 2 * math.pi, 32, endpoint=False)
        for theta in angles:
            v = direction_from_angle(theta)
            v2 = direction_from_angle(rotation_from_vec(v))
            self.assert_same_direction(v, v2)


class TestPolygonOrientation(unittest.TestCase):

    def assert_ccw(self, points, expected):
        """
        Helper to assert CCW orientation.
        """
        result = util_is_ccw(points)
        self.assertEqual(
            result,
            expected,
            msg=f"points={points}"
        )

    # ------------------------------------------------------------------
    # util_is_ccw
    # ------------------------------------------------------------------

    def test_simple_square_ccw(self):
        square_ccw = [(0, 0), (1, 0), (1, 1), (0, 1)]
        self.assert_ccw(square_ccw, True)

    def test_simple_square_cw(self):
        square_cw = [(0, 0), (0, 1), (1, 1), (1, 0)]
        self.assert_ccw(square_cw, False)

    def test_triangle_ccw(self):
        tri_ccw = [(0, 0), (1, 0), (0, 1)]
        self.assert_ccw(tri_ccw, True)

    def test_triangle_cw(self):
        tri_cw = [(0, 0), (0, 1), (1, 0)]
        self.assert_ccw(tri_cw, False)

    def test_concave_polygon_ccw(self):
        concave_ccw = [(0, 0), (4, 0), (4, 4), (2, 2), (0, 4)]
        self.assert_ccw(concave_ccw, True)

    def test_concave_polygon_cw(self):
        concave_cw = [(0, 4), (2, 2), (4, 4), (4, 0), (0, 0)]
        self.assert_ccw(concave_cw, False)

    def test_collinear_points_area_zero(self):
        # Degenerate polygon -> area = 0 -> not CCW
        collinear = [(0, 0), (1, 0), (2, 0)]
        self.assert_ccw(collinear, False)

    # ------------------------------------------------------------------
    # utils_ensure_points_ccw
    # ------------------------------------------------------------------

    def test_ensure_ccw_no_change(self):
        points = [(0, 0), (1, 0), (1, 1), (0, 1)]
        result = utils_ensure_points_ccw(points)

        self.assertIs(result, points)  # same object
        self.assert_ccw(result, True)

    def test_ensure_ccw_reverses_cw(self):
        points = [(0, 0), (0, 1), (1, 1), (1, 0)]
        result = utils_ensure_points_ccw(points)

        self.assert_ccw(result, True)
        self.assertEqual(result, list(reversed(points)))

    def test_ensure_ccw_idempotent(self):
        points = [(0, 0), (1, 0), (1, 1), (0, 1)]

        r1 = utils_ensure_points_ccw(points)
        r2 = utils_ensure_points_ccw(r1)

        self.assert_ccw(r1, True)
        self.assert_ccw(r2, True)
        self.assertEqual(r1, r2)

    def test_ensure_ccw_preserves_vertices(self):
        points = [(0, 0), (2, 0), (2, 2), (0, 2)]
        result = utils_ensure_points_ccw(points)

        self.assertCountEqual(points, result)


class TestClosestPointOnSegment(unittest.TestCase):

    def assert_close_point(self, p, a, b, expected):
        """
        Helper to assert closest point on segment.
        """
        result = closest_point_on_segment(np.array(p, dtype=float),
                                          np.array(a, dtype=float),
                                          np.array(b, dtype=float))
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)
        return result

    # ------------------------------------------------------------------
    # Basic axis-aligned segments
    # ------------------------------------------------------------------

    def test_point_on_segment_returns_same_point(self):
        a = np.array([0, 0])
        b = np.array([10, 0])
        p = np.array([5, 0])
        self.assert_close_point(p, a, b, p)

    def test_point_above_segment(self):
        a = np.array([0, 0])
        b = np.array([10, 0])
        p = np.array([5, 5])
        expected = np.array([5, 0])
        self.assert_close_point(p, a, b, expected)

    def test_point_before_segment_start(self):
        a = np.array([1, 1])
        b = np.array([4, 1])
        p = np.array([0, 2])
        expected = np.array([1, 1])
        self.assert_close_point(p, a, b, expected)

    def test_point_after_segment_end(self):
        a = np.array([1, 1])
        b = np.array([4, 1])
        p = np.array([5, 0])
        expected = np.array([4, 1])
        self.assert_close_point(p, a, b, expected)

    # ------------------------------------------------------------------
    # Diagonal segments
    # ------------------------------------------------------------------

    def test_point_on_diagonal(self):
        a = np.array([0, 0])
        b = np.array([10, 10])
        p = np.array([5, 5])
        self.assert_close_point(p, a, b, p)

    def test_point_off_diagonal(self):
        a = np.array([0, 0])
        b = np.array([10, 10])
        p = np.array([5, 0])
        expected = np.array([2.5, 2.5])
        self.assert_close_point(p, a, b, expected)

    # ------------------------------------------------------------------
    # Degenerate segments (a == b)
    # ------------------------------------------------------------------

    def test_degenerate_segment(self):
        a = np.array([1, 2])
        b = np.array([1, 2])
        p = np.array([5, 5])
        expected = a
        self.assert_close_point(p, a, b, expected)

    # ------------------------------------------------------------------
    # Negative coordinates
    # ------------------------------------------------------------------

    def test_negative_coordinates(self):
        a = np.array([-5, -5])
        b = np.array([-1, -1])
        p = np.array([-3, -6])
        expected = np.array([-4.5, -4.5])
        self.assert_close_point(p, a, b, expected)

    # ------------------------------------------------------------------
    # Zero-length segment at origin
    # ------------------------------------------------------------------

    def test_zero_length_origin(self):
        a = np.array([0, 0])
        b = np.array([0, 0])
        p = np.array([1, 1])
        expected = np.array([0, 0])
        self.assert_close_point(p, a, b, expected)


if __name__ == '__main__':
    unittest.main()

