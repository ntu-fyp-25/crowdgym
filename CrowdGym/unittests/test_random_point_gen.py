import random
import unittest
import shapely
from crowd_gym.common.random_point import RandomPointGenerator


class TestRandomPointGenerator_poisson_disk(unittest.TestCase):

    def setUp(self):
        self.square = [(0,0), (10,0), (10,10), (0,10)]
        self.rng = random.Random(42)

    def test_poisson_disk_basic(self):
        pts = RandomPointGenerator.poisson_disk_in_polygon(
            poly=self.square,
            min_dist=1.0,
            rng_seed=42,
            k=50
        )

        self.assertGreater(len(pts), 0)

        shp = shapely.Polygon(self.square)
        for x, y in pts:
            self.assertTrue(shp.contains(shapely.Point(x, y)))

    def test_poisson_disk_min_distance(self):
        pts = RandomPointGenerator.poisson_disk_in_polygon(
            poly=self.square,
            min_dist=1.0,
            rng_seed=42,
            k=50
        )

        for i in range(len(pts)):
            for j in range(i+1, len(pts)):
                dx = pts[i][0] - pts[j][0]
                dy = pts[i][1] - pts[j][1]
                self.assertGreaterEqual(dx*dx + dy*dy, 1.0**2)

    def test_poisson_disk_repeatable(self):
        ptsA = RandomPointGenerator.poisson_disk_in_polygon(
            poly=self.square,
            min_dist=1.0,
            rng_seed=42,
            k=50
        )

        ptsB = RandomPointGenerator.poisson_disk_in_polygon(
            poly=self.square,
            min_dist=1.0,
            rng_seed=42,
            k=50
        )

        # same count
        self.assertEqual(len(ptsA), len(ptsB))

        # same points, same order
        for pA, pB in zip(ptsA, ptsB):
            self.assertAlmostEqual(pA[0], pB[0], places=6)
            self.assertAlmostEqual(pA[1], pB[1], places=6)


class TestRandomPointGenerator_uniform_dist(unittest.TestCase):

    def setUp(self):
        self.square = [(0,0), (10,0), (10,10), (0,10)]

    def test_uniform_basic_generation(self):
        pts = RandomPointGenerator.uniform_agents_in_polygon(
            poly=self.square,
            min_dist=1.0,
            rng_seed=42,
            k=50
        )

        self.assertEqual(len(pts), 50)

        shp = shapely.Polygon(self.square)
        for x, y in pts:
            self.assertTrue(shp.contains(shapely.Point(x, y)))

    def test_uniform_minimum_distance(self):
        pts = RandomPointGenerator.uniform_agents_in_polygon(
            poly=self.square,
            min_dist=1.0,
            rng_seed=42,
            k=50
        )

        min_sq = 1.0 ** 2
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dx = pts[i][0] - pts[j][0]
                dy = pts[i][1] - pts[j][1]
                self.assertGreaterEqual(dx*dx + dy*dy, min_sq)

    def test_uniform_repeatability(self):
        ptsA = RandomPointGenerator.uniform_agents_in_polygon(
            poly=self.square,
            min_dist=1.0,
            rng_seed=123,
            k=50
        )

        ptsB = RandomPointGenerator.uniform_agents_in_polygon(
            poly=self.square,
            min_dist=1.0,
            rng_seed=123,
            k=50
        )

        self.assertEqual(len(ptsA), len(ptsB))

        for pA, pB in zip(ptsA, ptsB):
            self.assertAlmostEqual(pA[0], pB[0], places=6)
            self.assertAlmostEqual(pA[1], pB[1], places=6)

    def test_uniform_boundary_buffer(self):
        pts = RandomPointGenerator.uniform_agents_in_polygon(
            poly=self.square,
            min_dist=1.0,
            rng_seed=42,
            k=50,
            buffer=0.5
        )

        shp = shapely.Polygon(self.square).buffer(-0.5)
        for x, y in pts:
            self.assertTrue(shp.contains(shapely.Point(x, y)))

    def test_uniform_density_limit_returns_partial(self):
        pts = RandomPointGenerator.uniform_agents_in_polygon(
            poly=self.square,
            min_dist=2.0,
            rng_seed=42,
            k=500   # impossible packing density
        )

        # Should not reach requested count
        self.assertLess(len(pts), 500)

        # But should still place some valid agents
        self.assertGreater(len(pts), 0)

        # Still enforce minimum distance
        min_sq = 2.0 ** 2
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dx = pts[i][0] - pts[j][0]
                dy = pts[i][1] - pts[j][1]
                self.assertGreaterEqual(dx*dx + dy*dy, min_sq)

    def test_uniform_small_polygon(self):
        tiny = [(0,0), (1,0), (1,1), (0,1)]

        pts = RandomPointGenerator.uniform_agents_in_polygon(
            poly=tiny,
            min_dist=0.2,
            rng_seed=5,
            k=5
        )

        shp = shapely.Polygon(tiny).buffer(-0.1)
        for x, y in pts:
            self.assertTrue(shp.contains(shapely.Point(x, y)))


if __name__ == '__main__':
    unittest.main()
