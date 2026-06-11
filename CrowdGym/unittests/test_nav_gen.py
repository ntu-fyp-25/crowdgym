from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock
from crowd_gym.env.map.path_generators import MeshPathGenerator
import numpy as np
import random

from crowd_gym.env.map.nav_generator import NavMeshGenerator
from crowd_gym.env.map.obstacle import BaseObstacle
from crowd_gym.env.map.plane import BasePlane


class DummyObstacle(BaseObstacle):
    """Concrete obstacle for testing"""
    pass

class DummyPlane(BasePlane):
    def get_plane_poly_points(self):
        return [(0, 0), (10, 0), (10, 10), (0, 10)]

    def get_obstacles(self):
        return []

# ====================================

class TestNavMeshGenerator(unittest.TestCase):

    def test_init_and_setters(self):
        gen = NavMeshGenerator(max_mesh_trig_area=1.0, wall_buffer_size=0.2)

        self.assertEqual(gen.max_mesh_trig_area, 1.0)
        self.assertEqual(gen.obstacle_buffer_size, 0.2)

        self.assertIsNone(gen.plane)
        self.assertEqual(gen.obstacles, [])

        self.assertIsInstance(gen._smooth_path_cache, dict)

        # setters return self (fluent API)
        self.assertIs(gen.set_max_mesh_trig_area(0.5), gen)
        self.assertIs(gen.set_obstacle_buffer_size(0.1), gen)

        self.assertEqual(gen.max_mesh_trig_area, 0.5)
        self.assertEqual(gen.obstacle_buffer_size, 0.1)

    def test_assign_plane(self):
        gen = NavMeshGenerator(1.0, 0.2)
        plane = DummyPlane()

        gen.assign_plane(plane)

        self.assertIs(gen.plane, plane)

    def test_triarea2(self):
        gen = NavMeshGenerator(1.0, 0.2)

        a = (0, 0)
        b = (1, 0)
        c = (0, 1)

        area = gen._triarea2(a, b, c)

        self.assertGreater(area, 0)

        # reversed order should flip sign
        area_rev = gen._triarea2(a, c, b)
        self.assertLess(area_rev, 0)

    def test_funnel_short_path(self):
        gen = NavMeshGenerator(1.0, 0.2)

        start = (0, 0)
        goal = (5, 5)

        path = gen._funnel_smooth(
            start=start,
            goal=goal,
            path_triangles=[0, 1],
            get_portal=lambda a, b: ((1, 0), (0, 1))
        )

        self.assertEqual(path, [goal])

    def test_generate_path_no_triangles(self):
        gen = NavMeshGenerator(1.0, 0.2)

        # mock triangle finder to simulate failure
        gen._find_triangle_id = lambda p: None

        path = gen.generate_path(
            0, 0,
            5, 5,
            rng=random.Random(1)
        )

        self.assertTrue(np.array_equal(
            path,
            np.asarray([(0,0),(5,5)])
        ))

# ================================================================

class TestMeshPathGenerator(unittest.TestCase):

    # ========================================
    # Init
    # ========================================

    def test_init_assigns_plane_and_navmesh(self):
        plane = DummyPlane()

        mpg = MeshPathGenerator(
            plane=plane,
            max_mesh_trig_area=1.0,
            wall_buffer_size=0.5
        )

        self.assertIs(mpg.plane, plane)
        self.assertFalse(mpg._has_generated_navs)
        self.assertFalse(mpg.debug_show_mesh)

    def test_assign_plane_rejects_invalid_type(self):
        plane = DummyPlane()
        mpg = MeshPathGenerator(plane, 1.0, 0.5)

        with self.assertRaises(AssertionError):
            mpg.assign_plane("not a plane")

    # ========================================
    # Mesh generation
    # ========================================

    def test_generate_mesh_save_and_load(self):
        plane = DummyPlane()

        # Use a temporary directory for the mesh
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)

            # Initialize generator and set folder to temp
            mpg = MeshPathGenerator(plane, max_mesh_trig_area=1.0, wall_buffer_size=0.5, folder=tmp_path)

            # ------------------------
            # Generate mesh and save
            # ------------------------
            mpg.generate_map(save_map=True)

            # Check that a file was created
            files = list(tmp_path.glob("*_mesh.pkl"))
            self.assertTrue(len(files) == 1, "Mesh file should have been saved")

            # ------------------------
            # Create a new generator and load the saved mesh
            # ------------------------
            mpg2 = MeshPathGenerator(plane, max_mesh_trig_area=1.0, wall_buffer_size=0.5, folder=tmp_path)
            mpg2.generate_map(save_map=False)

            # Ensure navs were marked as generated
            self.assertTrue(mpg2._has_generated_navs)

            # Ensure loaded object has a nav_mesh with vertices/triangles (basic check)
            self.assertTrue(hasattr(mpg2.nav_mesh, "vertices"))
            self.assertTrue(hasattr(mpg2.nav_mesh, "triangles"))

    # ========================================
    # Path generation
    # ========================================

    def test_generate_path_requires_navs(self):
        plane = DummyPlane()
        mpg = MeshPathGenerator(plane, 1.0, 0.5)

        with self.assertRaises(AssertionError):
            mpg.generate_path(0, 0, 1, 1, random.Random())

    def test_generate_path_success(self):
        plane = DummyPlane()
        mpg = MeshPathGenerator(plane, 1.0, 0.5)

        mpg._has_generated_navs = True
        mpg.nav_mesh = MagicMock()
        mpg.nav_mesh.generate_path.return_value = [(0, 0), (1, 1)]

        path = mpg.generate_path(0, 0, 1, 1, random.Random())

        self.assertEqual(path, [(0, 0), (1, 1)])


if __name__ == "__main__":
    unittest.main()
