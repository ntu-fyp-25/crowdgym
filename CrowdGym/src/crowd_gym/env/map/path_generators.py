from pathlib import Path
import pickle
import random

from crowd_gym.common.hashing import hash_object
from crowd_gym.env.map.nav_generator import NavMeshGenerator
from crowd_gym.env.map.path_generator_abstract import PathGeneratorAbstract
from crowd_gym.env.map.plane import BasePlane


class MeshPathGenerator(PathGeneratorAbstract):
    '''
    An implementation of a path generator using a triangle mesh.
    '''
    def __init__(
        self,
        plane: BasePlane,
        max_mesh_trig_area: float,
        wall_buffer_size: float,
        folder: Path | str | None = None
    ):
        super().__init__(folder)

        self.nav_mesh = NavMeshGenerator(max_mesh_trig_area, wall_buffer_size)
        self.assign_plane(plane)

        self._has_generated_navs = False    # to ensure there is a nav map
        self.debug_show_mesh = False         # TODO: ensure False when shipped

    def set_max_mesh_trig_area(self, max_mesh_trig_area: float):
        '''To change the resolution of the grid'''
        self.nav_mesh.set_max_mesh_trig_area(max_mesh_trig_area)
        return self
    
    def assign_plane(self, plane: BasePlane):
        '''Set the plane to use to generate the navigation mesh'''

        assert isinstance(plane, BasePlane), "Plane must be of type BasePlane"

        self.plane = plane
        self.nav_mesh.assign_plane(plane)
        return self

    def generate_map(self, save_map: bool):
        '''
        Generate the navigation mesh for pathing.
        Will used cached version if available.
        
        :param save_mesh: Whether to save the mesh to file for reuse later.
        :type save_mesh: bool
        '''

        hash = hash_object({
            "plane_geom": self.plane.get_plane_poly_points(),
            "obstacles": self.plane.get_obstacles(),
            "plane_values": {
                k: v
                for k, v in self.plane.__dict__.items()
                if isinstance(v, (int, float, bool, str))
            }
        })

        filename = f"{hash}_mesh.pkl"
        file_path = self.folder / filename

        # check if a precomputed version exists
        if file_path.exists():
            with open(file_path, "rb") as f:
                self.nav_mesh: NavMeshGenerator = pickle.load(f)
            self.nav_mesh.generate_trig_lookup()

        else:
            # generate new nav mesh
            self.nav_mesh.generate_nav_mesh()

            # save is set to save
            if save_map:
                with open(file_path, "wb") as f:
                    pickle.dump(self.nav_mesh, f)

        # note that path generator has its map
        self._has_generated_navs = True        

        # FOR DEBUG
        if self.debug_show_mesh:
            self.nav_mesh._display_mesh()       # DEBUG view mesh

        return self

    def generate_path(self, startx: float, starty: float, endx: float, endy: float, rng: random.Random):
        """
        Generate a path from start to end coordinates (world space).
        Returns a list of (x, y) waypoints.
        """
        assert self._has_generated_navs, "Navigations have not been generated!"

        return self.nav_mesh.generate_path(startx, starty, endx, endy, rng)



