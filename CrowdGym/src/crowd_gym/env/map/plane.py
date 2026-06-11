from crowd_gym.common.poly import BasePolygon, PolygonInterface
from crowd_gym.common.utils import util_create_bounding_box
from crowd_gym.env.map.obstacle import BaseObstacle
from crowd_gym.env.map.path_gen_types import PathGenType_MESH, PathGenTypes
from crowd_gym.env.map.zone_and_point import BasePoint, BaseZone


class BasePlane:
    def __init__(self, hor_size: float = 10, vert_size: float = 10, poly: PolygonInterface = None):
        '''
        This is the map area where the agents interact with

        Args:
            hor_size (float): the x-axis
            vert_size (float): the length of the y-axis
            poly (Polygon): A polygon that defines the plane, allowing it to be irregular, overwrites hor_size and vert_size
        '''
        self.hor_size = hor_size
        self.vert_size = vert_size

        if poly:
            self._set_plane_poly(poly)
        else:
            self._make_plane_poly()

        self.obstacles: list[BaseObstacle] = []
        self.zones: list[BaseZone] = []
        self.points: list[BasePoint] = []

        # variables
        self.pathing_gen_type: PathGenTypes = PathGenType_MESH
        self.pathing_resolution: float = 0.2        # size of grid / navmesh sectors
        self.pathing_wall_buffer_size: float = 0.1         # For mesh pathing map, buffer amout not ratio

    def _set_plane_poly(self, poly: PolygonInterface):
        '''Set the polygon for the geometry of the plane'''
        self.plane_poly = poly

        # get the plane if it was just a box
        lower_x, lower_y, upper_x, upper_y = util_create_bounding_box(poly.get_points())

        # check origin is (0,0)
        assert lower_x == 0 and lower_y == 0, "The plane poly points must start from (0,0)"

        # set the overall bounding box size
        self.hor_size = upper_x
        self.vert_size = upper_y

    def _make_plane_poly(self):
        '''Helper to make a rectangular plane geometry using height and width.'''
        self._set_plane_poly(
            BasePolygon(
                [
                    (0, 0),
                    (self.hor_size, 0),
                    (self.hor_size, self.vert_size),
                    (0, self.vert_size)
                ]
            )
        )

    # =============

    def get_plane_poly_points(self):
        '''Get the coordinate points that make up the plane geometry.'''
        return self.plane_poly.get_points()

    # =============

    def add_obstacle(self, new_obstacle: BaseObstacle):
        '''Used to add an obstacle object to the plane.'''
        self.obstacles.append(new_obstacle)

    def remove_obstacle(self, obstacle_to_remove: BaseObstacle):
        '''Used to remove an obstacle from the plane.'''
        self.obstacles.remove(obstacle_to_remove)

    def get_obstacles(self):
        '''Get a list of the obstacles on the plane.'''
        return self.obstacles

    # =============

    def add_zone(self, new_zone: BaseZone):
        '''Used to add a zone object to the plane.'''
        self.zones.append(new_zone)

    def remove_zone(self, zone_to_remove: BaseZone):
        '''Used to remove a zone object from the plane.'''
        self.zones.remove(zone_to_remove)

    def get_zones(self):
        '''Get a list of zones on the plane.'''
        return self.zones
    
    # =============

    def add_point(self, new_point: BasePoint):
        '''Add a point object to the plane.'''
        self.points.append(new_point)

    def remove_point(self, point_to_remove: BasePoint):
        '''Remove a point object from the plane.'''
        self.points.remove(point_to_remove)

    def get_points(self):
        '''Get a list of the point objects on the plane.'''
        return self.points

    # =======================
    # Setters and Getters
    # =======================

    @property
    def pathing_resolution(self) -> float:
        '''Max size of the triangles in the navigation mesh.'''
        return self._pathing_resolution

    @pathing_resolution.setter
    def pathing_resolution(self, value: float):
        if value <= 0:
            raise ValueError("pathing_resolution must be > 0")
        self._pathing_resolution = value

    @property
    def pathing_wall_buffer_size(self) -> float:
        '''The buffer amount (not ratio) to shrink the navigation mesh so it is not too close to the obstacles.'''
        return self._pathing_wall_buffer_size

    @pathing_wall_buffer_size.setter
    def pathing_wall_buffer_size(self, value: float):
        if value < 0:
            raise ValueError("pathing_wall_buffer_size must be >= 0")
        self._pathing_wall_buffer_size = value

    @property
    def pathing_gen_type(self) -> PathGenTypes:
        '''An ENUM type representing what to use for path generation. '''
        return self._pathing_gen_type

    @pathing_gen_type.setter
    def pathing_gen_type(self, value: PathGenTypes):
        if not isinstance(value, PathGenTypes):
            raise TypeError("pathing_gen_type must be a PathGenTypes enum")
        self._pathing_gen_type = value

