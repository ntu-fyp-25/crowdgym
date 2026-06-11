from crowd_gym.env.map.plane import BasePlane
from crowd_gym.env.map.zone_and_point import BasePoint, BaseZone


class BaseCrowdSimEnv:
    '''
    This is to provide the structure for the scenario.
    Extend this to make a new gym env.
    '''
    def __init__(self):
        # world stuff
        self.planes: list[BasePlane] = []
        
        # all the zones mapped
        self.zones: dict[str, tuple[BaseZone, int]] = dict() # name: (zone, plane_num)
        self.points: dict[str, tuple[BasePoint, int]] = dict()
        self.zones_by_plane: list[list[BaseZone]] = list()
        self.points_by_plane: list[list[BasePoint]] = list()

        self._max_plane_num = -1

    def _extract_zones_and_points(self):
        '''Helper function to extract the zones and points into a dict for name-object mapping.'''
        self.zones.clear()
        self.points.clear()
        self.zones_by_plane.clear()
        self.points_by_plane.clear()

        for plane_num, plane in enumerate(self.get_planes()):
            # zones
            for zone in plane.get_zones():
                name = zone.get_name()
                self.zones[name] = (
                    zone,
                    plane_num
                )
            # points
            for point in plane.get_points():
                name = point.get_name()
                self.points[name] = (
                    point,
                    plane_num
                )

    def append_plane(self, new_plane: BasePlane):
        '''Add a plane to the environment.'''
        self.planes.append(new_plane)
        self._max_plane_num += 1

    def clear_planes(self):
        '''Remove all planes from the environment.'''
        self.planes.clear()
        self._max_plane_num = -1

    def get_plane(self, plane_num: int):
        '''Helper to retrieve the plane object by index.'''
        plane_num = max(0, min(self._max_plane_num, plane_num))
        return self.planes[plane_num]
    
    def get_planes(self):
        '''Returns a list of the current planes in the environment.'''
        return self.planes

    def get_plane_count(self):
        '''Get the current number of planes in the environment.'''
        return len(self.planes)

    def get_zone_point_object(self, name: str):
        """Helper function the get the zone / point object along with its plane number.

        Args:
            name (str): The name / identifier for the zone / point.

        Returns:
            tuple[BaseZone | BasePoint | None, int | None]: A tuple of the zone / point and the plane number. When not found it returns (None,None).
        """        
        poi, plane_num = self.zones.get(
            name,
            self.points.get(
                name,
                (None, None)
            )
        )
        return poi, plane_num