import shapely
from crowd_gym.common.hitbox import CircleHitbox, Hitbox, PolygonHitbox
from crowd_gym.common.poly import PolygonInterface


class ZoneName:
    '''
    Used to ensure scenario zone / point has a name.
    Name is used for identifying the zone / point
    '''
    def __init__(self, name: str):
        self.name = name

    def get_name(self):
        '''Get the identifier for the zone / point'''
        return self.name


class ZonePointHitbox:
    def __init__(self):
        self.hitbox: Hitbox = None

    def collides_with_point(self, x: float, y: float, radius: float):
        '''Check if a circle point touches the zone.'''
        hitbox: shapely.Polygon = self.hitbox.get_hitbox()
        point = shapely.Point(x, y).buffer(radius)
        return hitbox.intersects(point)

    def collides_with_hitbox(self, other: Hitbox):
        '''Check if a hitbox interacts with the zone hitbox.'''
        return self.hitbox.get_hitbox().intersects(other.get_hitbox())


class BaseZone(ZoneName, ZonePointHitbox):
    '''
    A zone is a designated area in the scenario.
    It is of a polygon shape.
    Used for spawning, exit and guidance.
    '''
    def __init__(self, name: str, poly: PolygonInterface, use_center_for_pathing: bool = False):
        ZoneName.__init__(self, name)
        ZonePointHitbox.__init__(self)
        self._poly: PolygonInterface = poly
        self.hitbox = PolygonHitbox(poly.get_points())
        self._use_center_for_pathing = use_center_for_pathing
        self._pathing_buffer_amount: float = 1.0
        self._calculate_center()

    def _calculate_center(self):
        '''
        Calculate the center point of the zone.
        '''
        points = self.get_poly_points()
        xs, ys = zip(*points)  # unzip into x and y
        self.center = (sum(xs) / len(points), sum(ys) / len(points))

    def get_poly(self):
        '''Get the polygon object that defines the zone area.'''
        return self._poly
    
    def get_poly_points(self):
        '''Get the points of the polygon that defines the zone area.'''
        return self._poly.get_points()
        
    def get_center_point(self):
        '''Get the center point of the zone.'''
        return self.center
    
    def use_center_for_pathing(self):
        '''
        Whether to use the center point as the guide (True), 
        or the closest point to the agent as the guide (False)
        '''
        return self._use_center_for_pathing
    
    def set_pathing_buffer(self, amount: float):
        """
        Seet the amount to move the closest point towards the center if not using center point for pathing.

        Args:
            amount (float): amount to move the closest point towards the center for pathing.
        """        
        self._pathing_buffer_amount = amount

    def get_pathing_buffer(self) -> float:
        """Get the amount to move the closest point towards the center for pathing.

        Returns:
            float: Amount to shift towards the center for pathing.
        """        
        return self._pathing_buffer_amount


class BasePoint(ZoneName, ZonePointHitbox):
    def __init__(self, name: str, x: float, y: float, radius: float):
        ZoneName.__init__(self, name)
        ZonePointHitbox.__init__(self)
        self.pos = (x, y)
        self.radius = radius
        self.hitbox = CircleHitbox(x, y, radius)

    def get_point(self):
        '''Get the coordinate of the point.'''
        return self.pos
    
    def get_center_point(self):
        '''Get the coordinate of the point.'''
        return self.pos
    
    def get_radius(self):
        '''Get the radius of the point.'''
        return self.radius

# ===========================================================
# Spawn
# ===========================================================

class SpawnZone(BaseZone):
    def __init__(self, name: str, poly: PolygonInterface, use_center_for_pathing: bool = False):
        BaseZone.__init__(self, name, poly, use_center_for_pathing)

# ===========================================================
# Navigation
# ===========================================================

class GuideZone(BaseZone):
    def __init__(self, name: str, poly: PolygonInterface, use_center_for_pathing: bool = False):
        BaseZone.__init__(self, name, poly, use_center_for_pathing)


class GuidePoint(BasePoint):
    def __init__(self, name: str, x: float, y: float, radius: float = 0.25):
        BasePoint.__init__(self, name, x, y, radius)

# ===========================================================
# Plane Transition
# ===========================================================

class TransitionZone(BaseZone):
    def __init__(self, name: str, poly: PolygonInterface, going_down: bool, use_center_for_pathing: bool = False):
        BaseZone.__init__(self, name, poly, use_center_for_pathing)
        self.for_going_down = going_down

    def is_going_down(self):
        '''This is wrt to the level the zone is placed'''
        return self.for_going_down
    
    def set_direction_down(self, going_down: bool):
        self.for_going_down = going_down


class StairZone(TransitionZone):
    '''
    Only moves agent up / down half way\
    For example: if on level 1
        - touch -> 0.75
        - exit -> 0.5
    Not implemented here, implemented in sim step
    '''
    def __init__(self, name: str, poly: PolygonInterface, going_down: bool = True, use_center_for_pathing: bool = False):
        TransitionZone.__init__(self, name, poly, going_down, use_center_for_pathing)
    
# ===========================================================
# Exit
# ===========================================================

class ExitZone(BaseZone):
    def __init__(self, name: str, poly: PolygonInterface, use_center_for_pathing: bool = False):
        BaseZone.__init__(self, name, poly, use_center_for_pathing)


class ExitPoint(BasePoint):
    def __init__(self, name: str, x: float, y: float, radius: float = 0.25):
        BasePoint.__init__(self, name, x, y, radius)



