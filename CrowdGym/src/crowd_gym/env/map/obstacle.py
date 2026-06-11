import shapely

from crowd_gym.common.poly import PolygonInterface
from crowd_gym.common.hitbox import Hitbox, PolygonHitbox

class BaseObstacle:
    '''
    An intraversable area of the scenario denoted by a polygon.
    '''
    def __init__(self, poly: PolygonInterface):
        self.poly: PolygonInterface = poly
        self.hitbox = PolygonHitbox(poly.get_points())

    # ====================
    # Hitbox
    # ====================

    def get_hitbox(self):
        '''Get the hitbox object for the obstacle.'''
        return self.hitbox

    # ====================
    # Functions
    # ====================

    def get_poly(self):
        '''Get the polygon object for the obstacle.'''
        return self.poly
    
    def get_poly_points(self):
        '''Get the points of the polygon for the obstacle.'''
        return self.poly.get_points()
    
    def get_point_convexes(self):
        '''Get a list of bools for whether the points of the polygon for the obstacle are convex.'''
        return self.poly.get_is_convex()
    
    def get_segments(self):
        '''Get a list of the wall segments as (pt_a, pt_b)'''
        wall_points = self.poly.get_points()
        n = len(wall_points)

        segments: list[tuple[tuple[float,float],tuple[float,float]]] = []

        for wall_point_i in range(n):

            wall_pt_a = wall_points[wall_point_i]
            wall_pt_b = wall_points[(wall_point_i + 1) % n]

            segments.append(
                (wall_pt_a, wall_pt_b)
            )

        return segments

    def collides_with_point(self, x: float, y: float, radius: float):
        '''Check if a circle collides with the obstacle's hitbox.'''
        hitbox: shapely.Polygon = self.hitbox.get_hitbox()

        point = shapely.Point(x, y).buffer(radius)
        return hitbox.intersects(point)
    
    def collides_with_hitbox(self, other: Hitbox):
        '''Check if a hitbox collides with the obstacle hitbox.'''
        return self.hitbox.get_hitbox().intersects(other.get_hitbox())



