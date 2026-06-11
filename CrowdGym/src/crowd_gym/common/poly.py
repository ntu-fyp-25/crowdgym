from abc import ABC, abstractmethod
import numpy as np

from crowd_gym.common.utils import utils_ensure_points_ccw


class PolygonInterface(ABC):
    '''An interface for implementing a polygon object.'''
    def __init__(self):
        pass

    @abstractmethod
    def get_points(self) -> list[tuple[float, float]]:
        '''Returns a list of points that form the polygon'''
        raise NotImplementedError
    
    @abstractmethod
    def get_is_convex(self) -> list[bool]:
        '''Returns a list of whether the point in the poly is convex'''
        raise NotImplementedError


class BasePolygon(PolygonInterface):
    '''
    A simple polygon that maintains the points as counterclockwise (CCW). 

    args
        points (list): A list of Vec2 to draw out the polygon on 2d plane
    '''
    def __init__(self, points: list[tuple[float,float]]):
        super().__init__()

        assert len(points) >= 3, "A polygon must have at >= 3 points"

        self.points: list[tuple[float,float]] = points

        self._ensure_points_ccw()
        self._calculate_convex()

    def _ensure_points_ccw(self):
        '''Helper to ensure points are CCW.'''
        self.points = utils_ensure_points_ccw(self.points)

    def _calculate_convex(self):
        '''
        Helper to calculate whether points are convex with respect
        to the other points that forms the polygon vertexes.
        '''
        self.convex_state: list[bool] = []
        n = len(self.points)
        for i in range(n):
            v1 = np.asarray(self.points[i]) - np.asarray(self.points[i-1])          # curr - prev
            v2 = np.asarray(self.points[(i+1) % n]) - np.asarray(self.points[i])    # next - curr
            cross = v1[0] * v2[1] - v1[1] * v2[0]
            self.convex_state.append(cross >= 0)

    def get_points(self):
        '''Get the coordinate points that form the polygon.'''
        return self.points
    
    def get_is_convex(self) -> list[bool]:
        '''Get a list of whether the points (of the polygon) are convex.'''
        return self.convex_state

