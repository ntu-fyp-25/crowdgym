from abc import ABC, abstractmethod
import math
from matplotlib import pyplot as plt
import shapely
from shapely.geometry import Point
from shapely.affinity import scale, rotate, translate

# =======================================
# Helpers
# =======================================

def _make_oval(posX: float, posY: float, radius_side: float, radius_front: float, rotation_rad: float = 0):
    circle = Point(posX, posY).buffer(1)
    oval = scale(circle, radius_front, radius_side) # 0 facing is towards the right on screen, the side is on the y axis 
    oval = _rotate_shape(oval, rotation_rad)
    return oval

def _rotate_shape(shape: shapely.Polygon, rotation_rad: float = 0):
    shape = rotate(
        shape,
        rotation_rad,
        use_radians=True
    )
    return shape

# =======================================
# Classes
# =======================================

class Hitbox(ABC):
    def __init__(self):
        super().__init__()
        self.shape: shapely.Polygon = None

    def get_hitbox(self) -> shapely.Polygon:
        return self.shape

    def set_rotation(self, rotation_rad: float):
        self.shape = _rotate_shape(self.shape, rotation_rad)

    def interesects(self, other: 'Hitbox'):
        return self.shape.intersects(other.get_hitbox())
    
    def translate_hitbox(self, dx: float, dy: float):
        self.shape = translate(self.shape, xoff=dx, yoff=dy)


class PolygonHitbox(Hitbox):
    def __init__(self, coords: list[tuple[float,float]]):
        super().__init__()
        self.shape = shapely.Polygon(coords)

    def set_rotation(self, rotation_rad: float):
        raise Exception("Polygon hitbox is not designed to be rotated")


class OvalHitbox(Hitbox):
    def __init__(self, posX: float, posY: float, radius_side: float, radius_front: float, rotation_rad: float):
        super().__init__()
        self.shape = _make_oval(posX, posY, radius_side, radius_front, rotation_rad)


class CircleHitbox(Hitbox):
    def __init__(self, posX: float, posY: float, radius: float):
        super().__init__()
        self.shape = shapely.Point(posX, posY).buffer(radius)

    def set_rotation(self, rotation_rad: float):
        pass    # its a circle
