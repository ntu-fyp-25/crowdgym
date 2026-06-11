import numpy as np


def util_distribute_weighted(weights: list[float], count_to_distribute: int):
    '''
    To distribute a number by weight.
    
    :param weights: The weight values.
    :type weights: list[float]
    :param count_to_distribute: The number to divide.
    :type count_to_distribute: int
    '''
    total = sum(weights)
    raw = [w / total * count_to_distribute for w in weights]
    result = [int(v) for v in raw]

    remainder = count_to_distribute - sum(result)

    # Distribute leftover starting with largest fractions
    fractions = sorted(
        enumerate(raw),
        key=lambda t: t[1] - int(t[1]),
        reverse=True
    )

    for i, _ in fractions[:remainder]:
        result[i] += 1

    return result

def util_is_point_in_poly(
    x: float,
    y: float, 
    poly: list[tuple[float,float]]
) -> bool:
    '''
    Used to check if a point is within or on the boundary of a polygon.

    :param x: x-axis position.
    :type x: float
    :param y: y-axis position.
    :type y: float
    :param poly: List of points (x,y) that forms the polygon.
    :type poly: list[tuple[float, float]]
    :return: Returns True for points inside the polygon or lying on an edge or vertex.
    :rtype: bool
    '''

    inside = False
    n = len(poly)
    
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i+1) % n]
        # check if ray crosses edge
        intersect = ((y0 > y) != (y1 > y)) and (x < (x1-x0) * (y - y0) / (y1-y0 + 1e-20) + x0)

        if intersect:
            inside = not inside
    
    return inside


def util_create_bounding_box(
    points: list[tuple[float,float]]
) -> tuple[float,float,float,float]:
    '''
    Find the bounding points that can fit the points in a rectangle.

    :param points: list of tuples that make up a polygon
    :type points: list[tuple[float, float]]
    :return: lower_x, lower_y, upper_x, upper_y
    :rtype: tuple[float, float, float, float]
    '''
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)

# =================================================================================
# For observation building 
# =================================================================================

def util_make_rays_by_facing(fov_rad: float, num_rays: int, cur_dir: np.ndarray):
    '''
    Create a list of ray directions from a current facing direction in the field of view.
    
    :param fov_rad: The total FOV in radians.
    :type fov_rad: float

    :param num_rays: The number of rays to create.
    :type num_rays: int

    :param cur_dir: The origin direction the rays will stem from.
    :type cur_dir: np.ndarray

    :return: Array of directions.
    :rtype: np.ndarray[num_rays, 2]
    '''

    offsets = np.linspace(-fov_rad / 2, fov_rad / 2, num_rays)

    c = np.cos(offsets)
    s = np.sin(offsets)

    # Rotation matrices applied to cur_dir
    ray_dirs = np.stack([
        c * cur_dir[0] - s * cur_dir[1],
        s * cur_dir[0] + c * cur_dir[1],
    ], axis=1)

    return ray_dirs


def util_make_fixed_rays(num_rays: int, start_angle: float = 0.0):
    """
    Create fixed ray directions evenly spaced over 360 degrees.

    :param num_rays: Number of rays.
    :param start_angle: Optional angular offset in radians.
    :return: Array of ray directions [num_rays, 2]
    """
    angles = np.linspace(
        0.0,
        2.0 * np.pi,
        num_rays,
        endpoint=False
    ) + start_angle

    ray_dirs = np.stack(
        (np.cos(angles), np.sin(angles)),
        axis=1
    )

    return ray_dirs


def normalize_vec(v: np.ndarray) -> np.ndarray:
    '''
    Normalize a direction vector.
    
    :param v: Vector to normalize.
    :type v: np.ndarray
    :return: Normalized vector.
    :rtype: np.ndarray
    '''
    n = np.linalg.norm(v)
    if n < 1e-6:
        return np.zeros(2, dtype=float)
    return v / n


def direction_from_angle(theta: float) -> np.ndarray:
    '''Get a direction vector given an angle in radians.'''
    return np.array([np.cos(theta), np.sin(theta)], dtype=float)


def rotation_from_vec(direction: np.ndarray):
    '''Returns an angle in radians.'''
    return np.arctan2(direction[1], direction[0])


def util_is_ccw(points: list[tuple[float, float]]) -> bool:
    """
    Returns True if polygon is CCW.
    Assumes points form a simple polygon in order.
    """
    area = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return area > 0


def utils_ensure_points_ccw(points: list[tuple[float, float]]):
    """
    Reverse only if CW.
    """
    if util_is_ccw(points):
        return points
    return list(reversed(points))


def closest_point_on_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray):
    '''
    Find the closest point on a wall segment (a to b) from a given point p.

    :param p: Position of point to test from.
    :type p: np.ndarray
    :param a: Wall segment start point.
    :type a: np.ndarray
    :param b: Wall segment end point.
    :type b: np.ndarray
    '''
    ab = b - a
    ab_len_sq = np.dot(ab, ab)

    if ab_len_sq == 0:  # degenerate segment
        return a.copy()

    t = np.dot(p - a, ab) / ab_len_sq
    t = max(0.0, min(1.0, t))  # clamp to segment
    return a + t * ab


def segments_intersect(p1, p2, q1, q2) -> bool:
    """Return True if segment p1->p2 intersects q1->q2"""

    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_segment(a, b, c):
        return (min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and
                min(a[1], b[1]) <= c[1] <= max(a[1], b[1]))

    o1 = orient(p1, p2, q1)
    o2 = orient(p1, p2, q2)
    o3 = orient(q1, q2, p1)
    o4 = orient(q1, q2, p2)

    # general case
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True

    # collinear cases
    if o1 == 0 and on_segment(p1, p2, q1): return True
    if o2 == 0 and on_segment(p1, p2, q2): return True
    if o3 == 0 and on_segment(q1, q2, p1): return True
    if o4 == 0 and on_segment(q1, q2, p2): return True

    return False
