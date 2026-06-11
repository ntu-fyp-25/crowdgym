import numpy as np

# ======================================
# Helper functions
# ======================================

def closest_point_on_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray):
    '''
    :param p: agent position
    :type p: np.ndarray
    :param a: segment start point
    :type a: np.ndarray
    :param b: segment end point
    :type b: np.ndarray
    '''
    ab = b - a
    ab_len_sq = np.dot(ab, ab)

    if ab_len_sq == 0:  # degenerate segment
        return a.copy()

    t = np.dot(p - a, ab) / ab_len_sq
    t = max(0.0, min(1.0, t))  # clamp to segment
    return a + t * ab

# ======================================
# Model functions
# ======================================

def NeighborRepulsion(pt1: np.ndarray, pt2: np.ndarray, radius_sum: float, repulsion_strength: float, repulsion_range: float):
    dist_vec = pt2 - pt1

    dist = np.linalg.norm(dist_vec)
    if dist == 0:
        return np.zeros(2)
    
    dist_vec_norm = dist_vec / dist

    magnitude = -repulsion_strength * np.exp(
        (radius_sum - dist) / repulsion_range
    )

    return dist_vec_norm * magnitude


def BoundaryRepulsion(agent_pos: np.ndarray, seg_p1: np.ndarray, seg_p2: np.ndarray, radius: float, repulsion_strength: float, repulsion_range: float):

    closest_pt = closest_point_on_segment(agent_pos, seg_p1, seg_p2)

    dist_vec = closest_pt - agent_pos
    dist = np.linalg.norm(dist_vec)
    if dist == 0:
        return np.zeros(2)
    
    dist_vec_norm = dist_vec / dist

    R_iw = -repulsion_strength * np.exp(
        (radius - dist) / repulsion_range
    )

    return dist_vec_norm * R_iw


def GetSpacing(pt1: np.ndarray, pt2: np.ndarray, dir_vec: np.ndarray, radius_sum: float) -> float:

    rel = pt2 - pt1

    in_front = np.dot(dir_vec, rel) >= 0.0
    if not in_front:
        return np.inf
    
    left = np.array([-dir_vec[1], dir_vec[0]])  # 2D 90° rotation: tangent direction

    in_corridor = abs(left.dot(rel)) <= radius_sum
    if not in_corridor:
        return np.inf

    return np.linalg.norm(rel) - radius_sum
    

def OptimalSpeed(desired_speed: float, spacing: float, time_gap: float) -> float:
    return min(max(spacing / time_gap, 0.0), desired_speed)
    


