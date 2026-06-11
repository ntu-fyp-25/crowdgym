# reference: https://github.com/PedestrianDynamics/jupedsim/blob/master/libsimulator/src/SocialForceModel.cpp

import numpy as np

from crowd_gym.common.utils import closest_point_on_segment

# ============================================================================
# ===== Social Force Model =====
# ============================================================================

def social_force(
    pt1: np.ndarray,
    pt2: np.ndarray,
    rel_vel: np.ndarray,
    A: float,
    B: float,
    r: float,
    body_force: float,
    friction: float
):
    """
    Social force between pedestrian at pt2 acting on the one at pt1.

    pt1, pt2: positions
    rel_vel: relative velocity (velocity of pt2 minus velocity of pt1)
    A (float): How strong the repulsion is at close distances.
    B (float): Controls how quickly the repulsion decays with distance.
    r (float): Minimum comfortable spacing between agents
    body_force: coefficient for physical pushing force (when overlapping)
    friction: tangential friction coefficient (when overlapping)
    """

    d = pt1 - pt2
    dist = np.linalg.norm(d)
    if dist == 0:
        return np.zeros(2)

    n = d / dist                 # normal direction
    t = np.array([-n[1], n[0]])  # 2D 90° rotation: tangent direction

    # --- Basic Social Force (pushing repulsion) ---
    pushing = A * np.exp((r - dist) / B)

    friction_force = 0.0
    if dist < r:
        # --- Body force term (linear overlap) ---
        overlap = r - dist
        pushing += body_force * overlap

        # --- Tangential friction term ---
        tangential_rel_vel = np.dot(rel_vel, t)
        friction_force = friction * overlap * tangential_rel_vel

    return  n * pushing + t * friction_force


def social_wall_force(
        agent_pos: np.ndarray,
        agent_vel: np.ndarray,
        wall_points: list[tuple[float, float]], 
        A: float, 
        B: float, 
        r: float,
        body_force: float,
        friction: float
    ):
    """
    Repulsive force from a polygon wall on an agent.
    
    Inputs:
        wall_points: list of (x,y) tuples defining the polygon in order
        A (float): How strong the repulsion is at close distances.
        B (float): Controls how quickly the repulsion decays with distance.
        r (float): Minimum comfortable spacing between agents
        body_force: coefficient for physical pushing force (when overlapping)
        friction: tangential friction coefficient (when overlapping)
    """
    total_force = np.zeros(2)

    # Loop segments
    n = len(wall_points)
    for i in range(n):
        p1 = np.array(wall_points[i], dtype=float)
        p2 = np.array(wall_points[(i+1) % n], dtype=float)

        closest = closest_point_on_segment(agent_pos, p1, p2)

        dist = np.linalg.norm(agent_pos - closest)
        if dist > r:
            continue

        f = social_force(
            pt1=agent_pos,
            pt2=closest,
            rel_vel=agent_vel,
            A=A,
            B=B,
            r=r,
            body_force=body_force,
            friction=friction
        )

        total_force += f

    return total_force
