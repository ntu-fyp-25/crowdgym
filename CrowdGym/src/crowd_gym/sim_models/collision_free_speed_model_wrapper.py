import numpy as np

from crowd_gym.common.utils import direction_from_angle, normalize_vec
from crowd_gym.env.entity.agent import BaseAgent
from crowd_gym.env.entity.area_lookup import AgentProximityMap, StaticObjectProximityMap
from crowd_gym.env.map.sim_type_enums import SimulationDesireType, SimulationDesireType_DESIRED_DIRECTION, SimulationModelType, SimulationModelType_VELOCITY
from crowd_gym.sim_models.collision_free_speed_model import BoundaryRepulsion, GetSpacing, NeighborRepulsion, OptimalSpeed
from crowd_gym.env.map.obstacle import BaseObstacle
from crowd_gym.sim_models.model_interface import SimulationModelAbstract

# ===================================================
# Helper
# ===================================================

EPS = 1e-9

def _orientation(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """
    Cross product sign of AB x AC
    >0 : counter-clockwise
    <0 : clockwise
     0 : collinear
    """
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    """
    Check if point c lies on segment ab (assuming collinear).
    """
    return (
        min(a[0], b[0]) - EPS <= c[0] <= max(a[0], b[0]) + EPS and
        min(a[1], b[1]) - EPS <= c[1] <= max(a[1], b[1]) + EPS
    )


def segments_intersect(
    p1: np.ndarray,
    q1: np.ndarray,
    p2: np.ndarray,
    q2: np.ndarray,
) -> bool:
    """
    Segment p1-q1 intersects segment p2-q2
    """
    o1 = _orientation(p1, q1, p2)
    o2 = _orientation(p1, q1, q2)
    o3 = _orientation(p2, q2, p1)
    o4 = _orientation(p2, q2, q1)

    # General case
    if o1 * o2 < 0.0 and o3 * o4 < 0.0:
        return True

    # Collinear cases
    if abs(o1) < EPS and _on_segment(p1, q1, p2):
        return True
    if abs(o2) < EPS and _on_segment(p1, q1, q2):
        return True
    if abs(o3) < EPS and _on_segment(p2, q2, p1):
        return True
    if abs(o4) < EPS and _on_segment(p2, q2, q1):
        return True

    return False


# ===================================================


def collision_free_speed_calc_helper(
        agent: BaseAgent, 
        desired_dir: np.ndarray,
        close_by_agents: list[BaseAgent], 
        close_by_walls: list[BaseObstacle],
        agent_repulsion_strength: float,
        agent_repulsion_range: float,
        obstacle_repulsion_strength: float,
        obstacle_repulsion_range: float,
        timegap: float,
        noise_amt: float
    ):

    # Remove self and obstructed agents
    filtered_agents: list[BaseAgent] = []
    for other_agent in close_by_agents:
        if agent == other_agent:
            continue

        blocked = False

        for wall in close_by_walls:
            wall_points = wall.get_poly_points()

            n = len(wall_points)
            for i in range(n):
                p1 = np.array(wall_points[i], dtype=float)
                p2 = np.array(wall_points[(i+1) % n], dtype=float)

                if segments_intersect(
                    agent.pos,
                    other_agent.pos,
                    p1,
                    p2
                ):
                    blocked = True
                    break

            if blocked:
                break

        if not blocked:
            filtered_agents.append(other_agent)

    # Neighbor repulsion
    neighbor_repulsion = np.zeros(2, dtype=float)
    for other_agent in filtered_agents:
        neighbor_repulsion += NeighborRepulsion(
            pt1=agent.pos,
            pt2=other_agent.pos,
            radius_sum=(agent.get_circle_radius() + other_agent.get_circle_radius()),
            repulsion_strength=agent_repulsion_strength,
            repulsion_range=agent_repulsion_range
        )

    # Boundary repulsion
    boundary_repulsion = np.zeros(2, dtype=float)
    for wall in close_by_walls:
        wall_points = wall.get_poly_points()
        n = len(wall_points)
        for i in range(n):
            p1 = np.array(wall_points[i], dtype=float)
            p2 = np.array(wall_points[(i+1) % n], dtype=float)

            boundary_repulsion += BoundaryRepulsion(
                agent_pos=agent.pos,
                seg_p1=p1,
                seg_p2=p2,
                radius=agent.get_circle_radius(),
                repulsion_strength=obstacle_repulsion_strength,
                repulsion_range=obstacle_repulsion_range
            )

    # sum repulsions to get direction of travel
    direction = normalize_vec(desired_dir + neighbor_repulsion + boundary_repulsion)

    # ensure there is a direction
    if np.array_equal(direction, np.zeros(2, dtype=float)):
        direction = direction_from_angle(agent.rotation_rad)

    # Spacing
    spacing = np.inf
    for other_agent in filtered_agents:
        spacing = min(
            spacing,
            GetSpacing(agent.pos, other_agent.pos, direction, (agent.get_circle_radius() + other_agent.get_circle_radius())),
        )

    # create noise
    if noise_amt > 0:
        noise = np.random.uniform(-noise_amt, noise_amt, size=2)
    else:
        noise = np.zeros(2)

    # calculate new velocity
    optimal_speed = OptimalSpeed(agent.desired_speed, spacing, timegap)
    velocity = direction * optimal_speed + noise

    return velocity

# ==================================
# Model Plugin implementation
# ==================================

class CollisionFreeSpeed_SimulationModel(SimulationModelAbstract):
    def __init__(
        self,
        agent_lookup_dist: float = 1,
        obstacle_lookup_dist: float = 1,
        agent_repulsion_strength: float = 8.0,
        agent_repulsion_range: float = 0.1,
        obstacle_repulsion_strength: float = 5.0,
        obstacle_repulsion_range: float = 0.02,
        timegap: float = 1.0,
        noise: float = 0.01
    ):
        super().__init__(agent_lookup_dist, obstacle_lookup_dist)

        self.SIM_DESIRE_TYPE: SimulationDesireType = SimulationDesireType_DESIRED_DIRECTION
        self.SIM_MODEL_TYPE = SimulationModelType_VELOCITY

        self.agent_repulsion_strength = agent_repulsion_strength
        self.agent_repulsion_range = agent_repulsion_range
        self.obstacle_repulsion_strength = obstacle_repulsion_strength
        self.obstacle_repulsion_range = obstacle_repulsion_range
        self.timegap = timegap
        self.noise = noise

    def __str__(self):
        return "CFS model"

    def compute(
        self, 
        agent: BaseAgent, 
        agent_lookup: AgentProximityMap, 
        obstacle_lookup: StaticObjectProximityMap
    ):
        # get initial force
        desired_dir = self.get_attr(agent)

        # find neighbours and walls
        close_by_agents, close_by_walls = self.get_close_by(
            agent,
            agent_lookup,
            obstacle_lookup
        )

        # calculate the SF for the agent
        final_vel = collision_free_speed_calc_helper(
            agent=agent,
            desired_dir=desired_dir,
            close_by_agents=close_by_agents,
            close_by_walls=close_by_walls,
            agent_repulsion_strength=self.agent_repulsion_strength,
            agent_repulsion_range=self.agent_repulsion_range,
            obstacle_repulsion_strength=self.obstacle_repulsion_strength,
            obstacle_repulsion_range=self.obstacle_repulsion_range,
            timegap=self.timegap,
            noise_amt=self.noise
        )

        return final_vel
