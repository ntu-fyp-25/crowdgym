import numpy as np
from crowd_gym.env.entity.agent import BaseAgent
from crowd_gym.env.entity.area_lookup import AgentProximityMap, StaticObjectProximityMap
from crowd_gym.env.map.sim_type_enums import SimulationDesireType_DESIRED_DIRECTION, SimulationModelType_ACCELERATION
from crowd_gym.sim_models.force_model import social_force, social_wall_force
from crowd_gym.common.plane_utils import is_same_plane_level
from crowd_gym.env.map.obstacle import BaseObstacle
from crowd_gym.sim_models.model_interface import SimulationModelAbstract


def social_force_calc_helper(
        agent: BaseAgent, 
        other_agents: list[BaseAgent], 
        obstacles: list[BaseObstacle],
        agent_force: float,
        agent_force_decay: float,
        wall_force: float,
        wall_force_decay: float,
        body_force: float,
        friction: float
    ):
    '''
    Parameters:
        agent: The agent the resulting force is for
        other_agents: Can include agent, function will ensure not to use it in calculations.

        body_force: coefficient for physical pushing force (when overlapping)
        friction: tangential friction coefficient (when overlapping)

    References:
        https://pedestriandynamics.org/models/social_force_model/
        https://github.com/PedestrianDynamics/jupedsim/blob/master/libsimulator/src/SocialForceModel.cpp
    '''

    forces = np.zeros(2, dtype=np.float64)

    # correct for other agents
    for other_agent in other_agents:
        # make sure the agents are same plane
        if agent != other_agent and is_same_plane_level(agent.plane_number, other_agent.plane_number):
            forces += social_force(
                pt1=agent.pos, 
                pt2=other_agent.pos,
                rel_vel=other_agent.vel - agent.vel,
                A=agent_force, 
                B=agent_force_decay, 
                r=agent.get_circle_radius() + other_agent.get_circle_radius(),
                body_force=body_force,
                friction=friction
            )

    # force correction: Walls
    for obst in obstacles:
        forces += social_wall_force(
            agent_pos=agent.pos,
            agent_vel=agent.vel, 
            wall_points=obst.get_poly_points(), 
            A=wall_force, 
            B=wall_force_decay, 
            r=agent.get_circle_radius(),
            body_force=body_force,
            friction=friction
        )

    return forces / agent.mass

# ==================================
# Model Plugin implementation
# ==================================

class SocialForce_SimulationModel(SimulationModelAbstract):
    def __init__(
        self,
        agent_lookup_dist: float = 1,
        obstacle_lookup_dist: float = 1,
        agent_force: float = 2000.0,
        agent_force_decay: float = 0.08,
        wall_force: float = 2000.0,
        wall_force_decay: float = 0.08,
        body_force: float = 120_000,
        friction: float = 240_000,
    ):
        super().__init__(agent_lookup_dist, obstacle_lookup_dist)

        self.SIM_DESIRE_TYPE = SimulationDesireType_DESIRED_DIRECTION
        self.SIM_MODEL_TYPE = SimulationModelType_ACCELERATION  # this is supposed to be acceleration 
                                                                # based on the equations.

        self.agent_force = agent_force
        self.agent_force_decay = agent_force_decay
        self.wall_force = wall_force
        self.wall_force_decay = wall_force_decay
        self.body_force = body_force
        self.friction = friction

    def __str__(self):
        return "SFM model"

    def compute(
        self, 
        agent: BaseAgent, 
        agent_lookup: AgentProximityMap, 
        obstacle_lookup: StaticObjectProximityMap
    ):
        # get initial force
        final_force = self.get_attr(agent)

        # find neighbours and walls
        close_by_agents, close_by_walls = self.get_close_by(
            agent,
            agent_lookup,
            obstacle_lookup
        )

        # calculate the SF for the agent
        final_force += social_force_calc_helper(
            agent=agent,
            other_agents=close_by_agents,
            obstacles=close_by_walls,
            agent_force=self.agent_force,
            agent_force_decay=self.agent_force_decay,
            wall_force=self.wall_force,
            wall_force_decay=self.wall_force_decay,
            body_force=self.body_force,
            friction=self.friction
        )

        return final_force




