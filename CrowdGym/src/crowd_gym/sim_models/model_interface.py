from abc import ABC, abstractmethod

import numpy as np

from crowd_gym.env.entity.agent import BaseAgent, BaseAgentWrapper
from crowd_gym.env.entity.area_lookup import AgentProximityMap, StaticObjectProximityMap
from crowd_gym.env.map.obstacle import BaseObstacle
from crowd_gym.env.map.sim_type_enums import SimulationDesireType, SimulationDesireType_DESIRED_DIRECTION, SimulationDesireType_DESIRED_FORCE, SimulationDesireType_DESIRED_VELOCITY, SimulationModelType, SimulationModelType_ACCELERATION, SimulationModelType_FORCE, SimulationModelType_VELOCITY


class SimulationModelAbstract(ABC):
    '''
    An Abstract class to create a simulation model to compute action for each agent.
    '''
    def __init__(
        self, 
        agent_lookup_dist: float = 1.0,
        obstacle_lookup_dist: float = 1.0
    ):
        ABC.__init__(self)
        # modify this in implemented module
        self.SIM_DESIRE_TYPE: SimulationDesireType = NotImplementedError
        self.SIM_MODEL_TYPE: SimulationModelType = NotImplementedError
        self.LIMIT_UPDATED_VELOCITY = True  # Whether to clip the velocity is exceed desired speed

        self.agent_lookup_dist = agent_lookup_dist
        self.obstacle_lookup_dist = obstacle_lookup_dist

    def get_sim_desire_type(self):
        return self.SIM_DESIRE_TYPE

    def get_agent_lookup_dist(self):
        return self.agent_lookup_dist

    def get_obstacle_lookup_dist(self):
        return self.obstacle_lookup_dist
    
    def get_attr(self, agent: BaseAgent) -> np.ndarray:
        """Helper function to get the desired direction / velocity / force of the agent for the timestep to reach its path waypoint.

        Args:
            agent (BaseAgent): The agent to retrieve from.

        Returns:
            np.ndarray: A (2,) numpy array of the desired direcction / velocity / force.
        """        
        if self.SIM_DESIRE_TYPE == SimulationDesireType_DESIRED_DIRECTION:
            return agent.get_desired_direction()
        elif self.SIM_DESIRE_TYPE == SimulationDesireType_DESIRED_FORCE:
            return agent.get_desired_force()
        elif self.SIM_DESIRE_TYPE == SimulationDesireType_DESIRED_VELOCITY:
            return agent.get_desired_velocity()

    def get_close_by(
        self, 
        agent: BaseAgent, 
        agent_lookup: AgentProximityMap, 
        obstacle_lookup: StaticObjectProximityMap
    ) -> tuple[set[BaseAgent], set[BaseObstacle]]:
        """Get the close by agents and obstacles

        Args:
            agent (BaseAgent): The agent the lookup is for.
            agent_lookup (AgentProximityMap): The lookup object for agents.
            obstacle_lookup (StaticObjectProximityMap): The lookup object for obstacles.

        Returns:
            tuple[set[BaseAgent], set[BaseObstacle]]: set[agents], set[obstacles]
        """        
        close_by_agents = agent_lookup.search_nearby(
            agent.x, 
            agent.y, 
            self.get_agent_lookup_dist(), 
            agent.get_plane_number()
        )
        close_by_walls = obstacle_lookup.search_for_objs(
            agent.x, 
            agent.y, 
            self.get_obstacle_lookup_dist(), 
            agent.get_plane_to_use()
        )
        return close_by_agents, close_by_walls

    @abstractmethod
    def compute(
        self, 
        agent: BaseAgent, 
        agent_lookup: AgentProximityMap, 
        obstacle_lookup: StaticObjectProximityMap
    ) -> np.ndarray:
        '''
        Implement this function to create a new simulation model.
        This function is used to calculate the new force / velocity / acceleration for the agent passed to it.
        '''
        raise NotImplementedError

    # ===============================
    # Update helpers
    # ===============================

    @classmethod
    def _update_using_force(
        cls,
        actions: list[np.ndarray],
        agents_to_update: list[BaseAgent],
        dt: float,
        limit_vel: bool,
        on_stairs: list[bool] = None
    ):
        if on_stairs is None:
            for agent, action in zip(agents_to_update, actions):
                agent.update_from_force(action, dt, limit_vel)
                agent.update_rotation()
        else:
            for agent, action, on_stair in zip(agents_to_update, actions, on_stairs):
                agent.set_on_stair(on_stair)
                agent.update_from_force(action, dt, limit_vel)
                agent.update_rotation()
        
    @classmethod
    def _update_using_velocity(
        cls,
        actions: list[np.ndarray],
        agents_to_update: list[BaseAgent],
        dt: float,
        limit_vel: bool,
        on_stairs: list[bool] = None
    ):
        if on_stairs is None:
            for agent, action in zip(agents_to_update, actions):
                agent.update_from_velocity(action, dt, limit_vel)
                agent.update_rotation()
        else:
            for agent, action, on_stair in zip(agents_to_update, actions, on_stairs):
                agent.set_on_stair(on_stair)
                agent.update_from_velocity(action, dt, limit_vel)
                agent.update_rotation()

    @classmethod
    def _update_using_acceleration(
        cls,
        actions: list[np.ndarray],
        agents_to_update: list[BaseAgent],
        dt: float,
        limit_vel: bool,
        on_stairs: list[bool] = None
    ):
        if on_stairs is None:
            for agent, action in zip(agents_to_update, actions):
                agent.update_from_acceleration(action, dt, limit_vel)
                agent.update_rotation()
        else:
            for agent, action, on_stair in zip(agents_to_update, actions, on_stairs):
                agent.set_on_stair(on_stair)
                agent.update_from_acceleration(action, dt, limit_vel)
                agent.update_rotation()

    def update(
        self,
        actions: list[np.ndarray],
        agents_to_update: list[BaseAgent | BaseAgentWrapper],
        dt: float,
        on_stairs: list[bool] = None
    ) -> None:
        if self.SIM_MODEL_TYPE == SimulationModelType_FORCE:
            self._update_using_force(
                actions=actions,
                agents_to_update=agents_to_update,
                dt=dt,
                limit_vel=self.LIMIT_UPDATED_VELOCITY,
                on_stairs=on_stairs
            )
        elif self.SIM_MODEL_TYPE == SimulationModelType_VELOCITY:
            self._update_using_velocity(
                actions=actions,
                agents_to_update=agents_to_update,
                dt=dt,
                limit_vel=self.LIMIT_UPDATED_VELOCITY,
                on_stairs=on_stairs
            )
        elif self.SIM_MODEL_TYPE == SimulationModelType_ACCELERATION:
            self._update_using_acceleration(
                actions=actions,
                agents_to_update=agents_to_update,
                dt=dt,
                limit_vel=self.LIMIT_UPDATED_VELOCITY,
                on_stairs=on_stairs
            )


