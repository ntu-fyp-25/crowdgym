import numpy as np
import torch

from crowd_gym.common.poly import BasePolygon
from crowd_gym.env.entity.agent import BaseAgent
from crowd_gym.env.entity.agent_controller import AgentController
from crowd_gym.env.entity.area_lookup import AgentProximityMap, StaticObjectProximityMap
from crowd_gym.env.environment import CrowdSimEnv
from crowd_gym.learning.reward_interface import RewardBuilderInterface, RewardModuleInterface
from crowd_gym.env.map.obstacle import BaseObstacle

# ==========================
# Helper
# ==========================

def point_in_polygon(pt: np.ndarray, poly: np.ndarray) -> bool:
    """
    pt: (2,)
    poly: (N,2) polygon vertices (ordered)
    """
    x, y = pt
    inside = False

    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]

        if ((y1 > y) != (y2 > y)):
            x_intersect = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1
            if x < x_intersect:
                inside = not inside

    return inside

def point_segment_distance(p, a, b):
    """
    Distance from point p to segment ab
    """
    ab = b - a
    t = np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-12)
    t = np.clip(t, 0.0, 1.0)
    closest = a + t * ab
    return np.linalg.norm(p - closest)

def circle_intersects_polygon(center, radius, poly_points):

    # check inside
    if point_in_polygon(center, poly_points):
        return True

    # check touch
    n = len(poly_points)
    for i in range(n):
        a = np.array(poly_points[i])
        b = np.array(poly_points[(i + 1) % n])
        if point_segment_distance(center, a, b) <= radius:
            return True
    
    return False

# ==========================
# Default Builders
# ==========================

class RewardBuilder(RewardBuilderInterface):
    '''
    An interface for a reward builder that the env will use to create the reward tensor.
    '''
    def __init__(
        self,
        reward_clip_lower = -10.0,
        reward_clip_upper = 10.0,
        clip: bool = False,
        normalize: bool = False,
        build_for_active: bool = False
    ):
        """
        An implementation of the reward builder interface.

        Args:
            reward_clip_lower (float, optional): lower bound to clip flinal reward. Defaults to -10.0.
            reward_clip_upper (float, optional): upper bound to clip flinal reward. Defaults to 10.0.
            clip (bool, optional): Whether to clip the final reward. Defaults to False.
            normalize (bool, optional): Whether to normalize final reward using upper bound. Defaults to False.
            build_for_active (bool, optional): Determines the size of reward array of size N (active agents or all spawned agents). Defaults to False.
        """    
        super().__init__()
        self.reward_clip_lower = reward_clip_lower
        self.reward_clip_upper = reward_clip_upper
        self.clip = clip
        self.normalize = normalize
        self.build_for_active = build_for_active
        self.modules: list[RewardModuleInterface] = []

    def add_module(self, module: RewardModuleInterface):
        """For adding a module to calculate a portion of the final reward for each agent

        Args:
            module (RewardModuleInterface): Reward calculation module.
        """        
        assert isinstance(module, RewardModuleInterface)
        self.modules.append(module)
        return self

    def clear_modules(self):
        """
        Used to remove all the reward modules.
        """        
        self.modules.clear()

    def build(
        self, 
        env: CrowdSimEnv
    ) -> torch.Tensor:
        
        agent_controller = env.get_agent_controller()
        agents = agent_controller.get_agents()  # still includes the agent to be despawned this step

        # build return array
        if self.build_for_active:
            num_active_agents = agent_controller.get_cur_agent_count()
            rewards = np.zeros(num_active_agents, dtype=np.float32)
        else:
            num_spawned_agents = agent_controller.get_spawned_agent_count()
            rewards = np.zeros(num_spawned_agents, dtype=np.float32)

        # calculate rewards for each agent
        for agent in agents:
            reward = 0
            for module in self.modules:
                reward += module.compute(agent, env)

            rewards[agent.get_id()] = reward
        
        # clip reward range
        if self.clip:
            rewards = np.clip(rewards, self.reward_clip_lower, self.reward_clip_upper)

        # normalize reward value
        if self.normalize:
            rewards = rewards / self.reward_clip_upper

        # format into numpy
        rewards = torch.from_numpy(rewards)
        
        return rewards

