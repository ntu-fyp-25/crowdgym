from abc import ABC, abstractmethod
from crowd_gym.env.entity.agent_controller import AgentController
from crowd_gym.env.entity.area_lookup import StaticObjectProximityMap
from crowd_gym.env.map.zone_and_point import BaseZone


class SpawnerInterface(ABC):
    def __init__(self):
        super().__init__()

    @abstractmethod
    def reset(self):
        '''
        To tell the module that it should reset itself.
        '''
        raise NotImplementedError

    @abstractmethod
    def try_spawn(
        self,
        zones: dict[str, tuple[BaseZone, int]],
        obstacle_lookup: StaticObjectProximityMap,
        agent_controller: AgentController,
        rng_seed: int
    ):
        '''Used to spawn the agents.'''
        raise NotImplementedError
