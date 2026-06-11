from abc import ABC, abstractmethod
from multiprocessing import Queue, shared_memory
from typing import Tuple

from crowd_gym.common.lookup_building_helpers import build_obstacle_lookup, build_zone_point_lookup
from crowd_gym.env.entity.agent import BaseAgentWrapper
from crowd_gym.env.entity.agent_controller import AgentController
from crowd_gym.env.entity.area_lookup import StaticObjectProximityMap
from crowd_gym.env.map.pickling import load_planes_pickle
from crowd_gym.sim_models.model_interface import SimulationModelAbstract
import numpy as np


def _create_agent_twin(agent_shm_arr: np.ndarray, num_planes: int):
    '''
    Helper to create agent object twin wrappers over the 
    shared buffer, stored in an agent controller.
    '''

    array_row_counts = len(agent_shm_arr)

    agent_controller = AgentController()
    agent_controller.reset(num_planes)

    for agent_id in range(array_row_counts):
        agent = BaseAgentWrapper(agent_shm_arr[agent_id], agent_id)

        if not agent.is_enabled():
            continue

        agent_controller.add_agent(agent_id, agent)

    return agent_controller


class SimulationWorkerInterface(ABC):
    '''
    This provides an interface to implement a plugin function for the multiprocessing worker.
    '''

    DEFAULT_OBSTACLE_LOOKUP_CLASS = StaticObjectProximityMap
    DEFAULT_ZONE_POINT_LOOKUP_CLASS = StaticObjectProximityMap

    @classmethod
    def _recreate_twin(
        cls,
        env_name: str, 
        shm_name: str, 
        shm_shape: Tuple[int, ...],
        shm_dtype: np.dtype
    ):
        '''
        A helper function to extract agent and obstacle twin.
        Make sure to close the agent_shm when done, main will unlink.
        '''
        # load the needed env features
        planes = load_planes_pickle(env_name)
        n_levels = len(planes)

        # Attach to existing shared memory
        agent_shm = shared_memory.SharedMemory(name=shm_name)
        agent_shm_arr = np.ndarray(shm_shape, dtype=shm_dtype, buffer=agent_shm.buf)

        # turn array into agent (wrapper)
        agent_controller = _create_agent_twin(agent_shm_arr, n_levels)

        # create obstacle lookup
        obstacle_lookup = build_obstacle_lookup(planes, cls.DEFAULT_OBSTACLE_LOOKUP_CLASS)

        # create zone point lookup
        zone_point_lookup = build_zone_point_lookup(planes, cls.DEFAULT_ZONE_POINT_LOOKUP_CLASS)

        return agent_controller, obstacle_lookup, zone_point_lookup, agent_shm

    @classmethod
    @abstractmethod
    def worker_function(
        cls,
        task_queue: Queue, 
        result_queue: Queue,
        sim_model: SimulationModelAbstract,
        updates_per_second: float,
        env_name: str, 
        rng_seed, 
        worker_num: int, 
        shm_name: str, 
        shm_shape: Tuple[int, ...],
        shm_dtype: np.dtype,
    ):
        '''
        This is for resolving operational model simulation calculations.
        Zone and Plane movement check not included.
        The task_queue should accept 'SimulationRequest' objects.
        On 'CALCULATE' the new force / velocity is calculated.
        On 'UPDATE' the new force / velocity is applied to the respective agents.
        Return True on the 'CALCULATE' / 'UPDATE' request in the result_queue to indicate step is done.
        '''
        raise NotImplementedError
