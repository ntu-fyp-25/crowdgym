import copy
from multiprocessing import shared_memory
import random
from typing import Callable

import numpy as np
from crowd_gym.common.random_point import RandomPointGenerator
from crowd_gym.env.entity.agent import BaseAgent
from crowd_gym.env.entity.agent_controller import AgentController
from crowd_gym.env.entity.agent_type import AgentType
from crowd_gym.env.entity.spawner_interface import SpawnerInterface
from crowd_gym.env.entity.area_lookup import StaticObjectProximityMap
from crowd_gym.env.map.obstacle import BaseObstacle
from crowd_gym.env.map.zone_and_point import BaseZone

# ==============================================================
# Helpers
# ==============================================================

def random_range(rng: random.Random, a: float, b: float): 
    return rng.random() * (b - a) + a

def random_gauss(rng: random.Random, mean: float, std: float):
    return rng.gauss(mean, std)

# ==============================================================
# Concrete Spawner Logic
# ==============================================================

class Spawner(SpawnerInterface):
    def __init__(
        self,
        min_dist_between = 0.65,
        spawn_zone_buffer = 1.0,
        oversample_factor = 2.0,
        random_func: Callable[[random.Random, float, float], float] = random_range
    ):
        SpawnerInterface.__init__(self)

        # map for zones (spawns)
        self.zones: dict[str, tuple[BaseZone, int]] = None # name: (zone, plane_num)

        # the number of agents to spawn at each zone
        self.spawn_counts: dict[str, int] = dict()
        self._spawn_counts_copy: dict[str, int] = None

        # spawn params
        self.set_spawn_min_distance(min_dist_between)
        self.set_spawn_zone_buffer(spawn_zone_buffer)
        self.set_oversample_factor(oversample_factor)
        self.set_random_function(random_func)

        # agent params
        self.agent_types: list[tuple[AgentType, type[BaseAgent]]] = []
        self.agent_types_weights: list[float] = []
        self._agent_types_spread: list[float] = None

        # for id of agents
        self.agent_id_counter = 0
        self.allocated_mem = False
        self.memory: np.ndarray = None

        # lock to prevent double spawn
        self._already_spawned = False
        
    def assign_zone_list(self, zones: dict[str, tuple[BaseZone, int]]) -> None:
        self.zones = zones

    def reset(self):
        self.agent_id_counter = 0
        self.allocated_mem = False
        self.memory = None
        self._spawn_counts_copy = None
        self._agent_types_spread = None
        self._already_spawned = False

    def set_spawn_min_distance(self, dist: float):
        '''
        Set the distance between agents when spawned.
        Calculations are based on the center points of the agents.
        
        :param dist: The seperation distance.
        :type dist: float
        '''
        assert dist > 0, "The min distance between agents must be more than 0"
        self.min_dist_between = dist

    def set_spawn_zone_buffer(self, buffer: float):
        '''
        Set the buffer for the spawn zones so agents do not spawn too close to the edge.
        
        :param buffer: The buffer amount. (not ratio)
        :type buffer: float
        '''
        assert buffer >= 0, "The min distance between agents must be >= 0"
        self.spawn_zone_buffer = buffer

    def set_oversample_factor(self, factor: float):
        '''
        Set the factor to sample points in a poisson disk.
        
        :param factor: The oversample factor.
        :type factor: float
        '''
        assert factor >= 1, "Must at least sample at a factor of 1"
        self.oversample_factor = factor

    def set_random_function(self, func: Callable[[random.Random, float, float], float]):
        '''
        Set the function to use to help create the agent hyperparameters.
        
        :param func: The function to use to determine agent desired speed etc.
        :type func: Callable[[random.Random, float, float], float]
        '''
        self.random_func = func

    def _save_state(self):
        if self._spawn_counts_copy is None:
            self._spawn_counts_copy = copy.deepcopy(self.spawn_counts)

    def clear_spawn_count(self):
        '''Clear all currently set spawn counts'''
        self.spawn_counts.clear()

    def set_spawn_count(self, place_name: str, count: int):
        '''
        Set the number of agents to spawn at a zone.
        Not possible to add more during runtime, but if there is remianing unspawned you can try_spawn again.
        '''
        self.spawn_counts[place_name] = count

    def add_agent_type(self, agent_type: AgentType, weight: float = 1, agent_constructor: type[BaseAgent] = BaseAgent):
        assert weight > 0, "Weight must be more than 0"
        self.agent_types.append((agent_type, agent_constructor))
        self.agent_types_weights.append(weight)
        return self
    
    def get_agent_types(self):
        ret = []
        for (stat, constructor), weight in zip(self.agent_types, self.agent_types_weights):
            ret.append((stat, constructor, weight))
        return ret

    def _preallocate_agent_memory(self):
        if self.allocated_mem:
            return
        self.allocated_mem = True

        # calculate needed memory
        num_agents = 0
        for _, count in self.spawn_counts.items():
            num_agents += count

        # calculate feature size needed
        size = 0
        for _, agent_constructor in self.agent_types:
            size = max(size, agent_constructor.get_mem_size())
        assert size != 0

        total_bytes = num_agents * size * np.dtype(np.float64).itemsize
        self._shm = shared_memory.SharedMemory(create=True, size=total_bytes)
        self.memory = np.ndarray((num_agents, size), dtype=np.float64, buffer=self._shm.buf)

    def _pass_shared_memory(self, agent_controller: AgentController):
        '''Pass the memory array to the agent controller to control (also free)'''
        agent_controller.set_shared_memory(
            shm=self._shm,
            shm_arr=self.memory
        )

    def compute_agent_type_weights(self):
        # compute agent type weights
        self._cumulative_agent_type_weights = []
        s = 0.0
        for w in self.agent_types_weights:
            s += w
            self._cumulative_agent_type_weights.append(s)
        self._agent_type_weights_total = s

    def pick_agent_type(self, rng: random.Random):
        r = rng.random() * self._agent_type_weights_total
        for i, v in enumerate(self._cumulative_agent_type_weights):
            if r <= v:
                return self.agent_types[i]
        raise Exception(f"Could not get agent type: r={r}, cum_weights={self._cumulative_agent_type_weights}")
                
    def try_spawn(self,
        zones: dict[str, tuple[BaseZone, int]],
        obstacle_lookup: StaticObjectProximityMap,
        agent_controller: AgentController,
        rng_seed: int
    ):
        if self._already_spawned:
            raise Exception("Not made to try to spawn twice.")
        self._already_spawned = True

        assert len(self.agent_types) > 0
        assert len(self.agent_types) == len(self.agent_types_weights)

        # update spawn zone map
        self.assign_zone_list(zones)

        # allocate shared memory if not already
        self._preallocate_agent_memory()
        self._pass_shared_memory(agent_controller)

        # make copy of spawn counts
        self._save_state()

        # compute weights
        self.compute_agent_type_weights()

        # make rng
        rng = random.Random(rng_seed)

        # spawn in the defined zones
        for zone_name, count in self._spawn_counts_copy.items():
            zone, plane_num = zones.get(zone_name, (None, 0))
            assert zone is not None, f"Zone named {zone_name} is not found."

            spawn_positions = RandomPointGenerator.uniform_agents_in_polygon(
                poly=zone.get_poly_points(),
                min_dist=self.min_dist_between,
                rng_seed=rng_seed,
                k=int(count * self.oversample_factor),
                buffer=self.spawn_zone_buffer
            )

            # build agent
            for pos in spawn_positions:

                if count <= 0:
                    break

                # select agent type
                agent_type, agent_constructor = self.pick_agent_type(rng)

                # check not in wall
                bad_spawn = False
                obstacles: set[BaseObstacle] = obstacle_lookup.search_for_objs(pos[0], pos[1], 0.3, plane_num)
                for obstacle in obstacles:
                    if obstacle.collides_with_point(pos[0], pos[1], self.min_dist_between):
                        bad_spawn = True
                        break

                if bad_spawn:
                    continue

                # build agent using type
                agent = agent_constructor(
                    given_id=self.agent_id_counter,
                    mem=self.memory[self.agent_id_counter],
                    pos=pos,
                    spawn_place=zone.get_name(),
                    plane_num=plane_num,
                    desired_speed=self.random_func(rng, *agent_type.speed),
                    tau=self.random_func(rng, *agent_type.tau),
                    mass=self.random_func(rng, *agent_type.mass),
                    radius_side=self.random_func(rng, *agent_type.radius_side),
                    radius_front=self.random_func(rng, *agent_type.radius_front)
                )

                # add agent to controller
                agent_controller.add_agent(self.agent_id_counter, agent)

                # update agent id counter
                self.agent_id_counter += 1

                # reduce spawns by the number spawned
                count -= 1

                # update remaining unspawned count
                self._spawn_counts_copy[zone_name] = count

        # print number of current agents
        print(f"Total Agents: {agent_controller.get_cur_agent_count()}")





