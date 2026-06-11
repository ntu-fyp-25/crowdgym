# stop torch RL warnings
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
# warnings.filterwarnings("ignore", module="torchrl")

from matplotlib import pyplot as plt
from matplotlib.patches import Circle, Polygon

import gymnasium as gym
from gymnasium import spaces
from enum import Enum
import math
from multiprocessing import Process, Queue
import random
from typing import Callable
import numpy as np
import torch

from crowd_gym.env.environment_base import BaseCrowdSimEnv
from crowd_gym.env.entity.agent_journey_director import AgentJourneyDirector
from crowd_gym.common.lookup_building_helpers import build_obstacle_lookup, build_zone_point_lookup
from crowd_gym.env.entity.agent import BaseAgent
from crowd_gym.env.entity.agent_controller import AgentController
from crowd_gym.env.entity.path_planning_dataclasses import PathPlanReturn, PathPlanRequest
from crowd_gym.env.entity.spawner_interface import SpawnerInterface
from crowd_gym.env.entity.area_lookup import StaticObjectProximityMap
from crowd_gym.sim_models.model_interface import SimulationModelAbstract
from crowd_gym.learning import rl_helper
from crowd_gym.learning.observation_interface import BlankObservationBuilder, ObservationBuilderInterface
from crowd_gym.learning.reward_interface import BlankRewardBuilder, RewardBuilderInterface
from crowd_gym.env.map.path_planner import PathPlanner
from crowd_gym.env.map.pickling import save_planes_pickle
from crowd_gym.env.map.simulation_request_types import SimulationRequest, SimulationRequestType
from crowd_gym.env.map.sim_type_enums import RL_Type_ACCELERATION, RL_Type_FORCE, RL_Type_VELOCITY
from crowd_gym.env.map.zone_and_point import BasePoint, BaseZone, ExitPoint, ExitZone, StairZone
from crowd_gym.env.map.pathing_worker import PathingWorker
from crowd_gym.env.map.pathing_worker_interface import PathingWorkerInterface
from crowd_gym.env.map.simulation_worker import SimulationWorker
from crowd_gym.env.map.simulation_worker_interface import SimulationWorkerInterface


# ========================================================

class CrowdSimEnv(BaseCrowdSimEnv, gym.Env):
    """
    Gym-compatible crowd simulation environment supporting both standard
    simulation execution and reinforcement learning interaction.

    The environment can be used in two modes:
    1. Normal crowd simulation (manual stepping)
    2. Reinforcement learning training using the Gym API

    *Not the full flow, does not show the supporting object creation*

    Normal Simulation Example
    -------------------------
    ```python
    env = CrowdSimEnv(
        env_name="example_env",
        rng_seed=42,
        spawner=spawner,
        agent_journey_director=director
    )

    env.set_sim_model(SocialForce_SimulationModel())

    env.reset()

    while True:
        done = env.sim_step()
        if done:
            break
        env.post_sim_step()
    ```

    Reinforcement Learning Example
    ------------------------------
    ```python
    env = CrowdSimEnv(
        env_name="example_env",
        rng_seed=42,
        spawner=spawner,
        agent_journey_director=director
    )

    env.set_rl_observation_builder(obs_builder)
    env.set_rl_reward_builder(reward_builder)

    cur_obs_dict = env.reset()

    while True:
        action = model(cur_obs_dict)

        next_obs_dict, rewards, terminated_agents, truncated_agents, info = env.step(action)

        if info["env_terminated"] or info["env_truncated"]:
            break
        
        cur_obs_dict = next_obs_dict
    ```
    """

    metadata = {"render_modes": ["matplotlib"]}

    SEED_MAX = 2**32 - 1

    def __init__(self, 
        env_name: str,
        rng_seed: int,
        agent_journey_director: AgentJourneyDirector | None,
        spawner: SpawnerInterface,
        agent_controller_class: type[AgentController] = AgentController,
        obstacle_lookup_class: type[StaticObjectProximityMap] = StaticObjectProximityMap,
        zone_point_lookup_class: type[StaticObjectProximityMap] = StaticObjectProximityMap,
        local_path_planner_class: type[PathPlanner] | None = PathPlanner,
        save_pathing_worker_map: bool = True,
        pathing_batch_size: int = 256,
        pathing_worker_class: type[PathingWorkerInterface] = PathingWorker,
        wait_for_paths: bool = True,
        observation_builder: ObservationBuilderInterface | None = None,
        reward_builder: RewardBuilderInterface | None = None,
        max_iterations: int = 10_000,
        updates_per_second: int = 30
    ):
        '''
        The simulation environment for RL and simulation models.
        
        :param env_name: The name to give the simulation scenario, ensure distinct for each scenario env as it is used to save the scenario.
        :type env_name: str

        :param rng_seed: The seed for the simulation.
        :type rng_seed: int

        :param agent_journey_director: The controller to ensure agents have journey / update path waypoints. To manually assign journey and path set to None.
        :type agent_journey_director: AgentJourneyDirector | None

        :param spawner: The spawner with all the agent data types the env will use to spawn the agents.
        :type spawner: BaseSpawner

        :param agent_controller_class: The agent controller class the env will create to use to store the agents.
        :type agent_controller_class: AgentController

        :param obstacle_lookup_class: The class to use to create a lookup for obstacles.
        :type obstacle_lookup_class: StaticObjectProximityMap

        :param zone_point_lookup_class: The class to use to create a lookup for zones and points.
        :type zone_point_lookup_class: StaticObjectProximityMap

        :param local_path_planner_class: A path planner object class to help compute the nav map once before allowing the subprocess path planners to load.
        :type local_path_planner_class: PathPlanner | None

        :param save_pathing_worker_map: Whether to save the map in the local path planner.
        :type save_pathing_worker_map: bool

        :param pathing_worker_class: The class to use to start the path planner workers.
        :type pathing_worker_class: PathingWorkerInterface

        :param wait_for_paths: Whether to wait for all the generated paths to be assigned before continuing the simulation.
        :type wait_for_paths: bool

        :param observation_builder: The builder object to generate the observations for RL.
        :type observation_builder: ObservationBuilderInterface | None

        :param reward_builder: The builder object to generate the rewards for RL.
        :type reward_builder: RewardBuilderInterface | None

        :param max_iterations: The max number of iterations before the env will return done / a done state.
        :type max_iterations: int
        '''

        BaseCrowdSimEnv.__init__(self)
        gym.Env.__init__(self)

        # render function styles
        self.OBSTACLE_STYLE = {
            "facecolor": "#4E4E4E",
            "alpha": 1.0,
            "linewidth": 1
        }

        self.AGENT_STYLE = {
            "facecolor": "#FF0000",
            "alpha": 1.0,
            "linewidth": 1
        }

        self.ZONE_STYLE = {
            "facecolor": "#E472D7", 
            "alpha": 0.5,
            "linewidth": 1
        }

        self.POINT_STYLE = {
            "facecolor": "#933BE0",
            "alpha": 0.5,
            "linewidth": 1
        }

        # simulation cap
        self.set_max_iterations(max_iterations)
        self._current_iter = 0

        # sim environment variables
        self.set_updates_per_second(updates_per_second)
        self.num_pathing_workers = 1
        self.num_sim_workers = 1

        # enviromental names
        self.env_name = env_name
        self.set_seed(rng_seed)

        # lookup objects
        self._obstacle_lookup_class = obstacle_lookup_class
        self._zone_point_lookup_class = zone_point_lookup_class
        self.obstacle_lookup: StaticObjectProximityMap = None   
        self.zone_point_lookup: StaticObjectProximityMap = None
        
        # agent controller
        self._agent_controller_class = agent_controller_class
        self.agent_controller: AgentController = self._agent_controller_class()

        # spawning
        self.spawner: SpawnerInterface = spawner
        self.agent_journey_director: AgentJourneyDirector | None = agent_journey_director

        # to track agents and stairs
        self._zone_entries = dict()     # to track whether agent is inside zone
        self._zone_entry_pos = dict()   # to track where agent entered zone
        self._last_zone_use_timestep: dict[str, int] = dict()   # tracks the step when the agent entered zone
        self.stair_reuse_cooldown: int = 300        # cooldown before able to reuse same stair obj
        self.stair_exit_min_timesteps: int = 30     # min steps before allowed to exit stair
        self.stair_exit_forward_eps: float = 1e-3   # epsilon value to check agent exits on other side of stair zone

        # marker variables for setup
        self._pre_sim_setup_done = False
        self._started_sim_processes = False

        # for pathing
        self._pathing_request_list: list[PathPlanRequest] = []                          # to store the path plan requests for the path planner
        self.pathing_batch_size: int = pathing_batch_size                               # size of each path plan request
        self.save_pathing_worker_map: bool = save_pathing_worker_map                    # whether to save the navigation map on the local planner to transfer to the subprocess planners
        self.local_path_planner_class: PathPlanner | None = local_path_planner_class    # make none to not use a local planner
        self._path_planner_local: PathPlanner = None                                    # the local path planner object
        self._pathing_worker_class: PathingWorkerInterface = pathing_worker_class       # The worker class implementation for path planning on the subprocesses
        self.wait_for_paths: bool = wait_for_paths                                      # wait for all path calculations per timestep or only those that are available
        self._n_agents_waiting_for_path: int = 0                                        # to track the number of agents needing a path

        self.pathing_task_queue = None              # queue used to pass request to subprocess path planners
        self.pathing_result_queue = None            # queue used to return the paths from the path planners
        self.pathing_workers: list[Process] = []    # list to store references to pathing workers
        self.use_default_pathing: bool = True       # whether to use the path planner system in the env

        # for operational model selection
        self.sim_model: SimulationModelAbstract = None  # the simulation model used to move the agents
        self.sim_use_subprocess = False                 # whether to run the simulation model on subprocesses
        self._sim_step_fn: Callable = None              # internal to control sim step local or subprocess
        self._sim_worker_class: SimulationWorkerInterface = SimulationWorker    # worker class to run the simulation model on subprocess

        self._sim_multiprocesses: list[Process] = []        # references to processes running the simulation workers
        self._sim_process_task_queues: list[Queue] = []     # queue to pass requests to the subprocess simulation workers
        self._sim_process_return_queue = Queue()            # queue to return done state from subprocess simulation workers

        # ============================
        # For reinforcement learning
        # ============================
        self._observation_builder: ObservationBuilderInterface = observation_builder    # observation builder object
        self._reward_builder: RewardBuilderInterface = reward_builder                   # reward builder object

        # env + agent limits
        # used for clipping / normalization in RL
        self.RL_ACTION_DIM = 3
        self.RL_USING_TYPE = RL_Type_FORCE
        self.RL_MAX_FORCE = 4000.0
        self.RL_MAX_SPEED = 2.0
        self.RL_MAX_ACCELERATION = 2.0
        self.RL_MAX_ROTATION = np.pi / 4

        # to store terminated / truncated agents for RL
        self._terminated_agents = None
        self._truncated_agents = None

    def render(self):
        '''
        Renders the current state of the different planes using matplotlib in one window.
        '''

        planes = self.get_planes()
        num_planes = len(planes)

        fig, axes = plt.subplots(num_planes, 1, figsize=(6, 6 * num_planes))

        # Ensure axes is iterable when only 1 plane
        if num_planes == 1:
            axes = [axes]

        agents = self.agent_controller.get_agents()

        for plane_num, plane in enumerate(planes):
            ax = axes[plane_num]

            # Draw zones
            for zone in plane.get_zones():
                poly = np.array(zone.get_poly_points())
                patch = Polygon(poly, closed=True, **self.ZONE_STYLE)
                ax.add_patch(patch)

            # Draw points
            for point in plane.get_points():
                pos = point.get_center_point()
                radius = point.get_radius()
                circle = Circle((pos[0], pos[1]), radius=radius, **self.POINT_STYLE)
                ax.add_patch(circle)

            # Draw obstacles
            for obstacle in plane.get_obstacles():
                poly = np.array(obstacle.get_poly_points())
                patch = Polygon(poly, closed=True, **self.OBSTACLE_STYLE)
                ax.add_patch(patch)

            # Draw agents
            for agent in agents:
                if agent.get_plane_to_use() != plane_num:
                    continue

                pos = agent.pos
                radius = agent.get_circle_radius()
                circle = Circle((pos[0], pos[1]), radius=radius, **self.AGENT_STYLE)
                ax.add_patch(circle)

            ax.set_title(f"Plane {plane_num}")
            ax.set_aspect("equal", adjustable="box")
            ax.autoscale_view()
            ax.grid(True)

        plt.tight_layout()
        plt.show()

    def close(self):
        '''
        Stops all workers and frees the agent memory buffer.
        '''
        self._stop_workers()
        self.get_agent_controller().reset()

    # =================================================================================
    # Setters and Getters for envrionment systems
    # =================================================================================
    
    def set_max_iterations(self, max_iterations: int):
        max_iterations = int(max_iterations)
        assert max_iterations > 0, "Max iterations must be more than 0"
        self.max_iterations = max_iterations

    def get_max_iterations(self):
        return self.max_iterations

    def set_updates_per_second(self, num: int):
        '''
        Set the number of updates per second.
        
        :param num: The new number of updates per second.
        :type num: int
        '''
        assert num > 0, "Must have at least 1 update per second"
        self.updates_per_second = num
        self._STEP_DT = 1 / num

    def set_number_of_simulation_workers(self, num: int):
        '''
        Set the number of multiprocess instance to spawn for simulating agent movements.
        Only applicable if using multiprocessing.
        
        :param self: Description
        :param num: The number of instances to spawn, must be at least 1.
        :type num: int
        '''
        assert num > 0, "Must have at least 1 instance"
        self.num_sim_workers = num

    def set_number_of_pathing_workers(self, num: int):
        '''
        Set the number of multiprocess instance to spawn for generating a path for the agents.

        :param num: The number of instances to spawn, must be at least 1.
        :type num: int
        '''
        assert num > 0, "Must have at least 1 instance"
        self.num_pathing_workers = num

    def set_save_pathing_worker_map(self, save: bool):
        self.save_pathing_worker_map = save

    def set_local_path_planner_class(self, path_planner_class: PathPlanner | None):
        '''Set the '''
        self.local_path_planner_class = path_planner_class

    def set_use_multiprocessing(self, use: bool):
        '''Whether to use multiprocessing for calculations.'''
        self.sim_use_subprocess = use

    def is_using_sim_multiprocess(self):
        '''Set whether to use subprocesses for simulation model.'''
        return self.sim_use_subprocess

    def set_seed(self, seed: int | None = None):
        '''Set the seed to use for randoms.'''
        if seed is None:
            seed = random.randint(0, CrowdSimEnv.SEED_MAX)
        self.rng_seed = seed
        self._reset_rng()

    def set_use_default_pathing(self, use: bool):
        '''Whether to start the path generator subprocesses'''
        self.use_default_pathing = use

    def is_using_default_pathing(self):
        '''Whether path generators have been started'''
        return self.use_default_pathing

    def set_spawner(self, spawner: SpawnerInterface):
        self.spawner = spawner
        return self

    # =================================================================================
    # iter number helpers
    # =================================================================================

    def get_current_iter(self):
        '''Get the current iteration number.'''
        return self._current_iter
    
    def increment_current_iter(self):
        '''Increment the current iteration number.'''
        self._current_iter += 1
    
    def reset_current_iter(self):
        self._current_iter = 0

    # =================================================================================
    # reset
    # =================================================================================

    def reset(self, seed: int = None, options: dict = None):
        """Reset and initialize the environment.

        Args:
            seed (int, optional): The seed for the random modules used. Defaults to None.
            options (dict, optional): Options for reset. Defaults to None. Currently unused.

        Returns:
            dict: A dictionary of the observations for the agents based on the set observation builder.
        """        
        super().reset(seed=seed)
        self.set_seed(seed)

        # ======================================================
        # update the sim step function
        # ======================================================
        if self.is_using_sim_multiprocess():
            self.set_sim_step_func(self._sim_step_multiprocess)
        else:
            self.set_sim_step_func(self._sim_step_local)

        # ======================================================
        # reset variables and data structures
        # ======================================================
        self.reset_current_iter()
        self._zone_entries.clear()
        self._last_zone_use_timestep.clear()
        self._n_agents_waiting_for_path = 0
        self._terminated_agents = None
        self._truncated_agents = None

        # reset spawner
        self.spawner.reset()

        # reset agents
        self.get_agent_controller().reset(
            num_planes=self.get_plane_count()
        )

        # ======================================================
        # stop all worker processes
        # ======================================================
        self._stop_workers()

        # ======================================================
        # setup environment
        # ======================================================
        self._pre_sim_setup()

        # ======================================================
        # ensure paths
        # ======================================================
        if self.agent_journey_director is not None:
            # distribute a journey to each agent
            self.agent_journey_director.distribute_journeys(
                self.get_agent_controller().get_agents()
            )

            # pathing is using the env system
            if self.is_using_default_pathing():
                # generate starting path for each agent
                self.ensure_agents_have_path()

        # ======================================================
        # set observation + reward builder if None
        # ======================================================
        if self._observation_builder is None:
            self.set_rl_observation_builder(
                BlankObservationBuilder()
            )

        if self._reward_builder is None:
            self.set_rl_reward_builder(
                BlankRewardBuilder()
            )

        # ======================================================
        # Get intial observation
        # ======================================================

        # refresh the agent positions lookup
        self.refresh_agent_lookup()

        # create initial observations
        obs_dict =  self.RL_get_observations()

        # setup observation and action space
        if obs_dict is not None:
            self._create_obs_space(obs_dict)
        self._create_action_space()

        # return initial observations
        return obs_dict

    def try_spawn(self):
        '''
        To to spawn the agents.
        Should be automatically called during reset.
        '''
        self.spawner.try_spawn(
            zones=self.zones,
            obstacle_lookup=self.get_obstacle_lookup(),
            agent_controller=self.get_agent_controller(),
            rng_seed=self.rng_seed
        )

    def _sanity_checks(self):
        '''
        Ensure settings in environment are correct.
        '''
        # ensure there is a scenario
        assert self.planes, "Must have atleast 1 plane"

    def _pre_sim_setup(self):
        '''
        This is a helper function to conduct the needed steps to startup the environment.
        '''

        # get ref to agent controller
        agent_cont = self.get_agent_controller()

        # =======================
        # Sanity check
        # =======================
        self._sanity_checks()

        # =======================
        # Precomputations
        # =======================

        # compute needed stuff
        self._save_planes()
        self._extract_zones_and_points()
        
        # setup util constants
        self._setup_variables()
        
        # create lookups for static objects
        self._create_obstacle_lookup()
        self._create_zone_point_lookup()

        # =======================
        # Try to spawn
        # =======================
        self.try_spawn()

        # =======================
        # Setup pathing
        # =======================
        # This is to prevent the pathing daemons from recomputing
        # the nav mesh / grid by having one precompute it first
        self._path_planner_local = None
        self._pathing_request_list = []
        if self.is_using_default_pathing():
            if self.local_path_planner_class is not None:
                self._path_planner_local = self.local_path_planner_class(self.save_pathing_worker_map)
                self._path_planner_local.setup(self.get_planes())
            self._init_pathing_workers()

        # setup journey director
        if self.agent_journey_director is not None:
            self.agent_journey_director.setup(
                agents=agent_cont.get_agents(),
                zones=self.zones,
                points=self.points
            )

        # ===============================
        # Setup operation model daemons
        # ===============================
        if self.is_using_sim_multiprocess():
            self._init_sim_multiprocesses_workers()

    def _create_zone_point_lookup(self):
        '''Create the spatial lookup object for zones and points.'''
        self.zone_point_lookup = build_zone_point_lookup(self.planes, self._zone_point_lookup_class)

    def _save_planes(self):
        '''Pickle the scenario for path planners / simulation models.'''
        save_planes_pickle(self.env_name, self.planes)

    def _setup_variables(self):
        '''To compute some variables based on setting in env'''

        # max plane width
        self._MAX_PLANE_WIDTH = 0
        for plane in self.get_planes():
            self._MAX_PLANE_WIDTH = max(self._MAX_PLANE_WIDTH, plane.hor_size)
            self._MAX_PLANE_WIDTH = max(self._MAX_PLANE_WIDTH, plane.vert_size)

    def _create_obstacle_lookup(self):
        '''Create the spacial lookup object for obstacles.'''
        self.obstacle_lookup = build_obstacle_lookup(
            planes=self.planes,
            lookup_class=self._obstacle_lookup_class
        )
    
    def _stop_workers(self):
        '''Stop the pathing and simulation workers.'''
        self._stop_pathing_workers()
        self._stop_sim_multiprocess_workers()
    
    # =================================================================================
    # Observation and Action space
    # =================================================================================

    def _create_obs_space(self, first_observation_dict: dict):
        """
        Create simple observation space object for RL.

        This builds a Dict observation space based on the first observation
        returned by the observation builder. All values are assumed to be
        normalized to [-1, 1].
        """

        obs_spaces = {}

        for key, value in first_observation_dict.items():

            # torch tensor -> numpy
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()

            value = np.asarray(value)

            # handle scalars
            if value.shape == ():
                value = value.reshape(1)

            obs_spaces[key] = spaces.Box(
                low=-1.0,
                high=1.0,
                shape=value.shape,
                dtype=np.float32,
            )

        self.observation_space = spaces.Dict(obs_spaces)

    def _create_action_space(self):
        '''Creates the default action space of (N, 3).'''
        agent_cont = self.get_agent_controller()
        num_agents_spawned = agent_cont.get_spawned_agent_count()
        self.action_space = spaces.Box(
            low=-1, high=1, shape=(num_agents_spawned, self.RL_ACTION_DIM), dtype=np.float64
        )

    # =================================================================================
    # env helper functions Private
    # =================================================================================

    def _reset_rng(self):
        '''Helper function to remake the randome modules using new seed.'''
        self.rng = random.Random(self.rng_seed)
        self.rng_np = np.random.RandomState(self.rng_seed)
        random.seed(self.rng_seed)
        np.random.seed(self.rng_seed)

    def refresh_agent_lookup(self):
        '''Rebuild the agent lookup object to ensure positions updated.'''
        self.get_agent_controller().refresh_agent_lookup()

    # =================================================================================
    # Controller access
    # =================================================================================

    def get_agent_controller(self):
        return self.agent_controller

    def set_agent_journey_director(self, new_director: AgentJourneyDirector):
        self.agent_journey_director = new_director

    def get_agent_journey_director(self):
        return self.agent_journey_director

    def get_local_path_planner(self) -> PathPlanner | None:
        return self._path_planner_local

    def get_obstacle_lookup(self):
        return self.obstacle_lookup

    def get_agent_lookup(self):
        return self.get_agent_controller().get_agent_lookup()

    def get_zone_and_point_lookup(self):
        return self.zone_point_lookup

    # =================================================================================
    # Zone Point handlers
    # =================================================================================

    def handle_zones_and_points(self, agent: BaseAgent) -> tuple[bool,bool]:
        '''
        Helper to handle exit and stair usage for an agent.
        Will automatically mark for despawn and step agent on stair transition.
        Extend the handle_zone_and_points_extended function for extended functionality.
        
        :param agent: The agent to handle.
        :type agent: BaseAgent
        :return: Returns (exited, on_stair)
        :rtype: tuple[bool, bool]
        '''

        # get agent controller
        agent_cont = self.get_agent_controller()

        # calculate whether agent is on a transition step
        in_between_plane = (agent.get_plane_number() != agent.get_plane_to_use())

        # check stair zones
        zone_point_lookup = self.get_zone_and_point_lookup()
        close_by_zones_points = zone_point_lookup.search_for_objs(agent.x, agent.y, 1.0, agent.get_plane_number())

        for poi in close_by_zones_points:
            
            # check if entered exit zone
            if isinstance(poi, ExitZone):
                if poi.collides_with_hitbox(agent.get_hitbox()):
                    agent_cont.mark_agent_for_despawn(agent)
                    return True, False
            
            # check if entered exit point
            elif isinstance(poi, ExitPoint):
                dist = np.linalg.norm(np.asarray(poi.get_point()) - agent.pos)
                if dist <= poi.get_radius():
                    agent_cont.mark_agent_for_despawn(agent)
                    return True, False

            # ensure it is a usable stair
            elif isinstance(poi, StairZone):
                if (
                    (poi.is_going_down() == agent.is_going_down()) or                               # both down / up
                    ((not poi.is_going_down() and in_between_plane) == agent.is_going_down()) or    # stair up from below + in between + agent down
                    (not agent.is_going_down() == (poi.is_going_down() and in_between_plane))       # stair down from above + in between + agent up
                ):
                    # make key to store if agent already entered zone
                    key = f"{poi.get_name()}#{agent.get_id()}"

                    # check if agent is in zone
                    agent_is_inside_zone = poi.collides_with_hitbox(agent.get_hitbox())

                    # get zone contact state
                    zone_contact_state = self._zone_entries.get(key, _StairUseState.EXITED)

                    # inside the zone
                    if agent_is_inside_zone:
                        # entered before, skip
                        if zone_contact_state == _StairUseState.ENTERED:
                            continue
                        
                        # still on cooldown
                        if (self._last_zone_use_timestep.get(key, -999999) + self.stair_reuse_cooldown) >= self.get_current_iter():
                            continue
                        
                        # update states
                        self._last_zone_use_timestep[key] = self.get_current_iter()
                        self._zone_entries[key] = _StairUseState.ENTERED
                        self._zone_entry_pos[key] = agent.pos.copy()
                        agent.step_plane_number()
                        return False, True

                    # not touching zone
                    else:
                        # not touched zone yet, skip
                        if zone_contact_state != _StairUseState.ENTERED:
                            continue
                        
                        # make sure it is not just the hitbox touch and exit
                        if (self._last_zone_use_timestep.get(key, -999999) + self.stair_exit_min_timesteps) >= self.get_current_iter():
                            continue
                        
                        # make sure it is running through the stair not same point
                        entry_pos = self._zone_entry_pos.get(key)
                        if entry_pos is not None:
                            center = np.asarray(poi.get_center_point())
                            vec_on_entry = center - entry_pos
                            vec_on_exit = agent.pos - entry_pos

                            # ensure dist covered in direction of stair > dist to center of stair
                            if np.dot(vec_on_exit, vec_on_entry) < np.dot(vec_on_entry, vec_on_entry) - self.stair_exit_forward_eps:
                                continue

                        # update states
                        self._last_zone_use_timestep[key] = self.get_current_iter()
                        self._zone_entries[key] = _StairUseState.EXITED
                        agent.step_plane_number()
                        return False, False

            else:
                # custom zone point handling
                self.handle_zone_and_points_extended(agent, poi)

        return False, False

    def handle_zone_and_points_extended(self, agent: BaseAgent, poi: BaseZone | BasePoint):
        '''
        To allow extension for new types of zones and points.
        Overwrite to use.
        
        :param agent: The agent to handle for interactions with zones and points.
        :type agent: BaseAgent
        :param poi: The zone or point to check for the agent.
        :type poi: BaseZone | BasePoint
        '''
        pass

    # =================================================================================
    # Nornmal Simulation Steps
    # =================================================================================

    def post_sim_step(self):
        '''
        Helper to resolve the end of a sim step.
        Assigns path if using the agent journey director.
        Should be called by the user explicitly after a sim_step call.
        '''

        if (
            self.agent_journey_director is not None
            and self.is_using_default_pathing()
        ):
            self.ensure_agents_have_path()

        self.get_agent_controller().despawn_agents()

    def set_sim_model(self, model: SimulationModelAbstract):
        self.sim_model = model

    def get_sim_model(self):
        return self.sim_model

    def set_sim_step_func(self, fn: Callable[[None], None]):
        '''Set the function to call every simulation step.'''
        self._sim_step_fn = fn

    def set_sim_worker_class(self, sim_worker_class: SimulationWorkerInterface):
        '''Set the class to use to start the multiprocess'''
        self._sim_worker_class = sim_worker_class

    def sim_step(self, increment_iter=True, call_post_step: bool = True) -> bool:
        """
        Using a simulation model to simulate a step in the environment.
        This will move the agents, move across planes, and mark for despawn.
        Still need to ensure paths and despawn separately.
        Assumes a simulation model has been set.

        Args:
            increment_iter (bool, optional): Whether to increment simulation iteration number. Defaults to True.
            call_post_step (bool, optional): Whether to call the post sim step function to check paths and despawn agents. Defaults to True.

        Returns:
            bool: Whether the simulation is done.
        """        
        # increment iteration count
        if increment_iter:
            self.increment_current_iter()

        # ensure still within epoch range
        if self.get_current_iter() >= self.get_max_iterations():
            return True

        # this is set during reset call
        # local or subprocess (multiprocess)
        done = self._sim_step_fn()

        if call_post_step:
            self.post_sim_step()

        return done

    def _sim_step_local(self):

        # get agents
        agent_cont = self.get_agent_controller()
        agents = agent_cont.get_agents()

        # no more agents, return done
        if len(agents) == 0:
            return True

        # build the proximity map for agents
        self.refresh_agent_lookup()

        # ======================================================
        # Simulate - Calculate
        # ======================================================

        agent_lookup = self.get_agent_lookup()
        obstacle_lookup = self.get_obstacle_lookup()

        actions: list[np.ndarray] = []
        on_stairs: list[bool] = []
        agents_to_update: list[BaseAgent] = []

        # call the simulation function for each agent
        for agent in agents:
            # check if on stairs / moving across planes
            exited, on_stair = self.handle_zones_and_points(
                agent=agent
            )

            # if exited, skip
            if exited:
                continue

            action = self.sim_model.compute(
                agent=agent,
                agent_lookup=agent_lookup,
                obstacle_lookup=obstacle_lookup
            )

            # add to queue to update all together
            actions.append(action)
            agents_to_update.append(agent)
            on_stairs.append(on_stair)

        # ======================================================
        # Simulate - Update
        # ======================================================

        self.sim_model.update(
            actions=actions,
            agents_to_update=agents_to_update,
            dt=self._STEP_DT,
            on_stairs=on_stairs
        )

        # exit func
        return False
    
    def _sim_step_multiprocess(self):
        # get agents
        agent_cont = self.get_agent_controller()
        agents = agent_cont.get_agents()
        num_agents = agent_cont.get_cur_agent_count()

        # no more agents, return done
        if num_agents == 0:
            return True

        # calculate the approx number of agents each process will handle
        num_process = self.num_sim_workers
        num_per_process = math.ceil(num_agents / num_process)

        process_ptr = 0
        process_count = 0

        assignment_lists = [[] for _ in range(num_process)]

        for agent in agents:
            # update agent hitbox
            # needed as agent position is updated only in subprocess
            # and hitbox is on main process
            agent.update_hitbox()

            # check if on stairs / moving across planes
            exited, on_stair = self.handle_zones_and_points(
                agent=agent
            )

            # if exited, skip
            if exited:
                continue
            
            # set on stairs
            agent.set_on_stair(on_stair)

            # add to to process list
            assignment_lists[process_ptr].append(agent.get_id())
            process_count += 1
            if process_count >= num_per_process:
                process_count = 0
                process_ptr += 1

        # pass to process to simulate
        self.step_multiprocess_sim_calculate(assignment_lists)

        # get process to update agent pos
        self.step_multiprocess_sim_update()

        # return not done
        return False

    # =================================================================================
    # Reinforcement Learning
    # =================================================================================

    def set_rl_observation_builder(self, builder: ObservationBuilderInterface):
        self._observation_builder = builder

    def set_rl_reward_builder(self, builder: RewardBuilderInterface):
        self._reward_builder = builder

    def RL_get_observations(self) -> None | dict:
        '''
        To get an observation of the environment.
        '''
        if self._observation_builder is None:
            return None

        return self._observation_builder.build(
            env=self
        )
    
    def RL_scale_action(self, action: np.ndarray | torch.Tensor):
        if self.RL_USING_TYPE == RL_Type_FORCE:
            scaled_actions = rl_helper.convert_action(
                action=action, 
                MAX_MOVEMENT=self.RL_MAX_FORCE, 
                MAX_ROTATION=self.RL_MAX_ROTATION
            )

        elif self.RL_USING_TYPE == RL_Type_VELOCITY:
            scaled_actions = rl_helper.convert_action(
                action=action, 
                MAX_MOVEMENT=self.RL_MAX_SPEED, 
                MAX_ROTATION=self.RL_MAX_ROTATION
            )

        elif self.RL_USING_TYPE == RL_Type_ACCELERATION:
            scaled_actions = rl_helper.convert_action(
                action=action, 
                MAX_MOVEMENT=self.RL_MAX_ACCELERATION, 
                MAX_ROTATION=self.RL_MAX_ROTATION
            )

        else:
            scaled_actions = action

        return scaled_actions
    
    def RL_update_agent(self, agent: BaseAgent, movement: np.ndarray, rotation: np.ndarray):
        # update position
        if self.RL_USING_TYPE == RL_Type_FORCE:
            agent.update_from_force(movement, self._STEP_DT)
            
        elif self.RL_USING_TYPE == RL_Type_VELOCITY:
            agent.update_from_velocity(movement, self._STEP_DT)
        
        elif self.RL_USING_TYPE == RL_Type_ACCELERATION:
            agent.update_from_acceleration(movement, self._STEP_DT)

        # update rotation
        agent.add_rotation(rotation)

    def RL_take_action(self, action: np.ndarray | torch.Tensor):
        
        # ---- Normalize input ----
        if isinstance(action, torch.Tensor):
            action = action.detach().cpu().numpy()

        if not isinstance(action, np.ndarray):
            raise TypeError("Action must be np.ndarray or torch.Tensor")

        if action.ndim != 2:
            raise ValueError(f"Action must be 2D, got shape {action.shape}")

        # ---- Active agents ----
        agent_cont = self.get_agent_controller()
        active_agents = agent_cont.get_agents()
        num_spawned_agents = agent_cont.get_spawned_agent_count()

        # ---- Shape checks ----
        if action.shape[0] != num_spawned_agents:
            raise ValueError(
                f"Number of actions ({action.shape[0]}) must match "
                f"number of agents ({num_spawned_agents})"
            )

        if action.shape[1] != self.RL_ACTION_DIM:
            raise ValueError(
                f"Action dim ({action.shape[1]}) must be {self.RL_ACTION_DIM} "
                f"(x, y, rotation)"
            )
            
        # ========================================
        # scale
        # ========================================

        scaled_actions = self.RL_scale_action(action)

        # split into force and rotation
        movements = scaled_actions[:,:2]
        rotations = scaled_actions[:,2]

        # ========================================
        # update
        # ========================================

        # go through each agent and update
        for agent in active_agents:

            # update position and rotation
            agent_id = agent.get_id()
            self.RL_update_agent(agent, movements[agent_id], rotations[agent_id])

            # check if on stairs / moving across planes
            exited, on_stair = self.handle_zones_and_points(
                agent=agent
            )

            # if exited, skip
            if exited:
                continue

            # update stair
            agent.set_on_stair(on_stair)

    def RL_calculate_rewards(self):
        return self._reward_builder.build(
            env=self
        )

    def step(self, action: np.ndarray | torch.Tensor):
        '''
        Step for reinforcement learning, only carries out the action, 
        ensuring path / waypoint update must be done after separately.
        
        :param action: Array of shape (N, 3) -> (force_x, force_y, rotation_radians), or new velocities.
        :type action: np.ndarray | torch.Tensor
        '''

        # increment epoch
        self.increment_current_iter()

        # Active agents BEFORE step
        agent_cont = self.get_agent_controller()
        num_spawned_agents = agent_cont.get_spawned_agent_count()

        # --------------------------------------------------
        # Apply actions
        # --------------------------------------------------

        self.RL_take_action(action)     # apply action and handle zones points
        self.refresh_agent_lookup()     # rebuild spatial lookup for agents

        # --------------------------------------------------
        # Compute rewards
        # --------------------------------------------------

        rewards = self.RL_calculate_rewards()

        # --------------------------------------------------
        # Per-agent termination / truncation
        # --------------------------------------------------

        if self._terminated_agents is None:
            self._terminated_agents = np.zeros(num_spawned_agents, dtype=bool)
        if self._truncated_agents is None:
            self._truncated_agents = np.zeros(num_spawned_agents, dtype=bool)

        # =========================
        # Normal exits
        # =========================

        # mark terminated
        for agent_marked_for_despawn in agent_cont.get_agents_marked_for_despawn():
            idx = agent_marked_for_despawn.get_id()
            self._terminated_agents[idx] = True

        # despawn / remove marked agents
        agent_cont.despawn_agents()

        # --------------------------------------------------
        # Build observations after remove exited agents
        # --------------------------------------------------

        observation_dict = self.RL_get_observations()

        assert observation_dict is not None,\
            "Check observation builder"

        # --------------------------------------------------
        # Environment-level termination (scalar)
        # --------------------------------------------------

        info = {
            "env_terminated": False,
            "env_truncated": False,
        }

        # Terminate episode if no agents left
        if agent_cont.get_cur_agent_count() == 0:
            info["env_terminated"] = True

        # Truncate episode if max epochs reached
        if self.get_current_iter() >= self.get_max_iterations():
            info["env_truncated"] = True
            self._truncated_agents.fill(1)
            
        # --------------------------------------------------
        # Convert to Torch.Tensor
        # --------------------------------------------------

        terminated_agents = torch.from_numpy(self._terminated_agents)
        truncated_agents = torch.from_numpy(self._truncated_agents)

        return observation_dict, rewards, terminated_agents, truncated_agents, info

    # =================================================================================
    # Pathing
    # =================================================================================

    def set_pathing_worker_class(self, pathing_worker_class: PathingWorkerInterface):
        '''Set the class to use to start the pathing worker subprocess'''
        self._pathing_worker_class = pathing_worker_class

    def ensure_agents_have_path(self):
        '''
        Ensures all agents have a path.
        Only usable when using an agent journey director and using the system implemented pathing.
        '''
        assert self.agent_journey_director is not None, "Only usable when the agent journey director is set"
        assert self.is_using_default_pathing(), "Only usable when pathing system is using the default env system"

        # get agents
        agent_cont = self.get_agent_controller()
        agents = agent_cont.get_agents()

        # ensure got path else get new
        self.agent_journey_director.ensure_agents_have_path(agents, self.get_new_path, self.get_obstacle_lookup())

        # flush path requests
        self.get_new_path_flush()

        # assign
        self.assign_queued_paths()

    def _stop_pathing_workers(self):
        '''Helper to stop the pathing workers.'''

        # Drain task queue
        while True:
            try:
                item = self.pathing_task_queue.get(block=False)
            except:
                break
        
        # drain result queue
        while True:
            try:
                item = self.pathing_result_queue.get(block=False)
            except:
                break  
        
        try:
            # kill daemons
            for i, process in enumerate(self.pathing_workers):
                # process.join(timeout=1)  # wait for graceful exit
                if process.is_alive():
                    process.terminate()
                    process.join()

            # check if there is a queue to close
            if self.pathing_task_queue == None and self.pathing_result_queue == None:
                return

            # close queues
            self.pathing_task_queue.close()
            self.pathing_result_queue.close()
            self.pathing_task_queue.join_thread()
            self.pathing_result_queue.join_thread()

        except Exception as e:
            print("Failed to terminate pathing workers", e)

    def _init_pathing_workers(self):
        '''Helper to start the pathing workers.'''
        self.pathing_task_queue = Queue()
        self.pathing_result_queue = Queue()
        self.pathing_workers: list[Process] = []

        for worker_num in range(self.num_pathing_workers):
            p = Process(
                target=self._pathing_worker_class.worker_function, 
                args=(
                    self.pathing_task_queue, 
                    self.pathing_result_queue, 
                    self.env_name, 
                    self.rng_seed + worker_num,
                    worker_num
                )
            )
            p.daemon = True
            p.start()
            self.pathing_workers.append(p)
        
    def assign_queued_paths(self):
        '''
        Helper function to get the agent journey director to assign 
        the agents the path from the result queue from the pathing workers.
        '''
        
        # === Helpers ===

        def set_path(plan: PathPlanReturn):
            
            # make sure there is a Path
            if plan is None:
                return
            
            # get agent
            agent: BaseAgent = self.get_agent_controller().get_agent(plan.agent_id)

            # ensure agent not deleted
            if agent is None:
                return
            
            # set path in agent through agent director
            self.agent_journey_director.set_path(agent, plan.path_points, plan.to_exit)

        # implementation to wait for all agents to have path
        def sync_assign_paths():
            while self._n_agents_waiting_for_path:
                paths: list[PathPlanReturn] = self.pathing_result_queue.get()
                for path in paths:
                    set_path(path)
                self._n_agents_waiting_for_path -= len(paths)
        
        # implementation to assign whatever path has been created to the respective agents.
        def async_assign_paths():
            while not self.pathing_result_queue.empty():
                paths: list[PathPlanReturn] = self.pathing_result_queue.get()
                for path in paths:
                    set_path(path)

        # ============================= Logic =============================

        # wait for paths to be calculated and update
        if self.wait_for_paths:
            sync_assign_paths()
        # Update paths when they come
        else:
            async_assign_paths()

    def get_new_path(self, request: PathPlanRequest):
        '''
        This is a callback to start to create a path for an agent.
        
        :param request: The request for a path for an agent.
        :type request: PathPlanRequest
        '''
        # add request to list
        self._pathing_request_list.append(request)

        # increment counter for number of agents waiting for path
        if self.wait_for_paths:
            self._n_agents_waiting_for_path += 1

        # if have not reached batch size return
        if len(self._pathing_request_list) < self.pathing_batch_size:
            return

        # reached batch size, pass to pathing worker
        self.get_new_path_flush()

    def get_new_path_flush(self):
        '''
        If there is a path plan request in the batch pass to pathing workers.
        '''
        # ensure there is a request
        if len(self._pathing_request_list) == 0:
            return

        # pass to pathing worker
        self.pathing_task_queue.put(self._pathing_request_list)
        self._pathing_request_list = []

    # =================================================================================
    # Multiprocess simulation
    # =================================================================================

    def _stop_sim_multiprocess_workers(self):
        '''Helper to stop the simulation workers'''
        try:
            # Drain task queues
            for task_q in self._sim_process_task_queues:
                while True:
                    try:
                        item = task_q.get(block=False)
                    except:
                        break

            # Drain result queue
            while True:
                try:
                    item = self._sim_process_return_queue.get(block=False)
                except:
                    break

            # Join workers
            for i, process in enumerate(self._sim_multiprocesses):
                # process.join(timeout=5)  # wait for graceful exit
                if process.is_alive():
                    process.terminate()
                    process.join()

            # close queues
            for queue in self._sim_process_task_queues:
                queue.close()
            self._sim_process_return_queue.close()

        except Exception as e:
            print("Failed to terminate simulation workers", e)

    def _init_sim_multiprocesses_workers(self):
        '''Helper to start the simulation subprocess workers'''

        assert self.sim_model is not None,\
            "Multiprocessing requires simulation model be set before reset is called."

        self._sim_multiprocesses: list[Process] = []
        self._sim_process_task_queues: list[Queue] = []
        self._sim_process_return_queue = Queue()

        for worker_num in range(self.num_sim_workers):
            
            task_q = Queue()
            self._sim_process_task_queues.append(task_q)

            shm_name, shm_shape, shm_dtype = self.get_agent_controller().get_shared_memory_details()

            p = Process(
                target=self._sim_worker_class.worker_function, 
                args=(
                    task_q,
                    self._sim_process_return_queue,
                    self.sim_model,
                    self.updates_per_second, 
                    self.env_name, 
                    self.rng_seed + worker_num,
                    worker_num,
                    shm_name,
                    shm_shape,
                    shm_dtype
                )
            )
            p.daemon = True
            p.start()
            self._sim_multiprocesses.append(p)
        
        print(f"{self.num_sim_workers} Simulation multiprocesses created")

    def _get_sim_multiprocess_task_queue(self, process_num: int) -> Queue:
        task_q: Queue = self._sim_process_task_queues[process_num]
        return task_q
    
    def _get_sim_multiprocess_return_queue(self) -> Queue:
        return self._sim_process_return_queue

    def _wait_multiprocess_sim_done(self):
        '''Helper to wait for the simulation workers to finish task'''
        return_q = self._get_sim_multiprocess_return_queue()

        done_count = 0
        num_process = self.num_sim_workers

        while done_count < num_process:
            _ = return_q.get()
            done_count += 1

    def step_multiprocess_sim_calculate(self, ids_for_processees: list[list[int]]):
        '''
        Get the simulation worker subprocesses to calculate the new force / velocity.
        
        :param ids_for_processees: List of agent id's for each process to work on.
        :type ids_for_processees: list[list[int]]
        '''
        # sanity check
        assert len(ids_for_processees) == self.num_sim_workers

        # get agent cont
        agent_cont = self.get_agent_controller()

        # exit ids
        exit_ids = [agent.get_id() for agent in agent_cont.get_agents_marked_for_despawn()]

        # assign tasks
        for process_num, id_list in enumerate(ids_for_processees):
            task_q = self._get_sim_multiprocess_task_queue(process_num)

            # pass a batch to simulate
            task_q.put(SimulationRequest(
                request_type=SimulationRequestType.CALCULATE,
                agent_id_list=id_list,
                exit_ids=exit_ids
            ))

        # wait for done
        self._wait_multiprocess_sim_done()

    def step_multiprocess_sim_update(self):
        '''
        Get the simulation workers subprocesses to update based on the calculated new force / velocity.
        '''
        num_process = self.num_sim_workers

        # assign tasks
        for process_num in range(num_process):
            task_q = self._get_sim_multiprocess_task_queue(process_num)

            task_q.put(SimulationRequest(
                request_type=SimulationRequestType.UPDATE,
                agent_id_list=[],
                exit_ids=[]
            ))

        # wait for done
        self._wait_multiprocess_sim_done()

# ======================
# Internal Enums
# ======================

class _StairUseState(Enum):
    ENTERED = 0
    EXITED = 1

