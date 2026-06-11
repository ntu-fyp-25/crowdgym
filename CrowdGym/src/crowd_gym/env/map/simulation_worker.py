from multiprocessing import Queue
from typing import Tuple

from crowd_gym.env.entity.agent import BaseAgentWrapper
from crowd_gym.env.map.simulation_request_types import SimulationRequest, SimulationRequestType
from crowd_gym.env.map.simulation_worker_interface import SimulationWorkerInterface
from crowd_gym.sim_models.model_interface import SimulationModelAbstract
import numpy as np


class SimulationWorker(SimulationWorkerInterface):
    @classmethod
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
        # calculate delta time
        STEP_DT = 1 / updates_per_second

        # create agent and obstacle twin
        agent_controller, obstacle_lookup, zone_point_lookup, agent_shm = \
            cls._recreate_twin(env_name, shm_name, shm_shape, shm_dtype)

        actions_to_take: list[np.ndarray] = []
        actions_for_agent: list[BaseAgentWrapper] = []

        # process the request
        while True:
            # get request
            request = task_queue.get()
            if request is None:
                break  # sentinel to stop the worker

            # for type hints
            request: SimulationRequest = request

            # ===========================
            # request -> update
            # ===========================
            if request.request_type == SimulationRequestType.UPDATE:
                # update positions
                sim_model.update(
                    actions=actions_to_take,
                    agents_to_update=actions_for_agent,
                    dt=STEP_DT
                )

                result_queue.put(True)
                continue

            # ==================================
            # request -> simulate / calculate
            # ==================================

            # clear exited agents
            exit_ids = request.exit_ids
            for agent_id in exit_ids:
                agent_controller.remove_agent_by_id(agent_id)

            # refresh and get agent lookup
            agent_controller.refresh_agent_lookup()
            agent_lookup = agent_controller.get_agent_lookup()

            # calculate
            agent_ids = request.agent_id_list
            current_actions = []
            current_agents = []
            for agent_id in agent_ids:

                # get agent
                agent = agent_controller.get_agent(agent_id)
                current_agents.append(agent)

                # compute action
                action = sim_model.compute(
                    agent=agent,
                    agent_lookup=agent_lookup,
                    obstacle_lookup=obstacle_lookup
                )
                current_actions.append(action)

            # store
            actions_to_take = current_actions
            actions_for_agent = current_agents

            # Return result
            result_queue.put(True)

        # --- trigger while loop end ---

        # cleanup
        agent_shm.close()  # just close, main will unlink