from multiprocessing import Queue
import random

from crowd_gym.env.entity.path_planning_dataclasses import PathPlanRequest, PathPlanReturn
from crowd_gym.env.map.path_planner import PathPlanner
from crowd_gym.env.map.pathing_worker_interface import PathingWorkerInterface
from crowd_gym.env.map.pickling import load_planes_pickle


class PathingWorker(PathingWorkerInterface):
    @classmethod
    def worker_function(
        cls,
        task_queue: Queue, 
        result_queue: Queue, 
        env_name: str, 
        rng_seed: int, 
        worker_num: int
    ):
        rng = random.Random(rng_seed)

        # load the needed env features
        planes = load_planes_pickle(env_name)

        # make path generators
        path_planner = PathPlanner(False)
        path_planner.setup(planes)

        # ----------------
        # Logic
        # ----------------

        # process the path query
        while True:
            # get request
            requests: list[PathPlanRequest] = task_queue.get()

            # ensure not stop signal
            if requests is None:
                return
            
            # make return list
            return_list: list[PathPlanReturn] = []

            for request in requests:
                path_plan = path_planner.direct(
                    request=request,
                    rng=rng
                )
                return_list.append(path_plan)

            # Return result
            result_queue.put(return_list)
