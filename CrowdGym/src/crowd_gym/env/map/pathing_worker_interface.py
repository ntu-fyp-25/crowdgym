from abc import ABC, abstractmethod
from multiprocessing import Queue


class PathingWorkerInterface(ABC):
    '''
    This provides an interface to implement a plugin function for the multiprocessing worker.
    '''
    @classmethod
    @abstractmethod
    def worker_function(
        cls,
        task_queue: Queue, 
        result_queue: Queue, 
        env_name: str, 
        rng_seed: int, 
        worker_num: int
    ):
        '''
        This is to create a process to calculate paths for the agents.
        
        :param task_queue: A queue to get the process to generate the path.
        :type task_queue: Queue[list[PathPlanRequest]]

        :param result_queue: A return queue for the paths generated.
        :type result_queue: Queue[list[PathPlanReturn]]

        :param env_name: A name for the environment to load to create the paths on.
        :type env_name: str

        :param rng_seed: A seed for the random used.
        :type rng_seed: int

        :param worker_num: The number given to the process for identification.
        :type worker_num: int
        '''
        raise NotImplementedError
