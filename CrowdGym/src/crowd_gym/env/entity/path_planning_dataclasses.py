from dataclasses import dataclass
import numpy as np


@dataclass
class PathPlanReturn:
    '''
    A container object that holds the path returned from the path planner / process.
    '''
    agent_id: int           # the given id for the agent
    path_points: np.ndarray # 2d array [(x,y), (x,y)...]
    to_exit: bool


@dataclass    
class PathPlanRequest:
    '''
    A container object that holds the path request data to be given to the path planner / process.
    '''
    agent_id: int
    start_x: float
    start_y: float
    goal_x: float
    goal_y: float
    plane_num: int
    to_exit: bool       # whether the path is suppose to be to an exit