from typing import Iterator
from rtree import index
import numpy as np
from scipy.spatial import KDTree
from crowd_gym.env.entity.agent import BaseAgent
from crowd_gym.common.plane_utils import PLANE_TRANSITION_STEP, round_to_half


class StaticObjectProximityMap:
    """
    Lookup table for objects that do not change position using R-tree.
    """

    def __init__(self, split_by_plane_step: bool = True):
        self._rtrees_dict: dict[float, index.Index] = dict()
        self.set_split_by_plane_step(split_by_plane_step)

        self._trans_step = PLANE_TRANSITION_STEP * 2

    def set_split_by_plane_step(self, use: bool):
        '''
        Whether to split by plane transition step, 
        if false will be inserted into the level stated during insert,
        if true will be inserted into:
        
            - level + 2 step
            - level
            - level - 2 step
        '''
        self._split_by_plane_step = use

    def clear(self):
        '''Clear the created rtrees.'''
        self._rtrees_dict.clear()

    def _get_rtree_for_level(self, level: float):
        '''Get the correct rtree to use for a plane number.'''
        return self._rtrees_dict.setdefault(level, index.Index())

    def insert_point(
        self, 
        id: int, 
        x1: float, 
        y1: float, 
        x2: float, 
        y2: float, 
        obj: object,
        level: int = 0,
        direction: int = 0
    ):
        """
        Insert an obstacle into the R-tree.

        :param direction: Where to include in the transition plane. (-1 for down, 0 for up and down, 1 for up).
        :type direction: int
        """
        self._get_rtree_for_level(level).insert(id, (x1, y1, x2, y2), obj)

        if not self._split_by_plane_step:
            return

        lower = level - self._trans_step
        upper = level + self._trans_step

        if (lower >= 0) and (direction <= 0):
            self._get_rtree_for_level(lower).insert(id, (x1, y1, x2, y2), obj)
        if (direction >= 0):
            self._get_rtree_for_level(upper).insert(id, (x1, y1, x2, y2), obj)

    def search_for_objs(self, x: float, y: float, radius: float | int, level: float | int = 0.0) -> set:
        '''
        Query for objects within a radius of a (x,y) position.
        
        :param x: X-axis of origin to search from.
        :type x: float
        :param y: Y-axis of origin to search from.
        :type y: float
        :param radius: The search radius.
        :type radius: float | int
        :param level: The level to look for the items
        :type level: float | int
        :return: A set of objects found within radius.
        :rtype: set
        '''
        # round level to middle if using splits
        if self._split_by_plane_step:
            level = round_to_half(level)
        
        # get objects in radius
        return set(
            self._get_rtree_for_level(level).intersection(
                (
                    x - radius, y - radius, 
                    x + radius, y + radius
                ),
                objects="raw"
            )
        )

    def search_for_ids(self, x: float, y: float, radius: float | int, level: float = 0.0) -> set:
        '''
        Query for objects within a radius of a (x,y) position.
        
        :param x: X-axis of origin to search from.
        :type x: float
        :param y: Y-axis of origin to search from.
        :type y: float
        :param radius: The search radius.
        :type radius: float | int
        :param level: The level to look for the items
        :type level: float | int
        :return: A set of ids found within radius.
        :rtype: set
        '''
        # round level to middle if using splits
        if self._split_by_plane_step:
            level = round_to_half(level)

        # get objects in radius
        hits = set(
            self._get_rtree_for_level(level).intersection(
                (
                    x - radius, y - radius, 
                    x + radius, y + radius
                ),
                objects=True
            )
        )
        return [item.id for item in hits]

    def get_number_of_items(self, level: float):
        '''Get the number of items stored in the rtree for a give plane number.'''

        if self._split_by_plane_step:
            level = round_to_half(level)
        
        # get objects in radius
        tree = self._get_rtree_for_level(level)

        return tree.count(tree.bounds)

    def bulk_insert_points(self, items: list, level: float = 0):
        """
        Bulk build R-tree for a single level.

        :param items: list of (id, (x1, y1, x2, y2), obj)
        :param level: level to build
        """
        assert self._split_by_plane_step is False, "Only works when not splitting"

        # Build tree using stream loading
        if len(items) > 0:
            self._rtrees_dict[level] = index.Index(
                (item for item in items)
            )
        else:
            self._rtrees_dict[level] = index.Index()

# =======================================================================================================

class AgentProximityMap:
    """
    A wrapper for KD-Trees to create a spatial lookup for agent objects.
    """    

    def __init__(self):
        self.agents_iterator: Iterator[BaseAgent] = None
        self.positions: dict[float, list[np.ndarray]] = None
        self.position_agents: dict[float, list[BaseAgent]] = None
        self.trees: dict[float, KDTree] = None
        self.max_plane_num = 1

    # ==========================================================================
    # Setup
    # ==========================================================================

    def set_num_planes(self, num_planes: int):
        '''
        Set the number of planes in the env.
        
        :param n_levels: The max number of planes 
        :type n_levels: int
        '''
        assert num_planes >= 1, "Number of planes in the env must be at least 1"
        self.max_plane_num = num_planes - 1

    def set_agents_iterator(self, agents_iterator: Iterator[BaseAgent]):
        self.agents_iterator = agents_iterator

    # ==========================================================================

    def build_tree(self):
        '''Create a different tree for each available level'''
        if self.agents_iterator is None:
            raise Exception("Agent iterator was not set before calling for build.")

        # create level floats from [0, n_level] inclusive in steps of PLANE_TRANSITION_STEP
        level_range = np.arange(0, self.max_plane_num + PLANE_TRANSITION_STEP, PLANE_TRANSITION_STEP)
        self.positions = {x: [] for x in level_range}
        self.position_agents = {x: [] for x in level_range}
        self.trees = dict()

        # go through each agent and place them in their specific level lookup tree +- 1
        for agent in self.agents_iterator:
            lvl = max(0, agent.get_plane_number())
            lvl_down = lvl - PLANE_TRANSITION_STEP
            lvl_up = lvl + 0.25

            if lvl_down >= 0:
                self.positions[lvl_down].append(agent.pos)
                self.position_agents[lvl_down].append(agent)

            self.positions[lvl].append(agent.pos)
            self.position_agents[lvl].append(agent)

            if lvl_up <= self.max_plane_num:
                self.positions[lvl_up].append(agent.pos)
                self.position_agents[lvl_up].append(agent)

        # for each plane number make a tree
        for lvl in level_range:
            
            positions = self.positions[lvl]

            # if nothing for the level skip
            if len(positions) == 0:
                self.trees[lvl] = None
                continue

            positions = np.array(positions)
            self.trees[lvl] = KDTree(positions)

        return self

    def search_nearby(self, x: float, y: float, radius: float, level: float) -> set[BaseAgent]:
        """Used for spatial lookup for a point.

        Args:
            x (float): X position to look from.
            y (float): Y position to look from.
            radius (float): Search radius.
            level (float): The plane number to search for the agents on.

        Returns:
            set[BaseAgent]: Set of agent objects found to be near the point.
        """        

        # null case
        if self.trees is None:
            return set()
        
        # ensure lvl within bounds
        level = max(0, level)

        # get the rtree to use to find close by agents
        tree = self.trees[level]

        if tree == None:
            return set()

        agents = self.position_agents[level]    # get all the agents at the level

        idxs = tree.query_ball_point([x, y], radius)
        return set(agents[i] for i in idxs)






