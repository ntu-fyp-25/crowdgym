from collections import defaultdict
from typing import Callable, Iterable

from crowd_gym.common.utils import normalize_vec, segments_intersect, util_distribute_weighted
from crowd_gym.env.entity.agent_journey_type import JourneyAllocType, JourneyAllocType_DISTANCE, JourneyAllocType_ROUND_ROBIN, JourneyAllocType_WEIGHT
from crowd_gym.env.entity.agent import BaseAgent
from crowd_gym.env.entity.agent_journeys import AgentJourneys
from crowd_gym.env.entity.path_planning_dataclasses import PathPlanRequest
from crowd_gym.env.entity.area_lookup import StaticObjectProximityMap
from crowd_gym.env.map.obstacle import BaseObstacle
from crowd_gym.env.map.zone_and_point import BasePoint, BaseZone, ExitPoint, ExitZone
import numpy as np


class AgentJourneyDirector:

    def __init__(
        self, 
        journeys: AgentJourneys,
        allocation_type: JourneyAllocType = JourneyAllocType_DISTANCE,
        goal_eps: float = 0.6
    ):
        """Controller to manage and update the route each agent takes, and the waypoints it should be moving to.

        Args:
            journeys (AgentJourneys): The journeys created by the user.
            allocation_type (JourneyAllocType, optional): How to allocate the journeys. Defaults to JourneyAllocType_DISTANCE.
            goal_eps (float, optional): Distane to waypoint to be considered reached. Defaults to 0.6.
        """        
        self.journeys = journeys
        self.goal_eps = goal_eps
        self.reset()
        self.allocation_type = allocation_type

    def set_allocation_type(self, allocation_type: JourneyAllocType):
        self.allocation_type = allocation_type

    # ===============================================
    # functions
    # ===============================================

    def get_goal_eps(self):
        return self.goal_eps

    def set_goal_eps(self, goal_eps: float):
        self.goal_eps = goal_eps

    def setup(
        self, 
        agents: Iterable[BaseAgent],
        zones: dict[str, tuple[BaseZone, int]],
        points: dict[str, tuple[BasePoint, int]],
    ):
        # reset
        self.reset()

        # save zones and points
        self.zones = zones
        self.points = points

        self._set_agent_start(agents)

    def reset(self):
        self._agent_journey_ids: dict[int, str] = dict()
        self._agent_cur_waypoint: dict[int, str] = dict()
        self._agent_prev_waypoint: dict[int, str] = dict()
        self._journey_waypoint_ptr: dict[tuple[str, str], int] = defaultdict(int)
        self.agent_current_direction: dict
        self.zones: dict[str, tuple[BaseZone, int]] = dict()
        self.points: dict[str, tuple[BasePoint, int]] = dict()
        self._agents_getting_path: dict[int, bool] = dict()

    def get_journeys(self):
        return self.journeys

    # ---------------------------------------
    # Journey distribution
    # ---------------------------------------

    def set_agent_journey_id(self, agent: BaseAgent, journey_id: str):
        self._agent_journey_ids[agent.get_id()] = journey_id

    def distribute_journeys(self, agents: list[BaseAgent]):
        '''
        Assign a journey to each agent at the start of the simulation.
        Extend this to have custom distribution logic.
        '''
        if self.allocation_type == JourneyAllocType_WEIGHT:
            self._distribute_journeys_weighted_distance(agents)
        elif self.allocation_type == JourneyAllocType_DISTANCE:
            self._distribute_journeys_distance(agents)
        elif self.allocation_type == JourneyAllocType_ROUND_ROBIN:
            self._distribute_journeys_rr(agents)

    def _distribute_journeys_weighted_distance(self, agents: Iterable[BaseAgent]):
        # calculate distances
        distances = defaultdict(list)
        spawn_distribution_count: dict[str, int] = defaultdict(int)

        for agent in agents:
            spawn_name = agent.get_spawn_place()

            # add to spawn distribution
            spawn_distribution_count[spawn_name] += 1

            possible_journey_ids = self.journeys.get_journey_ids(spawn_name)

            assert len(possible_journey_ids) > 0, f"No journeys assigned for spawn zone: {spawn_name}"

            for journey_id in possible_journey_ids:
                waypoint = self._get_first_waypoint_avg_pt(journey_id)                            # get avg waypoint coords
                dist_to_waypoint = np.linalg.norm(agent.pos - np.asarray(waypoint), ord=1)

                # save distance to first waypoint for the agent on journey_id
                distances[spawn_name].append((dist_to_waypoint, agent, journey_id))

        # sort for journey by distances
        for _, dist_list in distances.items():
            dist_list.sort(key = lambda x: x[0])

        # assign
        for spawn_loc, spawn_count in spawn_distribution_count.items():

            # get possible journeys from current spawn
            possible_journey_ids = self.journeys.get_journey_ids(spawn_loc)

            # ensure there is atleast 1 journey
            assert len(possible_journey_ids) != 0, f"No possible journey for agents spawning at {spawn_loc}"

            # normalize count for each journey
            counts = util_distribute_weighted([
                self.journeys.get_journey_weight(journey_id) 
                for journey_id in possible_journey_ids
            ], spawn_count)

            # convert to dict
            counts_left_per_journey = {
                journey_id: count
                for journey_id, count in zip(possible_journey_ids, counts)
            }

            # get the sorted distance to each first waypoint for 
            # each journey for the spawn location
            dist_list = distances.get(spawn_loc)

            # allocate journey
            seen = dict()
            for _, agent, journey_id in dist_list:

                # ensure still got space in the journey
                if counts_left_per_journey.get(journey_id) == 0:
                    continue

                # ensure not already allocated
                agent: BaseAgent = agent
                id = agent.get_id()
                if id in seen:
                    continue

                # update counter and seen map
                seen[id] = True
                counts_left_per_journey[journey_id] -= 1

                # allocate journey id to agent
                self.set_agent_journey_id(agent, journey_id)

    def _distribute_journeys_distance(self, agents: Iterable[BaseAgent]):

        for agent in agents:
            spawn_name = agent.get_spawn_place()

            # get possible journeys
            possible_journey_ids = self.journeys.get_journey_ids(spawn_name)

            # ensure there is at least 1 journey
            assert len(possible_journey_ids) > 0, f"No journeys assigned for spawn zone: {spawn_name}"

            # find the closest journey
            closest_journey_id = None
            closest_journey_dist = 1e31
            for journey_id in possible_journey_ids:
                waypoint = self._get_first_waypoint_avg_pt(journey_id)                            # get avg waypoint coords
                dist_to_waypoint = np.linalg.norm(agent.pos - np.asarray(waypoint), ord=1)

                if dist_to_waypoint < closest_journey_dist:
                    closest_journey_dist = dist_to_waypoint
                    closest_journey_id = journey_id

            assert closest_journey_id is not None, f"Failed to allocated journey for agent starting from {spawn_name}"

            # allocate journey id to agent
            self.set_agent_journey_id(agent, closest_journey_id)

    def _distribute_journeys_rr(self, agents: Iterable[BaseAgent]):

        # calculate spawn distribution
        spawn_distribution_count: dict[str, int] = defaultdict(int)
        spawn_distribution: dict[str, list[BaseAgent]] = defaultdict(list)
        for agent in agents:
            spawn_name = agent.get_spawn_place()
            spawn_distribution_count[spawn_name] += 1
            spawn_distribution[spawn_name].append(agent)

        # assign
        for spawn_name, agent_list in spawn_distribution.items():

            # get possible journeys from current spawn
            possible_journey_ids = self.journeys.get_journey_ids(spawn_name)

            # ensure there is atleast 1 journey
            assert len(possible_journey_ids) != 0, f"No possible journey for agents spawning at {spawn_name}"

            # normalize count for each journey
            spawn_count = spawn_distribution_count.get(spawn_name)
            counts = util_distribute_weighted([
                self.journeys.get_journey_weight(journey_id) 
                for journey_id in possible_journey_ids
            ], spawn_count)

            # convert to dict
            counts_left_per_journey = {
                journey_id: count
                for journey_id, count in zip(possible_journey_ids, counts)
            }

            # pointer per journey based on remaining quota
            journey_cycle = list(counts_left_per_journey.keys())

            j_ptr = 0
            for agent in agent_list:

                # find next journey that still needs agents
                while counts_left_per_journey[journey_cycle[j_ptr]] == 0:
                    j_ptr = (j_ptr + 1) % len(journey_cycle)

                journey_id = journey_cycle[j_ptr]

                # assign
                self.set_agent_journey_id(agent, journey_id)

                # consume quota
                counts_left_per_journey[journey_id] -= 1

    # ---------------------------------------
    # Path check
    # ---------------------------------------

    def ensure_agents_have_path(
        self, 
        agents: Iterable[BaseAgent], 
        get_path_callback: Callable[[PathPlanRequest], None],
        obstacle_lookup: StaticObjectProximityMap = None
    ) -> None:
        '''
        This is a helper to call for each agent to ensure that the agent has a path
        and has not reached the end of its current path.
        
        :param agents: The agents to ensure has a path.
        :type agents: Iterable[BaseAgent]
        :param get_path_callback: The callback to a planner to generate the path for the agent.
        :type get_path_callback: Callable[[PathPlanRequest], None]
        '''
        # =============================
        # === Helpers ===
        # =============================
        def _get_waypoint_pt(agent: BaseAgent, waypoint_obj: BaseZone | BasePoint) -> tuple[float,float]:
            """Helper function to get an appropriate point to path to.

            Args:
                agent (BaseAgent): Agent that is getting the path.
                waypoint_obj (BaseZone | BasePoint): The place the agent needs to path to.

            Returns:
                tuple[float,float]: Point to path to.
            """            

            if isinstance(waypoint_obj, BaseZone):
                poly_points: list[tuple[float, float]] = waypoint_obj.get_poly_points()
                poly_points = np.asarray(poly_points, dtype=float)
                num_poly_pts = len(poly_points)
                agent_radius = agent.get_circle_radius()

                # If agent already inside → done
                if waypoint_obj.collides_with_hitbox(agent.get_hitbox()):
                    return agent.pos.copy()
                
                elif waypoint_obj.use_center_for_pathing():
                    return waypoint_obj.get_center_point()

                else:
                    # -------------------------------------------------
                    # Find closest boundary point
                    # -------------------------------------------------
                    closest_pt: np.ndarray = None
                    closest_dist = float("inf")

                    for i in range(num_poly_pts):
                        pt_a = poly_points[i]
                        pt_b = poly_points[(i + 1) % num_poly_pts]

                        # projection onto segment
                        AB = pt_b - pt_a
                        t = np.dot(agent.pos - pt_a, AB) / (np.dot(AB, AB) + 1e-12)
                        t = np.clip(t, 0.0, 1.0)
                        Q = pt_a + t * AB

                        diff = Q - agent.pos
                        dist = diff[0] * diff[0] + diff[1] * diff[1]

                        if dist < closest_dist:
                            closest_dist = dist
                            closest_pt = Q

                    # Push slightly inward
                    inward_vec_norm = normalize_vec(waypoint_obj.get_center_point() - closest_pt)
                    candidate = closest_pt + waypoint_obj.get_pathing_buffer() * inward_vec_norm

                    # Fallback safety (for concave cases)
                    if not waypoint_obj.collides_with_point(candidate[0], candidate[1], 1e-3):
                        return waypoint_obj.get_center_point()

                    return candidate

            elif isinstance(waypoint_obj, BasePoint):
                return waypoint_obj.get_center_point()

        def _get_new_path(agent: BaseAgent):

            if self.is_getting_path(agent):
                return
            
            # get journey
            agent_id = agent.get_id()
            journey_id = self._agent_journey_ids.get(agent_id)
            journey = self._get_journey(journey_id)

            # get possible next waypoints (guide point)
            cur_waypoint = self._agent_cur_waypoint.get(agent_id)
            waypoint_names = journey.get_next(cur_waypoint)

            # make key to retrieve waypoint RR ptr
            _key = (journey_id, cur_waypoint)

            # default to cur waypoint
            waypoint_name = cur_waypoint

            # if end of journey
            if waypoint_names:
                # get RR ptr
                waypoint_ptr = self._journey_waypoint_ptr.get(_key, 0)
                self._journey_waypoint_ptr[_key] = (waypoint_ptr + 1) % len(waypoint_names)

                # get the next waypoint
                waypoint_name = waypoint_names[waypoint_ptr]

                # update waypoint movement
                self.update_path_waypoint_names(agent, waypoint_name)

            # get waypoint object
            waypoint_obj, _ = self.get_zone_or_point_obj(waypoint_name)
            # get if is exit
            is_exit = self.is_waypoint_exit(waypoint_name)
            # get waypoint point
            waypoint_pt = _get_waypoint_pt(agent, waypoint_obj)

            # make request
            request = PathPlanRequest(
                agent_id=agent.get_id(),
                start_x=agent.x,
                start_y=agent.y,
                goal_x=waypoint_pt[0],
                goal_y=waypoint_pt[1],
                plane_num=agent.get_plane_to_use(),
                to_exit=is_exit
            )
            self.set_getting_path(agent)
            get_path_callback(request)

            # set current position as goal
            agent.goal_pos = agent.pos

        def _repath(agent: BaseAgent):
            
            if self.is_getting_path(agent):
                return

            # get current path
            path = agent.get_path()
            is_exit = agent.path_to_exit

            # get last point in current 
            waypoint_pt = path[-1]

            # make request
            request = PathPlanRequest(
                agent_id=agent.get_id(),
                start_x=agent.x,
                start_y=agent.y,
                goal_x=waypoint_pt[0],
                goal_y=waypoint_pt[1],
                plane_num=agent.get_plane_to_use(),
                to_exit=is_exit
            )
            self.set_getting_path(agent)
            get_path_callback(request)
            # set current position as goal
            agent.goal_pos = agent.pos

        # =============================
        # === Logic ===
        # =============================
        for agent in agents:

            # check not already getting path
            if self._agents_getting_path.get(agent.get_id(), False):
                continue
            
            # update path waypoint
            code = self.update_current_waypoint(agent, obstacle_lookup)

            # handle based on need
            if code == 0:   # continue path
                continue
            elif code == 1: # new path to next guide point
                _get_new_path(agent)
                continue
            elif code == -1:    # repath to current guide point
                _repath(agent)
            else:
                raise NotImplementedError

    @classmethod
    def update_current_waypoint_helper(
        cls,
        agent: BaseAgent,
        goal_eps: float,
        obstacle_lookup: StaticObjectProximityMap = None
    ) -> int:
        '''
        A helper function to update waypoint for how far along the path the agent is,
        and return a bool of whether the agent has reached the end of its path.

        Returns:
            1: Need new path
            0: Still on current path
            -1: Need repath
        
        :param agent: Agent to update.
        :type agent: BaseAgent
        :param goal_eps: Distance to path waypoint to be considered to have reached.
        :type goal_eps: float
        '''
        path_points = agent.get_path()

        # --------------------------------------------------
        # No path -> finished
        # --------------------------------------------------
        if path_points is None:
            return 1

        n_points = len(path_points)

        passed_waypoint = False
        found_goal = False

        # --------------------------------------------------
        # Advance along path while possible
        # --------------------------------------------------
        while agent.path_checkpoint < n_points:
            idx = agent.path_checkpoint
            goal_pos = path_points[idx]
            vec_to_goal = goal_pos - agent.pos
            dist_to_goal = np.linalg.norm(vec_to_goal)

            is_last = (idx == n_points - 1)
            block_skip = agent.path_to_exit and is_last

            # check that there is no wall between agent and waypoint
            if obstacle_lookup is not None and dist_to_goal > 1e-6:

                mid_pt = agent.pos + vec_to_goal * 0.5

                close_by_obstacles: set[BaseObstacle] = obstacle_lookup.search_for_objs(
                    mid_pt[0], mid_pt[1],
                    radius=dist_to_goal/2,
                    level=agent.get_plane_to_use()
                )

                p1 = (agent.pos[0], agent.pos[1])
                p2 = (goal_pos[0], goal_pos[1])

                for obstacle in close_by_obstacles:
                    for pt_a, pt_b in obstacle.get_segments():
                        
                        # behind a wall, may have been push off
                        if segments_intersect(p1, p2, pt_a, pt_b):
                            return -1   # repath
                        
            # --------------------------------------------------
            # Passed current waypoint by projection
            # (disabled for final exit waypoint)
            # --------------------------------------------------
            if not block_skip:
                prev_goal = path_points[idx - 1]
                seg = goal_pos - prev_goal
                seg_len2 = np.dot(seg, seg)

                if seg_len2 > 0.0:
                    proj = np.dot(agent.pos - prev_goal, seg) / seg_len2
                    # passed or (last waypoint and getting further)
                    if proj > 1.0 or (is_last and agent.goal_dist > agent.prev_goal_dist):
                        # go to next waypoint
                        agent.path_checkpoint += 1
                        passed_waypoint = True
                        continue

            # --------------------------------------------------
            # Closer to next waypoint
            # (disabled for final exit waypoint)
            # --------------------------------------------------
            idx_plus_1 = idx + 1
            if not block_skip and idx_plus_1 < n_points:          
                next_goal = path_points[idx_plus_1]
                dist_to_next = np.linalg.norm(agent.pos - next_goal)

                if dist_to_next < dist_to_goal:
                    agent.path_checkpoint += 1
                    passed_waypoint = True
                    continue

            # --------------------------------------------------
            # Not yet at current waypoint -> use it as goal
            # --------------------------------------------------
            if dist_to_goal > goal_eps:
                agent.goal_pos = goal_pos
                agent.prev_goal_dist = agent.goal_dist
                agent.goal_dist = dist_to_goal
                found_goal = True
                break

            # --------------------------------------------------
            # Reached waypoint -> advance
            # --------------------------------------------------
            agent.path_checkpoint += 1
            passed_waypoint = True

        # --------------------------------------------------
        # Maintain distance consistency after skipping
        # --------------------------------------------------
        if passed_waypoint:
            agent.prev_goal_dist = agent.goal_dist

        # --------------------------------------------------
        # Finished path
        # --------------------------------------------------
        if not found_goal:
            return 1

        return 0
    
    def update_current_waypoint(
        self,
        agent: BaseAgent,
        obstacle_lookup: StaticObjectProximityMap = None
    ) -> int:
        '''
        For the current path, get the agent to be directed along the path.

        Returns:
            1: Need new path
            0: Still on current path
            -1: Need repath

        :param agent: The agent to update.
        :type agent: BaseAgent
        :return: Whether the current path is done / need a new path.
        :rtype: int
        '''

        # set the goal epsilon
        # based on the goal if is a point, else default
        goal_eps = self.get_goal_eps()
        current_waypoint_name = self.get_agent_cur_waypoint_name(agent)
        current_waypoint_poi, _ = self.get_zone_or_point_obj(current_waypoint_name)
        if isinstance(current_waypoint_poi, BasePoint):
            goal_eps = current_waypoint_poi.get_radius()

        # check if touched the guide point
        cur_waypoint_name = self.get_agent_cur_waypoint_name(agent)
        # ebsure not the spawn
        if agent.get_spawn_place() != cur_waypoint_name:
            cur_waypoint_obj, plane_num = self.get_zone_or_point_obj(cur_waypoint_name)

            if plane_num == agent.get_plane_to_use():
                if cur_waypoint_obj.collides_with_hitbox(agent.get_hitbox()):
                    return 1    # new path
        
        # update the path
        return self.update_current_waypoint_helper(
            agent,
            goal_eps,
            obstacle_lookup
        )

    def set_getting_path(self, agent: BaseAgent):
        self._agents_getting_path[agent.get_id()] = True

    def is_getting_path(self, agent: BaseAgent):
        return self._agents_getting_path.get(agent.get_id(), False)

    # ===============================================
    # helpers
    # ===============================================

    def set_path(
        self, 
        agent: BaseAgent, 
        path_points: np.ndarray,
        to_exit: bool
    ):
        '''
        To get the director to set the path for the given agent.
    
        :param agent: The agent the path is for.
        :type agent: BaseAgent

        :param path_points: The list of points (Nx2) of the path the agent should take to reach the next waypoint.
        :type path_points: np.ndarray
        '''
        # if agent.get_id() == 21:
        #     print(path_points)

        self._agents_getting_path[agent.get_id()] = False
        agent.set_path(path_points, to_exit)

    def get_agent_cur_waypoint_name(self, agent: BaseAgent):
        agent_id = agent.get_id()
        return self._agent_cur_waypoint.get(agent_id)

    def get_agent_prev_waypoint_name(self, agent: BaseAgent):
        agent_id = agent.get_id()
        return self._agent_prev_waypoint.get(agent_id)
    
    def update_path_waypoint_names(self, agent: BaseAgent, new_waypoint_name: str):
        self._agent_prev_waypoint[agent.get_id()] = self._agent_cur_waypoint[agent.get_id()]
        self._agent_cur_waypoint[agent.get_id()] = new_waypoint_name

    # ---------------------------------------

    def get_zone_or_point_obj(self, name: str):
        poi, plane_num = self.zones.get(
            name,
            self.points.get(
                name,
                (None, None)
            )
        )
        return poi, plane_num

    def get_zone_or_point_pt(self, name: str):
        '''
        Get the coordinate center of a zone / point given its name.
        
        :param name: Zone or Point name.
        :type name: str
        '''
        poi, plane_num = self.get_zone_or_point_obj(name)

        assert poi is not None, f"Bad waypoint name in journey: {name}"

        return poi.get_center_point(), plane_num

    def is_waypoint_exit(self, name: str):
        poi, _ = self.get_zone_or_point_obj(name)
        return isinstance(poi, ExitZone) or isinstance(poi, ExitPoint)

    # ===============================================
    # private helpers
    # ===============================================

    def _get_first_waypoint_avg_pt(self, journey_id: str):
        first_waypoints = self.journeys.get_first_waypoints(journey_id)
        avg_pt = np.zeros(2, dtype=float)
        for waypoint_name in first_waypoints:
            pt, _ = self.get_zone_or_point_pt(waypoint_name)
            avg_pt += pt
        return avg_pt / len(first_waypoints)
    
    def _set_agent_start(self, agents: Iterable[BaseAgent]):
        for agent in agents:
            self._agent_cur_waypoint[agent.get_id()] = agent.get_spawn_place()

    def _get_journey(self, journey_id: str):
        return self.journeys.get_journey(journey_id)


