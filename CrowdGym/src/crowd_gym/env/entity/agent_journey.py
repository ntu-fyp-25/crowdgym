import uuid
import networkx as nx


class Journey:
    """
    A route created by ther user from a spawn to exit.
    """    

    def __init__(self, start: str, goal: str):
        """
        A constructor. The start and goal here are not waypoints, add seperately.
        The start and goal here is only to differentiate where this particular journey starts and ends.

        Args:
            start (str): The spawn zone name.
            goal (str): The exit zone or point name.
        """        
        self.journey_id = str(uuid.uuid4())
        self.start = start
        self.goal = goal
        self.journey_graph = nx.DiGraph()

    # TODO: Ensure all waypoints can reach goal except for transition
    def sanity_check(self):
        '''
        To check if the journey is valid.
        '''
        # assert nx.has_path(self._journey_graph, self.start, self.goal),\
        # f"Start ({self.start}) cannot reach Goal ({self.goal})"
        pass

    def get_journey_id(self):
        return self.journey_id

    def add_waypoint(
        self, 
        start: str, 
        end: str, 
        going_down: bool = True, 
        transition: bool = False, 
        transition_journey_id: str = None
    ):
        '''
        Adds waypoint inplace and returns self.
        
        :param start: Start waypoint.
        :type start: str
        :param end: Goal waypoint.
        :type end: str
        :param going_down: Whether the waypoint is going down or up, if neither it does not matter.
        :type going_down: bool
        :param transition: Whether the waypoint is to transition to another journey. Only an attribute, not used in default.
        :type transition: bool
        :param transition_journey_id: The journey id the transition waypoint is for.
        :type transition_journey_id: str
        '''
        if transition:
            assert transition_journey_id is not None,\
                f"Transition waypoint {start} -> {end} is missing a transition_journey_id"

        self.journey_graph.add_edge(
            start, end, 
            direction=going_down,  # whether it is suppose to be a downward movement
            transition=transition,
            transition_journey_id=transition_journey_id
        )
        return self
    
    def get_next(self, cur_waypoint: str):
        '''
        Get the next possible waypoint from the current waypoint, does not include transition waypoints.
        
        :param self: Description
        :param cur_waypoint: Description
        :type cur_waypoint: str
        '''
        G = self.journey_graph
        return [
            v
            for v in G.successors(cur_waypoint)
            if not G[cur_waypoint][v].get("transition", False)
        ]
    
    def get_next_transition(self, cur_waypoint: str) -> list[tuple[str,str]]:
        '''
        Get the next possible waypoint from the current waypoint that is a transition waypoint.
        
        :param self: Description
        :param cur_waypoint: Description
        :type cur_waypoint: str
        :return: Returns list of next waypoint names along with the new journey id in a tuple.
        :rtype: list[tuple[str, str]]
        '''
        G = self.journey_graph
        return [
            (v, G[cur_waypoint][v].get("transition_journey_id"))
            for v in G.successors(cur_waypoint)
            if G[cur_waypoint][v].get("transition", False)
        ]
    
    def get_is_going_down(self, start: str, end: str) -> bool:
        return self.journey_graph.get_edge_data(start, end)["direction"]

    def get_start(self) -> str:
        return self.start
    
    def get_goal(self) -> str:
        return self.goal

    def get_journey_graph(self) -> nx.DiGraph:
        return self.journey_graph

    def iterate_through_segments(self):
        for start, end, data in self.journey_graph.edges(data=True):
            direction = data.get("direction")
            transition = data.get("transition")
            transition_journey_id = data.get("transition_journey_id")
            yield (start, end, direction, transition, transition_journey_id)

