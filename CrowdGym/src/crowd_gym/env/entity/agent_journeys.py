from collections import defaultdict

from crowd_gym.env.entity.agent_journey import Journey


class AgentJourneys:
    '''
    This is a container for all the journeys object.
    '''
    def __init__(self):
        self.start_to_journey_ids: dict[str, set[str]] = defaultdict(set)
        self.journey_id_to_journey: dict[str, Journey] = dict()
        self.journey_id_to_weight: dict[str, int] = dict()

    def clear(self):
        self.start_to_journey_ids.clear()
        self.journey_id_to_journey.clear()
        self.journey_id_to_weight.clear()

    def add_journey(self, journey: Journey, volume_weight: int = 1):
        start = journey.get_start()
        journey_id = journey.get_journey_id()

        self.start_to_journey_ids[start].add(journey_id)
        self.journey_id_to_journey[journey_id] = journey
        self.journey_id_to_weight[journey_id] = volume_weight

    def get_journey_ids(self, start: str = None):
        '''For a given starting point get possible journeys'''

        if start == None:
            return list(self.journey_id_to_journey.keys())

        ids = self.start_to_journey_ids.get(start, None)
        assert ids is not None, f"Path not assigned for a start of {start}"
        return list(ids)

    def get_journey_weight(self, journey_id: str):
        return self.journey_id_to_weight[journey_id]
    
    def get_journey(self, journey_id: str):
        return self.journey_id_to_journey[journey_id]
    
    def get_journeys(self):
        return self.journey_id_to_journey.values()
    
    def get_next_waypoints(self, journey_id: str, cur_waypoint: str):
        journey = self.get_journey(journey_id)
        return journey.get_next(cur_waypoint)
    
    def get_first_waypoints(self, journey_id: str):
        journey = self.get_journey(journey_id)
        return journey.get_next(journey.get_start())
    
    def get_is_going_down(self, journey_id: str, start: str, end: str):
        journey = self.get_journey(journey_id)
        return journey.get_is_going_down(start, end)
    