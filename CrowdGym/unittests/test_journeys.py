import unittest

from crowd_gym.env.entity.agent_journey_director import AgentJourneyDirector
from crowd_gym.env.entity.agent_journeys import AgentJourneys
import numpy as np

from crowd_gym.common.poly import BasePolygon
from crowd_gym.env.entity.agent import BaseAgent
from crowd_gym.env.entity.agent_journey import Journey
from crowd_gym.env.map.zone_and_point import BasePoint, ExitZone



class TestJourney(unittest.TestCase):

    def setUp(self):
        self.journey = Journey(start="A", goal="D")

    def test_journey_id_is_unique(self):
        j2 = Journey(start="X", goal="Y")
        self.assertNotEqual(self.journey.get_journey_id(), j2.get_journey_id())

    def test_add_waypoints_and_get_next(self):
        # Add waypoints
        self.journey.add_waypoint("A", "B", going_down=True)
        self.journey.add_waypoint("B", "C", going_down=True)
        self.journey.add_waypoint("C", "D", going_down=True)

        # Regular next waypoints
        next_from_A = self.journey.get_next("A")
        self.assertEqual(next_from_A, ["B"])

        next_from_B = self.journey.get_next("B")
        self.assertEqual(next_from_B, ["C"])

        next_from_C = self.journey.get_next("C")
        self.assertEqual(next_from_C, ["D"])

        # Goal has no next
        next_from_D = self.journey.get_next("D")
        self.assertEqual(next_from_D, [])

    def test_transitions(self):
        # Add normal and transition waypoints
        self.journey.add_waypoint("A", "B", going_down=True)
        self.journey.add_waypoint("B", "X", going_down=True, transition=True, transition_journey_id="other_journey")
        self.journey.add_waypoint("B", "C", going_down=True)

        # Normal next excludes transition
        next_from_B = self.journey.get_next("B")
        self.assertEqual(next_from_B, ["C"])

        # Transition next includes transition
        transitions_from_B = self.journey.get_next_transition("B")
        self.assertEqual(transitions_from_B, [("X", "other_journey")])

    def test_get_is_going_down(self):
        self.journey.add_waypoint("A", "B", going_down=True)
        self.journey.add_waypoint("B", "C", going_down=False)

        self.assertTrue(self.journey.get_is_going_down("A", "B"))
        self.assertFalse(self.journey.get_is_going_down("B", "C"))

    def test_start_and_goal(self):
        self.assertEqual(self.journey.get_start(), "A")
        self.assertEqual(self.journey.get_goal(), "D")

    # TODO
    def test_sanity_check(self):
        self.journey.sanity_check()


class TestAgentJourneys(unittest.TestCase):

    def setUp(self):
        # Create two simple journeys
        self.journey1 = Journey(start="A", goal="C")
        self.journey1.add_waypoint("A", "B", going_down=True)
        self.journey1.add_waypoint("B", "C", going_down=True)

        self.journey2 = Journey(start="A", goal="D")
        self.journey2.add_waypoint("A", "X", going_down=False)
        self.journey2.add_waypoint("X", "D", going_down=False)

        # Initialize AgentJourneys
        self.aj = AgentJourneys()
        self.aj.add_journey(self.journey1, volume_weight=2)
        self.aj.add_journey(self.journey2, volume_weight=5)

    def test_get_journey_ids(self):
        # Get all journeys
        all_ids = self.aj.get_journey_ids()
        self.assertIn(self.journey1.get_journey_id(), all_ids)
        self.assertIn(self.journey2.get_journey_id(), all_ids)

        # Get journeys from start "A"
        start_ids = self.aj.get_journey_ids("A")
        self.assertIn(self.journey1.get_journey_id(), start_ids)
        self.assertIn(self.journey2.get_journey_id(), start_ids)

    def test_get_journey_weight(self):
        jid1 = self.journey1.get_journey_id()
        jid2 = self.journey2.get_journey_id()
        self.assertEqual(self.aj.get_journey_weight(jid1), 2)
        self.assertEqual(self.aj.get_journey_weight(jid2), 5)

    def test_get_journey(self):
        jid1 = self.journey1.get_journey_id()
        self.assertEqual(self.aj.get_journey(jid1), self.journey1)

    def test_get_next_waypoints(self):
        jid1 = self.journey1.get_journey_id()
        next_from_A = self.aj.get_next_waypoints(jid1, "A")
        self.assertEqual(next_from_A, ["B"])

        next_from_B = self.aj.get_next_waypoints(jid1, "B")
        self.assertEqual(next_from_B, ["C"])

    def test_get_first_waypoints(self):
        jid2 = self.journey2.get_journey_id()
        first = self.aj.get_first_waypoints(jid2)
        self.assertEqual(first, ["X"])

    def test_get_is_going_down(self):
        jid1 = self.journey1.get_journey_id()
        self.assertTrue(self.aj.get_is_going_down(jid1, "A", "B"))

        jid2 = self.journey2.get_journey_id()
        self.assertFalse(self.aj.get_is_going_down(jid2, "A", "X"))

    def test_clear(self):
        self.aj.clear()
        self.assertEqual(len(self.aj.journey_id_to_journey), 0)
        self.assertEqual(len(self.aj.start_to_journey_ids), 0)
        self.assertEqual(len(self.aj.journey_id_to_weight), 0)

    def test_invalid_start_raises_assertion(self):
        with self.assertRaises(AssertionError):
            self.aj.get_journey_ids("InvalidStart")


class DummyPoint(BasePoint):
    """Dummy point for testing, returns center as fixed coordinates"""
    def __init__(self, x, y, radius=0.5):
        BasePoint.__init__(self, "dummy_pt", x, y, radius)

class TestAgentJourneyDirector(unittest.TestCase):

    def setUp(self):
        # Create two journeys
        self.journey1 = Journey("spawn1", "goal1")
        self.journey1.add_waypoint("spawn1", "wp1")
        self.journey1.add_waypoint("wp1", "goal1")

        self.journey2 = Journey("spawn2", "goal2")
        self.journey2.add_waypoint("spawn2", "wp2")
        self.journey2.add_waypoint("wp2", "goal2")

        # Register journeys
        self.agent_journeys = AgentJourneys()
        self.agent_journeys.add_journey(self.journey1, volume_weight=2)
        self.agent_journeys.add_journey(self.journey2, volume_weight=3)

        # Dummy zones and points
        self.zones = {
            "spawn1": (DummyPoint(0,0), 0),
            "spawn2": (DummyPoint(5,5), 0),
            "wp1": (DummyPoint(1,1), 0),
            "wp2": (DummyPoint(6,6), 0),
        }
        self.points = {}

        # Initialize director
        self.director = AgentJourneyDirector(self.agent_journeys, goal_eps=0.1)

        # Create agents
        mem = np.zeros(29)
        self.agent1 = BaseAgent(1, mem.copy(), pos=(0,0), spawn_place="spawn1", plane_num=0, desired_speed=1, tau=1, mass=1)
        self.agent2 = BaseAgent(2, mem.copy(), pos=(5,5), spawn_place="spawn2", plane_num=0, desired_speed=1, tau=1, mass=1)
        self.agents = [self.agent1, self.agent2]

        # Setup director with agents
        self.director.setup(self.agents, self.zones, self.points)

    def test_initial_waypoints_set(self):
        self.assertEqual(self.director.get_agent_cur_waypoint_name(self.agent1), "spawn1")
        self.assertEqual(self.director.get_agent_cur_waypoint_name(self.agent2), "spawn2")

    def test_get_point_and_radius(self):
        pt, plane = self.director.get_zone_or_point_obj("wp1")
        self.assertIsInstance(pt, DummyPoint)
        coords, _ = self.director.get_zone_or_point_pt("wp1")
        np.testing.assert_array_equal(coords, np.array([1,1]))

    def test_is_waypoint_exit(self):
        self.zones["exit1"] = (ExitZone("testexit", BasePolygon([(0,0), (1,1), (0,1)])), 0)
        self.assertTrue(self.director.is_waypoint_exit("exit1"))
        self.assertFalse(self.director.is_waypoint_exit("wp1"))

    def test_distribute_journeys_distance(self):
        self.director.distribute_journeys(self.agents)
        jid1 = self.agent_journeys.get_journey_ids("spawn1")[0]
        jid2 = self.agent_journeys.get_journey_ids("spawn2")[0]
        self.assertEqual(self.director._agent_journey_ids[self.agent1.get_id()], jid1)
        self.assertEqual(self.director._agent_journey_ids[self.agent2.get_id()], jid2)

    def test_set_path_and_update_current_waypoint(self):
        # assign path
        path_points = np.array([[0,0], [0.5,0.5], [1,1]])
        self.director.set_path(self.agent1, path_points, to_exit=False)
        self.director.update_path_waypoint_names(self.agent1, "goal1")
        self.assertFalse(self.director._agents_getting_path[self.agent1.get_id()])
        self.assertEqual(self.agent1.get_path().tolist(), path_points.tolist())

        # simulate agent near first waypoint
        self.agent1.pos = np.array([0,0])
        finished = self.director.update_current_waypoint(self.agent1)
        self.assertEqual(finished, 0)   # continue on path
        np.testing.assert_array_equal(self.agent1.goal_pos, np.array([0.5, 0.5]))

    def test_ensure_agents_have_path_callback_called(self):
        called_requests = []
        def callback(req):
            called_requests.append(req)

        # Assign journey ids manually
        self.director._agent_journey_ids[self.agent1.get_id()] = self.journey1.get_journey_id()
        self.director._agent_cur_waypoint[self.agent1.get_id()] = "spawn1"

        # Ensure path generated
        self.director.ensure_agents_have_path([self.agent1], get_path_callback=callback)
        self.assertEqual(len(called_requests), 1)
        req = called_requests[0]
        self.assertEqual(req.agent_id, self.agent1.get_id())



if __name__ == "__main__":
    unittest.main()
