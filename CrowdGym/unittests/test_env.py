import unittest
import time

from crowd_gym.common.poly import BasePolygon
from crowd_gym.env.entity.agent_journey import Journey
from crowd_gym.env.entity.agent_journey_director import AgentJourneyDirector
from crowd_gym.env.entity.agent_journeys import AgentJourneys
from crowd_gym.env.entity.agent_type import AgentType
from crowd_gym.env.entity.spawner import Spawner
from crowd_gym.env.environment import CrowdSimEnv
from crowd_gym.env.map.plane import BasePlane
from crowd_gym.env.map.zone_and_point import ExitZone, SpawnZone
from crowd_gym.sim_models.force_model_wrapper import SocialForce_SimulationModel


def create_scene(env: CrowdSimEnv, spawner: Spawner, journeys: AgentJourneys, spawn_count: int = 100):
    # create plane
    new_plane = BasePlane(30, 15)
    env.append_plane(new_plane)

    # spawn zones
    spawn_zone = SpawnZone(
        name=f"spawn_zone_0",
        poly=BasePolygon(
            [
                (3, 1),
                (3, 14),
                (13, 14),
                (13, 1)
            ]
        )
    )
    new_plane.add_zone(spawn_zone)

    # exit zones
    exit_zone = ExitZone(
        name=f"exit_zone_0",
        poly=BasePolygon(
            [
                (22, 1),
                (22, 14),
                (29, 14),
                (29, 1)
            ]
        ),
        use_center_for_pathing=True
    )
    new_plane.add_zone(exit_zone)

    # add spawn counts
    spawner.set_spawn_count(
        spawn_zone.get_name(),
        spawn_count
    )

    # add journey
    journey1 = Journey(f"spawn_zone_0", f"exit_zone_0").add_waypoint(f"spawn_zone_0", f"exit_zone_0")
    journeys.add_journey(journey1)


class TestEnv(unittest.TestCase):

    def setUp(self):
        # create spawner
        spawner = Spawner()
        spawner.add_agent_type(
            agent_type=AgentType()
        )

        # create directions object
        journeys = AgentJourneys()
        director = AgentJourneyDirector(journeys)

        # create environment
        env = CrowdSimEnv(
            env_name="test_env",
            rng_seed=45,
            spawner=spawner,
            agent_journey_director=director,
            max_iterations=10_000
        )

        # set sim model
        env.set_sim_model(SocialForce_SimulationModel())

        # create scene
        create_scene(env, spawner, journeys, 100)

        self.env = env


    def test_reset_basic(self):
        """Environment should reset without errors"""
        self.env.reset()
        self.assertIsNotNone(self.env)


    def test_reset_multiple(self):
        """Environment should allow multiple resets"""
        self.env.reset()
        self.env.reset()
        self.env.reset()

        self.assertIsNotNone(self.env)


    def test_reset_after_steps(self):
        """Environment should reset after simulation steps"""
        self.env.reset()

        for _ in range(5):
            self.env.sim_step()

        self.env.reset()

        # ensure simulation restarted
        self.assertEqual(self.env.get_current_iter(), 0)


    def test_reset_many_times(self):
        """Stress test multiple resets"""
        for _ in range(10):
            self.env.reset()

        self.assertIsNotNone(self.env)


    def test_reset_many_times_with_delay(self):
        """Stress test multiple resets"""
        for i in range(10):
            self.env.reset()
            time.sleep(i * 0.1)

        self.assertIsNotNone(self.env)


if __name__ == '__main__':
    unittest.main()

