import unittest
import numpy as np
from multiprocessing import shared_memory

from crowd_gym.env.entity.agent import BaseAgent
from crowd_gym.env.entity.agent_controller import AgentController



class TestAgentController(unittest.TestCase):

    def setUp(self):
        self.agent_class = BaseAgent
        self.controller = AgentController(agent_class=self.agent_class)

    def make_agent(self, uid=0, pos=(0.0, 0.0)):
        mem = np.zeros(self.agent_class.MEM_SIZE)
        return self.agent_class(
            given_id=uid,
            mem=mem,
            pos=pos,
            spawn_place="spawn",
            plane_num=0,
            desired_speed=1.0,
            tau=1.0,
            mass=1.0
        )

    def test_add_agent_increases_count(self):
        agent = self.make_agent(uid=1)
        self.controller.add_agent(agent.get_id(), agent)
        self.assertEqual(self.controller.get_cur_agent_count(), 1)
        self.assertIn(agent.get_id(), self.controller.get_active_agent_ids())

    def test_remove_agent_by_object_and_id(self):
        agent = self.make_agent(uid=2)
        self.controller.add_agent(agent.get_id(), agent)
        self.controller.remove_agent(agent)
        self.assertEqual(self.controller.get_cur_agent_count(), 0)
        self.assertIn(agent.get_id(), self.controller.get_removed_agent_ids())

        # Add again
        agent2 = self.make_agent(uid=3)
        self.controller.add_agent(agent2.get_id(), agent2)
        self.controller.remove_agent_by_id(agent2.get_id())
        self.assertEqual(self.controller.get_cur_agent_count(), 0)
        self.assertIn(agent2.get_id(), self.controller.get_removed_agent_ids())

    def test_mark_and_despawn_agents(self):
        agent1 = self.make_agent(uid=4)
        agent2 = self.make_agent(uid=5)
        self.controller.add_agent(agent1.get_id(), agent1)
        self.controller.add_agent(agent2.get_id(), agent2)

        self.controller.mark_agent_for_despawn(agent1)
        self.controller.mark_agent_for_despawn(agent2)
        self.assertEqual(len(self.controller.get_agents_marked_for_despawn()), 2)

        self.controller.despawn_agents()
        self.assertEqual(len(self.controller.get_agents_marked_for_despawn()), 0)
        self.assertEqual(len(self.controller.get_agents_just_despawned()), 2)
        self.assertEqual(self.controller.get_cur_agent_count(), 0)

    def test_shared_memory_operations(self):
        # create shared memory
        shm_arr = np.zeros((2, self.agent_class.MEM_SIZE + 5))  # extra space for observations
        shm = shared_memory.SharedMemory(create=True, size=shm_arr.nbytes)
        shm_np = np.ndarray(shm_arr.shape, dtype=shm_arr.dtype, buffer=shm.buf)

        self.controller.set_shared_memory(shm, shm_np)

        # Add agents to match memory rows
        agent1 = self.make_agent(uid=1)
        agent2 = self.make_agent(uid=2)
        self.controller.add_agent(agent1.get_id(), agent1)
        self.controller.add_agent(agent2.get_id(), agent2)

        # overwrite and read back
        new_mem = np.ones_like(shm_np[:2])
        self.controller.overwrite_shared_memory(new_mem)
        np.testing.assert_array_equal(self.controller.get_shared_memory()[:2], np.ones_like(new_mem[:2]))

        # # check state and observations split
        # state = self.controller.get_shared_memory_state()
        # obs = self.controller.get_shared_memory_observations()
        # self.assertEqual(state.shape[1], self.agent_class.MEM_SIZE)
        # self.assertEqual(obs.shape[1], 5)

        # cleanup
        self.controller._cleanup()
        shm.close()
        shm.unlink()

    def test_reset_clears_agents_and_prox_map(self):
        agent = self.make_agent(uid=6)
        self.controller.add_agent(agent.get_id(), agent)
        self.controller.reset(num_planes=2)
        self.assertEqual(self.controller.get_cur_agent_count(), 0)
        self.assertEqual(self.controller.spawned_agent_count, 0)
        self.assertIsNone(self.controller.agent_lookup.positions)

    def test_refresh_agent_lookup_builds_tree(self):
        agent = self.make_agent(uid=7, pos=(1.0,1.0))
        self.controller.add_agent(agent.get_id(), agent)
        self.controller.agent_lookup.set_agents_iterator(self.controller.get_agents())
        self.controller.refresh_agent_lookup()
        self.assertIsNotNone(self.controller.get_agent_lookup().trees)


if __name__ == "__main__":
    unittest.main()
