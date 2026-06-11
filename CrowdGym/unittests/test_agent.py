import unittest
import numpy as np

from crowd_gym.common.plane_utils import PLANE_TRANSITION_STEP
from crowd_gym.env.entity.agent import BaseAgent, BaseAgentWrapper


class TestBaseAgent(unittest.TestCase):

    def setUp(self):
        mem = np.zeros(BaseAgent.MEM_SIZE)
        self.agent = BaseAgent(
            given_id=1,
            mem=mem,
            pos=np.array([0.0, 0.0]),
            spawn_place="spawn",
            plane_num=0.0,
            desired_speed=1.0,
            tau=0.5,
            mass=80.0
        )

    # ---------------------------------------------------
    # Basic initialization
    # ---------------------------------------------------
    def test_initial_properties(self):
        self.assertEqual(self.agent.get_id(), 1)
        self.assertTrue(self.agent.is_enabled())
        self.assertEqual(self.agent.get_plane_number(), 0)
        self.assertEqual(self.agent.pos.tolist(), [0.0, 0.0])
        self.assertIsNotNone(self.agent.hitbox)

    # ---------------------------------------------------
    # Plane stepping
    # ---------------------------------------------------
    def test_step_plane_number_down(self):
        self.agent.is_moving_down = True
        self.agent.plane_number = 1.0
        self.agent.step_plane_number()
        self.assertAlmostEqual(self.agent.plane_number, 1.0 - PLANE_TRANSITION_STEP)

    def test_step_plane_number_up(self):
        self.agent.is_moving_down = False
        self.agent.plane_number = 1.0
        self.agent.step_plane_number()
        self.assertAlmostEqual(self.agent.plane_number, 1.0 + PLANE_TRANSITION_STEP)

    # ---------------------------------------------------
    # Velocity / position updates
    # ---------------------------------------------------
    def test_update_from_velocity(self):
        new_vel = np.array([1.0, 0.0])
        self.agent.update_from_velocity(new_vel, dt=1.0)
        # Check position updated correctly
        self.assertAlmostEqual(self.agent.pos[0], 1.0)
        self.assertAlmostEqual(self.agent.pos[1], 0.0)

    def test_update_from_force_limits_speed(self):
        force = np.array([200.0, 0.0])  # large force
        dt = 1.0
        self.agent.update_from_force(force, dt)
        speed = np.linalg.norm(self.agent.vel)
        self.assertLessEqual(speed, self.agent.desired_speed)

    # ---------------------------------------------------
    # Desired direction / velocity / force
    # ---------------------------------------------------
    def test_desired_direction_velocity_force(self):
        self.agent.goal_pos = np.array([1.0, 0.0])
        direction = self.agent.get_desired_direction()
        self.assertTrue(np.allclose(direction, [1.0, 0.0]))
        vel = self.agent.get_desired_velocity()
        self.assertTrue(np.allclose(vel, [1.0, 0.0]))
        force = self.agent.get_desired_force()
        self.assertTrue(np.all(force >= 0))

    # ---------------------------------------------------
    # Rotation updates
    # ---------------------------------------------------
    def test_set_rotation_and_add_rotation(self):
        self.agent.set_rotation(0.5)
        self.assertAlmostEqual(self.agent.rotation_rad, 0.5)
        self.agent.add_rotation(0.5)
        self.assertAlmostEqual(self.agent.rotation_rad, 1.0)

    def test_update_rotation_lerp(self):
        self.agent.vel = np.array([1.0, 0.0])
        old_rotation = self.agent.rotation_rad
        self.agent.update_rotation(t=1.0)
        self.assertAlmostEqual(self.agent.rotation_rad, 0.0)  # Facing +x

    # ---------------------------------------------------
    # Hitbox movement
    # ---------------------------------------------------
    def test_hitbox_moves_with_agent(self):
        old_pos = self.agent.pos.copy()
        self.agent.vel = np.array([1.0, 0.0])
        self.agent.step(1.0)
        self.assertAlmostEqual(self.agent.pos[0], old_pos[0] + 1.0)
        self.assertAlmostEqual(self.agent.pos[1], old_pos[1])

    # ---------------------------------------------------
    # Collisions
    # ---------------------------------------------------
    def test_collision_flags(self):
        self.agent.set_is_colliding_with_agent(True)
        self.assertTrue(self.agent.is_colliding_with_agent())
        self.agent.set_is_colliding_with_obstacle(True)
        self.assertTrue(self.agent.is_colliding_with_obstacle())
        self.agent.set_is_colliding_with_agent(False)
        self.assertFalse(self.agent.is_colliding_with_agent())
        self.agent.set_is_colliding_with_obstacle(False)
        self.assertFalse(self.agent.is_colliding_with_obstacle())

    # ---------------------------------------------------
    # Hitbox moves correctly with acceleration/force
    # ---------------------------------------------------
    def test_hitbox_moves_with_acceleration(self):
        old_hitbox_center = np.array(self.agent.hitbox.shape.centroid.coords[0])
        acceleration = np.array([1.0, 0.0])
        dt = 1.0
        self.agent.update_from_acceleration(acceleration, dt)
        new_hitbox_center = np.array(self.agent.hitbox.shape.centroid.coords[0])
        
        # Agent should have moved
        self.assertAlmostEqual(self.agent.pos[0], 1.0)
        self.assertAlmostEqual(self.agent.pos[1], 0.0)
        # Hitbox should have moved the same
        self.assertAlmostEqual(new_hitbox_center[0], old_hitbox_center[0] + 1.0)
        self.assertAlmostEqual(new_hitbox_center[1], old_hitbox_center[1])

    def test_hitbox_moves_with_force(self):
        old_hitbox_center = np.array(self.agent.hitbox.shape.centroid.coords[0])
        force = np.array([80.0, 0.0])  # F = m * a, here m = 80
        dt = 1.0
        self.agent.update_from_force(force, dt)
        new_hitbox_center = np.array(self.agent.hitbox.shape.centroid.coords[0])

        # Agent should have moved roughly by acceleration*dt
        # a = F/m = [1.0, 0.0], so delta_pos = [1.0, 0.0]
        self.assertAlmostEqual(self.agent.pos[0], 1.0)
        self.assertAlmostEqual(self.agent.pos[1], 0.0)
        # Hitbox should match
        self.assertAlmostEqual(new_hitbox_center[0], old_hitbox_center[0] + 1.0)
        self.assertAlmostEqual(new_hitbox_center[1], old_hitbox_center[1])

    def test_hitbox_moves_multiple_steps(self):
        old_hitbox_center = np.array(self.agent.hitbox.shape.centroid.coords[0])
        acceleration = np.array([1.0, 0.0])
        dt = 0.5

        # Step twice
        self.agent.update_from_acceleration(acceleration, dt)
        self.agent.update_from_acceleration(acceleration, dt)
        new_hitbox_center = np.array(self.agent.hitbox.shape.centroid.coords[0])

        # Total displacement = 1.0 (0.5 + 0.5 acceleration)
        # Because v = a*dt each step, and position += v*dt
        # First step: v = 0+0.5? Actually let's compute precisely:

        # Step 1: vel += a*dt = 0 + 1*0.5 = 0.5
        # pos += vel*dt = 0 + 0.5*0.5 = 0.25
        # Step 2: vel += a*dt = 0.5 + 0.5 = 1.0
        # pos += vel*dt = 0.25 + 1.0*0.5 = 0.75
        self.assertAlmostEqual(self.agent.pos[0], 0.75)
        self.assertAlmostEqual(new_hitbox_center[0], old_hitbox_center[0] + 0.75)
        self.assertAlmostEqual(self.agent.pos[1], 0.0)
        self.assertAlmostEqual(new_hitbox_center[1], old_hitbox_center[1])


class TestAgentExtensionAndWrapper(unittest.TestCase):

    def test_extend_agent_with_new_property(self):
        """Test extending BaseAgent with a new memory-backed property."""

        # -------------------------------
        # 1. Extend BaseAgent
        # -------------------------------
        class NewAgent(BaseAgent):
            # Compute new memory index
            new_mem_index = BaseAgent.MEM_SIZE

            # Extend MEM_LOCATIONS without overwriting
            MEM_LOCATIONS = {**BaseAgent.MEM_LOCATIONS, "panic_level": new_mem_index}

            # Update MEM_SIZE to account for new property
            MEM_SIZE = BaseAgent.MEM_SIZE + 1

        # Attach the property dynamically
        setattr(NewAgent, "panic_level", NewAgent._make_property("panic_level"))

        # -------------------------------
        # 2. Create memory array
        # -------------------------------
        mem = np.zeros(NewAgent.MEM_SIZE)
        agent = NewAgent(
            given_id=1,
            mem=mem,
            pos=(0, 0),
            spawn_place="spawn",
            plane_num=0,
            desired_speed=1.0,
            tau=1.0,
            mass=1.0
        )

        # -------------------------------
        # 3. Check default memory value
        # -------------------------------
        self.assertEqual(agent.panic_level, 0)

        # -------------------------------
        # 4. Set and read back
        # -------------------------------
        agent.panic_level = 5
        self.assertEqual(agent.panic_level, 5)
        self.assertEqual(mem[NewAgent.MEM_LOCATIONS["panic_level"]], 5)

    def test_base_agent_wrapper_memory_access(self):
        """Test BaseAgentWrapper can read/write memory without running __init__."""
        mem = np.zeros(BaseAgent.MEM_SIZE)

        # Initialize some memory values
        mem[BaseAgent.MEM_LOCATIONS["mass"]] = 70
        mem[BaseAgent.MEM_LOCATIONS["desired_speed"]] = 1.5
        mem[BaseAgent.MEM_LOCATIONS["x"]] = 10
        mem[BaseAgent.MEM_LOCATIONS["y"]] = 5

        # -------------------------------
        # 1. Create wrapper instance
        # -------------------------------
        wrapper_agent = BaseAgentWrapper(mem, given_id=123)

        # -------------------------------
        # 2. Check ID and memory properties
        # -------------------------------
        self.assertEqual(wrapper_agent.get_id(), 123)
        self.assertEqual(wrapper_agent.mass, 70)
        self.assertEqual(wrapper_agent.desired_speed, 1.5)
        self.assertEqual(wrapper_agent.x, 10)
        self.assertEqual(wrapper_agent.y, 5)

        # -------------------------------
        # 3. Update memory via wrapper
        # -------------------------------
        wrapper_agent.mass = 80
        wrapper_agent.desired_speed = 2.0
        self.assertEqual(mem[BaseAgent.MEM_LOCATIONS["mass"]], 80)
        self.assertEqual(mem[BaseAgent.MEM_LOCATIONS["desired_speed"]], 2.0)

    def test_wrapper_skips_init_but_sets_up(self):
        """Test that BaseAgentWrapper skips __init__ but still runs setup correctly."""
        mem = np.zeros(BaseAgent.MEM_SIZE)
        wrapper_agent = BaseAgentWrapper(mem, given_id=999)

        # -------------------------------
        # 1. Check that setup ran (hitbox exists)
        # -------------------------------
        self.assertTrue(hasattr(wrapper_agent, "hitbox"))

        # -------------------------------
        # 2. Check ID assignment
        # -------------------------------
        self.assertEqual(wrapper_agent.get_id(), 999)

        # -------------------------------
        # 3. Enabled flag should be defaulted from memory
        # -------------------------------
        wrapper_agent.enabled = 1
        self.assertEqual(wrapper_agent.enabled, 1)



if __name__ == '__main__':
    unittest.main()