import unittest

from crowd_gym.common.plane_utils import PLANE_TRANSITION_STEP
from crowd_gym.env.entity.area_lookup import AgentProximityMap, StaticObjectProximityMap


class MockAgent:
    def __init__(self, pos, plane):
        self.pos = pos
        self._plane = plane

    def get_plane_number(self):
        return self._plane

# ----------------------------------------------------------------------

class TestStaticObjectProximityMap(unittest.TestCase):

    def setUp(self):
        self.map_split = StaticObjectProximityMap(split_by_plane_step=True)
        self.map_no_split = StaticObjectProximityMap(split_by_plane_step=False)

        # Simple square object
        self.objA = "A"
        self.objB = "B"

    def test_insert_and_search_no_split(self):
        self.map_no_split.insert_point(
            id=1,
            x1=0, y1=0, x2=1, y2=1,
            obj=self.objA,
            level=0
        )

        found = self.map_no_split.search_for_objs(
            x=0.5, y=0.5, radius=0.1, level=0
        )

        self.assertEqual(found, {self.objA})

    def test_search_outside_radius(self):
        self.map_no_split.insert_point(
            id=1,
            x1=0, y1=0, x2=1, y2=1,
            obj=self.objA,
            level=0
        )

        found = self.map_no_split.search_for_objs(
            x=5, y=5, radius=1.0, level=0
        )

        self.assertEqual(found, set())

    def test_split_by_plane_step_inserts_multiple_levels(self):
        self.map_split.insert_point(
            id=1,
            x1=0, y1=0, x2=1, y2=1,
            obj=self.objA,
            level=1.0,
            direction=0
        )

        # base
        self.assertIn(
            self.objA,
            self.map_split.search_for_objs(0.5, 0.5, 0.1, level=1.0)
        )

        # upper
        self.assertIn(
            self.objA,
            self.map_split.search_for_objs(0.5, 0.5, 0.1, level=1.0 + PLANE_TRANSITION_STEP)
        )

        # lower
        self.assertIn(
            self.objA,
            self.map_split.search_for_objs(0.5, 0.5, 0.1, level=1.0 - PLANE_TRANSITION_STEP)
        )

    def test_direction_up_only(self):
        self.map_split.insert_point(
            id=1,
            x1=0, y1=0, x2=1, y2=1,
            obj=self.objA,
            level=1.0,
            direction=1
        )

        # upper included
        self.assertIn(
            self.objA,
            self.map_split.search_for_objs(0.5, 0.5, 0.1, level=1.5)
        )

        # lower excluded
        self.assertNotIn(
            self.objA,
            self.map_split.search_for_objs(0.5, 0.5, 0.1, level=0.5)
        )

    def test_direction_down_only(self):
        self.map_split.insert_point(
            id=1,
            x1=0, y1=0, x2=1, y2=1,
            obj=self.objA,
            level=1.0,
            direction=-1
        )

        self.assertIn(
            self.objA,
            self.map_split.search_for_objs(0.5, 0.5, 0.1, level=0.5)
        )

        self.assertNotIn(
            self.objA,
            self.map_split.search_for_objs(0.5, 0.5, 0.1, level=1.5)
        )

    def test_level_rounding_when_split(self):
        self.map_split.insert_point(
            id=1,
            x1=0, y1=0, x2=1, y2=1,
            obj=self.objA,
            level=1.5
        )

        # Query slightly off-level
        found = self.map_split.search_for_objs(
            x=0.5, y=0.5, radius=0.1, level=1.6
        )

        self.assertEqual(found, {self.objA})

    def test_search_for_ids(self):
        self.map_no_split.insert_point(
            id=42,
            x1=0, y1=0, x2=1, y2=1,
            obj=self.objA,
            level=0
        )

        ids = self.map_no_split.search_for_ids(
            x=0.5, y=0.5, radius=0.1, level=0
        )

        self.assertEqual(set(ids), {42})

    def test_clear(self):
        self.map_no_split.insert_point(
            id=1,
            x1=0, y1=0, x2=1, y2=1,
            obj=self.objA,
            level=0
        )

        self.map_no_split.clear()

        found = self.map_no_split.search_for_objs(
            x=0.5, y=0.5, radius=0.1, level=0
        )

        self.assertEqual(found, set())


class TestAgentProximityMap(unittest.TestCase):

    def setUp(self):
        self.map = AgentProximityMap()
        self.map.set_num_planes(3)

    # -------------------------------------------------
    # Setup / failure cases
    # -------------------------------------------------

    def test_build_without_iterator_raises(self):
        with self.assertRaises(Exception):
            self.map.build_tree()

    def test_empty_iterator_results_in_empty_search(self):
        self.map.set_agents_iterator(iter([]))
        self.map.build_tree()

        found = self.map.search_nearby(
            x=0, y=0, radius=1.0, level=0
        )

        self.assertEqual(found, set())

    # -------------------------------------------------
    # Core behavior
    # -------------------------------------------------

    def test_single_agent_found_same_plane(self):
        agent = MockAgent(pos=(1.0, 1.0), plane=0.0)

        self.map.set_agents_iterator(iter([agent]))
        self.map.build_tree()

        found = self.map.search_nearby(
            x=1.0, y=1.0, radius=0.1, level=0.0
        )

        self.assertEqual(found, {agent})

    def test_agent_not_found_outside_radius(self):
        agent = MockAgent(pos=(5.0, 5.0), plane=0.0)

        self.map.set_agents_iterator(iter([agent]))
        self.map.build_tree()

        found = self.map.search_nearby(
            x=0.0, y=0.0, radius=1.0, level=0.0
        )

        self.assertEqual(found, set())

    def test_multiple_agents_returned(self):
        a1 = MockAgent(pos=(0.0, 0.0), plane=0.0)
        a2 = MockAgent(pos=(0.5, 0.5), plane=0.0)
        a3 = MockAgent(pos=(5.0, 5.0), plane=0.0)

        self.map.set_agents_iterator(iter([a1, a2, a3]))
        self.map.build_tree()

        found = self.map.search_nearby(
            x=0.0, y=0.0, radius=1.0, level=0.0
        )

        self.assertEqual(found, {a1, a2})

    # -------------------------------------------------
    # Plane transition behavior
    # -------------------------------------------------

    def test_agent_visible_across_plane_step(self):
        agent = MockAgent(pos=(1.0, 1.0), plane=1.0)

        self.map.set_agents_iterator(iter([agent]))
        self.map.build_tree()

        found = self.map.search_nearby(
            x=1.0, y=1.0,
            radius=0.2,
            level=1.0 - PLANE_TRANSITION_STEP
        )

        self.assertIn(agent, found)

    def test_agent_not_visible_on_far_plane(self):
        agent = MockAgent(pos=(1.0, 1.0), plane=2.0)

        self.map.set_agents_iterator(iter([agent]))
        self.map.build_tree()

        found = self.map.search_nearby(
            x=1.0, y=1.0,
            radius=0.2,
            level=0.0
        )

        self.assertEqual(found, set())

    # -------------------------------------------------
    # Edge cases
    # -------------------------------------------------

    def test_negative_level_clamped_to_zero(self):
        agent = MockAgent(pos=(0.0, 0.0), plane=0.0)

        self.map.set_agents_iterator(iter([agent]))
        self.map.build_tree()

        found = self.map.search_nearby(
            x=0.0, y=0.0, radius=0.5, level=-5.0
        )

        self.assertEqual(found, {agent})


if __name__ == '__main__':
    unittest.main()