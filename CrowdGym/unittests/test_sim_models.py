import unittest

from crowd_gym.env.entity.agent import BaseAgent
from crowd_gym.env.environment_base import BaseCrowdSimEnv
from crowd_gym.env.map.zone_and_point import ExitZone, SpawnZone
from crowd_gym.sim_models.collision_free_speed_model_wrapper import collision_free_speed_calc_helper
from crowd_gym.sim_models.force_model_wrapper import social_force_calc_helper
from crowd_gym.common.poly import BasePolygon
from crowd_gym.env.map.obstacle import BaseObstacle
from crowd_gym.env.map.plane import BasePlane
from crowd_gym.saving.saving import RunReader

import numpy as np
import jupedsim as jps

STEP_DT: float = 1 / 25
AGENT_RADIUS = 0.3
DESIRED_SPEED = 0.8
LIMIT_VEL = True

REL_TOL = 1e-6
ABS_TOL = 4e-2


'''
Note, as i cannot control pathing in JPS, it is expected the movement direction is slightly diverged.
The relative difference is very small but the abs difference can be abit bigger.
Visual inspection does not show much change.
'''


def make_wall(center, length=0.2, thickness=0.02):
    x, y = center
    return [
        (x - length/2, y - thickness/2),
        (x + length/2, y - thickness/2),
        (x + length/2, y + thickness/2),
        (x - length/2, y + thickness/2),
    ]

def create_scene(
    agent_a_pos: tuple[float, float],
    agent_b_pos: tuple[float, float],
    wall_points: list[tuple[float,float]],
    sim_type: str,   # "SFM" | "CFS"
):
    agent_positions = [agent_a_pos, agent_b_pos]

    # make the scene
    env = BaseCrowdSimEnv()
    plane = BasePlane(hor_size=30, vert_size=30)
    env.append_plane(plane)
    plane.add_zone(SpawnZone("spawn", BasePolygon([
        (0,0), (0,0.1), (0.1,0.1), (0.1,0)
    ])))
    plane.add_zone(ExitZone("exit", BasePolygon([
        (0,0), (0,0.1), (0.1,0.1), (0.1,0)
    ])))

    # add wall
    close_by_walls = []
    if wall_points is not None:
        wall = BaseObstacle(BasePolygon(wall_points))
        plane.add_obstacle(wall)
        close_by_walls = [wall]
    
    # convert for jupedsim
    walkable_area, spawns, exits = RunReader.convert_env_for_jupedsim(env)

    simulation: jps.Simulation = None
    # create JPS simulation env
    if sim_type == "CFS":
        # make sim env
        simulation = jps.Simulation(
            model=jps.CollisionFreeSpeedModel(),
            geometry=walkable_area,
            dt=STEP_DT
        )

        # add agents
        for (spawn_name, spawn_area), (exit_name, exit_area) in zip(spawns, exits):
            # make journey
            exit_id = simulation.add_exit_stage(exit_area.exterior.coords[:-1])
            journey = jps.JourneyDescription([exit_id])
            journey_id = simulation.add_journey(journey)

            for pos in agent_positions:
                simulation.add_agent(
                    jps.CollisionFreeSpeedModelAgentParameters(
                        journey_id=journey_id,
                        stage_id=exit_id,
                        position=pos,
                        desired_speed=DESIRED_SPEED,
                        radius=AGENT_RADIUS,
                    )
                )
            break

    else:
        # Social Force Model
        simulation = jps.Simulation(
            model=jps.SocialForceModel(),
            geometry=walkable_area,
            dt=STEP_DT
        )

        # add agents
        for (spawn_name, spawn_area), (exit_name, exit_area) in zip(spawns, exits):
            # make journey
            exit_id = simulation.add_exit_stage(exit_area.exterior.coords[:-1])
            journey = jps.JourneyDescription([exit_id])
            journey_id = simulation.add_journey(journey)

            for pos in agent_positions:
                simulation.add_agent(
                    jps.SocialForceModelAgentParameters(
                        journey_id=journey_id,
                        stage_id=exit_id,
                        position=pos,
                        desired_speed=DESIRED_SPEED,
                        radius=AGENT_RADIUS,
                    )
                )
            break

    # format into lists for project sims
    agent_a = BaseAgent(
        given_id=0,
        mem=np.zeros(BaseAgent.MEM_SIZE),
        pos=np.array(agent_a_pos),
        spawn_place="spawn",
        plane_num=0.0,
        desired_speed=DESIRED_SPEED,
        tau=0.5,
        mass=80.0,
        radius_front=AGENT_RADIUS,
        radius_side=AGENT_RADIUS
    )

    agent_b = BaseAgent(
        given_id=1,
        mem=np.zeros(BaseAgent.MEM_SIZE),
        pos=np.array(agent_b_pos),
        spawn_place="spawn",
        plane_num=0.0,
        desired_speed=DESIRED_SPEED,
        tau=0.5,
        mass=80.0
    )

    return simulation, agent_a, agent_b, close_by_walls


class TestSimModels(unittest.TestCase):

    # ======================================
    # Helper
    # ======================================

    def sim_cfs(
        self, 
        simulation: jps.Simulation, 
        agent_a: BaseAgent, 
        agent_b: BaseAgent, 
        close_by_walls: list[BaseObstacle],
    ):
        # --- simulate 1 step for JPS ---
        simulation.iterate()

        # extract new positions
        jps_a = next(simulation.agents())
        jps_a_pos = np.asarray(jps_a.position)

        # --- simulate using project CFS method ---
        agent_a.goal_pos = np.zeros(2)
        desired_dir = agent_a.get_desired_direction()

        new_vel = collision_free_speed_calc_helper(
            agent=agent_a,
            desired_dir=desired_dir,
            close_by_agents=[agent_b],
            close_by_walls=close_by_walls,
            agent_repulsion_strength=8.0,
            agent_repulsion_range=0.1,
            obstacle_repulsion_strength=5.0,
            obstacle_repulsion_range=0.02,
            timegap=1.0,
            noise_amt=0.0
        )

        agent_a.update_from_velocity(
            new_vel=new_vel,
            dt=STEP_DT,
            limit_vel=LIMIT_VEL
        )

        # --- assertion ---
        np.testing.assert_allclose(
            agent_a.pos,
            jps_a_pos,
            rtol=REL_TOL,
            atol=ABS_TOL
        )

    def sim_sfm(
        self, 
        simulation: jps.Simulation, 
        agent_a: BaseAgent, 
        agent_b: BaseAgent, 
        close_by_walls: list[BaseObstacle],
    ):
        # --- simulate 1 step for JPS ---
        simulation.iterate()

        # extract new positions
        jps_a = next(simulation.agents())
        jps_a_pos = np.asarray(jps_a.position)

        # --- simulate using project SFM method ---
        agent_a.goal_pos = np.zeros(2)
        force = agent_a.get_desired_force()

        force += social_force_calc_helper(
            agent=agent_a,
            other_agents=[agent_b],
            obstacles=close_by_walls,
            agent_force = 2000.0,
            agent_force_decay = 0.08,
            wall_force = 2000.0,
            wall_force_decay = 0.08,
            body_force = 120_000,
            friction = 240_000
        )

        agent_a.update_from_force(
            force=force,
            dt=STEP_DT,
            limit_vel=LIMIT_VEL
        )

        # --- assertion ---
        np.testing.assert_allclose(
            agent_a.pos,
            jps_a_pos,
            rtol=REL_TOL,
            atol=ABS_TOL
        )

    # -------------------------
    # 1. Basic cases
    # -------------------------
    def test_basic_cases(self):
        cases = [
            ((1, 1), (3, 3), None),
            ((5, 1), (5, 2), None),
        ]

        for a_pos, b_pos, wall in cases:
            simulation, agent_a, agent_b, close_by_walls = create_scene(
                agent_a_pos=a_pos,
                agent_b_pos=b_pos,
                wall_points=wall,
                sim_type="CFS"
            )
            self.sim_cfs(simulation, agent_a, agent_b, close_by_walls)

            simulation, agent_a, agent_b, close_by_walls = create_scene(
                agent_a_pos=a_pos,
                agent_b_pos=b_pos,
                wall_points=wall,
                sim_type="SFM"
            )
            self.sim_sfm(simulation, agent_a, agent_b, close_by_walls)

    # -------------------------
    # 2. Agent interactions (VALID ONLY)
    # -------------------------
    def test_agent_interactions(self):
        cases = [
            ((1, 1), (1.8, 1.8), None),   # far
            ((1, 1), (1.6, 1.6), None),   # safe (> 0.6)
            ((1, 1), (1.61, 1.0), None),  # just outside contact
            ((1, 1), (1.7, 1.0), None),   # mild interaction
        ]

        for a_pos, b_pos, wall in cases:
            simulation, agent_a, agent_b, close_by_walls = create_scene(
                agent_a_pos=a_pos,
                agent_b_pos=b_pos,
                wall_points=wall,
                sim_type="CFS"
            )
            self.sim_cfs(simulation, agent_a, agent_b, close_by_walls)

            simulation, agent_a, agent_b, close_by_walls = create_scene(
                agent_a_pos=a_pos,
                agent_b_pos=b_pos,
                wall_points=wall,
                sim_type="SFM"
            )
            self.sim_sfm(simulation, agent_a, agent_b, close_by_walls)

    # -------------------------
    # 3. Wall interactions (VALID ONLY)
    # -------------------------
    def test_wall_interactions(self):
        cases = [
            ((1, 1), (5, 5), make_wall((3, 3))),      # far
            ((1, 1), (5, 5), make_wall((1.8, 1.0))),  # safe
            ((1, 1), (5, 5), make_wall((1.7, 1.0))),  # closer
            ((1, 1), (5, 5), make_wall((1.65, 1.0))), # near boundary (>0.3)
        ]

        for a_pos, b_pos, wall in cases:
            simulation, agent_a, agent_b, close_by_walls = create_scene(
                agent_a_pos=a_pos,
                agent_b_pos=b_pos,
                wall_points=wall,
                sim_type="CFS"
            )
            self.sim_cfs(simulation, agent_a, agent_b, close_by_walls)

            simulation, agent_a, agent_b, close_by_walls = create_scene(
                agent_a_pos=a_pos,
                agent_b_pos=b_pos,
                wall_points=wall,
                sim_type="SFM"
            )
            self.sim_sfm(simulation, agent_a, agent_b, close_by_walls)

    # -------------------------
    # 4. Combined interactions (VALID ONLY)
    # -------------------------

    def test_combined_interactions(self):
        cases = [
            ((1, 1), (1.7, 1.0), make_wall((0.5, 1.0))),    # Agent A: (1,1) → moving toward (0,0), Agent B: slightly to the right, Wall: to the left
            ((1, 1), (1.65, 1.3), make_wall((0.5, 0.5))),   # Agent B: diagonal (top-right), Wall: diagonal (bottom-left), Goal: also bottom-left
            ((2, 1), (2.7, 1.0), make_wall((1.4, 1.0))),    # Everything is aligned horizontally, Agent B: right, Wall: left, Goal: left
            ((1, 1), (1.61, 1.0), make_wall((0.39, 1.0)))   # Agent B → to the right, Wall → to the left, just slightly not touching agent nor wall
        ]

        for a_pos, b_pos, wall in cases:
            simulation, agent_a, agent_b, close_by_walls = create_scene(
                agent_a_pos=a_pos,
                agent_b_pos=b_pos,
                wall_points=wall,
                sim_type="CFS"
            )
            self.sim_cfs(simulation, agent_a, agent_b, close_by_walls)

            simulation, agent_a, agent_b, close_by_walls = create_scene(
                agent_a_pos=a_pos,
                agent_b_pos=b_pos,
                wall_points=wall,
                sim_type="SFM"
            )
            self.sim_sfm(simulation, agent_a, agent_b, close_by_walls)


if __name__ == '__main__':
    unittest.main()