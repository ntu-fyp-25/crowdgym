from enum import Enum
import gc
import pathlib
import random
import time

from crowd_gym.env.entity.agent_journey_director import AgentJourneyDirector
from crowd_gym.env.entity.agent_journeys import AgentJourneys
import jupedsim as jps
import numpy as np

from crowd_gym.env.entity.agent_type import AgentType
from crowd_gym.env.entity.spawner import Spawner
from crowd_gym.env.environment import CrowdSimEnv
from crowd_gym.render.renderer import RendererDefault
from crowd_gym.saving.saving import RunReader, RunSaver, save_folder_create_helper
from crowd_gym.sim_models.collision_free_speed_model_wrapper import CollisionFreeSpeed_SimulationModel
from crowd_gym.sim_models.force_model_wrapper import SocialForce_SimulationModel
from scene_create_helper import make_bottleneck_map_1, make_corner_map_1, make_crossflow_map_1


# ==============================

class SimType(Enum):
    SFM = 0
    CFS = 1

class MapType(Enum):
    BOTTLENECK = 0
    CORNER = 1
    CROSSFLOW = 2

# ======================================

VISUALIZE = False
TEST_SIM = False
JUST_REPLAY = False

RUN_OG_SIM = True
RUN_OTHER_SIM = True

MAX_ITERS = 5000
NUM_AGENTS = 50
RADIUS = 0.3
SPAWN_MIN_DIST = RADIUS*2 + 0.1
DESIRED_SPEED_RANGE = [0.8, 0.8]
FPS = 25
STEP_DT = 1 / FPS
SIM_TYPE = SimType.CFS
MAP_TYPE = MapType.BOTTLENECK
BOTTLENECK_MAP_DOOR_SIZE = 1.0
USE_MULTI_PROCESSING = False
NUM_MULTIPROCESS_WORKER = 4


# ===============================================================
# Create a test env
# ===============================================================
def main():

    # print the sim global configs
    SIM_CONFIG = {
        "MAP_TYPE": MAP_TYPE,
        "JUST_REPLAY": JUST_REPLAY,
        "RUN_OG_SIM": RUN_OG_SIM,
        "MAX_ITERS": MAX_ITERS,
        "NUM_AGENTS": NUM_AGENTS,
        "RADIUS": RADIUS,
        "SPAWN_MIN_DIST": SPAWN_MIN_DIST,
        "DESIRED_SPEED_RANGE": DESIRED_SPEED_RANGE,
        "FPS": FPS,
        "STEP_DT": STEP_DT,
        "SIM_TYPE": SIM_TYPE,
        "USE_MULTI_PROCESSING": USE_MULTI_PROCESSING,
        "NUM_MULTIPROCESS_WORKER": NUM_MULTIPROCESS_WORKER,
    }
    print(SIM_CONFIG)

    # create spawner
    spawner = Spawner()

    spawner.add_agent_type(
        agent_type=AgentType(
            speed=DESIRED_SPEED_RANGE,
            tau=[0.5, 0.5],
            mass=[80, 80],
            radius_side=(RADIUS, RADIUS),
            radius_front=(RADIUS, RADIUS)
        ),
        weight=1
    )

    # create directions object
    journeys = AgentJourneys()
    director = AgentJourneyDirector(journeys)

    # create environment
    env = CrowdSimEnv(
        env_name=f"env_to_jupedsim_{str(MAP_TYPE)}",
        rng_seed=45,
        spawner=spawner,
        agent_journey_director=director,
        max_iterations=MAX_ITERS
    )

    env.set_updates_per_second(FPS)
    spawner.set_spawn_min_distance(SPAWN_MIN_DIST)

    # =========================
    # Create scenario
    # =========================

    if MAP_TYPE == MapType.BOTTLENECK:
        plane = make_bottleneck_map_1(env, spawner, journeys, "plane0", NUM_AGENTS, BOTTLENECK_MAP_DOOR_SIZE)
    
    elif MAP_TYPE == MapType.CROSSFLOW:
        plane = make_crossflow_map_1(env, spawner, journeys, "plane0", NUM_AGENTS)
    
    elif MAP_TYPE == MapType.CORNER:
        plane = make_corner_map_1(env, spawner, journeys, "plane0", NUM_AGENTS)

    # =========================
    # visualize original env
    # =========================

    if VISUALIZE:
        renderer = RendererDefault()
        renderer.visualize(env)
        return

    # =========================
    # Configure Env
    # =========================

    if not JUST_REPLAY:
        # build model
        if SIM_TYPE == SimType.SFM:
            env.set_sim_model(
                SocialForce_SimulationModel()
            )
        elif SIM_TYPE == SimType.CFS:
            env.set_sim_model(
                CollisionFreeSpeed_SimulationModel()
            )

        env.set_use_multiprocessing(USE_MULTI_PROCESSING)
        if env.is_using_sim_multiprocess():
            env.set_number_of_simulation_workers(NUM_MULTIPROCESS_WORKER)
        env.reset()

    # =========================
    # Test Sim
    # =========================
    if TEST_SIM:

        def wrapper():
            done = env.sim_step()

            if done:
                renderer.close_window()

        renderer = RendererDefault()
        renderer.start(env, wrapper)
        return

    # =========================
    # Create save file names
    # =========================

    # create save folder
    SAVE_ROOT = save_folder_create_helper()

    trajectory_file_name = f"env_compare_{str(MAP_TYPE)}_{str(SIM_TYPE)}.sqlite"
    trajectory_file = SAVE_ROOT / trajectory_file_name  # output file
    og_trajectory_file = SAVE_ROOT / f"og_{trajectory_file_name}"

    # =========================
    # Replay files
    # =========================

    def replay():
        RendererDefault.replay(og_trajectory_file, is_jupedsim=False)
        RendererDefault.replay(trajectory_file, is_jupedsim=True)
        RendererDefault.wait_replay()

    if JUST_REPLAY:
        replay()
        return

    # =========================
    # Simulate original env
    # =========================

    if RUN_OG_SIM:
        print("Doing OG simulation")

        saver = RunSaver(env, og_trajectory_file)
        saver.start(str(SIM_TYPE))

        while True:
            done = env.sim_step()
            saver.log()

            if done:
                break

        saver.stop()

        print("OG Simulation done\n\n")

    # ===============================================================
    # Convert for JuPedSim if SFM/CFS
    # ===============================================================

    if RUN_OTHER_SIM:

        walkable_area, spawns, exits = RunReader.convert_env_for_jupedsim(env)

        # ========= create env =========
        # make writer
        trajectory_writer = jps.SqliteTrajectoryWriter(
            output_file=pathlib.Path(trajectory_file),
            every_nth_frame=1,
        )

        # # Collision Free Speed
        if SIM_TYPE == SimType.CFS:
            simulation = jps.Simulation(
                model=jps.CollisionFreeSpeedModel(),
                geometry=walkable_area,
                trajectory_writer=trajectory_writer,
                dt=STEP_DT
            )

        elif SIM_TYPE == SimType.SFM:
            # Social Force Model
            simulation = jps.Simulation(
                model=jps.SocialForceModel(),
                geometry=walkable_area,
                trajectory_writer=trajectory_writer,
                dt=STEP_DT
            )


        for (spawn_name, spawn_area), (exit_name, exit_area) in zip(spawns, exits):
            
            # ========= create spawn positions =========
            pos_in_spawning_area = jps.distributions.distribute_by_number(
                polygon=spawn_area,
                number_of_agents=int(NUM_AGENTS // len(spawns)),
                distance_to_agents=SPAWN_MIN_DIST,
                distance_to_polygon=0.3,
                seed=42,
            )

            # ========= make journey =========
            exit_id = simulation.add_exit_stage(exit_area.exterior.coords[:-1])
            journey = jps.JourneyDescription([exit_id])
            journey_id = simulation.add_journey(journey)

            # ========= add agents =========

            for pos in pos_in_spawning_area:
                desired_speed = random.uniform(*DESIRED_SPEED_RANGE)

                if SIM_TYPE == SimType.CFS:
                    # Collision Free Speed
                    simulation.add_agent(
                        jps.CollisionFreeSpeedModelAgentParameters(
                            journey_id=journey_id,
                            stage_id=exit_id,
                            position=pos,
                            desired_speed=desired_speed,
                            radius=RADIUS,
                        )
                    )

                elif SIM_TYPE == SimType.SFM:
                    # Social Force Model
                    simulation.add_agent(
                        jps.SocialForceModelAgentParameters(
                            journey_id=journey_id,
                            stage_id=exit_id,
                            position=pos,
                            desired_speed=desired_speed,
                            radius=RADIUS,
                        )
                    )
            print(f"Spawned {len(pos_in_spawning_area)} agents for JuPedSim")

        # ===============================================================
        # JuPedSim Simulation
        # ===============================================================

        print("Doing JuPedSim simulation")

        iter = 0
        while simulation.agent_count() > 0 and iter < MAX_ITERS:
            simulation.iterate()
            iter += 1

        # cleanup
        del trajectory_writer
        del simulation
        gc.collect()

        print("JuPedSim simulation Done")

    # ===============================================================
    # Render
    # ===============================================================

    # render
    replay()


if __name__ == "__main__":
    main()
