import json
import os
import time

from crowd_gym.env.entity.agent_journey_director import AgentJourneyDirector
from crowd_gym.env.entity.agent_journeys import AgentJourneys
from matplotlib import pyplot as plt
import pandas as pd

from crowd_gym.common.poly import BasePolygon
from crowd_gym.env.entity.agent_type import AgentType
from crowd_gym.env.entity.spawner import Spawner
from crowd_gym.env.environment import CrowdSimEnv
from crowd_gym.env.map.obstacle import BaseObstacle
from crowd_gym.env.map.plane import BasePlane
from crowd_gym.env.map.zone_and_point import ExitZone, SpawnZone
from crowd_gym.env.entity.agent_journey import Journey
from crowd_gym.sim_models.force_model_wrapper import SocialForce_SimulationModel

'''
This is to test the the step times of a simple simulation model at different agent numbers.
'''


def make_large_scenario(
    env: CrowdSimEnv,
    spawner: Spawner,
    journeys: AgentJourneys,
    prefix: str,
    count: int,
    plane_width: float,
    plane_height: float,
):
    SPAWN_ZONE_WIDTH = 45

    # --------------------------------------------------
    # Plane
    # --------------------------------------------------
    plane = BasePlane(plane_width, plane_height)
    env.append_plane(plane)

    # --------------------------------------------------
    # Boundary obstacles (optional but usually helpful)
    # --------------------------------------------------
    wall_thickness = 1

    # Bottom wall
    plane.add_obstacle(
        BaseObstacle(
            BasePolygon([
                (1, 0),
                (plane_width-1, 0),
                (plane_width-1, wall_thickness),
                (1, wall_thickness),
            ])
        )
    )

    # Top wall
    plane.add_obstacle(
        BaseObstacle(
            BasePolygon([
                (2, plane_height - wall_thickness),
                (plane_width-1, plane_height - wall_thickness),
                (plane_width-1, plane_height),
                (2, plane_height),
            ])
        )
    )

    # --------------------------------------------------
    # Spawn zone (left side)
    # --------------------------------------------------
    spawn_zone = SpawnZone(
        name=f"{prefix}_spawn",
        poly=BasePolygon([
            (wall_thickness, wall_thickness),
            (wall_thickness, plane_height - wall_thickness),
            (wall_thickness + SPAWN_ZONE_WIDTH, plane_height - wall_thickness),
            (wall_thickness + SPAWN_ZONE_WIDTH, wall_thickness),
        ])
    )
    plane.add_zone(spawn_zone)
    spawner.set_spawn_count(spawn_zone.get_name(), count)

    # --------------------------------------------------
    # Exit Zone + Journey
    # --------------------------------------------------
    exit_zone = ExitZone(
        name=f"{prefix}_exit",
        poly=BasePolygon([
            (plane_width, wall_thickness),
            (plane_width, plane_height - wall_thickness),
            (plane_width - 5, plane_height - wall_thickness),
            (plane_width - 5, wall_thickness),
        ]),
        use_center_for_pathing=False
    )
    plane.add_zone(exit_zone)

    # make journey
    journey = Journey(spawn_zone.get_name(), exit_zone.get_name())
    journey.add_waypoint(spawn_zone.get_name(), exit_zone.get_name())
    journeys.add_journey(journey)

    return plane

# ==============================================================================================================

RESULTS_FILE = "results/benchmark_results.jsonl"

def test():

    MAX_ITER = int(1e9)

    PLANE_WIDTH = 80    # x axis
    PLANE_HEIGHT = 300  # y axis

    AGENT_RADIUS = 0.3

    UPDATES_PER_SECOND = 25
    SIM_MODEL = SocialForce_SimulationModel()

    PLANE_PREFIX = "plane0"

    # create spawner
    spawner = Spawner(
        min_dist_between=AGENT_RADIUS*2.1
    )

    # create directions object
    journeys = AgentJourneys()
    director = AgentJourneyDirector(journeys)

    # create environment
    env = CrowdSimEnv(
        env_name="high_vol_demo_env",
        rng_seed=42,
        spawner=spawner,
        agent_journey_director=director,
        max_iterations=int(MAX_ITER)
    )

    # set env variables
    env.set_updates_per_second(UPDATES_PER_SECOND)
    env.set_sim_model(SIM_MODEL)

    # add spawn type
    spawner.add_agent_type(
        agent_type=AgentType(
            speed=(0.8, 0.8),
            tau=(0.5, 0.5),
            mass=(80, 80),
            radius_front=(AGENT_RADIUS, AGENT_RADIUS),
            radius_side=(AGENT_RADIUS, AGENT_RADIUS)
        ),
        weight=5
    )
    
    # ===============================
    # make plane
    # ===============================
    plane0 = make_large_scenario(
        env=env,
        spawner=spawner,
        journeys=journeys,
        prefix=PLANE_PREFIX,
        count=0,
        plane_width=PLANE_WIDTH,
        plane_height=PLANE_HEIGHT
    )

    # ==============================================================================
    # Test sim / render
    # ==============================================================================

    # # test render
    # renderer = RendererDefault()
    # renderer.visualize(env)
    # return

    # ===============================
    # Replay only
    # ===============================

    # RendererDefault.replay(save_path, is_jupedsim=False)
    # RendererDefault.wait_replay()
    # return

    # ===============================
    # Test sim with visual
    # ===============================

    # # setup
    # env.set_sim_model(
    #     SocialForce_SimulationModel()
    # )
    # env.set_number_of_pathing_workers(16)
    # # set agent count
    # spawner.set_spawn_count(f"{PLANE_PREFIX}_spawn", 15_000)
    # # reset
    # start = time.time()
    # env.reset()
    # print(f"Reset took: {time.time() - start:.6f}")

    # def wrapper():
    #     done = env.sim_step()

    #     if done:
    #         renderer.close_window()

    #     env.post_sim_step()

    # renderer = RendererDefault()
    # renderer.setup(env)
    # renderer.start(env, wrapper)
    # return

    # ===============================
    # Helpers for saving results
    # ===============================

    def load_completed_runs():
        completed = set()
        if not os.path.exists(RESULTS_FILE):
            return completed

        with open(RESULTS_FILE, "r") as f:
            for line in f:
                entry = json.loads(line)
                key = (
                    entry["agent_count"],
                    entry["worker_count"],
                    entry["use_multiprocessing"]
                )
                completed.add(key)
        return completed

    def append_result(result: dict):
        with open(RESULTS_FILE, "a") as f:
            f.write(json.dumps(result) + "\n")

    # ===============================
    # Simulate
    # ===============================

    STEPS_TO_SAMPLE = 60

    PATH_WORKER_COUNT = 1
    AGENT_COUNTS_TO_TEST = [500, 1000, 5000, 10_000, 15_000]
    NUM_SIM_WORKERS = [1, 4, 8, 16]
    USE_MULTI_FOR_SIM = [False, True, True, True]

    completed_runs = load_completed_runs()

    for agent_count in AGENT_COUNTS_TO_TEST:
        for sim_worker_count, use_multiprocessing in zip(
            NUM_SIM_WORKERS,
            USE_MULTI_FOR_SIM
        ):

            # check if already completed
            config_key = (agent_count, sim_worker_count, use_multiprocessing)
            if config_key in completed_runs:
                print(f"Skipping already completed: {config_key}")
                continue

            # set env params
            env.set_number_of_pathing_workers(PATH_WORKER_COUNT)
            env.set_number_of_simulation_workers(sim_worker_count)
            env.set_use_multiprocessing(use_multiprocessing)

            # set agent count
            spawner.set_spawn_count(f"{PLANE_PREFIX}_spawn", agent_count)

            # reset
            reset_start_time = time.time()
            env.reset(42)
            reset_time = time.time() - reset_start_time
            print(f"Time taken to reset: {reset_time:.2f}s")

            # simulate
            print(f"Simulating with {agent_count} agents using {sim_worker_count} workers. (sim mulit = {use_multiprocessing})")
            
            # init structure to save step times
            step_times = []
            
            try:
                for step_num in range(STEPS_TO_SAMPLE):
                    step_start = time.time()
                    done = env.sim_step()

                    # save step size
                    step_time = time.time() - step_start
                    step_times.append(step_time)

                    if done:
                        break

                # save results
                result = {
                    "agent_count": agent_count,
                    "worker_count": sim_worker_count,
                    "use_multiprocessing": use_multiprocessing,
                    "reset_time": reset_time,
                    "step_times": step_times,
                    "model": str(SIM_MODEL)
                }
                append_result(result)

            except Exception as e:
                print(f"Crash during config {config_key}")
                print(e)

    # ===============================
    # Replay
    # ===============================

    # RendererDefault.replay(REPLAY_SAVE_PATH, is_jupedsim=False)
    # RendererDefault.wait_replay()


def analyse_results(skip_first_n: int = 10):
    """
    Analyse simulation results using pandas.

    For each agent_count, plot step_times over simulation time.
    Each run is labeled in the legend.
    """

    # Load JSONL file
    df = pd.read_json(RESULTS_FILE, lines=True)

    # Group by agent_count
    for agent_count, group in df.groupby("agent_count"):
        plt.figure()

        for idx, (_, row) in enumerate(group.iterrows()):
            step_times = row["step_times"]

            # Skip first N timesteps (warmup removal)
            if skip_first_n > 0:
                step_times = step_times[skip_first_n:]

            label = (
                f"run {idx+1} | workers={row['worker_count']} "
                f"| mp={row['use_multiprocessing']}"
            )

            # Shift x-axis so it starts at 0 after skipping
            plt.plot(range(len(step_times)), step_times, label=label)

        plt.xlabel("Simulation Step (after skip)")
        plt.ylabel("Step Time (seconds)")
        plt.title(f"Step Times Over Time (agent_count={agent_count})")
        plt.legend()
        plt.tight_layout()
        plt.show()


def analyse_reset_times():

    # Load JSONL file
    df = pd.read_json(RESULTS_FILE, lines=True)

    # Sort for consistent plotting
    df = df.sort_values(["agent_count", "worker_count"])

    # =====================================================
    # Reset time vs agent_count
    # =====================================================
    plt.figure()

    grouped = df.groupby(["worker_count", "use_multiprocessing"])

    for (worker_count, use_mp), group in grouped:
        group = group.sort_values("agent_count")

        plt.plot(
            group["agent_count"],
            group["reset_time"],
            marker="o",
            label=f"workers={worker_count} | mp={use_mp}"
        )

    plt.xlabel("Agent Count")
    plt.ylabel("Reset Time (seconds)")
    plt.title("Reset Time vs Agent Count")
    plt.legend(title="Configuration")
    plt.tight_layout()
    plt.show()

    # =====================================================
    # Average reset time per agent_count
    # =====================================================
    avg_df = (
        df.groupby("agent_count")["reset_time"]
        .mean()
        .reset_index()
        .sort_values("agent_count")
    )

    plt.figure()
    plt.plot(
        avg_df["agent_count"],
        avg_df["reset_time"],
        marker="o",
        label="Average Reset Time"
    )

    plt.xlabel("Agent Count")
    plt.ylabel("Average Reset Time (seconds)")
    plt.title("Average Reset Time vs Agent Count")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # test()
    analyse_results()
    analyse_reset_times()