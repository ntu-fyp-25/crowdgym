import json
import time

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from crowd_gym.common.poly import BasePolygon
from crowd_gym.env.entity.agent_type import AgentType
from crowd_gym.env.entity.area_lookup import StaticObjectProximityMap
from crowd_gym.env.entity.spawner import Spawner
from crowd_gym.env.environment import CrowdSimEnv
from crowd_gym.env.map.plane import BasePlane
from crowd_gym.env.map.zone_and_point import SpawnZone
from crowd_gym.learning.observation_interface import BlankObservationBuilder
from crowd_gym.learning.reward_interface import BlankRewardBuilder

'''
This is to test the efficiency of the env.step(action) function
'''

RESULTS_FILE = "results/rl_step_test_results.jsonl"
PLANE_SIZE = 100
AGENT_COUNTS = [5000, 10_000, 15_000, 50_000, 100_000]

def test():

    # create spawner
    spawner = Spawner(min_dist_between=0.1)

    # create env
    env = CrowdSimEnv(
        env_name="test_rl_step_efficiency",
        rng_seed=42,
        agent_journey_director=None,
        spawner=spawner
    )

    # get agent controller
    agent_cont = env.get_agent_controller()

    # create plane
    plane = BasePlane(PLANE_SIZE, PLANE_SIZE)

    # create spawn zone
    spawn_zone = SpawnZone(
        name="spawn",
        poly=BasePolygon([
            (0,0),
            (PLANE_SIZE, 0),
            (PLANE_SIZE, PLANE_SIZE),
            (0, PLANE_SIZE)
        ])
    )
    plane.add_zone(spawn_zone)

    # add agent type
    spawner.add_agent_type(AgentType(
        radius_front=(0.1, 0.1),
        radius_side=(0.1, 0.1)
    ))

    # mock env reset
    env.zone_point_lookup = StaticObjectProximityMap()
    env.obstacle_lookup = StaticObjectProximityMap(False)
    env.set_rl_observation_builder(
        BlankRewardBuilder()
    )
    env.set_rl_reward_builder(
        BlankObservationBuilder()
    )
    
    for agent_count in AGENT_COUNTS:

        print(f"Doing for {agent_count} agents.")

        # reset the agents
        agent_cont.reset(1)
        spawner.reset()

        # add spawn count
        spawner.set_spawn_count("spawn", agent_count)

        # generate agents
        spawner.try_spawn(
            zones={"spawn": (spawn_zone, 0)},
            obstacle_lookup=env.get_obstacle_lookup(),
            agent_controller=agent_cont,
            rng_seed=42
        )

        # check correct number of agents spawned
        if agent_cont.get_cur_agent_count() != agent_count:
            print(f"Failed to create {agent_count} agents, only {agent_cont.get_cur_agent_count()}")
            break

        times = []

        # test
        for i in range(50):

            # create random action array
            action = np.random.rand(agent_count, 3)

            start = time.time()

            env.step(action)

            time_taken = time.time() - start

            times.append(time_taken)

        # prepare record
        record = {
            "agent_count": agent_count,
            "times": times
        }

        # append to JSONL file
        with open(RESULTS_FILE, "a") as f:
            f.write(json.dumps(record) + "\n")

        # report
        print(f"Done with avg of {np.mean(times)}s per step")


def analyze_results():

    # Load JSONL results
    df = pd.read_json(RESULTS_FILE, lines=True)

    # ------------------------------------------
    # Compute mean step time per agent_count
    # ------------------------------------------
    mean_records = []

    for _, row in df.iterrows():
        agent_count = row["agent_count"]
        times = row["times"]

        mean_time = float(np.mean(times))

        mean_records.append({
            "agent_count": agent_count,
            "mean_time": mean_time
        })

    mean_df = (
        pd.DataFrame(mean_records)
        .groupby("agent_count")["mean_time"]
        .mean()
        .reset_index()
        .sort_values("agent_count")
    )

    # ------------------------------------------
    # Plot mean step time vs agent_count
    # ------------------------------------------
    plt.figure()
    plt.plot(
        mean_df["agent_count"],
        mean_df["mean_time"],
        marker="o",
        label="Mean Step Time"
    )

    plt.xlabel("Agent Count")
    plt.ylabel("Mean env.step() Time (seconds)")
    plt.title("Mean Step Time vs Agent Count")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # test()
    analyze_results()