import json
import random
import time

from matplotlib import pyplot as plt
import pandas as pd

from crowd_gym.env.entity.path_planning_dataclasses import PathPlanRequest
from crowd_gym.env.map.path_planner import PathPlanner
from crowd_gym.env.map.plane import BasePlane

'''
This is to test the time needed to path find across different sized scenarios.
'''

RESULTS_FILE = "results/path_creation_test_results.jsonl"

PLANE_SIZES = [50, 100, 250, 500]


def test():

    rng = random.Random(42)

    for plane_size in PLANE_SIZES:
        
        # create plane
        plane0 = BasePlane(plane_size, plane_size)

        # create the path planner
        planner = PathPlanner(False)
        planner.setup([plane0])
        
        # try
        for i in range(10):

            start = time.time()
            
            # create path
            y = 5 + i * 2
            planner.direct(
                request=PathPlanRequest(
                    agent_id=0,
                    start_x=1,
                    start_y=y,
                    goal_x=plane_size - 1,
                    goal_y=y,
                    plane_num=0,
                    to_exit=True
                ),
                rng=rng
            )

            time_taken = time.time() - start

            # prepare record
            record = {
                "iteration": i,
                "plane_size": plane_size,
                "path_creation_time": time_taken
            }

            # append to JSONL file
            with open(RESULTS_FILE, "a") as f:
                f.write(json.dumps(record) + "\n")

            print(f"Plane Size: {plane_size} - Iteration {i}: {time_taken:.6f}s")


def analyze_results():

    # Load JSONL results
    df = pd.read_json(RESULTS_FILE, lines=True)

    # Sort properly
    df = df.sort_values(["plane_size", "iteration"])

    # ==========================================
    # times for different planes
    # ==========================================
    plt.figure()

    for plane_size, group in df.groupby("plane_size"):
        group = group.sort_values("iteration")

        plt.plot(
            group["iteration"],
            group["path_creation_time"],
            marker="o",
            label=f"plane_size={plane_size}"
        )

    plt.xlabel("Iteration")
    plt.ylabel("Path Creation Time (seconds)")
    plt.title("Path Creation Time over Iterations (All Plane Sizes)")
    plt.legend(title="Plane Size")
    plt.tight_layout()
    plt.show()

    # ==========================================
    # Average time vs plane size
    # ==========================================
    avg_df = (
        df.groupby("plane_size")["path_creation_time"]
        .mean()
        .reset_index()
        .sort_values("plane_size")
    )

    plt.figure()
    plt.plot(
        avg_df["plane_size"],
        avg_df["path_creation_time"],
        marker="o",
        label="Average"
    )

    plt.xlabel("Plane Size")
    plt.ylabel("Average Path Creation Time (seconds)")
    plt.title("Average Path Creation Time vs Plane Size")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # test()
    analyze_results()