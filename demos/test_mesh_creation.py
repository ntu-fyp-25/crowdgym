import gc
import json
import time

from crowd_gym.env.map.path_generators import MeshPathGenerator
from matplotlib import pyplot as plt
import pandas as pd

from crowd_gym.common.poly import BasePolygon
from crowd_gym.env.environment_base import BaseCrowdSimEnv
from crowd_gym.env.map.obstacle import BaseObstacle
from crowd_gym.env.map.path_planner import PathPlanner
from crowd_gym.env.map.plane import BasePlane
from crowd_gym.render.renderer import RendererDefault

'''
This is to test the time taken to generate the navigation mesh.
'''

RESULTS_FILE = "results/mesh_generation_test_results.jsonl"

OBSTACLE_SIZE = 5
OBSTACLE_GAP = 5

PLANE_SIZES = [50, 100, 250, 500]


def create_scenario(
    plane_width: float,
    plane_height: float,
    obstacle_size: float,
    obstacle_gap: float
):
    # --------------------------------------------------
    # Plane
    # --------------------------------------------------
    plane = BasePlane(plane_width, plane_height)

    # --------------------------------------------------
    # Grid obstacles
    # --------------------------------------------------
    start_x = 0
    end_x = plane_width

    start_y = 0
    end_y = plane_height

    y = start_y
    while y + obstacle_size < end_y:
        x = start_x

        # add obstacles
        while x + obstacle_size < end_x:
            plane.add_obstacle(
                BaseObstacle(
                    BasePolygon([
                        (x, y),
                        (x + obstacle_size, y),
                        (x + obstacle_size, y + obstacle_size),
                        (x, y + obstacle_size),
                    ])
                )
            )
            x += obstacle_size + obstacle_gap
        
        # increment y
        y += obstacle_size + obstacle_gap

    return plane


def test():

    # ===============================
    # make plane
    # ===============================

    for save in [False, True]:

        for plane_size in PLANE_SIZES:

            plane0 = create_scenario(
                plane_width=plane_size,
                plane_height=plane_size,
                obstacle_size=OBSTACLE_SIZE,
                obstacle_gap=OBSTACLE_GAP
            )
            
            for i in range(3):

                gc.collect()
                
                start = time.time()

                planner = PathPlanner(save)
                planner.setup([plane0])

                time_taken = time.time() - start

                gen: MeshPathGenerator = planner.path_generators[0]
                mesh = gen.nav_mesh
                num_triangles = len(mesh.triangles)

                # prepare record
                record = {
                    "iteration": i,
                    "num_triangles": num_triangles,
                    "plane_size": plane_size,
                    "obstacle_size": OBSTACLE_SIZE,
                    "obstacle_gap": OBSTACLE_GAP,
                    "mesh_generation_time_sec": time_taken,
                    "save": save
                }

                # append to JSONL file
                with open(RESULTS_FILE, "a") as f:
                    f.write(json.dumps(record) + "\n")

                print(f"Plane Size: {plane_size} - Iteration {i}: {time_taken:.6f} sec for {num_triangles} triangles")


def analyze_results():

    # Load JSONL file
    df = pd.read_json(RESULTS_FILE, lines=True)

    # ---------------------------
    # Overall stats
    # ---------------------------
    print("\n=== Overall Mesh Generation Time ===")
    print(df["mesh_generation_time_sec"].describe())

    # ---------------------------
    # Group by plane_size, save, iteration
    # ---------------------------
    grouped = df.groupby(["plane_size", "save", "iteration"])["mesh_generation_time_sec"]
    stats = grouped.agg(["count", "mean", "std", "min", "max"])
    print("\n=== Grouped Statistics (Plane Size + Save + Iteration) ===")
    print(stats)

    # ---------------------------
    # Compare cold (iteration 0) vs warm (iteration 1+)
    # ---------------------------
    cold = df[df["iteration"] == 0]
    warm = df[df["iteration"] > 0]

    cold_mean = cold.groupby(["plane_size", "save"])["mesh_generation_time_sec"].mean().unstack()
    warm_mean = warm.groupby(["plane_size", "save"])["mesh_generation_time_sec"].mean().unstack()

    print("\n=== Cold (Iteration 0) Mean ===")
    print(cold_mean)

    print("\n=== Warm (Iteration 1+) Mean ===")
    print(warm_mean)

    # ---------------------------
    # Compute save overhead for warm runs
    # ---------------------------
    if True in warm_mean.columns and False in warm_mean.columns:
        overhead = warm_mean[True] - warm_mean[False]
        percent_overhead = (overhead / warm_mean[False]) * 100
        print("\n=== Warm Save Overhead (seconds) ===")
        print(overhead)
        print("\n=== Warm Save Overhead (%) ===")
        print(percent_overhead)

    # ---------------------------
    # Plot: Cold vs Warm, Save vs No Save
    # ---------------------------
    plt.figure(figsize=(10, 6))

    for save_mode in [False, True]:
        subset = df[df["save"] == save_mode]
        # Pivot: rows=plane_size, columns=iteration
        pivot = subset.pivot_table(
            index="plane_size",
            columns="iteration",
            values="mesh_generation_time_sec",
            aggfunc="mean"
        )

        for iteration in pivot.columns:
            label = f"{'Save' if save_mode else 'No Save'} - Iter {iteration}"
            plt.plot(pivot.index, pivot[iteration], marker="o", label=label)

    plt.xlabel("Plane Size")
    plt.ylabel("Mesh Generation Time (seconds)")
    plt.title("Mesh Generation Time: Cold vs Warm, Save vs No Save")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def analyze_num_triangles():

    # Load JSONL file
    df = pd.read_json(RESULTS_FILE, lines=True)

    # ---------------------------
    # Check number of triangles per plane size
    # ---------------------------
    grouped = df.groupby("plane_size")["num_triangles"]
    stats = grouped.agg(["min", "max", "mean", "std"])
    print("\n=== Number of Triangles per Plane Size ===")
    print(stats)

    # ---------------------------
    # Confirm consistency (min == max)
    # ---------------------------
    consistent = stats["min"] == stats["max"]
    print("\n=== Consistency Check ===")
    for plane_size, is_consistent in consistent.items():
        status = "Consistent" if is_consistent else "Inconsistent"
        print(f"Plane Size {plane_size}: {status}")

    # ---------------------------
    # Plot number of triangles per plane size
    # ---------------------------
    plt.figure(figsize=(8, 5))
    plt.plot(stats.index, stats["mean"], marker="o")
    plt.xlabel("Plane Size")
    plt.ylabel("Number of Triangles")
    plt.title("Number of Triangles vs Plane Size")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def visualize():
    env = BaseCrowdSimEnv()
    env.append_plane(
        create_scenario(
            plane_width=50,
            plane_height=50,
            obstacle_size=OBSTACLE_SIZE,
            obstacle_gap=OBSTACLE_GAP
        )
    )
    renderer = RendererDefault()
    renderer.visualize(env)


if __name__ == "__main__":
    # visualize()
    # test()
    analyze_results()
    analyze_num_triangles()