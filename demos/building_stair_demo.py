from crowd_gym.common.poly import BasePolygon
from crowd_gym.env.entity.agent_journey import Journey
from crowd_gym.env.entity.agent_journey_director import AgentJourneyDirector
from crowd_gym.env.entity.agent_journeys import AgentJourneys
from crowd_gym.env.entity.agent_type import AgentType
from crowd_gym.env.entity.spawner import Spawner
from crowd_gym.env.environment import CrowdSimEnv
from crowd_gym.env.map.obstacle import BaseObstacle
from crowd_gym.env.map.plane import BasePlane
from crowd_gym.env.map.zone_and_point import ExitZone, GuidePoint, GuideZone, SpawnZone, StairZone
from crowd_gym.render.renderer import RendererDefault
from crowd_gym.saving.saving import RunSaver, save_folder_create_helper
from crowd_gym.sim_models.collision_free_speed_model_wrapper import CollisionFreeSpeed_SimulationModel
from crowd_gym.sim_models.force_model_wrapper import SocialForce_SimulationModel

'''
This is to demo the agents moving through a multi story building.
'''

# ==============================================================================================================
# CONFIG
# ==============================================================================================================

W, H = 20.0, 20.0              # plane size (change this freely)
WALL_T = 1.0                   # outer wall thickness
GUIDE_RADIUS = 1.35
WALL_BUFFER_SIZE = 0.3
USE_CENTER_FOR_PATH = True
STAIR_WALL_THICKNESS = 0.2
T = STAIR_WALL_THICKNESS
BASE_TOP = 30.0
SPAWN_COUNT_PER_PLANE = 25

REPLAY_ONLY = True
SIM_AND_RENDER = False
VISUALIZE_ONLY = False
# else is sim then replay

# print what sim is doing
if SIM_AND_RENDER:
    print("Mode: Simulating through renderer")
elif REPLAY_ONLY:
    print("Mode: Replaying previously ran simulation")
else:
    print("Mode: Simulating then replaying")

# ==============================================================================================================
# Helpers
# ==============================================================================================================

def tx(x):
    return x

def ty(y):
    return H - (BASE_TOP - y)

def make_plane(env: CrowdSimEnv, spawner: Spawner, journeys: AgentJourneys, prefix: str, count: int):

    new_plane = BasePlane(W, H)
    new_plane.pathing_wall_buffer_size = WALL_BUFFER_SIZE
    env.append_plane(new_plane)

    # =========================
    # HELPERS
    # =========================

    def make_poly(x, y, r):
        return BasePolygon([
            (x - r, y - r),
            (x + r, y - r),
            (x + r, y + r),
            (x - r, y + r),
        ])

    # =========================
    # OUTER WALLS (relative)
    # =========================

    walls = [
        # bottom
        [(0, 0), (0, WALL_T), (W, WALL_T), (W, 0)],
        # top
        [(0, H - WALL_T), (0, H), (W, H), (W, H - WALL_T)],
        # left
        [(0, WALL_T), (0, H - WALL_T), (WALL_T, H - WALL_T), (WALL_T, WALL_T)],
        # right
        [(W - WALL_T, WALL_T), (W - WALL_T, H - WALL_T), (W, H), (W, WALL_T)],
    ]

    for wall in walls:
        new_plane.add_obstacle(BaseObstacle(BasePolygon(wall)))

    # =========================
    # SPAWN ZONE
    # =========================

    spawn_zone1 = SpawnZone(
        name=f"{prefix}_spawn_zone_0",
        poly=BasePolygon([
            (WALL_T, WALL_T),
            (WALL_T, 0.4 * H),
            (W - WALL_T, 0.4 * H),
            (W - WALL_T, WALL_T),
        ])
    )
    new_plane.add_zone(spawn_zone1)

    # =========================
    # SPAWN COUNT
    # =========================

    spawner.set_spawn_count(
        spawn_zone1.get_name(),
        count
    )

    # =========================
    # STAIR GUIDE POSITIONS
    # =========================
    # Layout:
    # 0   2
    # 1   3

    # Anchor near top-left interior
    base_x = WALL_T + 1.5
    base_y_top = H - WALL_T - 1.5
    base_y_bottom = base_y_top - 6.5   # vertical spacing

    # horizontal spacing between columns
    dx = 3.0 + T / 2

    guide_positions = [
        (base_x, base_y_top),             # 0
        (base_x, base_y_bottom),          # 1
        (base_x + dx, base_y_top),        # 2
        (base_x + dx, base_y_bottom),     # 3
    ]

    for i, (gx, gy) in enumerate(guide_positions):
        zone = GuideZone(
            name=f"{prefix}_guide_{i}",
            poly=make_poly(gx, gy, GUIDE_RADIUS),
            use_center_for_pathing=USE_CENTER_FOR_PATH
        )
        new_plane.add_zone(zone)

    return new_plane

def make_building_scenario_1(env: CrowdSimEnv, spawner: Spawner, journeys: AgentJourneys):

    # ===============================
    # make planes
    # Set agent counts here
    # ===============================

    plane0 = make_plane(env, spawner, journeys, "plane0", count=0)
    plane1 = make_plane(env, spawner, journeys, "plane1", count=SPAWN_COUNT_PER_PLANE)
    plane2 = make_plane(env, spawner, journeys, "plane2", count=SPAWN_COUNT_PER_PLANE)

    # ===============================
    # PLANE 0 STAIRS
    # ===============================

    plane0.add_obstacle(BaseObstacle(BasePolygon([
        (tx(4), ty(22)),
        (tx(4+T), ty(22)),
        (tx(4+T), ty(26)),
        (tx(4), ty(26)),
    ])))

    plane0.add_obstacle(BaseObstacle(BasePolygon([
        (tx(4), ty(26+T)),
        (tx(4), ty(26)),
        (tx(7+T), ty(26)),
        (tx(7+T), ty(26+T)),
    ])))

    plane0.add_obstacle(BaseObstacle(BasePolygon([
        (tx(7), ty(29)),
        (tx(7+T), ty(29)),
        (tx(7+T), ty(26)),
        (tx(7), ty(26)),
    ])))

    stair_zone_0_up = StairZone(
        name="plane0_stair_zone_up",
        poly=BasePolygon([
            (tx(1), ty(22)),
            (tx(1), ty(26)),
            (tx(4), ty(26)),
            (tx(4), ty(22)),
        ]),
        going_down=False
    )
    plane0.add_zone(stair_zone_0_up)


    # ===============================
    # PLANE 1 STAIRS
    # ===============================

    plane1.add_obstacle(BaseObstacle(BasePolygon([
        (tx(4), ty(22)),
        (tx(4+T), ty(22)),
        (tx(4+T), ty(26)),
        (tx(4), ty(26)),
    ])))

    plane1.add_obstacle(BaseObstacle(BasePolygon([
        (tx(7), ty(29)),
        (tx(7+T), ty(29)),
        (tx(7+T), ty(22)),
        (tx(7), ty(22)),
    ])))

    stair_zone_1 = StairZone(
        name="plane1_stair_zone",
        poly=BasePolygon([
            (tx(4+T), ty(22)),
            (tx(4+T), ty(26)),
            (tx(7), ty(26)),
            (tx(7), ty(22)),
        ]),
        going_down=True
    )
    plane1.add_zone(stair_zone_1)

    stair_zone_1_up = StairZone(
        name="plane1_stair_zone_up",
        poly=BasePolygon([
            (tx(1), ty(22)),
            (tx(1), ty(26)),
            (tx(4), ty(26)),
            (tx(4), ty(22)),
        ]),
        going_down=False
    )
    plane1.add_zone(stair_zone_1_up)

    # ===============================
    # PLANE 2 STAIRS
    # ===============================

    plane2.add_obstacle(BaseObstacle(BasePolygon([
        (tx(4), ty(22)),
        (tx(4+T), ty(22)),
        (tx(4+T), ty(26)),
        (tx(4), ty(26)),
    ])))

    plane2.add_obstacle(BaseObstacle(BasePolygon([
        (tx(1), ty(22)),
        (tx(4), ty(22)),
        (tx(4), ty(22+T)),
        (tx(1), ty(22+T)),
    ])))

    plane2.add_obstacle(BaseObstacle(BasePolygon([
        (tx(7), ty(29)),
        (tx(7+T), ty(29)),
        (tx(7+T), ty(22)),
        (tx(7), ty(22)),
    ])))

    stair_zone_2 = StairZone(
        name="plane2_stair_zone",
        poly=BasePolygon([
            (tx(4+T), ty(22)),
            (tx(4+T), ty(26)),
            (tx(7), ty(26)),
            (tx(7), ty(22)),
        ]),
        going_down=True
    )
    plane2.add_zone(stair_zone_2)


    # ===============================
    # EXIT ZONE
    # ===============================

    exit_zone_0 = ExitZone(
        name="plane0_exit_zone",
        poly=BasePolygon([
            (WALL_T, WALL_T),
            (WALL_T, 0.4 * H),
            (W - WALL_T, 0.4 * H),
            (W - WALL_T, WALL_T),
        ])
    )
    plane0.add_zone(exit_zone_0)

# ==============================================================================================================
# Simulation
# ==============================================================================================================

def main():

    # ===============================
    # Configure
    # ===============================

    # sim_model = SocialForce_SimulationModel()
    sim_model = CollisionFreeSpeed_SimulationModel()

    SAVE_ROOT = save_folder_create_helper()
    save_name = f"building_stair_demo_{str(sim_model)}.sqlite"
    save_path = SAVE_ROOT / save_name

    def replay():
        RendererDefault.replay(save_path, is_jupedsim=False)
        RendererDefault.wait_replay()

    # ===============================
    # Create scenario
    # ===============================

    # create spawner
    spawner = Spawner()

    # create directions object
    journeys = AgentJourneys()
    director = AgentJourneyDirector(journeys)

    # create environment
    env = CrowdSimEnv(
        env_name="building_stair_demo_env",
        rng_seed=42,
        spawner=spawner,
        agent_journey_director=director
    )

    # set sim model
    env.set_sim_model(sim_model)
   
    # add spawn type
    spawner.add_agent_type(
        agent_type=AgentType()
    )

    # build scenario
    make_building_scenario_1(env, spawner, journeys)

    # ===============================
    # Make journeys
    # 0 2
    # 1 3
    # ===============================

    def add_path_for_plane_2(journey: Journey, cur_waypoint: str):
        journey.add_waypoint(cur_waypoint, "plane2_guide_3")
        journey.add_waypoint("plane2_guide_3", "plane2_guide_2")
        journey.add_waypoint("plane2_guide_2", "plane1_guide_0")
        journey.add_waypoint("plane1_guide_0", "plane1_guide_1")

    def add_path_for_plane_1(journey: Journey, cur_waypoint: str):
        journey.add_waypoint(cur_waypoint, "plane1_guide_3")
        journey.add_waypoint("plane1_guide_3", "plane1_guide_2")
        journey.add_waypoint("plane1_guide_2", "plane0_guide_0")
        journey.add_waypoint("plane0_guide_0", "plane0_guide_1")

    def add_path_for_plane_0(journey: Journey, cur_waypoint: str):
        journey.add_waypoint(cur_waypoint, "plane0_exit_zone")

    # =========

    journey_plane2 = Journey("plane2_spawn_zone_0", "plane0_exit_zone")
    journeys.add_journey(journey_plane2)
    add_path_for_plane_2(journey_plane2, "plane2_spawn_zone_0")
    add_path_for_plane_1(journey_plane2, "plane1_guide_1")
    add_path_for_plane_0(journey_plane2, "plane0_guide_1")
    
    journey_plane1 = Journey("plane1_spawn_zone_0", "plane0_exit_zone")
    journeys.add_journey(journey_plane1)
    add_path_for_plane_1(journey_plane1, "plane1_spawn_zone_0")
    add_path_for_plane_0(journey_plane1, "plane0_guide_1")

    journey_plane0 = Journey("plane0_spawn_zone_0", "plane0_exit_zone")
    journeys.add_journey(journey_plane0)
    add_path_for_plane_0(journey_plane0, "plane0_spawn_zone_0")

    # ==============================================================================
    # Replay only
    # ==============================================================================

    if REPLAY_ONLY:
        replay()
        return

    # ==============================================================================
    # Test sim / render
    # ==============================================================================

    # test render
    if VISUALIZE_ONLY:
        renderer = RendererDefault()
        renderer.visualize(env, journeys)
        return

    # ===============================
    # Rendering while Simulating
    # ===============================

    if SIM_AND_RENDER:
        # reset
        env.reset()

        def wrapper():
            # to simulate environment
            done = env.sim_step()       

            # check if simulation done
            if done:
                renderer.close_window()
            
        # start renderer
        renderer = RendererDefault()
        renderer.start(env, wrapper)
        return

    # ===============================
    # Simulate
    # ===============================

    env.reset(42)

    print("Simulating")

    # create saver
    saver = RunSaver(env, save_path)
    saver.start(str(sim_model))

    # simulate
    while True:
        done = env.sim_step()   # simulate env

        # log the step
        saver.log()

        # check if done
        if done:
            break

    saver.stop()

    print(f"Done by iter {env.get_current_iter()}")

    # ===============================
    # Replay
    # ===============================
    replay()


if __name__ == "__main__":
    main()
