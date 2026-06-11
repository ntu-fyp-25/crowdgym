from crowd_gym.common.poly import BasePolygon
from crowd_gym.env.entity.agent_journey import Journey
from crowd_gym.env.entity.agent_journeys import AgentJourneys
from crowd_gym.env.entity.spawner import Spawner
from crowd_gym.env.environment import CrowdSimEnv
from crowd_gym.env.map.obstacle import BaseObstacle
from crowd_gym.env.map.plane import BasePlane
from crowd_gym.env.map.zone_and_point import ExitZone, GuidePoint, GuideZone, SpawnZone


def make_bottleneck_map_1(env: CrowdSimEnv, spawner: Spawner, journeys: AgentJourneys, prefix: str, count: int, gap_size: float = 1) -> BasePlane:
    
    new_plane = BasePlane(30, 15)
    env.append_plane(new_plane)
    
    #make the 4 walls
    new_plane.add_obstacle(
        BaseObstacle(
            BasePolygon(
                [
                    (0, 0),
                    (0, 1),
                    (30, 1),
                    (30, 0)
                ]
            )
        )
    )
    new_plane.add_obstacle(
        BaseObstacle(
            BasePolygon(
                [
                    (0, 14),
                    (0, 15),
                    (30, 15),
                    (30, 14)
                ]
            )
        )
    )
    new_plane.add_obstacle(
        BaseObstacle(
            BasePolygon(
                [
                    (0, 1),
                    (0, 14),
                    (1, 14),
                    (1, 1)
                ]
            )
        )
    )
    new_plane.add_obstacle(
        BaseObstacle(
            BasePolygon(
                [
                    (29, 1),
                    (29, 14),
                    (30, 14),
                    (30, 1)
                ]
            )
        )
    )

    half_gap_size = gap_size/2

    # add obstacle
    new_plane.add_obstacle(
        BaseObstacle(
            BasePolygon(
                [
                    (15, 0),
                    (17, 0),
                    (17, 7.5 - half_gap_size),
                    (15, 7.5 - half_gap_size),
                ]
            )
        )
    )
    new_plane.add_obstacle(
        BaseObstacle(
            BasePolygon(
                [
                    (15, 7.5 + half_gap_size),
                    (17, 7.5 + half_gap_size),
                    (17, 15),
                    (15, 15)
                ]
            )
        )
    )

    # spawn zones
    spawn_zone0 = SpawnZone(
        name=f"{prefix}_spawn_zone_0",
        poly=BasePolygon(
            [
                (3, 1),
                (3, 14),
                (13, 14),
                (13, 1)
            ]
        )
    )
    new_plane.add_zone(spawn_zone0)

    # exit zones
    exit_zone0 = ExitZone(
        name=f"{prefix}_exit_zone_0",
        poly=BasePolygon(
            [
                (22, 1),
                (22, 14),
                (29, 14),
                (29, 1)
            ]
        ),
        use_center_for_pathing=True
    )
    new_plane.add_zone(exit_zone0)

    # add spawn counts
    spawner.set_spawn_count(
        spawn_zone0.get_name(),
        count
    )

    # add journey
    journey1 = Journey(f"{prefix}_spawn_zone_0", f"{prefix}_exit_zone_0").add_waypoint(f"{prefix}_spawn_zone_0", f"{prefix}_exit_zone_0")
    journeys.add_journey(journey1)
    
    return new_plane

def make_crossflow_map_1(env: CrowdSimEnv, spawner: Spawner, journeys: AgentJourneys, prefix: str, count: int) -> BasePlane:

    HEIGHT = 10
    ZONE_TOP = HEIGHT - 1
    ZONE_BOT = 1
    SPAWN_WIDTH = 10

    new_plane = BasePlane(50, HEIGHT)
    env.append_plane(new_plane)

    new_plane.pathing_resolution = 0.5
    
    # make the 4 walls
    new_plane.add_obstacle(
        BaseObstacle(
            BasePolygon(
                [
                    (1, 0),
                    (1, ZONE_BOT),
                    (49, ZONE_BOT),
                    (49, 0)
                ]
            )
        )
    )
    new_plane.add_obstacle(
        BaseObstacle(
            BasePolygon(
                [
                    (1, ZONE_TOP),
                    (1, HEIGHT),
                    (49, HEIGHT),
                    (49, ZONE_TOP)
                ]
            )
        )
    )

    # spawn zones
    spawn_zone0 = SpawnZone(
        name=f"{prefix}_spawn_zone_0",
        poly=BasePolygon(
            [
                (6, ZONE_BOT),
                (6, ZONE_TOP),
                (6 + SPAWN_WIDTH, ZONE_TOP),
                (6 + SPAWN_WIDTH, ZONE_BOT)
            ]
        )
    )
    new_plane.add_zone(spawn_zone0)
    spawn_zone1 = SpawnZone(
        name=f"{prefix}_spawn_zone_1",
        poly=BasePolygon(
            [
                (44 - SPAWN_WIDTH, ZONE_BOT),
                (44 - SPAWN_WIDTH, ZONE_TOP),
                (44, ZONE_TOP),
                (44, ZONE_BOT)
            ]
        )
    )
    new_plane.add_zone(spawn_zone1)

    # exit zones
    exit_zone0 = ExitZone(
        name=f"{prefix}_exit_zone_0",
        poly=BasePolygon(
            [
                (44, ZONE_BOT),
                (44, ZONE_TOP),
                (49, ZONE_TOP),
                (49, ZONE_BOT)
            ]
        )
    )
    new_plane.add_zone(exit_zone0)
    exit_zone1 = ExitZone(
        name=f"{prefix}_exit_zone_1",
        poly=BasePolygon(
            [
                (1, ZONE_BOT),
                (1, ZONE_TOP),
                (6, ZONE_TOP),
                (6, ZONE_BOT)
            ]
        )
    )
    new_plane.add_zone(exit_zone1)

    # add spawn counts
    spawner.set_spawn_count(
        spawn_zone0.get_name(),
        int(count // 2)
    )
    spawner.set_spawn_count(
        spawn_zone1.get_name(),
        int(count // 2)
    )

    # add journey
    journey1 = Journey(f"{prefix}_spawn_zone_0", f"{prefix}_exit_zone_0").add_waypoint(f"{prefix}_spawn_zone_0", f"{prefix}_exit_zone_0")
    journeys.add_journey(journey1)

    # add journey
    journey2 = Journey(f"{prefix}_spawn_zone_1", f"{prefix}_exit_zone_1").add_waypoint(f"{prefix}_spawn_zone_1", f"{prefix}_exit_zone_1")
    journeys.add_journey(journey2)

    return new_plane

def make_corner_map_1(env: CrowdSimEnv, spawner: Spawner, journeys: AgentJourneys, prefix: str, count: int) -> BasePlane:

    new_plane = BasePlane(30, 30)
    env.append_plane(new_plane)
    
    # make the 4 walls
    new_plane.add_obstacle(
        BaseObstacle(
            BasePolygon(
                [
                    (0, 0),
                    (0, 1),
                    (26, 1),
                    (26, 0)
                ]
            )
        )
    )
    new_plane.add_obstacle(
        BaseObstacle(
            BasePolygon(
                [
                    (0, 10),
                    (0, 11),
                    (15, 11),
                    (15, 10)
                ]
            )
        )
    )
    new_plane.add_obstacle(
        BaseObstacle(
            BasePolygon(
                [
                    (0, 1),
                    (0, 11),
                    (1, 11),
                    (1, 1)
                ]
            )
        )
    )
    new_plane.add_obstacle(
        BaseObstacle(
            BasePolygon(
                [
                    (25, 1),
                    (25, 29),
                    (26, 29),
                    (26, 1)
                ]
            )
        )
    )
    new_plane.add_obstacle(
        BaseObstacle(
            BasePolygon(
                [
                    (15, 10),
                    (15, 29),
                    (16, 29),
                    (16, 10)
                ]
            )
        )
    )

    # spawn zones
    spawn_zone0 = SpawnZone(
        name=f"{prefix}_spawn_zone_0",
        poly=BasePolygon(
            [
                (1, 1),
                (1, 10),
                (10, 10),
                (10, 1)
            ]
        )
    )
    new_plane.add_zone(spawn_zone0)

    # exit zones
    exit_zone0 = ExitZone(
        name=f"{prefix}_exit_zone_0",
        poly=BasePolygon(
            [
                (16, 17),
                (25, 17),
                (25, 26),
                (16, 26)
            ]
        ),
        use_center_for_pathing=True
    )
    new_plane.add_zone(exit_zone0)

    # add spawn counts
    spawner.set_spawn_count(
        spawn_zone0.get_name(),
        count
    )

    # add mid guide
    new_plane.add_zone(
        GuideZone(
            name="mid_1",
            poly=BasePolygon([
                (16.0, 9.0),
                (17.0, 10.0),
                (21.0, 6.0),
                (20.0, 5.0),
            ]),
            use_center_for_pathing=False
        )
    )

    # make directions
    journey1 = Journey(f"{prefix}_spawn_zone_0", f"{prefix}_exit_zone_0")
    journey1.add_waypoint(f"{prefix}_spawn_zone_0", "mid_1")
    journey1.add_waypoint(f"mid_1", f"{prefix}_exit_zone_0")
    journeys.add_journey(journey1)

    return new_plane

# ================================

def make_plane_with_4_exits(
    env: CrowdSimEnv,
    spawner: Spawner,
    journeys: AgentJourneys,
    prefix: str,
    count: int,
    width: float = 15,
    height: float = 15,
    door_sizes = [1, 1, 1, 1],
    num_exits: int = 4,
    add_journeys: bool = False,
):
    T = 1.0      # doorway thickness
    DY = 5.0     # vertical shift
    BUFF = 2     # spawn zone buffer
    SHIFT_X = 3  # shift everything right by this

    new_plane = BasePlane(width + SHIFT_X * 2, height + DY * 2)
    env.append_plane(new_plane)

    # door x positions (25% and 75% of width)
    left_x  = width * 0.25 + SHIFT_X
    right_x = width * 0.75 + SHIFT_X

    # These are the widths of the door
    top_doors = [
        (left_x  - door_sizes[2] / 2, left_x  + door_sizes[2] / 2),
        (right_x - door_sizes[3] / 2, right_x + door_sizes[3] / 2),
    ]
    bottom_doors = [
        (left_x  - door_sizes[0] / 2, left_x  + door_sizes[0] / 2),
        (right_x - door_sizes[1] / 2, right_x + door_sizes[1] / 2),
    ]

    # ---- Bottom wall ----
    new_plane.add_obstacle(BaseObstacle(BasePolygon([
        (SHIFT_X, DY), (SHIFT_X, DY + T),
        (bottom_doors[0][0], DY + T),
        (bottom_doors[0][0], DY),
    ])))

    new_plane.add_obstacle(BaseObstacle(BasePolygon([
        (bottom_doors[0][1], DY),
        (bottom_doors[0][1], DY + T),
        (bottom_doors[1][0], DY + T),
        (bottom_doors[1][0], DY),
    ])))

    new_plane.add_obstacle(BaseObstacle(BasePolygon([
        (bottom_doors[1][1], DY),
        (bottom_doors[1][1], DY + T),
        (width + SHIFT_X, DY + T),
        (width + SHIFT_X, DY),
    ])))

    # ---- Top wall ----
    Y0 = height - T + DY
    Y1 = height + DY

    new_plane.add_obstacle(BaseObstacle(BasePolygon([
        (SHIFT_X, Y0), (SHIFT_X, Y1),
        (top_doors[0][0], Y1),
        (top_doors[0][0], Y0),
    ])))

    new_plane.add_obstacle(BaseObstacle(BasePolygon([
        (top_doors[0][1], Y0),
        (top_doors[0][1], Y1),
        (top_doors[1][0], Y1),
        (top_doors[1][0], Y0),
    ])))

    new_plane.add_obstacle(BaseObstacle(BasePolygon([
        (top_doors[1][1], Y0),
        (top_doors[1][1], Y1),
        (width + SHIFT_X, Y1),
        (width + SHIFT_X, Y0),
    ])))

    # ---- Side walls ----
    new_plane.add_obstacle(BaseObstacle(BasePolygon([
        (SHIFT_X, DY), (SHIFT_X, height + DY),
        (SHIFT_X + 1, height + DY), (SHIFT_X + 1, DY),
    ])))

    new_plane.add_obstacle(BaseObstacle(BasePolygon([
        (width + SHIFT_X - 1, DY),
        (width + SHIFT_X - 1, height + DY),
        (width + SHIFT_X, height + DY),
        (width + SHIFT_X, DY),
    ])))

    # ---- Spawn zone ----
    spawn_zone0 = SpawnZone(
        name=f"{prefix}_spawn_zone_0",
        poly=BasePolygon([
            (BUFF + SHIFT_X, BUFF + DY),
            (BUFF + SHIFT_X, height + DY - BUFF),
            (width - BUFF + SHIFT_X, height + DY - BUFF),
            (width - BUFF + SHIFT_X, BUFF + DY),
        ])
    )
    new_plane.add_zone(spawn_zone0)

    # ---- Exit zones ----
    if num_exits >= 1:
        new_plane.add_zone(ExitZone(
            f"{prefix}_exit_zone_0",
            BasePolygon([
                (bottom_doors[0][0], DY),
                (bottom_doors[0][0], DY - T),
                (bottom_doors[0][1], DY - T),
                (bottom_doors[0][1], DY),
            ])
        ))

    if num_exits >= 2:
        new_plane.add_zone(ExitZone(
            f"{prefix}_exit_zone_1",
            BasePolygon([
                (bottom_doors[1][0], DY),
                (bottom_doors[1][0], DY - T),
                (bottom_doors[1][1], DY - T),
                (bottom_doors[1][1], DY),
            ])
        ))

    if num_exits >= 3:
        new_plane.add_zone(ExitZone(
            f"{prefix}_exit_zone_2",
            BasePolygon([
                (top_doors[0][0], height + DY + T),
                (top_doors[0][0], height + DY),
                (top_doors[0][1], height + DY),
                (top_doors[0][1], height + DY + T),
            ])
        ))

    if num_exits >= 4:
        new_plane.add_zone(ExitZone(
            f"{prefix}_exit_zone_3",
            BasePolygon([
                (top_doors[1][0], height + DY + T),
                (top_doors[1][0], height + DY),
                (top_doors[1][1], height + DY),
                (top_doors[1][1], height + DY + T),
            ])
        ))

    spawner.set_spawn_count(spawn_zone0.get_name(), count)

    if not add_journeys:
        return new_plane

    for i in range(num_exits):
        journeys.add_journey(
            Journey(
                f"{prefix}_spawn_zone_0",
                f"{prefix}_exit_zone_{i}"
            ).add_waypoint(
                f"{prefix}_spawn_zone_0",
                f"{prefix}_exit_zone_{i}"
            )
        )

    return new_plane

def make_plane_alt_exit_sizes(env: CrowdSimEnv, spawner: Spawner, journeys: AgentJourneys, prefix: str, count: int, left_door_sizes = [2, 1], right_doot_sizes = [1, 2]):

    def add_wall_row(
        plane: BasePlane,
        y: float,
        width: float,
        wall_thickness: float,
        gaps: list[tuple[float, float]],
    ):
        """
        gaps: [(center_x, gap_width), ...]
        """

        # sort by x
        gaps = sorted(gaps, key=lambda g: g[0])

        segments = []
        cur_x = 0.0

        for center_x, gap_width in gaps:
            gap_start = center_x - gap_width / 2
            gap_end = center_x + gap_width / 2

            # wall before gap
            if gap_start > cur_x:
                segments.append((cur_x, gap_start))

            cur_x = gap_end

        # final wall
        if cur_x < width:
            segments.append((cur_x, width))

        # create wall obstacles
        for x0, x1 in segments:
            plane.add_obstacle(
                BaseObstacle(
                    BasePolygon(
                        [
                            (x0, y),
                            (x0, y + wall_thickness),
                            (x1, y + wall_thickness),
                            (x1, y),
                        ]
                    )
                )
            )

    # --------------------------------------------

    WIDTH = 25
    HEIGHT = 33

    DOOR_THICKNESS = 0.8
    DOOR_Y_POS = [15, 22]

    LEFT_X = 10
    RIGHT_X = 15

    new_plane = BasePlane(WIDTH + 2, HEIGHT)
    env.append_plane(new_plane)

    for i, y in enumerate(DOOR_Y_POS):
        gaps = [
            (LEFT_X,  left_door_sizes[i]),
            (RIGHT_X, right_doot_sizes[i]),
        ]

        add_wall_row(
            plane=new_plane,
            y=y,
            width=WIDTH,
            wall_thickness=DOOR_THICKNESS,
            gaps=gaps,
        )

    # ---------------------------------------------

    left_lower_pt = GuidePoint(
        "left_lower_pt",
        LEFT_X, DOOR_Y_POS[0] + 1
    )
    new_plane.add_point(left_lower_pt)

    left_upper_pt = GuidePoint(
        "left_upper_pt",
        LEFT_X, DOOR_Y_POS[1] + 1
    )
    new_plane.add_point(left_upper_pt)

    right_lower_pt = GuidePoint(
        "right_lower_pt",
        RIGHT_X, DOOR_Y_POS[0] + 1
    )
    new_plane.add_point(right_lower_pt)

    right_upper_pt = GuidePoint(
        "right_upper_pt",
        RIGHT_X, DOOR_Y_POS[1] + 1
    )
    new_plane.add_point(right_upper_pt)

    # ---------------------------------------------

    # spawn zones
    spawn_zone0 = SpawnZone(
        name=f"{prefix}_spawn_zone_0",
        poly=BasePolygon(
            [
                (7, 1),
                (7, 10),
                (WIDTH-7, 10),
                (WIDTH-7, 1)
            ]
        )
    )
    new_plane.add_zone(spawn_zone0)

    # exit zones
    exit_zone0 = ExitZone(
        name=f"{prefix}_exit_zone_0",
        poly=BasePolygon(
            [
                (1, HEIGHT-1),
                (1, HEIGHT-6),
                (WIDTH-1, HEIGHT-6),
                (WIDTH-1, HEIGHT-1)
            ]
        )
    )
    new_plane.add_zone(exit_zone0)

    # -------------------------------------------

    spawner.set_spawn_count(
        spawn_zone0.get_name(),
        count
    )

    # make journeys
    journey1 = Journey(f"{prefix}_spawn_zone_0", f"{prefix}_exit_zone_0")
    journey2 = Journey(f"{prefix}_spawn_zone_0", f"{prefix}_exit_zone_0")
    journeys.add_journey(journey1)
    journeys.add_journey(journey2)

    # left path
    journey1\
        .add_waypoint(f"{prefix}_spawn_zone_0", "left_lower_pt")\
        .add_waypoint("left_lower_pt", "left_upper_pt")\
        .add_waypoint("left_lower_pt", "right_upper_pt", transition=True, transition_journey_id=journey2.get_journey_id())\
        .add_waypoint("left_upper_pt", f"{prefix}_exit_zone_0")
    
    # right path
    journey2\
        .add_waypoint(f"{prefix}_spawn_zone_0", "right_lower_pt")\
        .add_waypoint("right_lower_pt", "right_upper_pt")\
        .add_waypoint("right_lower_pt", "left_upper_pt", transition=True, transition_journey_id=journey1.get_journey_id())\
        .add_waypoint("right_upper_pt", f"{prefix}_exit_zone_0")

    return new_plane



def make_plane_with_4_exits_new(
    env: CrowdSimEnv,
    spawner: Spawner,
    journeys: AgentJourneys,
    prefix: str,
    count: int,
    width: float = 15,
    height: float = 15,
    door_sizes = [1, 1, 1, 1],  # [bottom, right, top, left]
    num_exits: int = 4,
    add_journeys: bool = False,
):
    T = 1.0      # doorway thickness
    DY = 1.0     # vertical shift
    BUFF = 1
    SHIFT_X = 1

    new_plane = BasePlane(width + SHIFT_X * 2, height + DY * 2)
    env.append_plane(new_plane)

    # --------------------------------------------------
    # Compute center positions for each wall
    #   2
    # 3   1 
    #   0
    # --------------------------------------------------

    center_x = width / 2 + SHIFT_X
    center_y = height / 2 + DY

    bottom_door = (
        center_x - door_sizes[0] / 2,
        center_x + door_sizes[0] / 2
    )

    right_door = (
        center_y - door_sizes[1] / 2,
        center_y + door_sizes[1] / 2
    )

    top_door = (
        center_x - door_sizes[2] / 2,
        center_x + door_sizes[2] / 2
    )

    left_door = (
        center_y - door_sizes[3] / 2,
        center_y + door_sizes[3] / 2
    )

    # ==================================================
    # ----------------- BOTTOM WALL --------------------
    # ==================================================

    new_plane.add_obstacle(BaseObstacle(BasePolygon([
        (SHIFT_X, DY),
        (SHIFT_X, DY + T),
        (bottom_door[0], DY + T),
        (bottom_door[0], DY),
    ])))

    new_plane.add_obstacle(BaseObstacle(BasePolygon([
        (bottom_door[1], DY),
        (bottom_door[1], DY + T),
        (width + SHIFT_X, DY + T),
        (width + SHIFT_X, DY),
    ])))

    # ==================================================
    # ------------------- TOP WALL ---------------------
    # ==================================================

    Y0 = height + DY - T
    Y1 = height + DY

    new_plane.add_obstacle(BaseObstacle(BasePolygon([
        (SHIFT_X, Y0),
        (SHIFT_X, Y1),
        (top_door[0], Y1),
        (top_door[0], Y0),
    ])))

    new_plane.add_obstacle(BaseObstacle(BasePolygon([
        (top_door[1], Y0),
        (top_door[1], Y1),
        (width + SHIFT_X, Y1),
        (width + SHIFT_X, Y0),
    ])))

    # ==================================================
    # ------------------- LEFT WALL --------------------
    # ==================================================

    new_plane.add_obstacle(BaseObstacle(BasePolygon([
        (SHIFT_X, DY),
        (SHIFT_X + T, DY),
        (SHIFT_X + T, left_door[0]),
        (SHIFT_X, left_door[0]),
    ])))

    new_plane.add_obstacle(BaseObstacle(BasePolygon([
        (SHIFT_X, left_door[1]),
        (SHIFT_X + T, left_door[1]),
        (SHIFT_X + T, height + DY),
        (SHIFT_X, height + DY),
    ])))

    # ==================================================
    # ------------------ RIGHT WALL --------------------
    # ==================================================

    X0 = width + SHIFT_X - T
    X1 = width + SHIFT_X

    new_plane.add_obstacle(BaseObstacle(BasePolygon([
        (X0, DY),
        (X1, DY),
        (X1, right_door[0]),
        (X0, right_door[0]),
    ])))

    new_plane.add_obstacle(BaseObstacle(BasePolygon([
        (X0, right_door[1]),
        (X1, right_door[1]),
        (X1, height + DY),
        (X0, height + DY),
    ])))

    # ==================================================
    # ------------------ SPAWN ZONE --------------------
    # ==================================================

    spawn_zone0 = SpawnZone(
        name=f"{prefix}_spawn_zone_0",
        poly=BasePolygon([
            (BUFF + SHIFT_X, BUFF + DY),
            (BUFF + SHIFT_X, height + DY - BUFF),
            (width - BUFF + SHIFT_X, height + DY - BUFF),
            (width - BUFF + SHIFT_X, BUFF + DY),
        ])
    )
    new_plane.add_zone(spawn_zone0)

    # ==================================================
    # ------------------ EXIT ZONES --------------------
    # ==================================================

    if num_exits >= 1:  # bottom
        new_plane.add_zone(ExitZone(
            f"{prefix}_exit_zone_0",
            BasePolygon([
                (bottom_door[0], DY),
                (bottom_door[0], DY - T),
                (bottom_door[1], DY - T),
                (bottom_door[1], DY),
            ])
        ))

    if num_exits >= 2:  # right
        new_plane.add_zone(ExitZone(
            f"{prefix}_exit_zone_1",
            BasePolygon([
                (width + SHIFT_X, right_door[0]),
                (width + SHIFT_X + T, right_door[0]),
                (width + SHIFT_X + T, right_door[1]),
                (width + SHIFT_X, right_door[1]),
            ])
        ))

    if num_exits >= 3:  # top
        new_plane.add_zone(ExitZone(
            f"{prefix}_exit_zone_2",
            BasePolygon([
                (top_door[0], height + DY),
                (top_door[0], height + DY + T),
                (top_door[1], height + DY + T),
                (top_door[1], height + DY),
            ])
        ))

    if num_exits >= 4:  # left
        new_plane.add_zone(ExitZone(
            f"{prefix}_exit_zone_3",
            BasePolygon([
                (SHIFT_X - T, left_door[0]),
                (SHIFT_X, left_door[0]),
                (SHIFT_X, left_door[1]),
                (SHIFT_X - T, left_door[1]),
            ])
        ))

    spawner.set_spawn_count(spawn_zone0.get_name(), count)

    if not add_journeys:
        return new_plane

    for i in range(num_exits):
        journeys.add_journey(
            Journey(
                f"{prefix}_spawn_zone_0",
                f"{prefix}_exit_zone_{i}"
            ).add_waypoint(
                f"{prefix}_spawn_zone_0",
                f"{prefix}_exit_zone_{i}"
            )
        )

    return new_plane