import ast
from collections import defaultdict
import pathlib
import sqlite3
import atexit
from pathlib import Path

from crowd_gym.env.environment_base import BaseCrowdSimEnv
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import pedpy
import shapely

from crowd_gym.common.poly import BasePolygon
from crowd_gym.common.utils import util_create_bounding_box, utils_ensure_points_ccw
from crowd_gym.env.environment import CrowdSimEnv
from crowd_gym.env.map.obstacle import BaseObstacle
from crowd_gym.env.map.plane import BasePlane
from crowd_gym.env.map.sim_type_enums import SimulationDesireType
from crowd_gym.env.map.zone_and_point import BaseZone, ExitPoint, ExitZone, GuidePoint, GuideZone, SpawnZone, StairZone


def save_folder_create_helper(root_folder: str = "./_run_replays"):
    save_root = pathlib.Path(root_folder)
    save_root.mkdir(parents=True, exist_ok=True)
    return save_root


class RunSaver:
    '''
    This is used to create a replay file to be able to be viewed later on.
    '''

    def __init__(self, env: CrowdSimEnv, savepath: str | Path, commit_threshold: int = 1000):
        self.env = env
        self.set_save_path(savepath)

        # for sync
        self.timestep = 0
        self.commit_threshold = commit_threshold
        self.timesteps_since_commit = 0

    def set_save_path(self, savepath: str | Path):
        '''Helper to set the savepath of the replay file.'''
        path = Path(savepath)

        # create folder if it does not exist
        path.parent.mkdir(parents=True, exist_ok=True)

        self.savepath = path

    @classmethod
    def create_tables(cls, savepath: Path):
        '''
        Helper to create the tables to save the various information of the run.
        '''

        # create SQLIte file
        conn = sqlite3.connect(savepath)
        cursor = conn.cursor()

        # clear tables if it already exists
        cursor.execute("DROP TABLE IF EXISTS cse_timeline")
        cursor.execute("DROP TABLE IF EXISTS cse_despawns")
        cursor.execute("DROP TABLE IF EXISTS cse_planes")
        cursor.execute("DROP TABLE IF EXISTS cse_obstacles")
        cursor.execute("DROP TABLE IF EXISTS cse_zones")
        cursor.execute("DROP TABLE IF EXISTS cse_points")
        cursor.execute("DROP TABLE IF EXISTS cse_metadata")
        cursor.execute("DROP TABLE IF EXISTS cse_agenttypes")
        cursor.execute("DROP TABLE IF EXISTS cse_agents")

        # create table for saving agent states for each timestep
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS cse_timeline (
            trajID INTEGER,
            frame INTEGER,
            posX REAL,
            posY REAL,
            velX REAL,
            velY REAL,
            rotR REAL,
            plane REAL,
            onStair INTEGER
        )
        """)

        # create table for saving when each agent despawns
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS cse_despawns (
            frame INTEGER,
            ids STRING
        )
        """)

        # create table to save plane geometry
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS cse_planes (
            plane INTEGER,
            points STRING
        )
        """)

        # create table to save the obstacles for each plane
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS cse_obstacles (
            plane INTEGER,
            points STRING
        )
        """)

        # create table to save the zones for each plane
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS cse_zones (
            plane INTEGER,
            points STRING,
            type STRING,
            name STRING,
            downwards INTEGER,
            path_use_center INTEGER,
            path_buffer REAL
        )
        """)

        # create table to save the points for each plane
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS cse_points (
            plane INTEGER,
            posX REAL,
            posY REAL,
            radius REAL,
            type STRING,
            name STRING
        )
        """)

        # create table for metadata
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS cse_metadata (
            key STRING,
            value STRING           
        )
        """)

        # create table for agent types
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS cse_agenttypes (
            id INTEGER,
            key STRING,
            value STRING           
        )
        """)

        # create table for agent init variables
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS cse_agents (
            id INTEGER,
            desired_speed REAL,
            radius_side REAL,
            radius_front REAL,
            mass REAL,
            tau REAL
        )
        """)

        conn.commit()
        cursor.execute("BEGIN")

        conn.close()

    def _write_agent_types(self):
        '''Used to write the agent types (schema) used to build the agents.'''

        def write_data(id: int, key: str, value):
            self.cursor.execute(f"""
            INSERT INTO cse_agenttypes (id, key, value)
            VALUES (?, ?, ?)
            """, (id, key, str(value)))

        agent_types = self.env.spawner.get_agent_types()
        for i, (stat, constructor, weight) in enumerate(agent_types):
            write_data(i, "constructor", constructor.__name__)
            write_data(i, "weight", weight)

            for key, value in stat.__dict__.items():
                write_data(i, key, value)

    def _write_agent_data(self):
        '''Used to write the hyperparameters used to create the agents.'''

        def write_data(id: int, desired_speed, radius_side, radius_front, mass, tau):
            self.cursor.execute(f"""
            INSERT INTO cse_agents (id, desired_speed, radius_side, radius_front, mass, tau)
            VALUES (?, ?, ?, ?, ?, ?)
            """, (id, desired_speed, radius_side, radius_front, mass, tau))

        agent_cont = self.env.get_agent_controller()
        agents = agent_cont.get_agents()
        for agent in agents:
            write_data(
                id=int(agent.get_id()),
                desired_speed=float(agent.desired_speed),
                radius_side=float(agent.radius_side),
                radius_front=float(agent.radius_front),
                mass=float(agent.mass),
                tau=float(agent.tau)
            )

    def _write_to_metadata(self, key: str, value):
        '''Helper to write the environmental hyperparameters.'''
        self.cursor.execute(f"""
        INSERT INTO cse_metadata (key, value)
        VALUES (?, ?)
        """, (key, str(value)))

    def _write_metadata(self):
        '''Used to write the environmental hyperparameters.'''
        # For env variables
        for key, value in self.env.__dict__.items():
            # skip private variables
            if key.startswith("_"):
                continue
            # add only the number types
            if isinstance(value, (int, float, bool)):
                self._write_to_metadata(key, value)

        # For the simulation model
        sim_model = self.env.get_sim_model()
        for key, value in sim_model.__dict__.items():
            if isinstance(value, (int, float, bool)):
                self._write_to_metadata(key, value)
            elif isinstance(value, SimulationDesireType):
                self._write_to_metadata(key, value)

    def _write_env_info(self):
        '''
        Used to write the scenario data into the replay file.
        '''

        def write_points(table_name: str, plane_num: int, points: list):
            self.cursor.execute(f"""
            INSERT INTO {table_name} (plane, points)
            VALUES (?, ?)
            """, (plane_num, str(points)))

        planes: list[BasePlane] = self.env.get_planes()

        # go through each plane
        for plane_num, plane in enumerate(planes):
            # save plane geometry
            geometry = plane.get_plane_poly_points()
            write_points("cse_planes", plane_num, geometry)

            # save obstacles
            for obstacle in plane.get_obstacles():
                write_points("cse_obstacles", plane_num, obstacle.get_poly_points())

            # save zones
            for zone in plane.get_zones():

                stair_direction = -1
                if isinstance(zone, StairZone):
                    if zone.is_going_down():
                        stair_direction = 1
                    else:
                        stair_direction = 0

                self.cursor.execute(f"""
                INSERT INTO cse_zones (plane, points, type, name, downwards, path_use_center, path_buffer)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """, 
                    (
                        plane_num, 
                        str(zone.get_poly_points()), 
                        zone.__class__.__name__, 
                        zone.get_name(), 
                        stair_direction, 
                        zone.use_center_for_pathing(), 
                        zone.get_pathing_buffer()
                    )
                )

            # save points
            for point in plane.get_points():
                x, y = point.get_point()
                radius = point.get_radius()
                self.cursor.execute(f"""
                INSERT INTO cse_points (plane, posX, posY, radius, type, name)
                VALUES (?, ?, ?, ?, ?, ?)
                """, (plane_num, x, y, radius, point.__class__.__name__, zone.get_name()))

    def _begin(self):
        '''Helper to start a transaction in replay file.'''
        self.cursor.execute("BEGIN")
    
    def _commit(self):
        '''Helper to commit in replay file.'''
        self.cursor.execute("COMMIT")

    def start(self, simulation_step_name: str = "Undefined"):
        '''
        Start recording the simulation, does all the setup needed.
        Should be called after the env has been reset.
        
        :param simulation_step_name: The type of simulation 
               (eg. social force / collision free speed / rvo2)
        :type simulation_step_name: str
        '''
        # create SQLIte file
        RunSaver.create_tables(self.savepath)

        # get connection and cursor
        self.conn = sqlite3.connect(self.savepath)
        self.cursor = self.conn.cursor()

        # prepare needed vars
        self.agent_cont = self.env.get_agent_controller()

        # write metadata
        self._write_to_metadata("simulation_step_name", simulation_step_name)
        self._write_metadata()
        
        # write env information
        self._write_env_info()

        # write agent types
        self._write_agent_types()

        # write agent init hyperparams
        self._write_agent_data()

        # commit
        self._commit()
        self._begin()

        # log initial positions 
        self.log()

    def log(self):
        '''Pulls information from environment to save to file'''
        
        agents = self.agent_cont.get_agents()
        just_despawned_agents = self.agent_cont.get_agents_just_despawned()

        # Insert simulation data
        for agent in agents:
            self.cursor.execute(
                """
                INSERT INTO cse_timeline (trajID, frame, posX, posY, velX, velY, rotR, plane, onStair)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(agent.given_id),
                    int(self.timestep),
                    float(agent.x),
                    float(agent.y),
                    float(agent.vel_x),
                    float(agent.vel_y),
                    float(agent.rotation_rad),
                    float(agent.plane_number),
                    int(agent.is_on_stair)
                )
            )

        # insert agent despawn data
        if just_despawned_agents:
            removed_ids = [agent.get_id() for agent in just_despawned_agents]
            self.cursor.execute("""
            INSERT INTO cse_despawns (frame, ids)
            VALUES (?, ?)
            """, (self.timestep, str(removed_ids)))

        # check if reached threshold to flush to disk
        if self.timesteps_since_commit >= self.commit_threshold:
            self._commit()
            self._begin()
            self.timesteps_since_commit = 0

        # update time sync variables
        self.timesteps_since_commit += 1
        self.timestep += 1

    def stop(self):
        '''Helper to commit and close connection to replay file.'''
        self.cursor.execute("COMMIT")
        self.conn.close()


class RunReader:
    '''
    This is used to parse the replay file into a simplified
    environment object along with timeline data for the renderer.
    '''

    ZONE_CLASS_REGISTRY = {
        StairZone.__name__: StairZone,
        SpawnZone.__name__: SpawnZone,
        ExitZone.__name__: ExitZone,
        GuideZone.__name__: GuideZone,
    }

    POINT_CLASS_REGISTRY = {
        GuidePoint.__name__: GuidePoint,
        ExitPoint.__name__: ExitPoint,
    }

    def __init__(self, savepath: str):

        path = Path(savepath)

        assert path.exists(), f"File does not exists: {path}"

        self.conn = sqlite3.connect(f"{savepath}")
        self.cursor = self.conn.cursor()
        
        # ensure close on exit
        atexit.register(self.conn.close)

    def read_despawns(self) -> dict[int, list[int]]:
        """Get the data of which agents despawn each frame.

        Returns:
            dict[int, list[int]]: List of agent id that despawns at the respective timesteps.
        """        
        rows = self.cursor.execute("""
            SELECT frame, ids
            FROM cse_despawns
            ORDER BY frame
        """).fetchall()

        despawns: dict[int, list] = dict()

        for frame, ids in rows:
            despawns[frame] = ast.literal_eval(ids)

        return despawns

    def read_env(self) -> BaseCrowdSimEnv:
        '''
        Read the scenario data and make a simplified env object.
        Does not copy environmental settings, env only used for rendering.
        '''
        # Extract plane data
        plane_geom_rows = self.cursor.execute("""
            SELECT plane, points
            FROM cse_planes
            ORDER BY plane
        """).fetchall()

        # recreate env
        env = BaseCrowdSimEnv()

        for plane_num, points_str in plane_geom_rows:
            points = ast.literal_eval(points_str)
            plane = BasePlane(poly=BasePolygon(points))
            env.append_plane(plane)

            # create the obstacles
            obstacles_rows = self.cursor.execute(
                """
                SELECT plane, points
                FROM cse_obstacles
                WHERE plane = ?
                """,
                (plane_num,)
            ).fetchall()
            for _, points_str in obstacles_rows:
                points = ast.literal_eval(points_str)
                plane.add_obstacle(
                    BaseObstacle(
                        BasePolygon(points)
                    )
                )

            # create the zones
            zone_rows = self.cursor.execute(
                """
                SELECT plane, points, type, name, downwards, path_use_center, path_buffer
                FROM cse_zones
                WHERE plane = ?
                """,
                (plane_num,)
            ).fetchall()
            for i, (_, points_str, zone_type, name, downwards, path_use_center, path_buffer) in enumerate(zone_rows):
                # rebuild
                points = ast.literal_eval(points_str)
                zone: BaseZone = RunReader.ZONE_CLASS_REGISTRY[zone_type](
                    name, 
                    BasePolygon(points),
                    bool(path_use_center)
                )
                zone.set_pathing_buffer(path_buffer)

                # add to plane
                plane.add_zone(zone)

                # set direction if applicable
                if isinstance(zone, StairZone):
                    zone.set_direction_down(bool(downwards))

            # create the points
            point_rows = self.cursor.execute(
                """
                SELECT plane, posX, posY, radius, type, name
                FROM cse_points
                WHERE plane = ?
                """,
                (plane_num,)
            ).fetchall()
            for i, (_, posX, posY, radius, point_type, name) in enumerate(point_rows):
                plane.add_point(
                    RunReader.POINT_CLASS_REGISTRY[point_type](
                        name, posX, posY, radius
                    )
                )

        # return
        return env

    def read_agent_data(self) -> dict[int, tuple]:
        """
        Read the hyperparameter data for the agents.
        
        Returns a dict of agent_id -> (desired_speed, radius_side, radius_front, mass, tau)

        Returns:
            dict[int, tuple]: Dictionary of the hyperparameters for each agent id.
        """        
        rows = self.cursor.execute("""
            SELECT id, desired_speed, radius_side, radius_front, mass, tau
            FROM cse_agents
            ORDER BY id
        """).fetchall()

        return {
            id: (desired_speed, radius_side, radius_front, mass, tau) 
            for id, desired_speed, radius_side, radius_front, mass, tau in rows
        }

    def read_all_steps(self) -> defaultdict[int, dict[int, tuple]]:
        """
        Read the timeline positional data.

        Returns a dict of frame number -> dict of (posX, posY, velX, velY, rotR, plane, onStair) by agent_id

        Returns:
            defaultdict[int, dict[int, tuple]]: For each timestep, the state of the different agents.
        """        

        rows = self.cursor.execute("""
            SELECT trajID, frame, posX, posY, velX, velY, rotR, plane, onStair
            FROM cse_timeline
            ORDER BY frame
        """).fetchall()

        frames: defaultdict[int, dict[int, tuple[int | float, ...]]] = defaultdict(dict)

        for traj_id, frame, x, y, velX, velY, rotR, plane, onStair in rows:
            frames[frame][traj_id] = (x, y, velX, velY, rotR, plane, onStair)

        return frames

    def read_meta(self, key: str) -> str | None:
        """Read the metadata (environmental hyperparameter settings).

        Args:
            key (str): The metadata key.

        Returns:
            str | None: The metadata value as str if key and value was found.
        """        
        row = self.cursor.execute("""
            SELECT value
            FROM cse_metadata
            WHERE key = ?
        """, (key,)).fetchone()

        return row[0] if row is not None else None

    @classmethod
    def format_for_pedpy(cls, savepath: str, plane_num: int = 0) -> pedpy.TrajectoryData:
        '''
        Formats the sqlite3 savefile into a TrajectoryData object to be used with pedpy
        '''

        # get connection
        conn = sqlite3.connect(f"{savepath}")
        cursor = conn.cursor()

        # read timeline data
        df = pd.read_sql_query(f"""
            SELECT
                trajID AS id,
                frame AS frame,
                posX AS x,
                posY AS y
            FROM cse_timeline
            WHERE {plane_num - 0.75} <= plane
            AND {plane_num} >= plane
            ORDER BY frame, id
        """, conn)

        # read fps
        row = cursor.execute("""
            SELECT value
            FROM cse_metadata
            WHERE key = ?
        """, ("updates_per_second",)).fetchone()
        fps = row[0] if row is not None else 30

        # close connection
        conn.close()

        # build trajectory
        traj = pedpy.TrajectoryData(
            data=df,
            frame_rate=fps
        )

        return traj

    @classmethod
    def format_from_jupedsim_for_render(cls, savepath: str) -> BaseCrowdSimEnv:
        '''
        Formats the sqlite savefile from juPedSim into a format usable by the renderer.
        
        :param savepath: Path to savefile.
        :type savepath: str
        :return: Returns a env object for the scenario render, and the fps
        :rtype: BaseCrowdSimEnv, int
        '''
        # create output tables
        RunSaver.create_tables(savepath)

        # open connection
        conn = sqlite3.connect(f"{savepath}")

        # ------------------------------------------------------------------
        # Load trajectory data from juPedSim
        # ------------------------------------------------------------------

        df = pd.read_sql_query("""
            SELECT
                frame,
                id,
                pos_x as posX,
                pos_y as posY,
                ori_x,
                ori_y
            FROM trajectory_data
            ORDER BY frame, id
        """, conn)

        # load fps to make dt
        meta = pd.read_sql_query(
            "SELECT value FROM metadata WHERE key = 'fps' LIMIT 1",
            conn
        )

        fps = float(meta.iloc[0]["value"])
        dt = 1.0 / fps

        # ------------------------------------------------------------------
        # Convert orientation vector -> radians
        # ------------------------------------------------------------------
        # angle in world frame
        df["rotR"] = np.arctan2(df["ori_y"], df["ori_x"])

        # ------------------------------------------------------------------
        # Compute velocities (per agent)
        # ------------------------------------------------------------------

        df[["velX", "velY"]] = 0.0

        for _, g in df.groupby("id"):
            idx = g.index

            dx = g["posX"].diff().values
            dy = g["posY"].diff().values

            df.loc[idx, "velX"] = np.divide(dx, dt, out=np.zeros_like(dx), where=dt > 0)
            df.loc[idx, "velY"] = np.divide(dy, dt, out=np.zeros_like(dy), where=dt > 0)

        # ------------------------------------------------------------------
        # Plane (single-plane sim -> default 0)
        # ------------------------------------------------------------------

        df["plane"] = 0.0

        # ------------------------------------------------------------------
        # Write timeline table
        # ------------------------------------------------------------------

        df_out = df[[
            "id", "frame",
            "posX", "posY",
            "velX", "velY",
            "rotR", "plane"
        ]].rename(columns={"id": "trajID"})

        df_out.to_sql(
            "cse_timeline",
            conn,
            if_exists="append",
            index=False
        )

        # ------------------------------------------------------------------
        # Detect despawns
        # ------------------------------------------------------------------
        despawn_rows = []

        frames = sorted(df["frame"].unique())
        prev_ids = set()

        for f in frames:
            curr_ids = set(df[df["frame"] == f]["id"])
            disappeared = prev_ids - curr_ids

            if disappeared:
                despawn_rows.append({
                    "frame": f,
                    "ids": str(sorted(disappeared))
                })

            prev_ids = curr_ids

        if despawn_rows:
            pd.DataFrame(despawn_rows).to_sql(
                "cse_despawns",
                conn,
                if_exists="append",
                index=False
            )

        # ------------------------------------------------------------------
        # Extract geometry
        # ------------------------------------------------------------------

        geom = pd.read_sql_query(
            "SELECT wkt FROM geometry LIMIT 1",
            conn
        )

        if geom.empty:
            raise RuntimeError("geometry table is empty")

        wkt = geom.iloc[0]["wkt"]
        
        # get walkable area and obstacle poly points list
        walkable_bounding_pts, obstacle_pts_list = cls._parse_wkt_polygon(wkt)

        # get the walls around the main walkable
        main_wall_pts_list = cls._make_main_wall(walkable_bounding_pts)

        # ------------------------------------------------------------------
        # Close connection
        # ------------------------------------------------------------------

        conn.commit()
        conn.close()

        # ------------------------------------------------------------------
        # Create env for replay
        # ------------------------------------------------------------------

        # get bounding size
        lower_x, lower_y, upper_x, upper_y = util_create_bounding_box(walkable_bounding_pts)
        width = upper_x
        height = upper_y

        env = BaseCrowdSimEnv()
        plane = BasePlane(hor_size=width, vert_size=height)
        env.append_plane(plane)

        # obstacle bounding the main walkable area
        for obst_poly_pts in main_wall_pts_list:
            plane.add_obstacle(
                BaseObstacle(
                    BasePolygon(
                        obst_poly_pts
                    )
                )
            ) 

        # obstacles within walkable area
        for obst_poly_pts in obstacle_pts_list:
            plane.add_obstacle(
                BaseObstacle(
                    BasePolygon(
                        obst_poly_pts
                    )
                )
            ) 

        return env, fps

    @classmethod
    def _make_main_wall(
        cls, 
        walkable_points: list[tuple[float, float]]
    ) -> list[list[tuple[float, float]]]:
        """
        Helper to invert walkable polygon to generate surrounding wall polygons.

        :param walkable_points: Boundary of walkable area (must form valid polygon)
        :param padding: Extra margin around polygon to form outer boundary
        :return: List of wall polygons (each polygon is list of (x,y))
        """

        # --- ensure polygon is CCW (walkable interior)
        walkable_points = utils_ensure_points_ccw(walkable_points)

        walkable_poly = shapely.Polygon(walkable_points)
        walkable_poly = walkable_poly.buffer(0)

        # --- Debug draw walkable poly ---
        # # Get x and y coordinates
        # x, y = walkable_poly.exterior.xy

        # # Plot
        # plt.figure()
        # plt.plot(x, y, color='blue')
        # plt.fill(x, y, alpha=0.5)
        # plt.axis('equal')
        # plt.show()

        # --- build outer boundary
        lower_x, lower_y, upper_x, upper_y = util_create_bounding_box(walkable_points)
        outer = shapely.Polygon([
            (0, 0),
            (0, upper_y),
            (upper_x, upper_y),
            (upper_x, 0)
        ])

        # --- subtract walkable from outer -> walls
        walls = outer.difference(walkable_poly)

        # --- extract polygons
        wall_polys = []
        if isinstance(walls, shapely.Polygon):
            wall_polys = [walls]
        elif isinstance(walls, shapely.MultiPolygon):
            wall_polys = list(walls.geoms)

        # --- convert to coordinate lists (drop closing duplicate)
        results = []
        for poly in wall_polys:
            coords = list(poly.exterior.coords)

            if not coords:
                continue

            if coords[0] == coords[-1]:
                coords.pop()
            results.append(coords)

        return results

    @classmethod
    def _parse_wkt_polygon(cls, wkt: str):
        """
        To help parse the geometry save format by jupedsim 
        into a walkable area and list of obstacle points within the walkable area. 

        Returns:
            walkable_area: list[tuple[float, float]]
            internal_obstacle_pts: list[list[tuple[float, float]]]
        """
        assert wkt.startswith("POLYGON")

        # strip POLYGON (( ... ))
        body = wkt.replace("POLYGON", "").strip()
        body = body[1:-1]  # remove outer parentheses

        # split rings: "), ("
        rings = body.split("), (")

        def parse_ring(r: str):
            r = r.replace("(", "").replace(")", "")
            pts = []
            for pair in r.split(","):
                x, y = map(float, pair.strip().split())
                pts.append((x, y))
            return pts[:-1]

        walkable_area = parse_ring(rings[0])
        internal_obstacle_pts = [parse_ring(r) for r in rings[1:]]

        return walkable_area, internal_obstacle_pts

    @classmethod
    def convert_env_for_jupedsim(cls, env: BaseCrowdSimEnv):
        '''
        Recreates needed environment objects needed for a jupedsim simulation.
        Only for a single plane environment.
        
        :param env: Environment with only 1 plane to convert to walkable areas for JuPedSim
        :type env: BaseCrowdSimEnv
        
        :return: walkable_area, spawns, exits
        :rtype: shapely.Polygon, list[tuple[str, shapely.Polygon]], list[tuple[str, shapely.Polygon]]
        '''

        assert env.get_plane_count() == 1, f"Conversion for JuPedSim only possible for a 1 plane environment, there are {env.get_plane_count()}"

        plane = env.get_plane(0)

        # get env data
        plane_geom = shapely.Polygon(plane.get_plane_poly_points())
        obstacles = plane.get_obstacles()
        zones = plane.get_zones()

        # make walkable area
        walkable_area = plane_geom
        for obstacle in obstacles:
            walkable_area = walkable_area.difference(
                shapely.Polygon(obstacle.get_poly_points())
            )

        # extract spawn and exits
        spawns: list[tuple[str, shapely.Polygon]] = []
        exits: list[tuple[str, shapely.Polygon]] = []

        for zone in zones:
            if isinstance(zone, ExitZone):
                exits.append(
                    (
                        zone.get_name(),
                        shapely.Polygon(zone.get_poly_points())
                    )
                )

            elif isinstance(zone, SpawnZone):
                spawns.append(
                    (
                        zone.get_name(),
                        shapely.Polygon(zone.get_poly_points())
                    )
                )

        return walkable_area, spawns, exits


