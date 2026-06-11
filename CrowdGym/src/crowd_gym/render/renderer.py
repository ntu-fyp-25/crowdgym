from collections import defaultdict
import colorsys
import hashlib
import math
from pathlib import Path
import subprocess
import sys
import numpy as np

import pyglet
from pyglet import shapes
from pyglet.window import key
from typing import Callable

import tkinter as tk
from tkinter import ttk

from crowd_gym.common.utils import util_make_fixed_rays
from crowd_gym.env.entity.agent import BaseAgent
from crowd_gym.env.entity.agent_controller import AgentController
from crowd_gym.common.plane_utils import resolve_plane_number
from crowd_gym.env.environment import CrowdSimEnv
from crowd_gym.common.poly import BasePolygon
from crowd_gym.env.map.zone_and_point import ExitPoint, ExitZone, GuidePoint, GuideZone, SpawnZone, StairZone
from crowd_gym.saving.saving import RunReader
from crowd_gym.render import render_colors
from crowd_gym.render.render_colors import AgentColorMeaning
from crowd_gym.render.render_elements import RenderAgent
from crowd_gym.env.entity.agent_journeys import AgentJourneys
from crowd_gym.env.environment_base import BaseCrowdSimEnv
from crowd_gym.render.renderer_config import PATH_LINE_THICKNESS, RENDERER_STARTING_SCALE


class RendererDefault:
    '''
    Scales up by 20 times.\
    Model 1f = 1 meter, render will make Npx as 1 meter (default is 20)
    '''
    
    RENDER_SHIFT_STEP = 10                          # for translation of map
    render_processes: list[subprocess.Popen] = []   # to hold the subprocess handlers in the main process

    def __init__(
        self, 
        window_width: int = 1280, 
        window_height: int = 780
    ):
        
        # visual scaling
        self.ZOOM_MAX = 50
        self.ZOOM_MIN = 0.1
        self.ZOOM_STEP = 0.5

        # replay speed
        self.replay_step_size = 1

        # built in scene variables
        self.RENDER_UPSCALE: float = RENDERER_STARTING_SCALE    # pixels per 1m (1.0f) in simulator
        # self.STEP_SIZE: float = 1/30                          # step size for env
        self.RENDER_STEP_SIZE: float = 1/30                     # time per refresh

        # window
        self.window = pyglet.window.Window(window_width, window_height, caption="unnamed")
        self.batch = pyglet.graphics.Batch()

        # render groups
        self.background_group = pyglet.graphics.Group(0)    # For the plane
        self.zone_group = pyglet.graphics.Group(1)          # For zones and points
        self.obstacle_group = pyglet.graphics.Group(2)      # For obstacles
        self.agent_group = pyglet.graphics.Group(3)         # For agents
        self.overlay_group = pyglet.graphics.Group(4)       # To display over everything

        # container to hold the render objects
        self.obstacles: list[pyglet.shapes.ShapeBase] = []
        self.zones: list[pyglet.shapes.ShapeBase] = []
        self.points: list[pyglet.shapes.ShapeBase] = []
        self.render_agents: dict[int, RenderAgent] = dict()
        self._env_simulating: CrowdSimEnv = None

        # for path lines (replay)
        self._paths_segment_points_per_plane = defaultdict(list)
        self._all_path_segment_lines = []
        self._is_draw_all_paths = False

        # on screen text
        TEXT_X_BUFFER = 10
        TEXT_Y_BUFFER = 20
        FONT_SIZE = 16

        self.step_num_text = pyglet.text.Label("", x=TEXT_X_BUFFER, y=TEXT_Y_BUFFER * 2, font_size=FONT_SIZE, batch=self.batch, group=self.overlay_group)
        self.render_info_text = pyglet.text.Label("", x=TEXT_X_BUFFER, y=TEXT_Y_BUFFER, font_size=FONT_SIZE, batch=self.batch, group=self.overlay_group)
        self.key_info_text = pyglet.text.Label("", x=TEXT_X_BUFFER, y=window_height - TEXT_Y_BUFFER, font_size=FONT_SIZE, batch=self.batch, group=self.overlay_group)

        # ==========================
        # ===== Scene Controls =====
        # ==========================

        self._RAN_APP = False   # to prevent running renderer twice on same process

        self.DISPLAY_MOUSE_POS_ON_CLICK = True  # whether to print map coords on mouse click
        self.DISPLAY_DIR_LINE = True            # whether to draw direction line for each agent

        self.DRAW_PATH = True       # whether to draw path for selected agent
        self.DRAW_RAYCAST = False   # whether to draw raycasts for selected agent

        # for plane change
        self.ACTION_COOLDOWN = 10           # cooldown amount per keyboard action
        self._action_cooldown_counter = 0   # cooldown counter

        # for selecting agent
        self.selected_agent: BaseAgent = None
        self.selected_agent_render: RenderAgent = None
        self.path_line = []         # to hold the path line for selected agent
        self.raycast_lines = []     # to hold raycast lines for selected agent

        # agent segment count
        self.AGENT_SEGMENT_COUNT = 8    # number of segments to make up agent body (oval) render

        # for coloring
        self.color_meaning: AgentColorMeaning = AgentColorMeaning.LEVEL

        # Create the keyboard keypress handler
        self.key_handler = key.KeyStateHandler()
        self.window.push_handlers(self.key_handler)

        # for pausing
        self._is_paused: bool = True

        # reset variables for control over render
        self.reset_control_variables()

        # setup HMI
        self._setup_mouse_keyboard_interaction()

    # ==================================================
    # keyboard and mouse setup
    # ==================================================

    def _setup_mouse_keyboard_interaction(self):
        """
        Used to setup the keyboard and mouse buttons.
        """        

        def _action_cooldown():
            self._action_cooldown_counter = self.ACTION_COOLDOWN

        def handle_translation():
            # translate scene
            if self.key_handler[key.LEFT]:
                self.offset_x = RendererDefault.RENDER_SHIFT_STEP
            if self.key_handler[key.RIGHT]:
                self.offset_x = -RendererDefault.RENDER_SHIFT_STEP
            if self.key_handler[key.UP]:
                self.offset_y = -RendererDefault.RENDER_SHIFT_STEP
            if self.key_handler[key.DOWN]:
                self.offset_y = RendererDefault.RENDER_SHIFT_STEP

            if self.offset_x == 0 and self.offset_y == 0:
                return

            # update with transition
            self.window.view = self.window.view.translate((self.offset_x, self.offset_y))
            self.total_offset_x -= self.offset_x
            self.total_offset_y -= self.offset_y

            # move text
            self.move_text(-self.offset_x, -self.offset_y)

            # reset the amount to translate
            self.offset_x = self.offset_y = 0

        def handle_zoom():
            # zoom
            if self.key_handler[key.Z]:
                self.RENDER_UPSCALE = min(self.RENDER_UPSCALE + self.ZOOM_STEP, self.ZOOM_MAX)
                self._clear_scene()

            if self.key_handler[key.X]:
                self.RENDER_UPSCALE = max(self.ZOOM_MIN, self.RENDER_UPSCALE - self.ZOOM_STEP)
                self._clear_scene()

        def handle_plane_change():
            # change plane
            if not self._action_cooldown_counter:
                if self.key_handler[key.PAGEUP]:
                    self.plane_num = min(self._max_plane_num, self.plane_num + 1)
                    self._clear_scene()
                    _action_cooldown()
                    self.update_render_state_text()
                if self.key_handler[key.PAGEDOWN]:
                    self.plane_num = max(0, self.plane_num - 1)
                    self._clear_scene()
                    _action_cooldown()
                    self.update_render_state_text()

        def handle_color_meaning_change():
            if not self._action_cooldown_counter:
                if self.key_handler[key.C]:
                    color_meaning_idx = (self.color_meaning.value + 1) % len(AgentColorMeaning)
                    self.color_meaning = AgentColorMeaning(color_meaning_idx)
                    _action_cooldown()
                    self.update_render_state_text()

        def handle_pause():
            if not self._action_cooldown_counter:
                if self.key_handler[key.P]:
                    self.toggle_pause()
                    self.update_render_state_text()
                    _action_cooldown()

        def handle_replay_scroll():
            if self.key_handler[key.A]:
                self._replay_frame_num = max(0, self._replay_frame_num - self.replay_step_size)
            elif self.key_handler[key.S]:
                self._replay_frame_num += self.replay_step_size
                self._replay_forward_skip_count += self.replay_step_size
            elif self.key_handler[key.R]:
                self._replay_frame_num = 0

        def handle_refresh():
            if not self._action_cooldown_counter:
                if self.key_handler[key.F5]:
                    self._clear_scene()
                    _action_cooldown()

        def handle_move_back_to_origin():
            if not self._action_cooldown_counter:
                if self.key_handler[key.F6]:
                    _action_cooldown()
                    self.window.view = self.window.view.translate((self.total_offset_x, self.total_offset_y))
                    self.move_text(-self.total_offset_x, -self.total_offset_y)
                    self.total_offset_x = 0
                    self.total_offset_y = 0

        def handle_draw_all_paths():
            if not self._action_cooldown_counter:
                if self.key_handler[key.L]:
                    self._is_draw_all_paths = not self._is_draw_all_paths
                    _action_cooldown()
                    self._draw_all_path_lines()

        def handle_help_popup():
            if not self._action_cooldown_counter:
                if self.key_handler[key.F1]:
                    self._pop_up_help()
                    _action_cooldown()

        def handle_replay_speed():
            if not self._action_cooldown_counter:
                if self.key_handler[key.EQUAL] or self.key_handler[key.NUM_ADD]:
                    self.replay_step_size += 1
                    _action_cooldown()
                    self.update_render_state_text()

                elif self.key_handler[key.MINUS] or self.key_handler[key.NUM_SUBTRACT]:
                    self.replay_step_size = max(1, self.replay_step_size - 1)
                    _action_cooldown()
                    self.update_render_state_text()

        @self.window.event
        def on_draw():
            # clear for new frame
            self.window.clear()

            handle_translation()

            handle_zoom()

            handle_plane_change()

            handle_color_meaning_change()

            handle_pause()

            handle_replay_scroll()

            handle_refresh()

            handle_move_back_to_origin()

            handle_draw_all_paths()

            handle_help_popup()

            handle_replay_speed()

            # draw the scene
            self.batch.draw()

            # update action cooldown
            if self._action_cooldown_counter:
                self._action_cooldown_counter -= 1

        @self.window.event
        def on_mouse_press(x, y, button, modifiers):
            
            x_with_offset = x + self.total_offset_x
            y_with_offset = y + self.total_offset_y
        
            # print map position if needed
            if self.DISPLAY_MOUSE_POS_ON_CLICK:
                map_x = x_with_offset / self.RENDER_UPSCALE
                map_y = y_with_offset / self.RENDER_UPSCALE
                self.set_key_info_text(f"Mouse pressed at ({map_x:.2f}, {map_y:.2f}), button={button}")
                # x, y are the coordinates in window space
                # scaled down to actual map space

            # select an agent
            selected_new_agent = False
            for agent_id, render_agent in self.render_agents.items():

                pos = render_agent.get_pos()
                dist_agent_to_mouse = math.sqrt((pos[0] - x_with_offset)**2 + (pos[1] - y_with_offset)**2)

                if dist_agent_to_mouse <= render_agent.get_circle_radius() * self.RENDER_UPSCALE:
                    self.selected_agent_render = render_agent
                    selected_new_agent = True

                    # show what agent was selected
                    self.set_key_info_text(f"Selected Agent {agent_id}")
                    break
            
            # if no new agent selected, deselected instead
            if not selected_new_agent:  
                self.selected_agent_render = None
                self.path_line.clear()

    # ==================================================
    # Setters and Getters
    # ==================================================

    def set_render_fps(self, fps: int):
        '''Used to set the frames per second of the render.'''
        assert fps > 0
        self.RENDER_STEP_SIZE = 1 / fps

    # ==================================================
    # Helpers
    # ==================================================

    def _pop_up_help(self):
        root = tk.Tk()
        root.title("Simulation Controls")

        root.geometry("600x400")
        root.resizable(False, False)

        title = ttk.Label(root, text="Keyboard / Mouse Controls", font=("Arial", 14, "bold"))
        title.pack(pady=10)

        columns = ("Input", "Function")

        tree = ttk.Treeview(root, columns=columns, show="headings")
        tree.heading("Input", text="Input")
        tree.heading("Function", text="Function")

        tree.column("Input", width=150, anchor="center")
        tree.column("Function", width=420, anchor="w")

        controls = [
            ("Arrow Keys", "Translate the environment render in the direction of arrow key input"),
            ("Z / X", "Zoom in / Zoom out"),
            ("A / S", "Previous / Next replay frame (Replay only)"),
            ("- / +", "replay speed down / up (Replay only)"),
            ("P", "Pause / Unpause the simulation or replay"),
            ("R", "Go to first frame in replay (Replay only)"),
            ("L", "Draw path lines for all agents (Replay only)"),
            ("Page Up / Page Down", "Go to plane above / below"),
            ("Mouse click", "Get position in simulation space."),
            ("F5", "Refresh render"),
            ("F6", "Reset render translation to starting position"),
        ]

        for input_key, desc in controls:
            tree.insert("", tk.END, values=(input_key, desc))

        tree.pack(expand=True, fill="both", padx=20, pady=10)

        close_button = ttk.Button(root, text="Close", command=root.destroy)
        close_button.pack(pady=10)

        root.mainloop()

    def is_paused(self):
        '''Check whether the render is to be paused.'''
        return self._is_paused

    def toggle_pause(self):
        '''Toggle between render pause / unpause.'''
        self._is_paused = not self._is_paused

    def move_text(self, dx: int, dy: int):
        '''Helper to move the text overlay.'''
        self.render_info_text.x += dx
        self.render_info_text.y += dy

        self.key_info_text.x += dx
        self.key_info_text.y += dy

        self.step_num_text.x += dx
        self.step_num_text.y += dy

    def set_render_info_text(self, text: str):
        '''To set the render information.'''
        self.render_info_text.text = text

    def set_key_info_text(self, text: str):
        '''
        Set the text for the key information (eg. click position / agent state).
        This is mainly for dynamic text to for feedback from interacting with the environment through renderer.
        '''
        self.key_info_text.text = text

    def set_step_num_text(self, iter_num: int):
        '''
        Set the current iter number for the text overlay.
        '''
        self.step_num_text.text = f"Step: {iter_num}"

    def update_render_state_text(self):
        '''
        Helper to update the text overlay for scene information.
        '''
        self.set_render_info_text(
            f"Plane: {self.plane_num} - Agent Color Meaning: {str(self.color_meaning).split(".")[1]} - {"Paused" if self.is_paused() else "Upaused"} - {self.replay_step_size}x"
        )

    # ==================================================
    # Control
    # ==================================================

    def close_window(self):
        '''Used to close the renderer window.'''
        self.window.close()
        pyglet.app.exit()

    def caption_window(self, caption: str):
        '''Used to set the window title.'''
        self.window.set_caption(f"{caption} | F1 for controls")

    def setup(self, env: BaseCrowdSimEnv):
        '''Used to setup the renderer'''
        self._env_simulating = env
        self.reset_control_variables()
        self._plane_count = env.get_plane_count()
        self._max_plane_num = max(0, self._plane_count - 1)

    def reset_control_variables(self):
        '''To reset render control variables'''
        # for control over render
        self.need_update_plane = True
        self.offset_x = 0           # how much offset to translate view by
        self.offset_y = 0
        self.total_offset_x = 0     # how much offset has been given to view
        self.total_offset_y = 0

        self.plane_num = 0
        self._replay_frame_num = 0
        self._replay_frame_num_max = 0
        self._replay_forward_skip_count = 0

        self._is_paused = True

        self._clear_scene()

    def _schedule(self, fn):
        '''Used to set the looping function to control the rendering.'''
        
        if self._RAN_APP:
            raise Exception("Renderer can only be started once per process!")

        self._RAN_APP = True
        pyglet.clock.schedule_interval(fn, self.RENDER_STEP_SIZE)
        pyglet.app.run()

    # ==========================================================
    # Simulation Render
    # ==========================================================

    def start(self, env: CrowdSimEnv, step_fn: Callable[[None], bool], save_callback: Callable[[None], None] = None):
        '''
        To render the envirnment while it is being simulated.
        Must have called env.reset() manually.
        Will automatically close the renderer window when the simulation ends.

        :param env: The gym environment to render.
        :type env: CrowdSimEnv

        :param step_fn: The simulation step callable, returns True when done to close app.
        :type step_fn: Callable[[None], bool]

        :param save_callback: Optional, a callback to a RunSaver to save the simulation.
        :type save_callback: Callable[[None], None]
        '''
        # run setup
        self.setup(env)

        # set window caption
        self.caption_window(env.env_name)
    
        # get needed
        agent_cont = env.get_agent_controller()

        # print current render state
        self.update_render_state_text()

        # wrapper to process the dt before using for simulation
        def main_func_call(dt):
            # run a simulation step if not paused
            if not self.is_paused():
                if step_fn():
                    print("Simulation done, exiting")
                    pyglet.clock.unschedule(main_func_call)
                    self.close_window()
                    return
            
            # draw
            self._update_scene(env)
            self._update_agents(agent_cont)
            self.set_step_num_text(env.get_current_iter())

            # write to save file via callback
            if save_callback != None:
                save_callback()

        self._schedule(main_func_call)

    # ==========================================================
    # Visualization
    # ==========================================================

    def visualize(self, env: BaseCrowdSimEnv, journeys: AgentJourneys = None):
        '''Used to just visualize the scenario, does not draw or call agents to move'''

        # ==================================================
        # For visualization of the routes
        # ==================================================

        # to store
        _route_segments_by_plane = defaultdict(list)
        _route_segment_lines = list()
        _route_color_cache: dict[int, list[int, int, int, int]] = dict()

        # create lines for journeys if wanted
        if journeys is not None:
            # extract the zones and points
            env._extract_zones_and_points()

            seen_routes = list()

            # for each journey 
            for journey in journeys.get_journeys():
                for (start, end, direction, transition, transition_journey_id) in journey.iterate_through_segments():

                    # check not already created
                    key = (start, end)
                    if key in seen_routes:
                        continue
                    seen_routes.append(key)

                    # get objs
                    start_obj, start_plane_num = env.get_zone_point_object(start)
                    end_obj, end_plane_num = env.get_zone_point_object(end)

                    # get center pt tuples
                    start_pt = start_obj.get_center_point()
                    end_pt = end_obj.get_center_point()

                    # segment
                    seg = (start_pt, end_pt, journey.get_journey_id(), start_plane_num != end_plane_num)

                    # store segment points
                    _route_segments_by_plane[end_plane_num].append(seg)

        def _get_route_color(journey_id: str) -> list[int, int, int, int]:
            cached = _route_color_cache.get(journey_id)
            if cached is not None:
                return cached.copy()

            # --- stable hash ---
            digest = hashlib.sha1(journey_id.encode("utf-8")).digest()

            # convert first bytes into hue (0–1)
            hue = int.from_bytes(digest[:2], "big") / 65535.0

            # optional: vary saturation slightly so similar hues still differ
            sat = 0.65 + (digest[2] / 255.0) * 0.25
            val = 0.85 + (digest[3] / 255.0) * 0.15

            r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
            color = [int(r*255), int(g*255), int(b*255), 255]   # RGBA

            _route_color_cache[journey_id] = color
            return color.copy()

        # function to draw the route lines
        def _draw_route_lines():
            _route_segment_lines.clear()

            segments = _route_segments_by_plane.get(self.plane_num)
            if segments is None:
                return
            
            for seg in segments:
                (x_i, y_i), (x_j, y_j), journey_id, across_plane = seg

                x1 = (x_i) * self.RENDER_UPSCALE
                y1 = (y_i) * self.RENDER_UPSCALE
                x2 = (x_j) * self.RENDER_UPSCALE
                y2 = (y_j) * self.RENDER_UPSCALE

                color = _get_route_color(journey_id)

                if across_plane:
                    color[-1] = 135

                _route_segment_lines.append(
                    shapes.Line(x1, y1, x2, y2, thickness=3, color=color, batch=self.batch, group=self.overlay_group)
                )

        # scene update function to be scheduled
        def _visualize_loop(dt):
            self._update_scene(env)
            _draw_route_lines()

        self.caption_window("Visualizing")

        # setup and start visualizing
        self.setup(env)
        self.update_render_state_text()
        self._schedule(_visualize_loop)

    # ==========================================================
    # Replay
    # ==========================================================

    @classmethod
    def replay(
        cls,
        file_path: str, 
        is_jupedsim: bool = False,
        default_radius: float = 0.3,
        window_width: int = 1280,
        window_height: int = 780
    ):
        '''
        Starts a subprocess to replay the simulation file
        
        :param filename: Path to file to replay
        :type filename: str
        :param is_jupedsim: Whether the file is from JuPedSim
        :type is_jupedsim: bool
        :param default_radius: The default radius to use if not defined in savefile
        :type default_radius: float
        '''
        
        replay_script = Path(__file__).resolve().parent / "replay.py"

        p = subprocess.Popen([
            sys.executable,
            str(replay_script),
            file_path,
            str(int(is_jupedsim)),
            str(default_radius),
            str(window_width),
            str(window_height)
        ])

        cls.render_processes.append(p)

    @classmethod
    def wait_replay(cls):
        '''
        To be used on the main process to wait for all the replays on the 
        subproceses to close before allowing continue execution on main process.
        '''
        for p in cls.render_processes:
            p.wait()
        cls.render_processes.clear()

    def _replay(
        self, 
        file_path: str, 
        is_jupedsim: bool,
        default_radius: float
    ):
        '''
        A helper function to replay a savefile on a subprocess.
        To be used in the subprocess to control the replay.
        
        :param self: Description
        :param filename: The path to the save file to replay.
        :type filename: str
        :param is_jupedsim: Whether the file is from JuPedSim.
        :type is_jupedsim: bool
        :param default_radius: The default radius to draw each agent as a circle.
        :type default_radius: float
        '''

        def get_despawn_list(despawn_timeline: dict) -> list[int]:

            # get the despawns for the few frames
            despawns = []
            for i in range(self.replay_step_size + self._replay_forward_skip_count):
                j = self._replay_frame_num - i  # the frame number before and at current
                despawns_at_j = despawn_timeline.get(j, [])
                despawns.extend(despawns_at_j)
            
            # clear skip frame count
            self._replay_forward_skip_count = 0

            return despawns

        def update_to_frame(replay_frames: dict[int, dict], despawn_timeline: dict, agent_data: dict):

            # get the frame
            frame = replay_frames.get(self._replay_frame_num, None)

            # get despawn list
            despawn_list = get_despawn_list(despawn_timeline)
            
            # no more frames, exit
            if frame is None:
                return True

            for agent_id, (x, y, velX, velY, rotR, plane_num, on_stair) in frame.items():
                
                # get the data of the agent
                # else default
                data = agent_data.get(agent_id, None)
                if data:
                    desired_speed, radius_side, radius_front, mass, tau = data
                else:
                    radius_side = default_radius
                    radius_front = default_radius

                # update the render agent
                self._update_agent_helper(
                    agent_id=agent_id,
                    newX=x,
                    newY=y,
                    vel=(velX, velY),
                    newRot=rotR,
                    plane_num=plane_num,
                    radius_side=radius_side,
                    radius_front=radius_front,
                    removed_agent_ids=despawn_list
                )

                # print states if it is selected
                if self.selected_agent_render and self.selected_agent_render.get_id() == agent_id and data is not None:
                    vel = np.asarray([velX, velY])
                    speed = np.linalg.norm(vel)

                    self.set_key_info_text(
                        f"{self._replay_frame_num}: id={agent_id}, "
                        f"dspd={desired_speed}, spd={speed:.2f}, "
                        f"str={int(on_stair)}, pnum={plane_num}"
                    )

            return False
            
        # =================================================================

        self.caption_window(file_path)

        # get the reader
        replay_reader = RunReader(file_path)

        # convert if needed
        if is_jupedsim:
            env, fps = RunReader.format_from_jupedsim_for_render(file_path)
        else:
            env = replay_reader.read_env()
            fps = replay_reader.read_meta("updates_per_second")

        # set renderer fps
        self.set_render_fps(fps)

        # read data
        replay_reader = RunReader(file_path)
        despawn_timeline = replay_reader.read_despawns()    # to know when to remove agents from render
        replay_frames = replay_reader.read_all_steps()      # gets all frame data
        agent_data = replay_reader.read_agent_data()

        # build the paths for each plane
        self._create_path_lines(replay_frames)

        # create the function to schedule
        def _replay_loop(dt):

            # update visual
            done = update_to_frame(replay_frames, despawn_timeline, agent_data)
            self._update_scene(env)
            self.set_step_num_text(self._replay_frame_num)

            # check if done
            if done:
                self._is_paused = True
                self._replay_frame_num = self._replay_frame_num_max

            # increment frame number
            if not self.is_paused() and not done:
                self._replay_frame_num += self.replay_step_size

        # setup renderer
        self.setup(env)
        self.update_render_state_text()

        # overwrite the max frame num
        self._replay_frame_num_max = len(replay_frames) - 1

        # schedule function of how to render
        self._schedule(_replay_loop)

    # ==========================================================
    # Helper
    # ==========================================================

    def _create_path_lines(self, replay_frames: dict[int, dict[int, tuple[int | float, ...]]]):
        '''
        Helper function used to create the path lines.
        This is for replay file.
        '''
        self._paths_segment_points_per_plane.clear()
        num_frames = len(replay_frames)
        for frame_num_i in range(num_frames - 1):
            frame_num_j = frame_num_i + 1

            # get frame data
            frame_i = replay_frames.get(frame_num_i)
            frame_j = replay_frames.get(frame_num_j)

            # go through the agents and make segment
            for agent_id, (x_j, y_j, velX_j, velY_j, rotR_j, plane_j, onStair_j) in frame_j.items():
                frame_i_data = frame_i.get(agent_id, None)
                assert frame_i_data is not None
                (x_i, y_i, velX_i, velY_i, rotR_i, plane_i, onStair_i) = frame_i_data

                plane_num = resolve_plane_number(plane_i)

                seg = ((x_i, y_i), (x_j, y_j))
                self._paths_segment_points_per_plane[plane_num].append(seg)

    def _draw_all_path_lines(self):
        '''
        Helper function to draw the path lines created from _create_path_lines().
        '''
        self._all_path_segment_lines.clear()

        if not self._is_draw_all_paths:
            return
            
        segments = self._paths_segment_points_per_plane.get(self.plane_num, None)
        if segments is None:
            return

        for seg in segments:
            (x_i, y_i), (x_j, y_j) = seg

            x1 = (x_i) * self.RENDER_UPSCALE
            y1 = (y_i) * self.RENDER_UPSCALE
            x2 = (x_j) * self.RENDER_UPSCALE
            y2 = (y_j) * self.RENDER_UPSCALE

            self._all_path_segment_lines.append(
                shapes.Line(x1, y1, x2, y2, thickness=PATH_LINE_THICKNESS, batch=self.batch, group=self.overlay_group)
            )

    def _update_agent_color(self, vel: tuple | np.ndarray, plane_num: float, render_agent: RenderAgent):
        '''
        Helper function to update the agent colors.
        '''
        
        def lerp_colors(colors: list[tuple[int, int, int]], t: float) -> tuple[int, int, int]:
            n = len(colors)
            if n == 0:
                raise ValueError("colors list cannot be empty")
            if n == 1:
                return colors[0]

            # Clamp to [0, 1]
            t = max(0.0, min(1.0, t))

            # Determine which segment of the list t falls into
            segment = (n - 1) * t
            i = int(segment)
            if i >= n - 1:
                return colors[-1]

            local_t = segment - i
            c1, c2 = colors[i], colors[i + 1]

            # Linear interpolation between the two colors
            return tuple(int(c1[k] + (c2[k] - c1[k]) * local_t) for k in range(3))
        

        # paint the selected agent
        if self.selected_agent_render == render_agent:
            render_agent.update_color(render_colors.AGENT_SELECTED_COLOR)
            return

        # color updates based on color meaning selected
        if self.color_meaning == AgentColorMeaning.LEVEL:
            # Get the plane number normalized to [0,1]
            if self._max_plane_num == 0:
                t = 1
            else:
                t = plane_num / (self._max_plane_num)
            # t = max(0.0, min(1.0, t))  # clamp
            
            # Interpolate
            rgb = lerp_colors(render_colors.AGENT_LEVEL_COLOR_RANGE, t)
            
            # update color
            render_agent.update_color(rgb)

        elif self.color_meaning == AgentColorMeaning.SPEED:
            # get the speed
            speed = np.linalg.norm(vel)

            # get percentage of speed range agent is at
            t = speed / 5
            # t = max(0.0, min(1.0, t))  # clamp

            # cmap = cm.get_cmap("plasma")
            # rgba = cmap(t)
            # rgb = tuple(int(255 * c) for c in rgba[:3])

            # Interpolate
            rgb = lerp_colors(render_colors.AGENT_SPEED_COLOR_RANGE, t)

            # update color
            render_agent.update_color(rgb)

        # ==========================================================
        
        # # Normalize plane number into [0,1] for colormap
        # norm = mcolors.Normalize(vmin=0, vmax=self.plane_count)   # adjust vmax depending on max plane number
        # cmap = cm.get_cmap("viridis")   # try "plasma", "coolwarm" "viridis", etc.
        
        # # Get RGBA from colormap
        # rgba = cmap(norm(plane_num))
        
        # # Convert to 0–255 RGB
        # rgb = tuple(int(255 * c) for c in rgba[:3])
        
        # render_agent.update_color(rgb)

    def _draw_path_line(self, sim_agent: BaseAgent):
        """This is a helper to draw the path for the agent when simulating and rendering.

        Args:
            sim_agent (BaseAgent): Agent whose path to draw.
        """
        def _draw_line(p1: tuple[float,float], p2: tuple[float,float]):
            x1 = (p1[0]) * self.RENDER_UPSCALE
            y1 = (p1[1]) * self.RENDER_UPSCALE
            x2 = (p2[0]) * self.RENDER_UPSCALE
            y2 = (p2[1]) * self.RENDER_UPSCALE

            self.path_line.append(
                shapes.Line(x1, y1, x2, y2, batch=self.batch, group=self.agent_group, thickness=PATH_LINE_THICKNESS)
            )

        self.path_line.clear()
        path = sim_agent.get_path()

        if path is None:
            return

        # draw the lines
        for i in range(len(path) - 1):
            p1 = path[i]
            p2 = path[i+1]

            _draw_line(p1, p2)

        # if path is only goal draw
        if len(path) == 1:
            _draw_line(sim_agent.pos, path[0])

    def _draw_raycasts(self, sim_agent: BaseAgent):
        '''
        To draw a set of rays from an agent.
        
        :param sim_agent: The agent the rays should originate from.
        :type sim_agent: BaseAgent
        '''
        self.raycast_lines.clear()

        NUM_RAYS = 20
        LEN = 5

        ray_dirs = util_make_fixed_rays(NUM_RAYS)

        start = sim_agent.pos * self.RENDER_UPSCALE

        for ray_dir in ray_dirs:

            end = start + ray_dir * LEN * self.RENDER_UPSCALE

            self.raycast_lines.append(
                shapes.Line(start[0], start[1], end[0], end[1], batch=self.batch, group=self.agent_group)
            )

    def _correct_plane(self, agent_plane_num):
        '''
        To check whether a plane number (including transition) is to be rendered.
        
        :param agent_plane_num: The plane number to check.
        '''
        return self.plane_num == resolve_plane_number(agent_plane_num)
        
    def _update_agent_helper(
        self, 
        agent_id: int, 
        newX: float, newY: float,
        vel: tuple | np.ndarray, 
        newRot: float, 
        plane_num: float,
        radius_side: float,
        radius_front: float,
        removed_agent_ids: list[int]
    ):
        '''
        A helper function to update / create / remove the render agents.
        '''

        render_agent = self.render_agents.get(
            agent_id,
            None
        )

        # if correct plane render current render plane and the stairs landing from below it
        if self._correct_plane(plane_num):
            # render agent not created yet
            if not render_agent:
                render_agent = RenderAgent(
                    given_id=agent_id,
                    x=newX * self.RENDER_UPSCALE,
                    y=newY * self.RENDER_UPSCALE,
                    rotation_rad=newRot,
                    batch=self.batch,
                    group=self.agent_group,
                    scale=self.RENDER_UPSCALE,
                    radius_side=radius_side,
                    radius_front=radius_front,
                    num_poly_segments=self.AGENT_SEGMENT_COUNT
                )
                self.render_agents[agent_id] = render_agent

                # set the line draw
                render_agent.set_draw_rotation_line(self.DISPLAY_DIR_LINE)

            else:
                # update position
                render_agent.move(
                    newX * self.RENDER_UPSCALE,
                    newY * self.RENDER_UPSCALE,
                    newRot
                )
        
            # update color
            self._update_agent_color(vel, plane_num, render_agent)

        # wrong plane
        else:
            # if it is rendered, stop rendering
            if render_agent:
                self.render_agents[agent_id].stop_render()
                del self.render_agents[agent_id]
            
            # if it was a selected agent clear selection
            if render_agent == self.selected_agent_render:
                self.selected_agent_render = None
                self.path_line.clear()
                self.raycast_lines.clear()

        # loop through removed agents and removed if needed
        for agent_id in removed_agent_ids:

            # if currently rendering
            if self.render_agents.get(agent_id, False):
                
                # if it was a selected agent clear selection
                if self.render_agents[agent_id] == self.selected_agent_render:
                    self.selected_agent_render = None
                    self.path_line.clear()

                # delete
                self.render_agents[agent_id].stop_render()
                del self.render_agents[agent_id]

    def _update_agents(self, agent_controller: AgentController):
        '''
        Helper function to update the the rendered agents for rendering while simulating. 
        '''

        # get all sim agents
        agents_dict = agent_controller.get_agent_dict()
        removed_agent_ids = agent_controller.get_removed_agent_ids()

        # loop through and update
        for agent_id, sim_agent in agents_dict.items():
            self._update_agent_helper(
                agent_id=agent_id,
                newX=sim_agent.x,
                newY=sim_agent.y,
                vel=sim_agent.vel,
                newRot=sim_agent.rotation_rad,
                plane_num=sim_agent.get_plane_number(),
                radius_side=sim_agent.radius_side,
                radius_front=sim_agent.radius_front,
                removed_agent_ids=removed_agent_ids
            )

            # draw path
            render_agent = self.render_agents.get(
                agent_id,
                None
            )

            if ((render_agent != None) and (render_agent == self.selected_agent_render)):
                if self.DRAW_PATH:
                    self._draw_path_line(sim_agent)

                if self.DRAW_RAYCAST:
                    self._draw_raycasts(sim_agent)

                # print text
                step_num = self._env_simulating.get_current_iter()
                agent_id = sim_agent.get_id()
                desired_speed = sim_agent.desired_speed
                speed = np.linalg.norm(sim_agent.vel)
                on_stair = sim_agent.is_on_stair
                plane_num = sim_agent.get_plane_number()
                plane_to_use = sim_agent.get_plane_to_use()

                director = self._env_simulating.get_agent_journey_director()
                cur_waypoint = director.get_agent_cur_waypoint_name(sim_agent)
                prev_waypoint = director.get_agent_prev_waypoint_name(sim_agent)

                self.set_key_info_text(
                    f"{step_num}: id={agent_id}, dspd={desired_speed}, "
                    f"spd={speed:.2f}, str={int(on_stair)}, pnum={plane_num}, pnum_={plane_to_use}, "
                    f"cway={cur_waypoint}, pway={prev_waypoint}"
                )

        # clear removed agent ref
        agent_controller.clear_removed_agent_ids()

    def _clear_scene(self):
        '''
        To clear the render scene.
        '''
        self.need_update_plane = True
        self.obstacles.clear()
        self.zones.clear()
        self.points.clear()
        self.render_agents.clear()
        self.selected_agent_render = None
        self.path_line.clear()
        self.raycast_lines.clear()

        self._all_path_segment_lines.clear()

    def _update_scene(self, env: BaseCrowdSimEnv):
        '''
        To update the scenario (less agents) being rendered.
        '''
        if not self.need_update_plane:
            return
        self.need_update_plane = False

        # render plane (bg)
        plane_to_render = env.get_plane(self.plane_num)
        self.plane_render = self._make_polygon(
            coords=plane_to_render.get_plane_poly_points(),
            group=self.background_group,
            color=render_colors.PLANE_COLOR,
        )

        # render obstacles
        for obstacle in plane_to_render.get_obstacles():
            # ensure poly
            poly = obstacle.get_poly()
            if not isinstance(poly, BasePolygon):
                continue
            
            # draw wall
            poly_render = self._make_polygon(
                coords=poly.get_points(), 
                group=self.obstacle_group,
                color=render_colors.WALL_COLOR
            )
            self.obstacles.append(poly_render)

        # render zones
        for zone in plane_to_render.get_zones():
            # ensure poly
            poly = zone.get_poly()
            if not isinstance(poly, BasePolygon):
                continue
            
            # resolve color
            color = render_colors.DEFAULT_ZONE_COLOR
            if isinstance(zone, SpawnZone):
                color = render_colors.SPAWN_ZONE_COLOR
            elif isinstance(zone, GuideZone):
                color = render_colors.GUIDE_ZONE_COLOR
            elif isinstance(zone, ExitZone):
                color = render_colors.EXIT_ZONE_COLOR
            elif isinstance(zone, StairZone):
                if zone.is_going_down():
                    color = render_colors.STAIR_ZONE_DOWN_COLOR
                else:
                    color = render_colors.STAIR_ZONE_UP_COLOR

            # make render polygon
            poly_render = self._make_polygon(
                coords=poly.get_points(), 
                color=color,
                group=self.zone_group
            )
            self.zones.append(poly_render)

        # render points
        for point in plane_to_render.get_points():
            if isinstance(zone, GuidePoint):
                color = render_colors.GUIDE_POINT_COLOR

            elif isinstance(zone, ExitPoint):
                color = render_colors.EXIT_POINT_COLOR

            x, y = point.get_point()
            radius = point.get_radius()
            circle = pyglet.shapes.Circle(
                x=x * self.RENDER_UPSCALE,
                y=y * self.RENDER_UPSCALE,
                radius=radius * self.RENDER_UPSCALE,
                color=color,
                batch=self.batch,
                group=self.zone_group
            )
            self.points.append(circle)

        # render the path lines if needed
        self._draw_all_path_lines()

    def _make_polygon(self, coords, group, color=(0, 0, 0, 255)):
        """Add a polygon with given coordinates and color."""

        scaled_cords = []

        for p in coords:
            scaled_cords.append(
                (
                    p[0] * self.RENDER_UPSCALE,
                    p[1] * self.RENDER_UPSCALE,
                )
            )

        poly = shapes.Polygon(*scaled_cords, color=color, batch=self.batch, group=group)
        return poly  # In case you want to store or manipulate it directly


