import math
import numpy as np
from crowd_gym.common.utils import normalize_vec, rotation_from_vec
from crowd_gym.common.hitbox import OvalHitbox
from crowd_gym.common.plane_utils import PLANE_TRANSITION_STEP, resolve_plane_number


class BaseAgent:

    # the row size of the memory array the agent needs.
    MEM_SIZE = 29

    # mapping of variable names to locations in memory.
    MEM_LOCATIONS = {

        "enabled": 0,

        "pos": slice(1, 3),
        "x": 1,
        "y": 2,

        "vel": slice(3, 5),
        "vel_x": 3,
        "vel_y": 4,

        "mass": 5,
        "tau": 6,
        "desired_speed": 7,
        "plane_number": 8,
        "is_moving_down": 9,
        "pos_delta": 10,

        "goal_pos": slice(11, 13),
        "goal_dist": 13,

        "radius_side": 14,
        "radius_front": 15,

        "rotation_rad": 16,

        "stair_down_slow_coeff": 17,
        "stair_up_slow_coeff": 18,

        "is_idle": 19,
        "is_on_stair": 20,

        "prev_pos": slice(21, 23),
        "prev_x": 21,
        "prev_y": 22,

        "prev_vel": slice(23, 25),
        "prev_vel_x": 23,
        "prev_vel_y": 24,

        "prev_rotation_rad": 25,
        "prev_goal_dist": 26,

        "_collision_agent": 27,
        "_collision_wall": 28,
    }

    def __init__(self,
        given_id: int,
        mem: np.ndarray,
        pos: tuple[float,float],
        spawn_place: str,
        plane_num: float,
        desired_speed: float, 
        tau:float, 
        mass: float,
        radius_side: float = 0.23,
        radius_front: float = 0.2
    ):
        """_summary_

        Args:
            given_id (int): The ID of the agent.
            mem (np.ndarray): The row reference to the memory array.
            pos (tuple[float,float]): The position of the agent at the start.
            spawn_place (str): The name of the spawn zone the agent is spawned at.
            plane_num (float): The current plane number of the agent.
            desired_speed (float): The max speed and the default speed the agent should use when there are no other factors.
            tau (float): The rate of change in speed.
            mass (float): The mass of the agent in Kg.
            radius_side (float, optional): The radius of the agent (oval) to the side. Defaults to 0.23.
            radius_front (float, optional): The radius of the agent (oval) to the front. Defaults to 0.2.
        """        

        # Not used by agent, only by controller
        self.given_id = given_id
        self.memory = mem

        self.pos: np.ndarray = pos
        self.prev_pos = pos
        self.goal_pos = pos
        # self.x = pos[0]
        # self.y = pos[1]
        # self.vel = np.zeros(2, dtype=float)       # velocity (vx,vy) # already set as 0 when mem created
        self.mass = mass
        self.tau = tau                              # time to reach desired speed
        self.desired_speed = desired_speed          # m/s
        self.rotation_rad = 0 # TODO: Make random ?

        # collision flags
        self._collision_agent = 0
        self._collision_wall = 0
        
        # to know which plane the 
        self.transition_plane: bool = False
        self.plane_number = round(plane_num)    # property
        self.is_moving_down = True              # property
        self.level_step = 0

        # stair speed coefficient
        self.stair_down_slow_coeff = 0.7
        self.stair_up_slow_coeff = 0.5

        # for pathing
        self.path_points = None
        self.path_checkpoint = 0
        self.spawn_place = spawn_place
        self.path_to_exit: bool = False

        # mark enabled
        self.enabled = 1

        # radius of the body
        self.radius_side = radius_side
        self.radius_front = radius_front

        # local data dict
        # used to add extra data that is fully local
        self.local_data_dict = dict()

        # setup dynamic things
        self.setup()

    def setup(self):
        # for stair speeds
        self.compute_max_speeds()
        # create hitbox
        self.create_hitbox()

    def get_local_data_dict(self):
        return self.local_data_dict

    # ==========================
    # Hitbox functionality
    # ==========================

    def create_hitbox(self):
        self.hitbox = OvalHitbox(
            posX=self.x,
            posY=self.y,
            radius_side=self.radius_side,
            radius_front=self.radius_front,
            rotation_rad=self.rotation_rad
        )

    def get_hitbox(self):
        return self.hitbox
    
    def rotate_hitbox(self):
        self.hitbox.set_rotation(self.rotation_rad)

    def move_hitbox(self):
        dx = self.x - self.prev_x
        dy = self.y - self.prev_y
        self.hitbox.translate_hitbox(dx, dy)

    def update_hitbox(self):
        self.move_hitbox()
        self.rotate_hitbox()

    # ==========================
    # model functions
    # ==========================

    def is_enabled(self):
        return self.enabled != 0

    def get_id(self):
        return self.given_id

    def get_spawn_place(self):
        return self.spawn_place

    def mark_despawned(self):
        self.enabled = 0

    def get_plane_number(self):
        '''The actual plane level'''
        return self.plane_number

    def get_plane_to_use(self):
        '''The plane to use to find the correct map to use'''
        return resolve_plane_number(
            plane_number=self.get_plane_number()
        )

    def is_going_down(self) -> bool:
        return self.is_moving_down

    def set_is_going_down(self, is_going_down: bool):
        self.is_going_down = is_going_down

    def step_plane_number(self):
        if self.is_going_down():
            self.plane_number -= PLANE_TRANSITION_STEP
        else:
            self.plane_number += PLANE_TRANSITION_STEP

    def get_circle_radius(self):
        return max(self.radius_side, self.radius_front)

    def set_path(self, new_path_points: np.ndarray, to_exit: bool):
        self.path_points = new_path_points
        self.path_checkpoint = 0
        self.prev_goal_dist = 0
        self.goal_dist = 0
        self.path_to_exit = to_exit

    def get_path(self):
        return self.path_points

    # --- Functions ---

    def compute_max_speeds(self):
        self.desired_speed_down = self.desired_speed * self.stair_down_slow_coeff
        self.desired_speed_up = self.desired_speed * self.stair_up_slow_coeff

    def set_on_stair(self, on_stair: bool):
        self.is_on_stair = on_stair

    def _limit_velocity(self):

        desired_speed = self.desired_speed

        # Apply stair modifier first
        if self.is_on_stair:
            if self.is_moving_down:
                desired_speed = self.desired_speed_down
            else:
                desired_speed = self.desired_speed_up

        speed = np.linalg.norm(self.vel)

        # Clamp final speed
        if speed > desired_speed:
            self.vel = self.vel / speed * desired_speed

    def _save_key_states(self):
        self.prev_vel = self.vel
        self.prev_pos = self.pos
        # self.prev_rotation_rad = self.rotation_rad    # handled by rotation update function
        # self.prev_goal_dist = self.goal_dist          # handled by director

    def update_from_acceleration(self, acceleration: np.ndarray, dt: float, limit_vel: bool = True):
        # save current core state
        self._save_key_states()

        # update velocity
        self.vel += acceleration * dt

        # limit speed
        if limit_vel:
            self._limit_velocity()

        # update position
        self.step(dt)

    def update_from_force(self, force: np.ndarray, dt: float, limit_vel: bool = True):
        '''
        Use a force to update agent position.
        Where F = ma.
        '''
        self.update_from_acceleration(force / self.mass, dt, limit_vel)

    def update_from_velocity(self, new_vel: np.ndarray, dt: float, limit_vel: bool = True):
        '''Use a new velocity vector to update agent position'''

        # save current core state
        self._save_key_states()

        self.vel = new_vel

        # limit speed
        if limit_vel:
            self._limit_velocity()

        # update position
        self.step(dt)

    def step(self, dt):
        '''Move the agent based on current velocity'''
        # calculate move
        delta_pos = self.vel * dt
        self.pos_delta = np.linalg.norm(delta_pos)

        # update position
        self.pos += delta_pos

        # update hitbox position
        # position only as rotation update happens separately
        self.move_hitbox()

    def set_rotation(self, new_rotation_rad: float):
        self.prev_rotation_rad = self.rotation_rad
        self.rotation_rad = new_rotation_rad
        self.rotate_hitbox()

    def add_rotation(self, rotation_to_add: float):
        angle = self.rotation_rad + rotation_to_add
        angle = (angle + math.pi) % (2 * math.pi) - math.pi
        self.set_rotation(angle)

    def update_rotation(self, t = 0.3):
        '''
        The main function to update the rotation to face velocity direction smoothly.
        '''
        
        def angle_diff(target, current):
            return (target - current + np.pi) % (2 * np.pi) - np.pi
        
        # new rotation
        new_rot = rotation_from_vec(self.vel)
        
        # lerp angle
        self.rotation_rad = self.rotation_rad + angle_diff(new_rot, self.rotation_rad) * t

        # rotate hitbox
        self.rotate_hitbox()

    def update_velocity(self, new_vel):
        self.vel = new_vel

        # limit speed
        self._limit_velocity()

    def get_desired_direction(self) -> np.ndarray:
        direction = self.goal_pos - self.pos
        return normalize_vec(direction)

    def get_desired_velocity(self) -> np.ndarray:
        direction = self.get_desired_direction()
        return self.desired_speed * direction

    def get_desired_force(self) -> np.ndarray:
        return (self.get_desired_velocity() - self.vel) / self.tau

    def is_colliding_with_agent(self):
        return self._collision_agent == 1

    def is_colliding_with_obstacle(self):
        return self._collision_wall == 1
    
    def set_is_colliding_with_agent(self, colliding: bool):
        self._collision_agent = int(colliding)

    def set_is_colliding_with_obstacle(self, colliding: bool):
        self._collision_wall = int(colliding)

    # =============================================================
    # class functions
    # =============================================================

    def __eq__(self, other):
        if not isinstance(other, BaseAgent):
            return NotImplemented
        return self.given_id == other.given_id

    def __hash__(self):
        return hash(self.given_id)
    
    @classmethod
    def get_mem_size(cls):
        '''The width size of the memory space to store states'''
        return cls.MEM_SIZE
    
    # =============================================================
    # Properties
    # =============================================================

    def _get(self, name):
        return self.memory[self.MEM_LOCATIONS[name]]

    def _set(self, name, value):
        self.memory[self.MEM_LOCATIONS[name]] = value

    def mem_property(self, name):
        def getter(self):
            return self._get(name)

        def setter(self, value):
            self._set(name, value)

        return property(getter, setter)
    
    # ---- Property factory ----
    @classmethod
    def _make_property(cls, name):
        def getter(self):
            return self._get(name)

        def setter(self, value):
            self._set(name, value)

        return property(getter, setter)

    # ---- Debug helper ----
    def as_dict(self):
        return {k: self._get(k) for k in BaseAgent.MEM_LOCATIONS}


# ---- Automatically attach properties ----
for _name in BaseAgent.MEM_LOCATIONS:
    setattr(
        BaseAgent, 
        _name, 
        BaseAgent._make_property(_name)
    )


# # To extend the class please do it like the following:
# class NewAgent(BaseAgent):
#     MEM = {
#         **BaseAgent.MEM,
#         "panic_level": 22,
#     }

# # attach ONLY the new properties
# setattr(NewAgent, "panic_level",
#         NewAgent._make_property("panic_level"))


# =====================================================================
# Wrapper to just access mem locations
# =====================================================================


class BaseAgentWrapper(BaseAgent):
    """Rebuild a BaseAgent instance using only shared memory, skipping BaseAgent.__init__."""

    def __new__(cls, mem: np.ndarray, given_id: int):
        # Create instance without running BaseAgent.__init__
        obj = super(BaseAgent, cls).__new__(cls)
        obj.memory = mem            # attach shared memory
        obj.given_id = given_id     # set the id
        obj.setup()
        return obj

    def __init__(self, mem: np.ndarray, given_id: int):
        '''This is just a wrapper for memory space to allow access to properties more easily'''
        # Do NOT call super().__init__() to avoid the full constructor
        # We already attached memory in __new__
        pass

    
