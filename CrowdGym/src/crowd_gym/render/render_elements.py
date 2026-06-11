from crowd_gym.render.renderer_config import PATH_LINE_LENGTH, RENDERER_STARTING_SCALE
from matplotlib import pyplot as plt
import numpy as np
import pyglet
from pyglet import shapes
from crowd_gym.render import render_colors

# =========================================================
# Helpers
# =========================================================

def _make_oval_poly_points(
    posX: float, 
    posY: float, 
    radius_side: float, 
    radius_front: float, 
    angle_rad: float,
    scale: float,
    segments: int
):
    """Used to create an oval polygon to represent the agent.

    Args:
        posX (float): X Position of the center of the oval.
        posY (float): Y Position of the center of the oval.
        radius_side (float): The radius of the side of the oval.
        radius_front (float): The radius of the front of the oval.
        angle_rad (float): CCW rotation, 0 is to the right.
        scale (float): To scale for rendering 
        segments (int): The number of points to use.

    Returns:
        list[tuple[float,float]...]: Points that make up the polygon.
    """    

    points = []
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    for i in range(segments):
        theta = 2 * np.pi * i / segments
        x = radius_front * scale * np.cos(theta)
        y = radius_side * scale * np.sin(theta)
        # rotate
        x_rot = x * cos_a - y * sin_a
        y_rot = x * sin_a + y * cos_a
        # translate
        px = posX + x_rot
        py = posY + y_rot
        points.append((px, py))

    return points

# ===== Visual Test =====

def _visual_test_agent_poly_rotation():
    # Parameters
    cx, cy = 0, 0
    radius_front = 0.15
    radius_side = 0.21
    angle = 0 # np.pi / 6   # 30 degrees
    scale = 20

    # Get points
    points = _make_oval_poly_points(cx, cy, radius_side, radius_front, angle, scale, 8)
    x, y = zip(*points)  # unzip to x and y lists

    # Plot
    plt.figure(figsize=(6,6))
    plt.plot(x + (x[0],), y + (y[0],), color="orange")  # close the polygon
    plt.scatter(cx, cy, color="blue", label="Center")
    plt.gca().set_aspect("equal")
    plt.title("Rotated, Scaled Oval Polygon")
    plt.legend()
    plt.grid(True)
    plt.show()

# =========================================================
# Classes
# =========================================================

class RenderAgent:
    def __init__(
        self, 
        given_id: int, 
        x: float, 
        y: float, 
        rotation_rad: float, 
        batch: pyglet.graphics.Batch, 
        group: pyglet.graphics.Group, 
        scale: float, 
        radius_side: float,
        radius_front: float,
        num_poly_segments: int = 8
    ):
        '''
        A twin of the simulation agent with the most basic information needed to render in the window.
        
        :param given_id: ID of the agent it references.
        :type given_id: int
        :param x: x position on screen space.
        :type x: float
        :param y: y position on screen space.
        :type y: float
        :param rotation_rad: The rotation of the agent in radians.
        :type rotation_rad: float
        :param batch: The batch to render in.
        :type batch: pyglet.graphics.Batch
        :param group: The group to render in.
        :type group: pyglet.graphics.Group
        :param scale: The scale of the rander.
        :type scale: float
        :param radius_side: Width of agent to the side (meters), not scaled.
        :type radius_side: float
        :param radius_front: Width of agent to the front (meters), not scaled.
        :type radius_front: float
        :param num_poly_segments: Number of polygon segments to use to draw the agent.
        :type num_poly_segments: int
        '''

        self.given_id = given_id
        self.x = x
        self.y = y
        self.rotation_rad = rotation_rad
        self.radius_side = radius_side
        self.radius_front = radius_front

        self.batch = batch
        self.group = group
        self.scale = scale
        self.num_poly_segments = num_poly_segments

        self.color = render_colors.AGENT_COLOR

        # line to show where the agent is looking
        self.draw_rotation_line: bool = False
        self.rotation_line = None
        self.update_rotation_line()

        # draw body
        self.move(x, y, rotation_rad)

    def __eq__(self, other):
        if not isinstance(other, RenderAgent):
            return NotImplemented
        return self.given_id == other.given_id

    def __hash__(self):
        return hash(self.given_id)
    
    def get_id(self):
        return self.given_id

    def stop_render(self):
        '''
        Helper to stop rendering the render agent and to remove the facing lines if applicable.
        '''
        self.body.delete()
        if self.rotation_line:
            self.rotation_line.delete()

    def update_color(self, color: tuple[int, int, int]):
        '''
       Update color of render agent.
        
        :param color: The new color in RGB.
        :type color: tuple[int, int, int]
        '''
        self.body.color = color
        self.color = color

    def print(self):
        print(self.x, self.y, self.rotation_rad)

    def move(self, new_x: float, new_y: float, new_rotation_rad: float):
        '''
        To move the agent drawn on screen.
        
        :param new_x: x position on screen space (eg. agent.x * scale)
        :type new_x: float
        :param new_y: y position on screen space (eg. agent.y * scale)
        :type new_y: float
        :param new_rotation_rad: The new rotation of the agent.
        :type new_rotation_rad: float
        '''

        # update rotation line
        self.update_rotation_line()

        # update held variables
        self.x = new_x
        self.y = new_y
        self.rotation_rad = new_rotation_rad

        # update shape
        poly_points = _make_oval_poly_points(
            self.x, self.y, 
            self.radius_side, self.radius_front, 
            self.rotation_rad,
            self.scale,
            self.num_poly_segments
        )

        self.body = pyglet.shapes.Polygon(
            *poly_points,
            color=self.color,
            batch=self.batch,
            group=self.group
        )
    
    def get_pos(self) -> tuple[float,float]:
        '''
        Get the position.
        
        :return: Tuple of the position (x,y) of the render agent.
        :rtype: tuple[float, float]
        '''
        return (self.x, self.y)
    
    def set_draw_rotation_line(self, draw: bool):
        '''
        A setter to set whether to draw the line to show facing.
        
        :param draw: Whether to draw the line to show facing.
        :type draw: bool
        '''
        self.draw_rotation_line = draw

        if not draw:
            self.rotation_line = None
    
    def update_rotation_line(self):
        '''
        Helper to update the line to show where the agent is facing.
        '''

        if not self.draw_rotation_line:
            return

        # calculate rotation line points
        rotation_rad = self.rotation_rad

        # start point
        x1, y1 = self.get_pos()

        # end point
        x2 = x1 + PATH_LINE_LENGTH * np.cos(rotation_rad) * (self.scale / RENDERER_STARTING_SCALE)
        y2 = y1 + PATH_LINE_LENGTH * np.sin(rotation_rad) * (self.scale / RENDERER_STARTING_SCALE)

        self.rotation_line = shapes.Line(x1, y1, x2, y2, thickness=2, batch=self.batch, group=self.group)

    def get_circle_radius(self):
        '''
        Helper to get the radius of the agent if it was a circle, not scaled.
        '''
        return max(self.radius_front, self.radius_side)


