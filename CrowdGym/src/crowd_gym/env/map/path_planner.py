import random
from crowd_gym.env.entity.path_planning_dataclasses import PathPlanRequest, PathPlanReturn
from crowd_gym.env.map.path_gen_types import PathGenType_MESH
from crowd_gym.env.map.path_generator_abstract import PathGeneratorAbstract
from crowd_gym.env.map.path_generators import MeshPathGenerator
from crowd_gym.env.map.plane import BasePlane



class PathPlanner():
    '''
    This is the wrapper for the path generator.
    '''

    def __init__(self, save_map: bool):
        self.save_map = save_map
        self.path_generators: list[PathGeneratorAbstract] = None

    def make_path_gen(self, plane: BasePlane) -> PathGeneratorAbstract | None:
        '''
        Based on the set generator type set within the plane,
        create a path generator for the plane.
        Extend this to 
        
        :param plane: Plane to generate path generator for.
        :type plane: BasePlane
        :return: Returns a path generator is the gen type is 
        :rtype: PathGenerator | None
        '''
        path_gen: PathGeneratorAbstract | None = None 
        gen_type = plane.pathing_gen_type

        if gen_type == PathGenType_MESH:
            path_gen = MeshPathGenerator(
                    plane=plane,
                    max_mesh_trig_area=plane.pathing_resolution,
                    wall_buffer_size=plane.pathing_wall_buffer_size
                )
        
        return path_gen

    def setup(self, planes: list[BasePlane]):
        '''
        Used to create the path generators for each plane, such that a path can be generated.
        
        :param self: Description
        :param planes: Description
        :type planes: list[BasePlane]
        '''
        path_generators = []
        for plane in planes:
            path_gen = self.make_path_gen(plane)
            assert path_gen is not None, f"Failed to generate path generator of type: {str(plane.pathing_gen_type)}"
            path_gen.generate_map(self.save_map)
            path_generators.append(path_gen)

        self.path_generators = path_generators

    
    def direct(self, request: PathPlanRequest, rng: random.Random = random.Random()) -> PathPlanReturn:
        '''
        For the current agent, plan a path for it to generally follow
        '''
        plane_num = request.plane_num
        path_gen = self.path_generators[plane_num]

        # make path
        new_path = path_gen.generate_path(
            startx=request.start_x,
            starty=request.start_y,
            endx=request.goal_x,
            endy=request.goal_y,
            rng=rng
        )

        # make return path object
        return PathPlanReturn(
            agent_id=request.agent_id,
            path_points=new_path,
            to_exit=request.to_exit
        )

    