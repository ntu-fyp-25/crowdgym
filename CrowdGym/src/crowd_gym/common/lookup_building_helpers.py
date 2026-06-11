from crowd_gym.common.utils import util_create_bounding_box
from crowd_gym.env.entity.area_lookup import StaticObjectProximityMap
from crowd_gym.env.map.plane import BasePlane
from crowd_gym.env.map.zone_and_point import BasePoint, BaseZone, StairZone


def build_obstacle_lookup(planes: list[BasePlane], lookup_class: type[StaticObjectProximityMap]) -> StaticObjectProximityMap:
    """
    Helper to build the obstacle spatial lookup object.

    Args:
        planes (list[BasePlane]): The planes to build the obstacle lookup for.
        lookup_class (type[StaticObjectProximityMap]): The class to use to initialize the lookup object.

    Returns:
        StaticObjectProximityMap: The lookup object for obstacles.
    """    
    obstacle_lookup = lookup_class(False)
    obst_idx = 0
    for plane_num, plane in enumerate(planes):
        obstacle_list = []
        # add obstacles
        for obstacle in plane.get_obstacles():
            poly_points = obstacle.get_poly_points()
            lower_x, lower_y, upper_x, upper_y = util_create_bounding_box(poly_points)
            obstacle_list.append((
                (obst_idx, (lower_x, lower_y, upper_x, upper_y), obstacle)
            ))
            obst_idx += 1
        obstacle_lookup.bulk_insert_points(
            items=obstacle_list,
            level=plane_num
        )

    return obstacle_lookup


def build_zone_point_lookup(planes: list[BasePlane], lookup_class: type[StaticObjectProximityMap]) -> StaticObjectProximityMap:
    """
    Helper to build the zone and point spatial lookup object.

    Args:
        planes (list[BasePlane]): The planes to build the obstacle lookup for.
        lookup_class (type[StaticObjectProximityMap]): The class to use to initialize the lookup object.

    Returns:
        StaticObjectProximityMap: The lookup object for zones and points.
    """    
    zone_point_prox_map = lookup_class()
    poi_idx = 0
    for plane_num, plane in enumerate(planes):
        
        # get zones and points
        pois = plane.get_zones() + plane.get_points()

        # add obstacles
        for poi in pois:

            if isinstance(poi, BaseZone):
                direction = 0
                if isinstance(poi, StairZone):
                    if poi.is_going_down():
                        direction = -1
                    else:
                        direction = 1
                
                # get bounding boxes
                poly_points = poi.get_poly_points()
                lower_x, lower_y, upper_x, upper_y = util_create_bounding_box(poly_points)

                zone_point_prox_map.insert_point(
                    id=poi_idx,
                    x1=lower_x,
                    y1=lower_y,
                    x2=upper_x,
                    y2=upper_y,
                    obj=poi,
                    level=plane_num,
                    direction=direction
                )
                poi_idx += 1

            elif isinstance(poi, BasePoint):
                # get bounding boxes
                pt = poi.get_point()
                radius = poi.get_radius()

                zone_point_prox_map.insert_point(
                    id=poi_idx,
                    x1=pt[0] - radius,
                    y1=pt[1] - radius,
                    x2=pt[0] + radius,
                    y2=pt[1] + radius,
                    obj=poi,
                    level=plane_num
                )
                poi_idx += 1

    return zone_point_prox_map


