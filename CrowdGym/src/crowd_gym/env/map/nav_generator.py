from collections import defaultdict
import heapq
import math
import random
from typing import Callable
import uuid
import numpy as np
import shapely.geometry as geom
import shapely.ops as ops
import triangle
import matplotlib.pyplot as plt
import numpy as np

from crowd_gym.env.entity.area_lookup import StaticObjectProximityMap
from crowd_gym.env.map.plane import BasePlane


class NavMeshGenerator:
    def __init__(
        self, 
        max_mesh_trig_area: float, 
        wall_buffer_size: float
    ):
        '''
        To generate a nav mesh for path finding.
        
        :param max_mesh_trig_area: The max are for each triangle in the mesh.
        :type max_mesh_trig_area: float
        :param wall_buffer_size: Buffer the mesh around walls by an amount not ratio.
        :type wall_buffer_size: float
        '''
        self.uuid = str(uuid.uuid4())

        self.plane: BasePlane = None
        self.set_max_mesh_trig_area(max_mesh_trig_area)
        self.set_obstacle_buffer_size(wall_buffer_size)
        self.obstacles: list[geom.Polygon] = []

        # to cache path
        self._smooth_path_cache: dict[tuple[int,int], np.ndarray] = dict()

    # ============================================================
    # Settings
    # ============================================================

    def assign_plane(self, plane: "BasePlane"):
        '''
        Assign the plane to the generator. 
        The mesh will be generated specifically for this plane.
        
        :param plane: Description
        :type plane: BasePlane
        '''
        self.plane = plane

    def set_max_mesh_trig_area(self, max_mesh_trig_area: float):
        '''Set the max size of the mesh triangles.'''
        self.max_mesh_trig_area = max_mesh_trig_area
        return self

    def set_obstacle_buffer_size(self, obstacle_buffer_size: float):
        '''Set the amount to buffer away from obstacles.'''
        self.obstacle_buffer_size = obstacle_buffer_size
        return self

    # ============================================================
    # Generation
    # ============================================================

    def generate_nav_mesh(self):
        '''
        Generate a new nav mesh based on the plane assigned.
        '''

        # helper function to extract the points in the ring from shapely 
        # without the duplicate first point.
        def ring_to_coords_list(ring):
            pts = list(ring.coords)
            # shapely rings close (first == last). drop the repeated final point
            if len(pts) >= 2 and pts[0] == pts[-1]:
                pts = pts[:-1]
            return pts
    
        assert self.plane is not None, "Must Assign plane to nav mesh generator"

        # ----------------------------------------------
        # 1. Define boundary
        # ----------------------------------------------
        hor_size = self.plane.hor_size
        vert_size = self.plane.vert_size
        assert hor_size > 0 and vert_size > 0, "Plane cannot have 0 size"
        boundary = geom.Polygon(self.plane.get_plane_poly_points())
        boundary = boundary.buffer(0)

        # ----------------------------------------------
        # 2. Collect obstacle polygons and union them
        # ----------------------------------------------
        obstacles = [geom.Polygon(o.get_poly_points()) for o in self.plane.get_obstacles()]
        obstacles = [obs.buffer(self.obstacle_buffer_size) for obs in obstacles]
        obstacles = [obs.buffer(0) for obs in obstacles]
        obstacles_union = ops.unary_union(obstacles)
        free = boundary.difference(obstacles_union)

        # ----------------------------------------------
        # SHRINK WALKABLE SPACE
        # ----------------------------------------------
        free = free.buffer(-self.obstacle_buffer_size)
        free = free.buffer(0)

        if free.is_empty:
            raise RuntimeError("Walkable area disappeared — shrink_amount too large.")

        # Normalize walkable geometry
        if isinstance(free, geom.Polygon):
            polys = [free]
        elif isinstance(free, geom.MultiPolygon):
            polys = list(free.geoms)
        else:
            raise RuntimeError(f"Unexpected geometry type: {type(free)}")

        if not polys:
            raise RuntimeError("No walkable polygons after buffering.")

        # ----------------------------------------------
        # 4. Build vertices + segments + holes for Triangle
        # ----------------------------------------------

        all_vertices = []
        all_triangles = []

        vertex_offset = 0

        flag = f"pq30a{self.max_mesh_trig_area:.4f}"

        for poly in polys:
            
            vertices = []
            segments = []
            holes = []

            # -------------------------
            # Outer boundary
            # -------------------------
            outer_coords = ring_to_coords_list(poly.exterior)
            if len(outer_coords) < 3:
                continue

            start_idx = 0
            vertices.extend(outer_coords)

            n = len(outer_coords)
            for trig_idx_i in range(n):
                segments.append((trig_idx_i, (trig_idx_i + 1) % n))

            # -------------------------
            # Holes (obstacles)
            # -------------------------
            for interior in poly.interiors:
                ring = ring_to_coords_list(interior)
                if len(ring) < 3:
                    continue

                start_idx = len(vertices)
                vertices.extend(ring)
                rn = len(ring)

                for trig_idx_i in range(rn):
                    segments.append((start_idx + trig_idx_i, start_idx + (trig_idx_i + 1) % rn))

                # wrap ring as Polygon
                hole_poly = geom.Polygon(interior)
                hole_pt = hole_poly.representative_point()
                holes.append((hole_pt.x, hole_pt.y))

            A = {
                "vertices": np.array(vertices, dtype=float),
                "segments": np.array(segments, dtype=int),
            }

            if holes:
                A["holes"] = np.array(holes, dtype=float)

            # -------------------------
            # Triangulate with fallback
            # -------------------------
            try:
                T = triangle.triangulate(A, flag)
                if "triangles" not in T or "vertices" not in T:
                    print("Triangle returned incomplete result.")
                    raise RuntimeError("Triangle returned incomplete result.")
            except Exception:
                T = triangle.triangulate(A, "pq30")
                if "triangles" not in T or "vertices" not in T:
                    raise RuntimeError("Triangle failed even without area constraint.")

            # -------------------------
            # Accumulate (with offset)
            # -------------------------
            all_vertices.append(T["vertices"])
            all_triangles.append(T["triangles"] + vertex_offset)

            vertex_offset += len(T["vertices"])

        # ------------------------------------------------------------
        # 5. Store triangle vertex indices
        # ------------------------------------------------------------

        if not all_vertices or not all_triangles:
            raise RuntimeError("No triangles generated for walkable space.")

        self.vertices = np.vstack(all_vertices)
        self.triangles = np.vstack(all_triangles)

        # ------------------------------------------------------------
        # 6. Build adjacency graph between triangles
        # ------------------------------------------------------------
        
        def orient_portal(p0, p1, c_from, c_to):
            """
            Ensure portal is (left, right) relative to direction from c_from -> c_to.
            """
            d = c_to - c_from
            edge = p1 - p0
            cross = d[0] * edge[1] - d[1] * edge[0]
            return (p1, p0) if cross > 0 else (p0, p1)
            
        # init structure to map triangle edges
        edge_to_tris = defaultdict(list)

        # init structure to store graph
        num_trigs = len(self.triangles)
        self.centers = np.zeros((num_trigs, 2), dtype=np.float32)
        self.neighbours = [[] for _ in range(num_trigs)]
        self.costs = [[] for _ in range(num_trigs)]
        self.portals = dict()  # (i, j) or (j, i) -> (left, right)

        # for each side / edge of each triangle
        # map the side (vertex_a, vertex_b) to be used by triangle X for faster lookup
        for tri_idx, tri in enumerate(self.triangles):
            # compute which triangles share which edges
            a, b, c = tri
            edges = [
                tuple(sorted((a, b))),
                tuple(sorted((b, c))),
                tuple(sorted((c, a))),
            ]
            for e in edges:
                edge_to_tris[e].append(tri_idx)

            # compute the centers
            self.centers[tri_idx] = np.mean(self.vertices[tri], axis=0)

        # build graph
        for edge, tris in edge_to_tris.items():
            if len(tris) != 2:
                continue
            
            # get triangle ids
            trig_idx_i, trig_idx_j = tris

            # get edge pts
            v0, v1 = edge
            p0 = self.vertices[v0]
            p1 = self.vertices[v1]

            # get triangle center pts
            c1 = self.centers[trig_idx_i]
            c2 = self.centers[trig_idx_j]

            # Compute cost using L2
            dx = c1[0] - c2[0]
            dy = c1[1] - c2[1]

            # calculate cost
            w = math.hypot(dx, dy)

            # Add bi-directional
            self.neighbours[trig_idx_i].append(trig_idx_j)
            self.costs[trig_idx_i].append(w)

            self.neighbours[trig_idx_j].append(trig_idx_i)
            self.costs[trig_idx_j].append(w)

            # Portal orientation
            left, right = orient_portal(p0, p1, c1, c2)

            # portal from trig 1 center to trig 2 center
            # save the shared edge vertex for lookup as left right in the direction of travel from centers
            self.portals[(trig_idx_i, trig_idx_j)] = (left, right)
            self.portals[(trig_idx_j, trig_idx_i)] = (right, left)

        # ========================
        # generate lookup for trigs
        # ========================
        self.generate_trig_lookup()

    def generate_trig_lookup(self):
        '''
        Generate the lookup for the triangles to find
        the best triangle to use for pathing given coordinates.
        '''
        # start = time.time()
        self.trig_prox_map = StaticObjectProximityMap()
        self.trig_prox_map.set_split_by_plane_step(False)
        trig_list = []

        for trig_id, trig in enumerate(self.triangles):
            p = self.centers[trig_id]
            trig_list.append((
                (trig_id, (p[0], p[1], p[0], p[1]), trig)
            ))

        self.trig_prox_map.bulk_insert_points(
            items=trig_list
        )
        # print(f"Took {time.time() - start:.6f}s to make lookup")

    def _find_triangle_id(self, point: tuple[float, float]) -> int:
        '''
        Helper to find the closest triangle for a given coordinate point.
        
        :param point: The coordinate to look for the closest triangle.
        :type point: tuple[float, float]
        '''

        # ----------------------------
        # Helpers
        # ----------------------------
        def _point_in_tri(pt_to_check, pt_a, pt_b, pt_c):
            '''Helper to check if a point is in a triangle.'''
            px, py = pt_to_check
            ax, ay = pt_a
            bx, by = pt_b
            cx, cy = pt_c

            v0x = cx - ax
            v0y = cy - ay
            v1x = bx - ax
            v1y = by - ay
            v2x = px - ax
            v2y = py - ay

            dot00 = v0x * v0x + v0y * v0y
            dot01 = v0x * v1x + v0y * v1y
            dot02 = v0x * v2x + v0y * v2y
            dot11 = v1x * v1x + v1y * v1y
            dot12 = v1x * v2x + v1y * v2y

            denom = dot00 * dot11 - dot01 * dot01
            if denom == 0:
                return False

            inv = 1.0 / denom
            u = (dot11 * dot02 - dot01 * dot12) * inv
            v = (dot00 * dot12 - dot01 * dot02) * inv

            return (u >= 0) and (v >= 0) and (u + v <= 1)

        def _sq_dist_point_to_segment(pt, pt_a, pt_b):
            '''Helper to get the distance to triangle edge segment.'''
            px, py = pt
            ax, ay = pt_a
            bx, by = pt_b

            abx = bx - ax
            aby = by - ay
            apx = px - ax
            apy = py - ay

            ab_len_sq = abx * abx + aby * aby
            if ab_len_sq == 0:
                dx = px - ax
                dy = py - ay
                return dx * dx + dy * dy

            t = (apx * abx + apy * aby) / ab_len_sq
            t = max(0.0, min(1.0, t))

            cx = ax + t * abx
            cy = ay + t * aby

            dx = px - cx
            dy = py - cy
            return dx * dx + dy * dy

        def _sq_dist_point_to_tri(pt, pt_a, pt_b, pt_c):
            # Fast method: min distance to 3 edges
            return min(
                _sq_dist_point_to_segment(pt, pt_a, pt_b),
                _sq_dist_point_to_segment(pt, pt_b, pt_c),
                _sq_dist_point_to_segment(pt, pt_c, pt_a),
            )
        
        # ----------------------------
        # Logic
        # ----------------------------
        # find close by triangles
        trig_ids = self.trig_prox_map.search_for_ids(point[0], point[1], 0.3)

        # find the closest triangle
        closest_trig = None
        min_dist = float("inf")

        for trig_id in trig_ids:
            vert_idx_a, vert_idx_b, vert_idx_c = self.triangles[trig_id]
            pt_a = self.vertices[vert_idx_a]
            pt_b = self.vertices[vert_idx_b]
            pt_c = self.vertices[vert_idx_c]

            # Fast inside test
            if _point_in_tri(point, pt_a, pt_b, pt_c):
                return trig_id

            # Fallback: squared distance
            d = _sq_dist_point_to_tri(point, pt_a, pt_b, pt_c)
            if d < min_dist:
                min_dist = d
                closest_trig = trig_id

        return closest_trig

    def _triarea2(self, a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        """2D signed triangle area * 2 (used for left/right tests)."""
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def _funnel_smooth(
        self, 
        start: tuple[float, float], 
        goal: tuple[float, float], 
        path_triangles: list[int], 
        get_portal: Callable[[int,int], tuple[tuple[float,float], tuple[float,float]]]
    ):
        '''
        Helper to smooth the path generated.
        Based on the simple stupid funnel algorithm:
        https://gamedev.stackexchange.com/questions/68302/how-does-the-simple-stupid-funnel-algorithm-work
        
        :param start: Start point.
        :type start: tuple[float, float]
        :param goal: Goal point.
        :type goal: tuple[float, float]
        :param path_triangles: Triangle ids used in the path.
        :type path_triangles: list[int]
        :param get_portal: Callback function to get shared edges.
        :type get_portal: Callable[[int, int], tuple[tuple[float, float], tuple[float, float]]]
        '''
        if len(path_triangles) <= 2:
            return [goal]   # [start, goal]

        # Funnel state
        apex = start
        left = start
        right = start

        i_apex = 0
        i_left = 0
        i_right = 0

        out = []    # [start]

        # Walk through triangle sequence — portals are between triangle[i] and triangle[i+1]
        for i in range(1, len(path_triangles)):
            A = path_triangles[i - 1]
            B = path_triangles[i]
            p_left, p_right = get_portal(A, B)
            
            # make sure the sides are correct
            if self._triarea2(apex, p_left, p_right) < 0:
                p_left, p_right = p_right, p_left

            # Push right boundary inward
            if self._triarea2(apex, right, p_right) <= 0.0:
                if np.array_equal(apex, right) or self._triarea2(apex, left, p_right) > 0.0:
                    # Tighten right side
                    right = p_right
                    i_right = i
                else:
                    # Right crosses left -> output left as waypoint
                    out.append(left)
                    apex = left
                    i_apex = i_left
                    left = apex
                    right = apex
                    i_left = i_apex
                    i_right = i_apex
                    continue

            # Push left boundary inward
            if self._triarea2(apex, left, p_left) >= 0.0:
                if np.array_equal(apex, left) or self._triarea2(apex, right, p_left) < 0.0:
                    # Tighten left
                    left = p_left
                    i_left = i
                else:
                    # Left crosses right -> output right as waypoint
                    out.append(right)
                    apex = right
                    i_apex = i_right
                    left = apex
                    right = apex
                    i_left = i_apex
                    i_right = i_apex
                    continue

        # Treat goal as last portal
        p_left = goal
        p_right = goal

        # Run one last funnel update with goal
        if self._triarea2(apex, right, p_right) <= 0.0:
            if np.array_equal(apex, right) or self._triarea2(apex, left, p_right) > 0.0:
                right = p_right
            else:
                out.append(left)
                apex = left
                left = apex
                right = apex

        if self._triarea2(apex, left, p_left) >= 0.0:
            if np.array_equal(apex, left) or self._triarea2(apex, right, p_left) < 0.0:
                left = p_left
            else:
                out.append(right)
                apex = right
                left = apex
                right = apex

        # return
        out.append(goal)
        return out

    def _debug_plot_astar(self, visited_list, start_id=None, goal_id=None):
        '''DEBUG FUNCTION TO VISUALIZE A* PATH'''
        import matplotlib.pyplot as plt

        plt.figure(figsize=(6, 6))

        # draw all triangles faint
        for tri in self.triangles:
            poly = self.vertices[tri]
            plt.fill(poly[:, 0], poly[:, 1],
                    edgecolor="lightgray", fill=False)

        # highlight visited
        for tri_id, visited in enumerate(visited_list):
            if not visited:
                continue
            tri = self.triangles[tri_id]
            poly = self.vertices[tri]
            plt.fill(poly[:, 0], poly[:, 1],
                    color="orange", alpha=0.3)

        # highlight start
        if start_id is not None:
            tri = self.triangles[start_id]
            poly = self.vertices[tri]
            plt.fill(poly[:, 0], poly[:, 1],
                    color="green", alpha=0.7)

        # highlight goal
        if goal_id is not None:
            tri = self.triangles[goal_id]
            poly = self.vertices[tri]
            plt.fill(poly[:, 0], poly[:, 1],
                    color="red", alpha=0.7)

        plt.gca().set_aspect("equal", adjustable="box")
        plt.show()

    def _astar_triangles(self, start_tri_id: int, goal_tri_id: int) -> list[int]:
        '''
        Used to find the path using A* algorithm.
        
        :param start_tri_id: The start triangle idx
        :type start_tri_id: int
        :param goal_tri_id: The goal triangle idx
        :type goal_tri_id: int
        :return: A path as a list of trig_idx
        :rtype: list[int]
        '''
        # already at goal
        if start_tri_id == goal_tri_id:
            return [self.centers[goal_tri_id]]

        def _do_astar():
            centers = self.centers
            neighbours = self.neighbours
            costs = self.costs

            n = len(centers)
            goal_x, goal_y = centers[goal_tri_id]

            # Preallocate arrays
            g_score = [float("inf")] * n
            came_from = [-1] * n
            visited = [False] * n

            g_score[start_tri_id] = 0.0

            heap = []
            heapq.heappush(heap, (0.0, start_tri_id))

            while heap:
                _, current = heapq.heappop(heap)

                if visited[current]:
                    continue
                visited[current] = True

                if current == goal_tri_id:
                    break

                base_g = g_score[current]

                # iterate neighbours by index (faster than zip)
                neighs = neighbours[current]
                edge_costs = costs[current]

                for k in range(len(neighs)):
                    nb = neighs[k]

                    if visited[nb]:
                        continue

                    tentative_g = base_g + edge_costs[k]

                    if tentative_g < g_score[nb]:
                        g_score[nb] = tentative_g
                        came_from[nb] = current

                        dx = centers[nb][0] - goal_x
                        dy = centers[nb][1] - goal_y
                        h = math.hypot(dx, dy)

                        heapq.heappush(heap, (tentative_g + h, nb))

            if came_from[goal_tri_id] == -1:
                self._debug_plot_astar(visited, start_tri_id, goal_tri_id)
                raise Exception((start_tri_id, goal_tri_id, centers[start_tri_id], centers[goal_tri_id]))
            
            return came_from

        # get the camefrom
        came_from: list[int] = _do_astar()

        # reconstruct path
        path = []
        cur = goal_tri_id
        while cur != -1:
            # add waypoint
            path.append(cur)
            cur = came_from[cur]

            # reach the start, can stop
            if cur == start_tri_id:
                break

        path.reverse()      # reverse as it is currently from goal to start

        # return triangle path
        return path

    def generate_path(
        self, 
        startx: float, 
        starty: float, 
        endx: float, 
        endy: float, 
        rng: random.Random
    ) -> np.ndarray:
        '''
        Main function to call to get a smooth path.
        
        :type startx: float
        :type starty: float
        :type endx: float
        :type endy: float
        :type rng: random.Random
        :return: Path waypoints of list[tuple[float,float]...] as np.ndarray
        :rtype: np.ndarray
        '''

        start = (startx, starty)
        goal = (endx, endy)

        start_tri_id: int = self._find_triangle_id(start)
        goal_tri_id: int = self._find_triangle_id(goal)

        if start_tri_id is None or goal_tri_id is None:
            return np.asarray([start, goal])

        # ---------------------------------------------------------------------
        # Check cache
        # ---------------------------------------------------------------------
        cache_key = (start_tri_id, goal_tri_id)
        smooth = self._smooth_path_cache.get(cache_key, None)
        if smooth is not None:
            return np.vstack([np.asarray(start), smooth])

        # ---------------------------------------------------------------------
        # A* search to get triangle path
        # ---------------------------------------------------------------------
        path_triangles = self._astar_triangles(start_tri_id, goal_tri_id)

        # ---------------------------------------------------------------------
        # Funnel preparation: extract portals between triangle pairs
        # ---------------------------------------------------------------------
        def get_portal(triA: int, triB: int):
            return self.portals[(triA, triB)]
        
        # ---------------------------------------------------------------------
        # Run funnel algorithm
        # ---------------------------------------------------------------------
        smooth = self._funnel_smooth(start, goal, path_triangles, get_portal)

        # # Debug plot path
        # self._draw_path([start] + smooth, path_triangles)

        # ----------------------------------------------
        # Save smooth path to cache
        # ----------------------------------------------
        smooth = np.asarray(smooth)
        self._smooth_path_cache[cache_key] = smooth

        # return path
        return np.vstack([np.asarray(start), smooth])

    # ============================================================
    # Visual Debug
    # ============================================================

    def _display_mesh(self):
        '''
        DEBUG FUNCTION TO VISUALIZE MESH.
        '''
        plt.figure(figsize=(6, 6))

        # Plot triangulation
        for tri in self.triangles:
            poly = self.vertices[tri]
            plt.fill(poly[:, 0], poly[:, 1], edgecolor="lightgray", fill=False)

        # Plot obstacle polygons
        for obs in self.obstacles:
            x, y = obs.exterior.xy
            plt.fill(x, y, color="black", alpha=0.5)

        plt.gca().set_aspect("equal", adjustable="box")
        plt.show()

    def _draw_path(self, smooth_path: list[tuple[float,float]], original_path_trig_ids: list[int] = None):
        """DEBUG FUNCTION TO VIEW A PATH"""

        if smooth_path is None or len(smooth_path) == 0:
            return
        
        plt.figure(figsize=(6, 6))

        # Plot triangulation
        for tri in self.triangles:
            poly = self.vertices[tri]
            plt.fill(poly[:, 0], poly[:, 1], edgecolor="lightgray", fill=False)

        # Plot obstacle polygons
        for obs in self.obstacles:
            x, y = obs.exterior.xy
            plt.fill(x, y, color="black", alpha=0.5)

        # draw original path
        if original_path_trig_ids:
            og_path_pts = [self.centers[trig_id] for trig_id in original_path_trig_ids]
            cx, cy = zip(*og_path_pts)
            plt.plot(cx, cy, "-o", color="red", linewidth=2)

        # Plot smooth path
        cx, cy = zip(*smooth_path)
        plt.plot(cx, cy, "-o", color="blue", linewidth=2)

        # Start/Goal Markers
        plt.scatter([smooth_path[0][0]], [smooth_path[0][1]], color="green", s=80)

        plt.tight_layout()
        plt.gca().set_aspect("equal", adjustable="box")
        plt.show()



