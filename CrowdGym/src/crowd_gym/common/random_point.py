import random, math
import shapely


class RandomPointGenerator:

    @classmethod
    def uniform_agents_in_polygon(
        cls,
        poly: list[tuple[float, float]],
        min_dist: float,
        rng_seed: int,
        k: int,
        buffer: float | None = None,
        max_attempts_per_point: int = 100
    ):
        """
        Uses Fast Poisson Disk Sampling in Arbitrary Dimensions.

        href: https://www.cs.ubc.ca/~rbridson/docs/bridson-siggraph07-poissondisk.pdf
        """

        rng = random.Random(rng_seed)

        polygon = shapely.Polygon(poly)
        if not polygon.is_valid or polygon.is_empty:
            return []

        if buffer is None:
            buffer = min_dist / 2

        polygon = polygon.buffer(-buffer)
        if polygon.is_empty:
            return []

        xmin, ymin, xmax, ymax = polygon.bounds

        # --------------------------------------------------
        # Spatial grid
        # --------------------------------------------------
        cell_size = min_dist / math.sqrt(2)
        grid_w = int((xmax - xmin) / cell_size) + 1
        grid_h = int((ymax - ymin) / cell_size) + 1
        grid = [[None for _ in range(grid_h)] for _ in range(grid_w)]

        def grid_coords(p):
            return int((p[0] - xmin) / cell_size), int((p[1] - ymin) / cell_size)

        def has_neighbor(p):
            gx, gy = grid_coords(p)

            for i in range(max(0, gx - 2), min(grid_w, gx + 3)):
                for j in range(max(0, gy - 2), min(grid_h, gy + 3)):
                    q = grid[i][j]
                    if q is None:
                        continue
                    dx = p[0] - q[0]
                    dy = p[1] - q[1]
                    if dx * dx + dy * dy < min_dist * min_dist:
                        return True
            return False

        # --------------------------------------------------
        # Global sampling
        # --------------------------------------------------
        samples = []

        for _ in range(k):

            attempts = 0

            while attempts < max_attempts_per_point:
                attempts += 1

                p = (
                    rng.uniform(xmin, xmax),
                    rng.uniform(ymin, ymax)
                )

                if not polygon.contains(shapely.Point(p)):
                    continue

                if has_neighbor(p):
                    continue

                # accept
                samples.append(p)
                gx, gy = grid_coords(p)
                grid[gx][gy] = p
                break

        return samples

