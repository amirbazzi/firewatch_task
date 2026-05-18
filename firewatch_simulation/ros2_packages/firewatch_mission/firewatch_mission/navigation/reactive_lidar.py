from __future__ import annotations

from dataclasses import dataclass
import heapq
import math


@dataclass(frozen=True)
class LidarScan2D:
    ranges: tuple[float, ...]
    angle_min: float
    angle_step: float
    range_min: float
    range_max: float


@dataclass(frozen=True)
class LidarNavigatorConfig:
    max_body_angle_rad: float = math.pi
    vehicle_radius_m: float = 0.45
    clearance_margin_m: float = 0.55
    local_goal_distance_m: float = 16.0
    grid_resolution_m: float = 0.3
    grid_horizon_m: float = 22.0
    grid_half_width_m: float = 18.0
    waypoint_tolerance_m: float = 0.45
    path_lookahead_m: float = 1.0
    frontier_progress_weight: float = 1.0
    frontier_lateral_weight: float = 0.35
    frontier_clearance_weight: float = 0.25
    passage_min_depth_m: float = 5.0
    passage_extra_clearance_m: float = 0.4
    passage_max_goal_error_rad: float = math.radians(120.0)
    passage_range_jump_m: float = 1.0
    passage_crossing_margin_m: float = 2.0
    passage_max_angular_width_rad: float = math.radians(150.0)


@dataclass(frozen=True)
class LidarNavigationDecision:
    status: str
    mode: str
    body_angle_rad: float
    selected_clearance_m: float
    goal_clearance_m: float
    direct_clearance_m: float
    hold_position: bool = False
    path_body: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class _PassageCandidate:
    center_angle_rad: float
    depth_m: float
    width_m: float
    goal_error_rad: float
    score: float


@dataclass
class _OccupancyGrid:
    cells: list[list[int]]
    x_min: float
    y_min: float
    resolution: float

    @property
    def rows(self) -> int:
        return len(self.cells)

    @property
    def cols(self) -> int:
        return len(self.cells[0]) if self.cells else 0

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.rows and 0 <= col < self.cols

    def cell(self, x: float, y: float) -> tuple[int, int] | None:
        col = int(round((x - self.x_min) / self.resolution))
        row = int(round((y - self.y_min) / self.resolution))
        return (row, col) if self.in_bounds(row, col) else None

    def point(self, cell: tuple[int, int]) -> tuple[float, float]:
        row, col = cell
        return self.x_min + col * self.resolution, self.y_min + row * self.resolution

    def is_free(self, cell: tuple[int, int]) -> bool:
        row, col = cell
        return self.in_bounds(row, col) and self.cells[row][col] == 1


class LidarReactiveNavigator:
    """Pure local LiDAR planner.

    The caller supplies a 2D scan in body frame and a goal angle in body frame.
    This class does not know about fire, smoke, PX4, Gazebo, or ROS.
    """

    def __init__(self, config: LidarNavigatorConfig | None = None) -> None:
        self.config = config or LidarNavigatorConfig()
        self.mode = "local_plan"

    def reset(self) -> None:
        self.mode = "local_plan"

    def decide(
        self,
        scan: LidarScan2D,
        goal_angle_body_rad: float,
    ) -> LidarNavigationDecision:
        goal_angle = _wrap_pi(goal_angle_body_rad)
        direct_clearance = min_range(scan, goal_angle, math.radians(10.0))
        grid = self._build_grid(scan)
        start = grid.cell(0.0, 0.0)
        self._mark_disc_free(grid, 0.0, 0.0, self.config.vehicle_radius_m)
        if start is None:
            return LidarNavigationDecision(
                status="blocked_hold",
                mode=self.mode,
                body_angle_rad=0.0,
                selected_clearance_m=0.0,
                goal_clearance_m=0.0,
                direct_clearance_m=0.0,
                hold_position=True,
            )
        goal_xy = self._target_xy(goal_angle)
        goal_cell = self._nearest_free_cell(grid, goal_xy)
        costs, parents = self._dijkstra(grid, start)
        reachable = set(costs)
        goal_clearance = self._distance_to_nearest_occupied(grid, goal_xy)

        if goal_cell is not None and goal_cell in reachable:
            target = goal_cell
            status = "direct_path_clear" if abs(_wrap_pi(self._path_initial_angle(grid, parents, start, target) - goal_angle)) < math.radians(12.0) else "path_follow"
        else:
            target = self._best_frontier_cell(grid, reachable, goal_angle)
            status = "frontier_path"

        if target is None:
            passage = self._select_passage(scan, goal_angle)
            if passage is not None:
                path_body = self._centerline_path(passage.center_angle_rad, passage.depth_m)
                if self._path_is_free(grid, path_body):
                    return LidarNavigationDecision(
                        status="passage_center",
                        mode=self.mode,
                        body_angle_rad=passage.center_angle_rad,
                        selected_clearance_m=passage.depth_m,
                        goal_clearance_m=passage.width_m,
                        direct_clearance_m=direct_clearance,
                        path_body=path_body,
                    )

        if target is None or target == start:
            return LidarNavigationDecision(
                status="blocked_hold",
                mode=self.mode,
                body_angle_rad=0.0,
                selected_clearance_m=0.0,
                goal_clearance_m=goal_clearance,
                direct_clearance_m=direct_clearance,
                hold_position=True,
            )

        path_cells = self._reconstruct_path(parents, start, target)
        path_body = tuple(grid.point(cell) for cell in path_cells)
        if not path_body or math.hypot(path_body[-1][0], path_body[-1][1]) <= self.config.waypoint_tolerance_m + grid.resolution:
            return LidarNavigationDecision(
                status="blocked_hold",
                mode=self.mode,
                body_angle_rad=0.0,
                selected_clearance_m=0.0,
                goal_clearance_m=goal_clearance,
                direct_clearance_m=direct_clearance,
                hold_position=True,
            )
        next_xy = self._lookahead_point(path_body)
        body_angle = math.atan2(next_xy[1], next_xy[0])
        selected_clearance = math.hypot(path_body[-1][0], path_body[-1][1])
        return LidarNavigationDecision(
            status=status,
            mode=self.mode,
            body_angle_rad=body_angle,
            selected_clearance_m=selected_clearance,
            goal_clearance_m=goal_clearance,
            direct_clearance_m=direct_clearance,
            path_body=path_body,
        )

    def _select_passage(self, scan: LidarScan2D, goal_angle: float) -> _PassageCandidate | None:
        if len(scan.ranges) < 3 or scan.angle_step <= 0.0:
            return None
        ranges = [normalized_range(scan, item) for item in scan.ranges]
        segments = self._range_discontinuity_segments(scan, ranges)
        minimum_width = 2.0 * (self.config.vehicle_radius_m + self.config.clearance_margin_m) + self.config.passage_extra_clearance_m
        candidates: list[_PassageCandidate] = []
        for start, end in segments:
            angular_width = max(scan.angle_step, (end - start) * scan.angle_step)
            if angular_width > self.config.passage_max_angular_width_rad:
                continue
            left_index = start % len(scan.ranges)
            right_index = (end + 1) % len(scan.ranges)
            left_obstacle = ranges[left_index]
            right_obstacle = ranges[right_index]
            left_angle = scan.angle_min + left_index * scan.angle_step
            right_angle = scan.angle_min + right_index * scan.angle_step
            left_xy = (left_obstacle * math.cos(left_angle), left_obstacle * math.sin(left_angle))
            right_xy = (right_obstacle * math.cos(right_angle), right_obstacle * math.sin(right_angle))
            width = math.hypot(right_xy[0] - left_xy[0], right_xy[1] - left_xy[1])
            if width < minimum_width:
                continue
            center_xy = ((left_xy[0] + right_xy[0]) * 0.5, (left_xy[1] + right_xy[1]) * 0.5)
            center_distance = math.hypot(center_xy[0], center_xy[1])
            if center_distance <= self.config.vehicle_radius_m:
                continue
            center_angle = math.atan2(center_xy[1], center_xy[0])
            goal_error = _wrap_pi(center_angle - goal_angle)
            if abs(goal_error) > self.config.passage_max_goal_error_rad:
                continue
            progress = math.cos(goal_error) * min(self.config.local_goal_distance_m, self.config.grid_horizon_m)
            if progress <= self.config.vehicle_radius_m:
                continue
            score = progress - 0.65 * abs(math.sin(goal_error)) * self.config.local_goal_distance_m + 0.15 * width
            depth = min(
                self.config.local_goal_distance_m,
                self.config.grid_horizon_m,
                max(center_distance + self.config.passage_crossing_margin_m, self.config.path_lookahead_m),
            )
            candidates.append(
                _PassageCandidate(
                    center_angle_rad=center_angle,
                    depth_m=depth,
                    width_m=width,
                    goal_error_rad=goal_error,
                    score=score,
                )
            )
        if not candidates:
            return None
        return max(candidates, key=lambda item: item.score)

    def _range_discontinuity_segments(self, scan: LidarScan2D, ranges: list[float]) -> list[tuple[int, int]]:
        count = len(ranges)
        max_near = min(scan.range_max * 0.98, self.config.grid_horizon_m)
        jump = max(self.config.passage_range_jump_m, self.config.vehicle_radius_m + self.config.clearance_margin_m)
        starts: list[int] = []
        ends: list[int] = []
        for index in range(count):
            next_index = (index + 1) % count
            current = ranges[index]
            following = ranges[next_index]
            if current < max_near and following - current >= jump:
                starts.append(index)
            if current - following >= jump and following < max_near:
                ends.append(index)
        segments: list[tuple[int, int]] = []
        for start in starts:
            for offset in range(1, count):
                candidate_end = (start + offset) % count
                if candidate_end not in ends:
                    continue
                interior_count = offset
                if interior_count < 2:
                    break
                segments.append(self._normalize_segment(start, candidate_end, count))
                break
        return segments

    def _open_segments(self, open_beams: list[bool]) -> list[tuple[int, int]]:
        if not any(open_beams) or all(open_beams):
            return []
        count = len(open_beams)
        start_index = 0
        while start_index < count and open_beams[start_index]:
            start_index += 1
        ordered = open_beams[start_index:] + open_beams[:start_index]
        segments: list[tuple[int, int]] = []
        segment_start: int | None = None
        for offset, is_open in enumerate(ordered):
            real_index = (start_index + offset) % count
            if is_open and segment_start is None:
                segment_start = real_index
            elif not is_open and segment_start is not None:
                end_index = (start_index + offset - 1) % count
                segments.append(self._normalize_segment(segment_start, end_index, count))
                segment_start = None
        if segment_start is not None:
            end_index = (start_index + count - 1) % count
            segments.append(self._normalize_segment(segment_start, end_index, count))
        return segments

    def _normalize_segment(self, start: int, end: int, count: int) -> tuple[int, int]:
        return (start, end) if end >= start else (start, end + count)

    def _centerline_path(self, angle: float, distance: float) -> tuple[tuple[float, float], ...]:
        step = max(self.config.grid_resolution_m, self.config.path_lookahead_m * 0.5)
        points: list[tuple[float, float]] = [(0.0, 0.0)]
        traveled = step
        while traveled < distance:
            points.append((traveled * math.cos(angle), traveled * math.sin(angle)))
            traveled += step
        points.append((distance * math.cos(angle), distance * math.sin(angle)))
        return tuple(points)

    def _path_is_free(self, grid: _OccupancyGrid, path: tuple[tuple[float, float], ...]) -> bool:
        if not path:
            return False
        previous = path[0]
        for point in path:
            if not self._point_is_free(grid, point):
                return False
            segment = math.hypot(point[0] - previous[0], point[1] - previous[1])
            steps = max(1, int(math.ceil(segment / max(grid.resolution * 0.5, 1e-6))))
            for step in range(1, steps + 1):
                ratio = step / steps
                sample = (
                    previous[0] + (point[0] - previous[0]) * ratio,
                    previous[1] + (point[1] - previous[1]) * ratio,
                )
                if not self._point_is_free(grid, sample):
                    return False
            previous = point
        return True

    def _point_is_free(self, grid: _OccupancyGrid, point: tuple[float, float]) -> bool:
        cell = grid.cell(*point)
        return cell is not None and grid.is_free(cell)

    def _build_grid(self, scan: LidarScan2D) -> _OccupancyGrid:
        resolution = max(0.05, self.config.grid_resolution_m)
        x_min = -self.config.grid_half_width_m
        x_max = self.config.grid_horizon_m
        y_min = -self.config.grid_half_width_m
        y_max = self.config.grid_half_width_m
        cols = int(round((x_max - x_min) / resolution)) + 1
        rows = int(round((y_max - y_min) / resolution)) + 1
        grid = _OccupancyGrid([[0 for _ in range(cols)] for _ in range(rows)], x_min, y_min, resolution)
        occupied: set[tuple[int, int]] = set()
        for index, raw_distance in enumerate(scan.ranges):
            angle = scan.angle_min + index * scan.angle_step
            if abs(angle) > self.config.max_body_angle_rad:
                continue
            distance = normalized_range(scan, raw_distance)
            if distance <= scan.range_min:
                continue
            observed_obstacle = math.isfinite(raw_distance) and raw_distance < scan.range_max * 0.98
            ray_distance = min(distance, self.config.grid_horizon_m)
            free_distance = max(0.0, ray_distance - (resolution if observed_obstacle else 0.0))
            steps = max(1, int(free_distance / (resolution * 0.5)))
            for step in range(steps + 1):
                r = min(free_distance, step * resolution * 0.5)
                cell = grid.cell(r * math.cos(angle), r * math.sin(angle))
                if cell is not None:
                    row, col = cell
                    if grid.cells[row][col] != 2:
                        grid.cells[row][col] = 1
            if observed_obstacle and distance <= self.config.grid_horizon_m:
                obstacle_cell = grid.cell(distance * math.cos(angle), distance * math.sin(angle))
                if obstacle_cell is not None:
                    occupied.add(obstacle_cell)
        for row, col in occupied:
            grid.cells[row][col] = 2
        self._inflate_occupied(grid, occupied)
        return grid

    def _inflate_occupied(self, grid: _OccupancyGrid, occupied: set[tuple[int, int]]) -> None:
        radius = max(0.0, self.config.vehicle_radius_m + self.config.clearance_margin_m)
        cells = int(math.ceil(radius / grid.resolution))
        for row, col in occupied:
            for d_row in range(-cells, cells + 1):
                for d_col in range(-cells, cells + 1):
                    if math.hypot(d_col * grid.resolution, d_row * grid.resolution) > radius:
                        continue
                    candidate = (row + d_row, col + d_col)
                    if grid.in_bounds(*candidate):
                        grid.cells[candidate[0]][candidate[1]] = 2

    def _mark_disc_free(self, grid: _OccupancyGrid, x: float, y: float, radius: float) -> None:
        cells = int(math.ceil(max(0.0, radius) / grid.resolution))
        center = grid.cell(x, y)
        if center is None:
            return
        row, col = center
        for d_row in range(-cells, cells + 1):
            for d_col in range(-cells, cells + 1):
                candidate = (row + d_row, col + d_col)
                if grid.in_bounds(*candidate):
                    grid.cells[candidate[0]][candidate[1]] = 1

    def _target_xy(self, goal_angle: float) -> tuple[float, float]:
        distance = max(self.config.grid_resolution_m, self.config.local_goal_distance_m)
        return distance * math.cos(goal_angle), distance * math.sin(goal_angle)

    def _nearest_free_cell(self, grid: _OccupancyGrid, point: tuple[float, float]) -> tuple[int, int] | None:
        center = grid.cell(*point)
        if center is None:
            return None
        if grid.is_free(center):
            return center
        max_radius = int(math.ceil(max(self.config.vehicle_radius_m, self.config.clearance_margin_m) / grid.resolution)) + 8
        best: tuple[int, int] | None = None
        best_distance = math.inf
        for radius in range(1, max_radius + 1):
            for d_row in range(-radius, radius + 1):
                for d_col in range(-radius, radius + 1):
                    if abs(d_row) != radius and abs(d_col) != radius:
                        continue
                    candidate = (center[0] + d_row, center[1] + d_col)
                    if not grid.is_free(candidate):
                        continue
                    x, y = grid.point(candidate)
                    distance = math.hypot(x - point[0], y - point[1])
                    if distance < best_distance:
                        best = candidate
                        best_distance = distance
            if best is not None:
                return best
        return None

    def _dijkstra(
        self,
        grid: _OccupancyGrid,
        start: tuple[int, int],
    ) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], tuple[int, int]]]:
        costs: dict[tuple[int, int], float] = {start: 0.0}
        parents: dict[tuple[int, int], tuple[int, int]] = {}
        heap: list[tuple[float, tuple[int, int]]] = [(0.0, start)]
        while heap:
            cost, cell = heapq.heappop(heap)
            if cost > costs[cell]:
                continue
            for neighbor, step_cost in self._neighbors(grid, cell):
                new_cost = cost + step_cost
                if new_cost >= costs.get(neighbor, math.inf):
                    continue
                costs[neighbor] = new_cost
                parents[neighbor] = cell
                heapq.heappush(heap, (new_cost, neighbor))
        return costs, parents

    def _neighbors(self, grid: _OccupancyGrid, cell: tuple[int, int]) -> list[tuple[tuple[int, int], float]]:
        result: list[tuple[tuple[int, int], float]] = []
        row, col = cell
        for d_row in (-1, 0, 1):
            for d_col in (-1, 0, 1):
                if d_row == 0 and d_col == 0:
                    continue
                neighbor = (row + d_row, col + d_col)
                if not grid.is_free(neighbor):
                    continue
                if d_row != 0 and d_col != 0:
                    if not grid.is_free((row + d_row, col)) or not grid.is_free((row, col + d_col)):
                        continue
                result.append((neighbor, math.hypot(d_row, d_col) * grid.resolution))
        return result

    def _best_frontier_cell(
        self,
        grid: _OccupancyGrid,
        reachable: set[tuple[int, int]],
        goal_angle: float,
    ) -> tuple[int, int] | None:
        goal_unit = (math.cos(goal_angle), math.sin(goal_angle))
        best: tuple[int, int] | None = None
        best_score = -math.inf
        for cell in reachable:
            x, y = grid.point(cell)
            distance = math.hypot(x, y)
            if distance < max(grid.resolution, self.config.waypoint_tolerance_m):
                continue
            progress = x * goal_unit[0] + y * goal_unit[1]
            if progress <= grid.resolution:
                continue
            lateral = abs(x * goal_unit[1] - y * goal_unit[0])
            clearance = self._distance_to_nearest_occupied(grid, (x, y))
            score = (
                self.config.frontier_progress_weight * progress
                - self.config.frontier_lateral_weight * lateral
                + self.config.frontier_clearance_weight * clearance
            )
            if score > best_score:
                best_score = score
                best = cell
        return best

    def _distance_to_nearest_occupied(self, grid: _OccupancyGrid, point: tuple[float, float]) -> float:
        best = math.inf
        for row in range(grid.rows):
            for col in range(grid.cols):
                if grid.cells[row][col] != 2:
                    continue
                x, y = grid.point((row, col))
                best = min(best, math.hypot(x - point[0], y - point[1]))
        return self.config.grid_horizon_m if best == math.inf else best

    def _reconstruct_path(
        self,
        parents: dict[tuple[int, int], tuple[int, int]],
        start: tuple[int, int],
        target: tuple[int, int],
    ) -> list[tuple[int, int]]:
        path = [target]
        while path[-1] != start:
            parent = parents.get(path[-1])
            if parent is None:
                break
            path.append(parent)
        path.reverse()
        return path

    def _lookahead_point(self, path: tuple[tuple[float, float], ...]) -> tuple[float, float]:
        if not path:
            return (0.0, 0.0)
        previous = path[0]
        distance = 0.0
        for point in path[1:]:
            distance += math.hypot(point[0] - previous[0], point[1] - previous[1])
            if distance >= self.config.path_lookahead_m:
                return point
            previous = point
        return path[-1]

    def _path_initial_angle(
        self,
        grid: _OccupancyGrid,
        parents: dict[tuple[int, int], tuple[int, int]],
        start: tuple[int, int],
        target: tuple[int, int],
    ) -> float:
        path = self._reconstruct_path(parents, start, target)
        points = tuple(grid.point(cell) for cell in path)
        point = self._lookahead_point(points)
        return math.atan2(point[1], point[0])


class SmokeBearingTracker:
    def __init__(self, alpha: float, gate_rad: float) -> None:
        self.alpha = min(1.0, max(0.0, alpha))
        self.gate_rad = max(0.0, gate_rad)
        self.bearing_rad: float | None = None
        self.last_observed_s = -1.0

    def reset(self) -> None:
        self.bearing_rad = None
        self.last_observed_s = -1.0

    def update(self, measured_rad: float, observed_s: float) -> tuple[float, str, float]:
        if observed_s <= self.last_observed_s and self.bearing_rad is not None:
            return self.bearing_rad, "stale", 0.0
        self.last_observed_s = observed_s
        measured = _wrap_pi(measured_rad)
        if self.bearing_rad is None:
            self.bearing_rad = measured
            return self.bearing_rad, "locked", 0.0
        error = _wrap_pi(measured - self.bearing_rad)
        if abs(error) > self.gate_rad:
            return self.bearing_rad, "ignored_jump", error
        self.bearing_rad = _wrap_pi(self.bearing_rad + error * self.alpha)
        return self.bearing_rad, "refined", error


def min_range(scan: LidarScan2D, center_angle: float, width_rad: float) -> float:
    half_width = max(width_rad / 2.0, scan.angle_step)
    best = math.inf
    for index, distance in enumerate(scan.ranges):
        distance = normalized_range(scan, distance)
        if distance <= scan.range_min:
            continue
        angle = scan.angle_min + index * scan.angle_step
        if abs(_wrap_pi(angle - center_angle)) <= half_width:
            best = min(best, distance)
    return scan.range_max if best == math.inf else best


def normalized_range(scan: LidarScan2D, distance: float) -> float:
    if not math.isfinite(distance):
        return scan.range_max
    return min(max(distance, scan.range_min), scan.range_max)


def scan_half_width(scan: LidarScan2D) -> float:
    left = abs(_wrap_pi(scan.angle_min + (len(scan.ranges) - 1) * scan.angle_step))
    right = abs(scan.angle_min)
    return min(left, right)


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi
