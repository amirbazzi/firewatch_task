from __future__ import annotations

import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from firewatch_mission.common.frames import bearing_to_ned_velocity
from firewatch_mission.common.frames import wrap_pi
from firewatch_mission.msg_like.types import AvoidanceStatus
from firewatch_mission.msg_like.types import decode_std
from firewatch_mission.msg_like.types import encode_std
from firewatch_mission.navigation.reactive_lidar import LidarNavigationDecision
from firewatch_mission.navigation.reactive_lidar import LidarNavigatorConfig
from firewatch_mission.navigation.reactive_lidar import LidarReactiveNavigator
from firewatch_mission.navigation.reactive_lidar import LidarScan2D


class ObstacleAvoidanceNode(Node):
    def __init__(self) -> None:
        super().__init__("firewatch_obstacle_avoidance")
        self.declare_parameter("command_hz", 8.0)
        self.declare_parameter("default_altitude_m", 6.75)
        self.declare_parameter("lidar_positive_angle_is_left", True)
        self.declare_parameter("max_body_angle_deg", 180.0)
        self.declare_parameter("vehicle_radius_m", 0.45)
        self.declare_parameter("clearance_margin_m", 0.55)
        self.declare_parameter("local_goal_distance_m", 16.0)
        self.declare_parameter("replan_distance_m", 3.5)
        self.declare_parameter("plan_hold_s", 0.8)
        self.declare_parameter("grid_resolution_m", 0.30)
        self.declare_parameter("grid_horizon_m", 22.0)
        self.declare_parameter("grid_half_width_m", 18.0)
        self.declare_parameter("waypoint_tolerance_m", 0.45)
        self.declare_parameter("path_lookahead_m", 1.0)
        self.declare_parameter("path_follow_speed_m_s", 0.6)
        self.declare_parameter("frontier_progress_weight", 1.0)
        self.declare_parameter("frontier_lateral_weight", 0.35)
        self.declare_parameter("frontier_clearance_weight", 0.25)
        self.declare_parameter("passage_min_depth_m", 5.0)
        self.declare_parameter("passage_extra_clearance_m", 0.4)
        self.declare_parameter("passage_max_goal_error_deg", 120.0)
        self.declare_parameter("passage_range_jump_m", 1.0)
        self.declare_parameter("passage_crossing_margin_m", 2.0)
        self.declare_parameter("passage_max_angular_width_deg", 150.0)
        self.declare_parameter("centerline_cross_track_gain", 0.45)
        self.declare_parameter("replan_bearing_change_deg", 12.0)
        self.declare_parameter("opening_log_interval_s", 2.0)
        self.declare_parameter("course_line_correction_activation_m", 1.5)
        self.declare_parameter("course_line_correction_lookahead_m", 5.0)
        self.declare_parameter("course_line_correction_max_deg", 75.0)
        self.declare_parameter("minimum_dominant_progress_m", 0.25)

        self._navigator = LidarReactiveNavigator(
            LidarNavigatorConfig(
                max_body_angle_rad=math.radians(float(self.get_parameter("max_body_angle_deg").value)),
                vehicle_radius_m=float(self.get_parameter("vehicle_radius_m").value),
                clearance_margin_m=float(self.get_parameter("clearance_margin_m").value),
                local_goal_distance_m=float(self.get_parameter("local_goal_distance_m").value),
                grid_resolution_m=float(self.get_parameter("grid_resolution_m").value),
                grid_horizon_m=float(self.get_parameter("grid_horizon_m").value),
                grid_half_width_m=float(self.get_parameter("grid_half_width_m").value),
                waypoint_tolerance_m=float(self.get_parameter("waypoint_tolerance_m").value),
                path_lookahead_m=float(self.get_parameter("path_lookahead_m").value),
                frontier_progress_weight=float(self.get_parameter("frontier_progress_weight").value),
                frontier_lateral_weight=float(self.get_parameter("frontier_lateral_weight").value),
                frontier_clearance_weight=float(self.get_parameter("frontier_clearance_weight").value),
                passage_min_depth_m=float(self.get_parameter("passage_min_depth_m").value),
                passage_extra_clearance_m=float(self.get_parameter("passage_extra_clearance_m").value),
                passage_max_goal_error_rad=math.radians(float(self.get_parameter("passage_max_goal_error_deg").value)),
                passage_range_jump_m=float(self.get_parameter("passage_range_jump_m").value),
                passage_crossing_margin_m=float(self.get_parameter("passage_crossing_margin_m").value),
                passage_max_angular_width_rad=math.radians(float(self.get_parameter("passage_max_angular_width_deg").value)),
            )
        )
        self._scan: LidarScan2D | None = None
        self._bearing: dict | None = None
        self._heading_ned = 0.0
        self._x_ned = 0.0
        self._y_ned = 0.0
        self._last_opening_log_s = -math.inf
        self._phase = "idle"
        self._phase_started_s = -math.inf
        self._plan_origin_xy_ned: tuple[float, float] | None = None
        self._plan_bearing_ned: float | None = None
        self._plan_waypoints_ned: list[tuple[float, float]] = []
        self._plan_index = 0
        self._plan_decision: LidarNavigationDecision | None = None
        self._velocity_pub = self.create_publisher(String, "/firewatch/nav/velocity", 10)
        self._status_pub = self.create_publisher(String, "/firewatch/nav/avoidance_status", 10)
        self.create_subscription(
            LaserScan,
            "/firewatch/lidar/scan",
            self._scan_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(String, "/firewatch/nav/desired_bearing", self._bearing_callback, 10)
        self.create_subscription(String, "/firewatch/vehicle/state", self._vehicle_state_callback, 10)
        self.create_timer(1.0 / max(1.0, float(self.get_parameter("command_hz").value)), self._timer_callback)
        self.get_logger().info("LiDAR obstacle avoidance ready.")

    def _scan_callback(self, msg: LaserScan) -> None:
        self._scan = LidarScan2D(
            ranges=tuple(float(item) for item in msg.ranges),
            angle_min=float(msg.angle_min),
            angle_step=float(msg.angle_increment),
            range_min=float(msg.range_min),
            range_max=float(msg.range_max),
        )

    def _bearing_callback(self, msg: String) -> None:
        data = decode_std(msg)
        self._bearing = data if bool(data.get("valid", True)) else None
        if self._bearing is None:
            self._reset_plan()

    def _vehicle_state_callback(self, msg: String) -> None:
        data = decode_std(msg)
        if bool(data.get("valid", False)):
            self._heading_ned = float(data.get("heading_ned_rad", 0.0))
            self._x_ned = float(data.get("x_ned", 0.0))
            self._y_ned = float(data.get("y_ned", 0.0))

    def _timer_callback(self) -> None:
        if self._scan is None or self._bearing is None:
            return
        yaw_bearing = float(self._bearing.get("bearing_ned_rad", self._heading_ned))
        planning_bearing = self._course_corrected_bearing(yaw_bearing)
        altitude_m = float(self._bearing.get("altitude_m", self.get_parameter("default_altitude_m").value))
        if self._should_start_planning(planning_bearing):
            self._start_planning(planning_bearing)
        if self._phase == "hover_planning":
            self._publish_hold("planning_hold", altitude_m, yaw_bearing=yaw_bearing)
            if self._now_s() - self._phase_started_s < float(self.get_parameter("plan_hold_s").value):
                return
            self._plan_segment(planning_bearing, yaw_bearing, altitude_m)
            return
        if self._phase == "execute_plan":
            self._execute_plan(planning_bearing, yaw_bearing, altitude_m)

    def _course_corrected_bearing(self, desired_bearing: float) -> float:
        return desired_bearing

    def _log_opening(self, status: str, body_angle_rad: float, clearance_m: float) -> None:
        if status not in ("passage_center", "path_follow", "frontier_path", "direct_path_clear"):
            return
        now_s = self.get_clock().now().nanoseconds * 1e-9
        interval_s = max(0.1, float(self.get_parameter("opening_log_interval_s").value))
        if now_s - self._last_opening_log_s < interval_s:
            return
        self._last_opening_log_s = now_s
        self.get_logger().info(
            "LiDAR opening detected: "
            f"status={status}, "
            f"body_angle={math.degrees(body_angle_rad):.1f}deg, "
            f"distance_ahead={clearance_m:.1f}m"
        )

    def _should_start_planning(self, desired_bearing: float) -> bool:
        if self._phase == "idle":
            return True
        if self._phase == "execute_plan" and self._plan_decision is not None and self._plan_decision.status == "passage_center":
            return False
        if self._phase == "execute_plan" and self._plan_origin_xy_ned is not None:
            dx = self._x_ned - self._plan_origin_xy_ned[0]
            dy = self._y_ned - self._plan_origin_xy_ned[1]
            return math.hypot(dx, dy) >= float(self.get_parameter("replan_distance_m").value)
        if self._plan_bearing_ned is None:
            return False
        threshold = math.radians(float(self.get_parameter("replan_bearing_change_deg").value))
        return abs(wrap_pi(desired_bearing - self._plan_bearing_ned)) > threshold

    def _start_planning(self, desired_bearing: float) -> None:
        self._phase = "hover_planning"
        self._phase_started_s = self._now_s()
        self._plan_origin_xy_ned = (self._x_ned, self._y_ned)
        self._plan_bearing_ned = desired_bearing
        self._plan_waypoints_ned = []
        self._plan_index = 0
        self._plan_decision = None

    def _plan_segment(self, planning_bearing: float, yaw_bearing: float, altitude_m: float) -> None:
        plan = self._select_plan(planning_bearing, yaw_bearing)
        if plan is None:
            self._publish_hold("blocked_hold", altitude_m, yaw_bearing=yaw_bearing)
            return
        decision, waypoints, selected_bearing = plan
        self._plan_decision = decision
        self._plan_bearing_ned = selected_bearing
        self._log_opening(decision.status, decision.body_angle_rad, decision.selected_clearance_m)
        self._plan_waypoints_ned = waypoints
        self._log_plan(decision)
        self._plan_index = 0
        self._phase = "execute_plan"
        self._phase_started_s = self._now_s()
        self._execute_plan(selected_bearing, yaw_bearing, altitude_m)

    def _select_plan(
        self,
        planning_bearing: float,
        yaw_bearing: float,
    ) -> tuple[LidarNavigationDecision, list[tuple[float, float]], float] | None:
        plans = [
            plan
            for candidate in self._candidate_plan_bearings(planning_bearing)
            if (plan := self._plan_for_candidate(candidate, yaw_bearing, planning_bearing)) is not None
        ]
        if not plans:
            return None
        decision, waypoints, selected_bearing, _ = max(plans, key=lambda item: item[3])
        return decision, waypoints, selected_bearing

    def _plan_for_candidate(
        self,
        candidate_bearing: float,
        yaw_bearing: float,
        planning_bearing: float,
    ) -> tuple[LidarNavigationDecision, list[tuple[float, float]], float, float] | None:
        decision = self._decide_for_bearing(candidate_bearing)
        if decision.hold_position or not decision.path_body:
            return None
        waypoints = self._body_path_to_ned(decision.path_body, self._heading_ned, self._x_ned, self._y_ned)
        if not waypoints:
            return None
        score = self._score_plan_endpoint(waypoints[-1], yaw_bearing, candidate_bearing, planning_bearing)
        if score is None:
            return None
        return decision, waypoints, candidate_bearing, score

    def _candidate_plan_bearings(self, planning_bearing: float) -> tuple[float, ...]:
        candidates = [
            planning_bearing,
            self._dominant_axis_bearing(planning_bearing),
        ]
        unique: list[float] = []
        for bearing in candidates:
            if all(abs(wrap_pi(bearing - existing)) > math.radians(5.0) for existing in unique):
                unique.append(bearing)
        return tuple(unique)

    def _dominant_axis_bearing(self, bearing: float) -> float:
        north_component = math.cos(bearing)
        east_component = math.sin(bearing)
        if abs(east_component) >= abs(north_component):
            return math.pi / 2.0 if east_component >= 0.0 else -math.pi / 2.0
        return 0.0 if north_component >= 0.0 else math.pi

    def _decide_for_bearing(self, desired_bearing: float) -> LidarNavigationDecision:
        positive_left = bool(self.get_parameter("lidar_positive_angle_is_left").value)
        bearing_error = wrap_pi(desired_bearing - self._heading_ned)
        goal_body = -bearing_error if positive_left else bearing_error
        return self._navigator.decide(self._scan, goal_body)

    def _score_plan_endpoint(
        self,
        endpoint_ned: tuple[float, float],
        yaw_bearing: float,
        candidate_bearing: float,
        planning_bearing: float,
    ) -> float | None:
        minimum_progress = float(self.get_parameter("minimum_dominant_progress_m").value)
        dx = endpoint_ned[0] - self._x_ned
        dy = endpoint_ned[1] - self._y_ned
        route_bearing = self._dominant_axis_bearing(planning_bearing)
        route_x = math.cos(route_bearing)
        route_y = math.sin(route_bearing)
        progress_gain = dx * route_x + dy * route_y
        if progress_gain < minimum_progress:
            return None
        lateral = abs(dx * route_y - dy * route_x)
        candidate_alignment_penalty = abs(wrap_pi(candidate_bearing - planning_bearing))
        route_alignment_penalty = abs(wrap_pi(math.atan2(dy, dx) - planning_bearing))
        distance = math.hypot(endpoint_ned[0] - self._x_ned, endpoint_ned[1] - self._y_ned)
        return (
            3.0 * progress_gain
            + 0.10 * distance
            - 0.08 * lateral
            - 0.20 * candidate_alignment_penalty
            - 0.10 * route_alignment_penalty
        )

    def _route_metrics(self, point_ned: tuple[float, float], route_bearing: float) -> tuple[float, float]:
        if self._bearing is not None and "origin_x_ned" in self._bearing and "origin_y_ned" in self._bearing:
            origin_x = float(self._bearing["origin_x_ned"])
            origin_y = float(self._bearing["origin_y_ned"])
        else:
            origin_x, origin_y = self._x_ned, self._y_ned
        dx = point_ned[0] - origin_x
        dy = point_ned[1] - origin_y
        route_x = math.cos(route_bearing)
        route_y = math.sin(route_bearing)
        progress = dx * route_x + dy * route_y
        cross_track = dx * route_y - dy * route_x
        return progress, cross_track

    def _dominant_progress(self, dx_ned: float, dy_ned: float, bearing: float) -> float:
        north_component = math.cos(bearing)
        east_component = math.sin(bearing)
        if abs(east_component) >= abs(north_component):
            return dy_ned if east_component >= 0.0 else -dy_ned
        return dx_ned if north_component >= 0.0 else -dx_ned

    def _log_plan(self, decision: LidarNavigationDecision) -> None:
        end_x, end_y = self._plan_waypoints_ned[-1] if self._plan_waypoints_ned else (self._x_ned, self._y_ned)
        positive_left = bool(self.get_parameter("lidar_positive_angle_is_left").value)
        steering_ned = wrap_pi(self._heading_ned - decision.body_angle_rad if positive_left else self._heading_ned + decision.body_angle_rad)
        self.get_logger().info(
            "LiDAR plan selected: "
            f"status={decision.status}, "
            f"body_angle={math.degrees(decision.body_angle_rad):.1f}deg, "
            f"steering={math.degrees(steering_ned):.1f}deg, "
            f"origin=({self._x_ned:.2f},{self._y_ned:.2f}), "
            f"heading={math.degrees(self._heading_ned):.1f}deg, "
            f"end=({end_x:.2f},{end_y:.2f}), "
            f"width={decision.goal_clearance_m:.1f}m, "
            f"direct_clearance={decision.direct_clearance_m:.1f}m"
        )

    def _execute_plan(self, planning_bearing: float, yaw_bearing: float, altitude_m: float) -> None:
        if not self._plan_waypoints_ned:
            self._start_planning(planning_bearing)
            self._publish_hold("segment_complete", altitude_m, yaw_bearing=yaw_bearing)
            return
        if self._plan_decision is not None and self._plan_decision.status == "passage_center":
            self._execute_centerline_plan(planning_bearing, yaw_bearing, altitude_m, self._plan_decision)
            return
        target = self._path_follow_target()
        if target is None:
            self._start_planning(planning_bearing)
            self._publish_hold("segment_complete", altitude_m, yaw_bearing=yaw_bearing)
            return
        motion_bearing = math.atan2(target[1] - self._y_ned, target[0] - self._x_ned)
        speed = min(
            float(self._bearing.get("speed_m_s", 0.8)) if self._bearing is not None else 0.8,
            float(self.get_parameter("path_follow_speed_m_s").value),
        )
        vx, vy = bearing_to_ned_velocity(motion_bearing, speed)
        self._velocity_pub.publish(
            encode_std(
                {
                    "type": "velocity",
                    "frame": "ned",
                    "velocity": [vx, vy, 0.0],
                    "altitude_m": altitude_m,
                    "yaw_ned_rad": yaw_bearing,
                }
            )
        )
        body_angle = self._motion_body_angle(motion_bearing)
        decision = self._plan_decision
        self._publish_status(
            status=(decision.status if decision is not None else "path_follow"),
            body_angle_rad=body_angle,
            selected_clearance_m=(decision.selected_clearance_m if decision is not None else 0.0),
            goal_clearance_m=(decision.goal_clearance_m if decision is not None else 0.0),
            direct_clearance_m=(decision.direct_clearance_m if decision is not None else 0.0),
            hold_position=False,
        )

    def _execute_centerline_plan(
        self,
        planning_bearing: float,
        yaw_bearing: float,
        altitude_m: float,
        decision: LidarNavigationDecision,
    ) -> None:
        if self._plan_origin_xy_ned is None or not self._plan_waypoints_ned:
            self._start_planning(planning_bearing)
            self._publish_hold("segment_complete", altitude_m, decision, yaw_bearing=yaw_bearing)
            return
        origin_x, origin_y = self._plan_origin_xy_ned
        end_x, end_y = self._plan_waypoints_ned[-1]
        line_x = end_x - origin_x
        line_y = end_y - origin_y
        length = math.hypot(line_x, line_y)
        if length <= 1e-6:
            self._start_planning(planning_bearing)
            self._publish_hold("segment_complete", altitude_m, decision, yaw_bearing=yaw_bearing)
            return
        dir_x = line_x / length
        dir_y = line_y / length
        rel_x = self._x_ned - origin_x
        rel_y = self._y_ned - origin_y
        along = rel_x * dir_x + rel_y * dir_y
        tolerance = float(self.get_parameter("waypoint_tolerance_m").value)
        if along >= length - tolerance:
            self._start_planning(planning_bearing)
            self._publish_hold("segment_complete", altitude_m, decision, yaw_bearing=yaw_bearing)
            return
        normal_x = -dir_y
        normal_y = dir_x
        cross_track = rel_x * normal_x + rel_y * normal_y
        speed = min(
            float(self._bearing.get("speed_m_s", 0.8)) if self._bearing is not None else 0.8,
            float(self.get_parameter("path_follow_speed_m_s").value),
        )
        correction = max(
            -0.5 * speed,
            min(0.5 * speed, float(self.get_parameter("centerline_cross_track_gain").value) * cross_track),
        )
        vx = dir_x * speed - normal_x * correction
        vy = dir_y * speed - normal_y * correction
        magnitude = math.hypot(vx, vy)
        if magnitude > speed and magnitude > 1e-6:
            scale = speed / magnitude
            vx *= scale
            vy *= scale
        self._velocity_pub.publish(
            encode_std(
                {
                    "type": "velocity",
                    "frame": "ned",
                    "velocity": [vx, vy, 0.0],
                    "altitude_m": altitude_m,
                    "yaw_ned_rad": yaw_bearing,
                }
            )
        )
        self._publish_status(
            status=decision.status,
            body_angle_rad=decision.body_angle_rad,
            selected_clearance_m=decision.selected_clearance_m,
            goal_clearance_m=decision.goal_clearance_m,
            direct_clearance_m=decision.direct_clearance_m,
            hold_position=False,
        )

    def _path_follow_target(self) -> tuple[float, float] | None:
        if not self._plan_waypoints_ned:
            return None
        origin = self._plan_origin_xy_ned or (self._x_ned, self._y_ned)
        path = [origin, *self._plan_waypoints_ned]
        if len(path) < 2:
            return None
        tolerance = float(self.get_parameter("waypoint_tolerance_m").value)
        lookahead = float(self.get_parameter("path_lookahead_m").value)
        end = path[-1]
        if math.hypot(end[0] - self._x_ned, end[1] - self._y_ned) <= tolerance:
            return None

        start_segment = max(0, min(self._plan_index, len(path) - 2))
        closest_segment = start_segment
        closest_t = 0.0
        closest_distance = math.inf
        for index in range(start_segment, len(path) - 1):
            ax, ay = path[index]
            bx, by = path[index + 1]
            dx = bx - ax
            dy = by - ay
            length_sq = dx * dx + dy * dy
            if length_sq <= 1e-9:
                continue
            t = ((self._x_ned - ax) * dx + (self._y_ned - ay) * dy) / length_sq
            t = max(0.0, min(1.0, t))
            px = ax + t * dx
            py = ay + t * dy
            distance = math.hypot(self._x_ned - px, self._y_ned - py)
            if distance < closest_distance:
                closest_distance = distance
                closest_segment = index
                closest_t = t

        self._plan_index = closest_segment
        remaining = lookahead
        ax, ay = path[closest_segment]
        bx, by = path[closest_segment + 1]
        seg_dx = bx - ax
        seg_dy = by - ay
        seg_len = math.hypot(seg_dx, seg_dy)
        if seg_len > 1e-9:
            remaining += closest_t * seg_len
        for index in range(closest_segment, len(path) - 1):
            ax, ay = path[index]
            bx, by = path[index + 1]
            seg_dx = bx - ax
            seg_dy = by - ay
            seg_len = math.hypot(seg_dx, seg_dy)
            if seg_len <= 1e-9:
                continue
            if remaining <= seg_len:
                ratio = remaining / seg_len
                return (ax + ratio * seg_dx, ay + ratio * seg_dy)
            remaining -= seg_len
        return end

    def _body_path_to_ned(
        self,
        path_body: tuple[tuple[float, float], ...],
        heading_ned: float,
        x_ned: float,
        y_ned: float,
    ) -> list[tuple[float, float]]:
        waypoints: list[tuple[float, float]] = []
        tolerance = float(self.get_parameter("waypoint_tolerance_m").value)
        for x_body, y_body in path_body:
            if math.hypot(x_body, y_body) < tolerance:
                continue
            dx_ned = x_body * math.cos(heading_ned) + y_body * math.sin(heading_ned)
            dy_ned = x_body * math.sin(heading_ned) - y_body * math.cos(heading_ned)
            waypoints.append((x_ned + dx_ned, y_ned + dy_ned))
        return waypoints

    def _motion_body_angle(self, motion_bearing_ned: float) -> float:
        positive_left = bool(self.get_parameter("lidar_positive_angle_is_left").value)
        bearing_error = wrap_pi(motion_bearing_ned - self._heading_ned)
        return -bearing_error if positive_left else bearing_error

    def _publish_hold(
        self,
        status: str,
        altitude_m: float,
        decision: LidarNavigationDecision | None = None,
        *,
        yaw_bearing: float | None = None,
    ) -> None:
        self._velocity_pub.publish(
            encode_std(
                {
                    "type": "velocity",
                    "frame": "ned",
                    "velocity": [0.0, 0.0, 0.0],
                    "altitude_m": altitude_m,
                    "yaw_ned_rad": self._heading_ned if yaw_bearing is None else yaw_bearing,
                }
            )
        )
        self._publish_status(
            status=status,
            body_angle_rad=(decision.body_angle_rad if decision is not None else 0.0),
            selected_clearance_m=(decision.selected_clearance_m if decision is not None else 0.0),
            goal_clearance_m=(decision.goal_clearance_m if decision is not None else 0.0),
            direct_clearance_m=(decision.direct_clearance_m if decision is not None else 0.0),
            hold_position=True,
        )

    def _publish_status(
        self,
        *,
        status: str,
        body_angle_rad: float,
        selected_clearance_m: float,
        goal_clearance_m: float,
        direct_clearance_m: float,
        hold_position: bool,
    ) -> None:
        self._status_pub.publish(
            encode_std(
                AvoidanceStatus(
                    active=True,
                    status=status,
                    body_angle_rad=body_angle_rad,
                    selected_clearance_m=selected_clearance_m,
                    goal_clearance_m=goal_clearance_m,
                    direct_clearance_m=direct_clearance_m,
                    hold_position=hold_position,
                )
            )
        )

    def _reset_plan(self) -> None:
        self._phase = "idle"
        self._phase_started_s = -math.inf
        self._plan_origin_xy_ned = None
        self._plan_bearing_ned = None
        self._plan_waypoints_ned = []
        self._plan_index = 0
        self._plan_decision = None
        self._navigator.reset()

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

def main(args=None) -> None:
    rclpy.init(args=args)
    node = ObstacleAvoidanceNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
