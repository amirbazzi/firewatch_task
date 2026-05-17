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
from firewatch_mission.navigation.reactive_lidar import LidarNavigatorConfig
from firewatch_mission.navigation.reactive_lidar import LidarReactiveNavigator
from firewatch_mission.navigation.reactive_lidar import LidarScan2D


class ObstacleAvoidanceNode(Node):
    def __init__(self) -> None:
        super().__init__("firewatch_obstacle_avoidance")
        self.declare_parameter("clear_distance_m", 5.4)
        self.declare_parameter("release_distance_m", 6.2)
        self.declare_parameter("direct_path_clearance_m", 3.6)
        self.declare_parameter("min_safe_clearance_m", 2.4)
        self.declare_parameter("command_hz", 8.0)
        self.declare_parameter("default_altitude_m", 6.75)
        self.declare_parameter("lidar_positive_angle_is_left", True)

        self._navigator = LidarReactiveNavigator(
            LidarNavigatorConfig(
                clear_distance_m=float(self.get_parameter("clear_distance_m").value),
                release_distance_m=float(self.get_parameter("release_distance_m").value),
                direct_path_clearance_m=float(self.get_parameter("direct_path_clearance_m").value),
                min_safe_clearance_m=float(self.get_parameter("min_safe_clearance_m").value),
            )
        )
        self._scan: LidarScan2D | None = None
        self._bearing: dict | None = None
        self._heading_ned = 0.0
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

    def _vehicle_state_callback(self, msg: String) -> None:
        data = decode_std(msg)
        if bool(data.get("valid", False)):
            self._heading_ned = float(data.get("heading_ned_rad", 0.0))

    def _timer_callback(self) -> None:
        if self._scan is None or self._bearing is None:
            return
        desired_bearing = float(self._bearing.get("bearing_ned_rad", self._heading_ned))
        speed = float(self._bearing.get("speed_m_s", 0.8))
        altitude_m = float(self._bearing.get("altitude_m", self.get_parameter("default_altitude_m").value))
        # ROS/Gazebo LaserScan angles are positive to the sensor's left by
        # convention, while PX4/NED yaw bearings are positive clockwise/right.
        # Convert between these sign conventions at the adapter boundary.
        positive_left = bool(self.get_parameter("lidar_positive_angle_is_left").value)
        bearing_error = wrap_pi(desired_bearing - self._heading_ned)
        goal_body = -bearing_error if positive_left else bearing_error
        decision = self._navigator.decide(self._scan, goal_body)
        if decision.hold_position:
            velocity = [0.0, 0.0, 0.0]
        else:
            safe_bearing = wrap_pi(
                self._heading_ned - decision.body_angle_rad
                if positive_left
                else self._heading_ned + decision.body_angle_rad
            )
            vx, vy = bearing_to_ned_velocity(safe_bearing, speed)
            velocity = [vx, vy, 0.0]
        self._velocity_pub.publish(
            encode_std(
                {
                    "type": "velocity",
                    "frame": "ned",
                    "velocity": velocity,
                    "altitude_m": altitude_m,
                    "yaw_ned_rad": desired_bearing,
                }
            )
        )
        self._status_pub.publish(
            encode_std(
                AvoidanceStatus(
                    active=True,
                    status=decision.status,
                    body_angle_rad=decision.body_angle_rad,
                    selected_clearance_m=decision.selected_clearance_m,
                    goal_clearance_m=decision.goal_clearance_m,
                    direct_clearance_m=decision.direct_clearance_m,
                    hold_position=decision.hold_position,
                )
            )
        )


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
