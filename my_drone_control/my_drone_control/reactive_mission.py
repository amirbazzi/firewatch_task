#!/usr/bin/env python3

import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from std_msgs.msg import Bool

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleStatus,
)


class ReactiveMission(Node):
    def __init__(self):
        super().__init__("reactive_mission")

        # ============================================================
        # Mission settings
        # PX4 local frame is NED:
        # x = forward/north, y = right/east, z = down
        # So flying upward means z is negative.
        # ============================================================

        self.target_x = 5.0
        self.target_y = 0.0
        self.flight_z = -3.0

        self.home_x = 0.0
        self.home_y = 0.0

        self.position_tolerance = 0.8

        # Spiral search settings
        self.search_center_x = self.target_x
        self.search_center_y = self.target_y
        self.search_radius = 0.7
        self.search_angle = 0.0
        self.radius_growth = 0.015
        self.angular_speed = 0.15
        self.max_search_radius = 8.0

        # X shape settings
        self.x_size = 2.0
        self.x_waypoints = []
        self.x_index = 0

        # Mission state
        self.state = "WAITING_FOR_OFFBOARD_START"
        self.offboard_counter = 0
        self.orange_detected = False

        # Current drone position
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_z = 0.0

        # ============================================================
        # PX4 QoS
        # PX4 publishes telemetry as BEST_EFFORT.
        # If we use default ROS QoS, subscribers will not receive data.
        # ============================================================

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # ============================================================
        # Publishers to PX4
        # ============================================================

        self.offboard_control_mode_pub = self.create_publisher(
            OffboardControlMode,
            "/fmu/in/offboard_control_mode",
            10,
        )

        self.trajectory_setpoint_pub = self.create_publisher(
            TrajectorySetpoint,
            "/fmu/in/trajectory_setpoint",
            10,
        )

        self.vehicle_command_pub = self.create_publisher(
            VehicleCommand,
            "/fmu/in/vehicle_command",
            10,
        )

        # ============================================================
        # Subscribers from PX4 and detector
        # ============================================================

        self.local_position_sub = self.create_subscription(
            VehicleLocalPosition,
            "/fmu/out/vehicle_local_position_v1",
            self.local_position_callback,
            px4_qos,
        )

        self.vehicle_status_sub = self.create_subscription(
            VehicleStatus,
            "/fmu/out/vehicle_status_v4",
            self.vehicle_status_callback,
            px4_qos,
        )

        self.detection_sub = self.create_subscription(
            Bool,
            "/brick_roof_detected",
            self.detection_callback,
            10,
        )

        # 20 Hz control loop
        self.timer = self.create_timer(0.05, self.control_loop)

        self.get_logger().info("Reactive mission started.")
        self.get_logger().info(
            f"Mission: takeoff → go to ({self.target_x}, {self.target_y}) "
            f"→ spiral search → detect orange → draw X → return home → land"
        )

    # ============================================================
    # Callbacks
    # ============================================================

    def local_position_callback(self, msg):
        self.current_x = msg.x
        self.current_y = msg.y
        self.current_z = msg.z

    def vehicle_status_callback(self, msg):
        # We subscribe mainly to make sure PX4 status is available.
        # The mission logic currently does not need to inspect it.
        pass

    def detection_callback(self, msg):
        self.orange_detected = msg.data

    # ============================================================
    # PX4 publishing helpers
    # ============================================================

    def publish_offboard_control_mode(self):
        msg = OffboardControlMode()
        msg.timestamp = self.now_us()
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        self.offboard_control_mode_pub.publish(msg)

    def publish_position_setpoint(self, x, y, z, yaw=0.0):
        msg = TrajectorySetpoint()
        msg.timestamp = self.now_us()
        msg.position = [float(x), float(y), float(z)]
        msg.yaw = float(yaw)
        self.trajectory_setpoint_pub.publish(msg)

    def publish_vehicle_command(self, command, param1=0.0, param2=0.0, param3=0.0):
        msg = VehicleCommand()
        msg.timestamp = self.now_us()
        msg.command = command
        msg.param1 = float(param1)
        msg.param2 = float(param2)
        msg.param3 = float(param3)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.vehicle_command_pub.publish(msg)

    def set_offboard_mode(self):
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
            param1=1.0,
            param2=6.0,
        )
        self.get_logger().info("Offboard mode command sent.")

    def arm(self):
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
            param1=1.0,
        )
        self.get_logger().info("Arm command sent.")

    def land(self):
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.get_logger().info("Land command sent.")

    def now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    # ============================================================
    # Mission helpers
    # ============================================================

    def distance_to(self, x, y, z):
        dx = self.current_x - x
        dy = self.current_y - y
        dz = self.current_z - z
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def reached(self, x, y, z):
        return self.distance_to(x, y, z) < self.position_tolerance

    def create_x_waypoints(self, center_x, center_y):
        s = self.x_size
        z = self.flight_z

        return [
            (center_x - s, center_y - s, z),
            (center_x + s, center_y + s, z),
            (center_x, center_y, z),
            (center_x - s, center_y + s, z),
            (center_x + s, center_y - s, z),
            (center_x, center_y, z),
        ]

    # ============================================================
    # Main mission loop
    # ============================================================

    def control_loop(self):
        self.publish_offboard_control_mode()

        # PX4 requires several setpoints before switching to Offboard mode.
        if self.offboard_counter < 20:
            self.publish_position_setpoint(0.0, 0.0, self.flight_z)
            self.offboard_counter += 1
            return

        if self.state == "WAITING_FOR_OFFBOARD_START":
            self.set_offboard_mode()
            self.arm()
            self.state = "TAKEOFF"
            self.get_logger().info("State: TAKEOFF")
            return

        if self.state == "TAKEOFF":
            self.publish_position_setpoint(0.0, 0.0, self.flight_z)

            if self.reached(0.0, 0.0, self.flight_z):
                self.state = "GO_TO_TARGET"
                self.get_logger().info("State: GO_TO_TARGET")
            return

        if self.state == "GO_TO_TARGET":
            self.publish_position_setpoint(
                self.target_x,
                self.target_y,
                self.flight_z,
            )

            if self.reached(self.target_x, self.target_y, self.flight_z):
                self.state = "SPIRAL_SEARCH"
                self.search_center_x = self.target_x
                self.search_center_y = self.target_y
                self.get_logger().info("Reached target point.")
                self.get_logger().info("State: SPIRAL_SEARCH")
            return

        if self.state == "SPIRAL_SEARCH":
            if self.orange_detected:
                detect_x = self.current_x
                detect_y = self.current_y

                self.x_waypoints = self.create_x_waypoints(detect_x, detect_y)
                self.x_index = 0

                self.state = "DRAW_X"
                self.get_logger().info(
                    f"Orange detected at approx x={detect_x:.2f}, y={detect_y:.2f}."
                )
                self.get_logger().info("State: DRAW_X")
                return

            x = self.search_center_x + self.search_radius * math.cos(self.search_angle)
            y = self.search_center_y + self.search_radius * math.sin(self.search_angle)

            yaw = self.search_angle
            self.publish_position_setpoint(x, y, self.flight_z, yaw)

            self.search_angle += self.angular_speed
            self.search_radius += self.radius_growth

            if self.search_radius > self.max_search_radius:
                self.search_radius = self.max_search_radius

            return

        if self.state == "DRAW_X":
            if self.x_index >= len(self.x_waypoints):
                self.state = "RETURN_HOME"
                self.get_logger().info("X shape completed.")
                self.get_logger().info("State: RETURN_HOME")
                return

            x, y, z = self.x_waypoints[self.x_index]
            self.publish_position_setpoint(x, y, z)

            if self.reached(x, y, z):
                self.get_logger().info(
                    f"Reached X waypoint {self.x_index + 1}/{len(self.x_waypoints)}"
                )
                self.x_index += 1

            return

        if self.state == "RETURN_HOME":
            self.publish_position_setpoint(
                self.home_x,
                self.home_y,
                self.flight_z,
            )

            if self.reached(self.home_x, self.home_y, self.flight_z):
                self.state = "LAND"
                self.get_logger().info("Returned home.")
                self.get_logger().info("State: LAND")
            return

        if self.state == "LAND":
            self.land()
            self.state = "DONE"
            self.get_logger().info("State: DONE")
            return

        if self.state == "DONE":
            # Keep publishing while PX4 completes landing.
            self.publish_position_setpoint(
                self.home_x,
                self.home_y,
                self.flight_z,
            )
            return


def main(args=None):
    rclpy.init(args=args)
    node = ReactiveMission()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
