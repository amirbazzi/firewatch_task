#!/usr/bin/env python3

import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
)


class StabilityTest(Node):
    def __init__(self):
        super().__init__("stability_test")

        self.offboard_counter = 0
        self.state = "INIT"

        self.current_x = 0.0
        self.current_y = 0.0
        self.current_z = 0.0

        self.flight_z = -3.0
        self.position_tolerance = 0.7

        self.waypoints = [
            (0.0, 0.0, -3.0),
            (3.0, 0.0, -3.0),
            (3.0, 3.0, -3.0),
            (0.0, 3.0, -3.0),
            (0.0, 0.0, -3.0),
        ]

        self.waypoint_index = 0

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.offboard_pub = self.create_publisher(
            OffboardControlMode,
            "/fmu/in/offboard_control_mode",
            10,
        )

        self.setpoint_pub = self.create_publisher(
            TrajectorySetpoint,
            "/fmu/in/trajectory_setpoint",
            10,
        )

        self.command_pub = self.create_publisher(
            VehicleCommand,
            "/fmu/in/vehicle_command",
            10,
        )

        self.position_sub = self.create_subscription(
            VehicleLocalPosition,
            "/fmu/out/vehicle_local_position_v1",
            self.position_callback,
            px4_qos,
        )

        self.timer = self.create_timer(0.05, self.loop)

        self.get_logger().info("Stability test started.")

    def now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def position_callback(self, msg):
        self.current_x = msg.x
        self.current_y = msg.y
        self.current_z = msg.z

    def publish_offboard_mode(self):
        msg = OffboardControlMode()
        msg.timestamp = self.now_us()
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        self.offboard_pub.publish(msg)

    def publish_setpoint(self, x, y, z, yaw=0.0):
        msg = TrajectorySetpoint()
        msg.timestamp = self.now_us()
        msg.position = [float(x), float(y), float(z)]
        msg.yaw = float(yaw)
        self.setpoint_pub.publish(msg)

    def publish_command(self, command, param1=0.0, param2=0.0):
        msg = VehicleCommand()
        msg.timestamp = self.now_us()
        msg.command = command
        msg.param1 = float(param1)
        msg.param2 = float(param2)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.command_pub.publish(msg)

    def arm(self):
        self.publish_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
            1.0,
        )
        self.get_logger().info("Arm command sent.")

    def set_offboard(self):
        self.publish_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
            1.0,
            6.0,
        )
        self.get_logger().info("Offboard mode command sent.")

    def land(self):
        self.publish_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.get_logger().info("Land command sent.")

    def distance_to(self, x, y, z):
        return math.sqrt(
            (self.current_x - x) ** 2
            + (self.current_y - y) ** 2
            + (self.current_z - z) ** 2
        )

    def reached(self, x, y, z):
        return self.distance_to(x, y, z) < self.position_tolerance

    def loop(self):
        self.publish_offboard_mode()

        if self.offboard_counter < 20:
            self.publish_setpoint(0.0, 0.0, self.flight_z)
            self.offboard_counter += 1
            return

        if self.state == "INIT":
            self.set_offboard()
            self.arm()
            self.state = "WAYPOINTS"
            self.get_logger().info("State: WAYPOINTS")
            return

        if self.state == "WAYPOINTS":
            if self.waypoint_index >= len(self.waypoints):
                self.state = "LAND"
                self.get_logger().info("State: LAND")
                return

            x, y, z = self.waypoints[self.waypoint_index]
            self.publish_setpoint(x, y, z)

            if self.reached(x, y, z):
                self.get_logger().info(
                    f"Reached waypoint {self.waypoint_index + 1}/{len(self.waypoints)}"
                )
                self.waypoint_index += 1

            return

        if self.state == "LAND":
            self.land()
            self.state = "DONE"
            return

        if self.state == "DONE":
            self.publish_setpoint(0.0, 0.0, self.flight_z)


def main(args=None):
    rclpy.init(args=args)
    node = StabilityTest()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
