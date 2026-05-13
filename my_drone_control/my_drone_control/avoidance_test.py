#!/usr/bin/env python3

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from std_msgs.msg import Bool, Float32

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
)


class AvoidanceMission(Node):
    def __init__(self):
        super().__init__("avoidance_mission")

        self.state = "INIT"
        self.offboard_counter = 0

        self.current_x = 0.0
        self.current_y = 0.0
        self.current_z = 0.0

        self.obstacle_detected = False
        self.obstacle_distance = -1.0

        # Mission parameters
        self.declare_parameter("goal_x", 0.0)
        self.declare_parameter("goal_y", 240.0)
        self.declare_parameter("altitude", 2.0)
        self.declare_parameter("avoid_step", 1.5)
        self.declare_parameter("return_to_center", True)

        self.goal_x = float(self.get_parameter("goal_x").value)
        self.goal_y = float(self.get_parameter("goal_y").value)

        # PX4 NED: negative z means altitude above ground
        self.flight_z = -float(self.get_parameter("altitude").value)

        self.avoid_step = float(self.get_parameter("avoid_step").value)
        self.return_to_center = bool(self.get_parameter("return_to_center").value)

        # Face +Y direction because the mission is from start side to far side
        self.fixed_yaw = 1.5708

        self.position_tolerance = 0.6

        self.avoid_target_x = 0.0
        self.avoid_sign = 1.0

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

        self.obstacle_sub = self.create_subscription(
            Bool,
            "/obstacle_detected",
            self.obstacle_callback,
            10,
        )

        self.distance_sub = self.create_subscription(
            Float32,
            "/obstacle_distance",
            self.distance_callback,
            10,
        )

        self.timer = self.create_timer(0.05, self.loop)

        self.get_logger().info(
            f"Avoidance mission started | goal=({self.goal_x}, {self.goal_y}) | "
            f"altitude={-self.flight_z} m | yaw={self.fixed_yaw}"
        )

    def now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def position_callback(self, msg):
        self.current_x = msg.x
        self.current_y = msg.y
        self.current_z = msg.z

    def obstacle_callback(self, msg):
        self.obstacle_detected = msg.data

    def distance_callback(self, msg):
        self.obstacle_distance = msg.data

    def publish_offboard_mode(self):
        msg = OffboardControlMode()
        msg.timestamp = self.now_us()
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        self.offboard_pub.publish(msg)

    def publish_setpoint(self, x, y, z):
        msg = TrajectorySetpoint()
        msg.timestamp = self.now_us()
        msg.position = [float(x), float(y), float(z)]
        msg.yaw = float(self.fixed_yaw)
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

    def set_offboard(self):
        self.publish_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
            1.0,
            6.0,
        )
        self.get_logger().info("Offboard mode command sent.")

    def arm(self):
        self.publish_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
            1.0,
        )
        self.get_logger().info("Arm command sent.")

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

    def choose_side_direction(self):
        # Simple alternating logic:
        # first avoid right, next time avoid left, then right again.
        self.avoid_sign *= -1.0
        self.avoid_target_x = self.current_x + (self.avoid_sign * self.avoid_step)

    def start_avoidance(self):
        self.choose_side_direction()
        self.state = "AVOID_SIDEWAYS"
        self.get_logger().warn(
            f"Obstacle detected at {self.obstacle_distance:.2f} m | "
            f"current=({self.current_x:.2f}, {self.current_y:.2f}) | "
            f"side target x={self.avoid_target_x:.2f}"
        )

    def loop(self):
        self.publish_offboard_mode()

        # PX4 needs setpoints before Offboard mode
        if self.offboard_counter < 80:
            self.publish_setpoint(0.0, 0.0, self.flight_z)
            self.offboard_counter += 1
            return

        if self.state == "INIT":
            self.set_offboard()
            self.arm()
            self.state = "TAKEOFF"
            self.get_logger().info("State: TAKEOFF")
            return

        if self.state == "TAKEOFF":
            # Vertical takeoff only
            self.publish_setpoint(0.0, 0.0, self.flight_z)

            if self.reached(0.0, 0.0, self.flight_z):
                self.state = "GO_TO_GOAL"
                self.get_logger().info("Takeoff complete. State: GO_TO_GOAL")

            return

        if self.state == "GO_TO_GOAL":
            if self.obstacle_detected:
                self.start_avoidance()
                return

            self.publish_setpoint(self.goal_x, self.goal_y, self.flight_z)

            if self.reached(self.goal_x, self.goal_y, self.flight_z):
                self.state = "LAND"
                self.get_logger().info("Goal reached. State: LAND")

            return

        if self.state == "AVOID_SIDEWAYS":
            # Move sideways only, freeze forward progress at current y
            self.publish_setpoint(self.avoid_target_x, self.current_y, self.flight_z)

            if not self.obstacle_detected:
                self.state = "GO_TO_GOAL"
                self.get_logger().info("Obstacle cleared. Continuing toward far side.")
                return

            if abs(self.current_x - self.avoid_target_x) < self.position_tolerance:
                self.avoid_target_x = self.current_x + (self.avoid_sign * self.avoid_step)
                self.get_logger().warn(
                    f"Obstacle still visible. Continuing sideways to x={self.avoid_target_x:.2f}"
                )

            return

        if self.state == "LAND":
            self.land()
            self.state = "DONE"
            return

        if self.state == "DONE":
            self.publish_setpoint(self.current_x, self.current_y, self.flight_z)


def main(args=None):
    rclpy.init(args=args)
    node = AvoidanceMission()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
