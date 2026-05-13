import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
)


class AutonomousMission(Node):
    def __init__(self):
        super().__init__("autonomous_mission")

        qos_profile = QoSProfile(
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

        self.trajectory_pub = self.create_publisher(
            TrajectorySetpoint,
            "/fmu/in/trajectory_setpoint",
            10,
        )

        self.command_pub = self.create_publisher(
            VehicleCommand,
            "/fmu/in/vehicle_command",
            10,
        )

        self.local_position_sub = self.create_subscription(
            VehicleLocalPosition,
            "/fmu/out/vehicle_local_position_v1",
            self.local_position_callback,
            qos_profile,
        )

        # Current drone position from PX4 telemetry
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.received_position = False

        # Mission parameters
        self.home_x = 0.0
        self.home_y = 0.0
        self.altitude = -5.0  # NED frame: negative z means up

        self.target_x = 10.0
        self.target_y = 0.0

        self.circle_radius = 5.0
        self.circle_duration = 10.0
        self.circle_speed = 0.6  # radians/sec

        self.state = "WAIT_FOR_POSITION"
        self.setpoint_counter = 0
        self.circle_start_time = None

        self.timer = self.create_timer(0.1, self.timer_callback)  # 10 Hz

        self.get_logger().info("Autonomous mission node started")

    def local_position_callback(self, msg):
        self.x = msg.x
        self.y = msg.y
        self.z = msg.z
        self.received_position = True

    def now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def publish_offboard_mode(self):
        msg = OffboardControlMode()
        msg.timestamp = self.now_us()
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        self.offboard_pub.publish(msg)

    def publish_position_setpoint(self, x, y, z, yaw=0.0):
        msg = TrajectorySetpoint()
        msg.timestamp = self.now_us()
        msg.position = [float(x), float(y), float(z)]
        msg.yaw = float(yaw)
        self.trajectory_pub.publish(msg)

    def send_vehicle_command(self, command, param1=0.0, param2=0.0):
        msg = VehicleCommand()
        msg.timestamp = self.now_us()
        msg.param1 = float(param1)
        msg.param2 = float(param2)
        msg.command = int(command)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.command_pub.publish(msg)

    def arm(self):
        self.get_logger().info("Sending ARM command")
        self.send_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
            param1=1.0,
        )

    def set_offboard_mode(self):
        self.get_logger().info("Sending OFFBOARD mode command")
        self.send_vehicle_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
            param1=1.0,
            param2=6.0,
        )

    def land(self):
        self.get_logger().info("Sending LAND command")
        self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)

    def distance_to(self, tx, ty, tz):
        return math.sqrt(
            (self.x - tx) ** 2
            + (self.y - ty) ** 2
            + (self.z - tz) ** 2
        )

    def reached(self, tx, ty, tz, threshold=0.7):
        return self.distance_to(tx, ty, tz) < threshold

    def timer_callback(self):
        # Offboard requires continuous publishing
        self.publish_offboard_mode()

        if self.state == "WAIT_FOR_POSITION":
            self.publish_position_setpoint(self.home_x, self.home_y, self.altitude)

            if self.received_position:
                self.get_logger().info("Receiving position telemetry")
                self.state = "PRE_OFFBOARD"

        elif self.state == "PRE_OFFBOARD":
            # PX4 needs setpoints before switching to offboard
            self.publish_position_setpoint(self.home_x, self.home_y, self.altitude)
            self.setpoint_counter += 1

            if self.setpoint_counter > 20:
                self.set_offboard_mode()
                self.arm()
                self.state = "TAKEOFF"

        elif self.state == "TAKEOFF":
            self.publish_position_setpoint(self.home_x, self.home_y, self.altitude)

            if self.reached(self.home_x, self.home_y, self.altitude):
                self.get_logger().info("Takeoff complete")
                self.state = "GO_TO_TARGET"

        elif self.state == "GO_TO_TARGET":
            self.publish_position_setpoint(
                self.target_x,
                self.target_y,
                self.altitude,
            )

            if self.reached(self.target_x, self.target_y, self.altitude):
                self.get_logger().info("Reached target point")
                self.circle_start_time = time.time()
                self.state = "CIRCLE"

        elif self.state == "CIRCLE":
            elapsed = time.time() - self.circle_start_time
            angle = self.circle_speed * elapsed

            circle_x = self.target_x + self.circle_radius * math.cos(angle)
            circle_y = self.target_y + self.circle_radius * math.sin(angle)

            yaw = math.atan2(
                circle_y - self.target_y,
                circle_x - self.target_x,
            )

            self.publish_position_setpoint(
                circle_x,
                circle_y,
                self.altitude,
                yaw,
            )

            if elapsed >= self.circle_duration:
                self.get_logger().info("Circle complete")
                self.state = "RETURN_HOME"

        elif self.state == "RETURN_HOME":
            self.publish_position_setpoint(
                self.home_x,
                self.home_y,
                self.altitude,
            )

            if self.reached(self.home_x, self.home_y, self.altitude):
                self.get_logger().info("Returned home")
                self.state = "LAND"

        elif self.state == "LAND":
            self.land()
            self.state = "DONE"

        elif self.state == "DONE":
            # Keep node alive but stop sending new trajectory decisions
            pass


def main(args=None):
    rclpy.init(args=args)
    node = AutonomousMission()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
