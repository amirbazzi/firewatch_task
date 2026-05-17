#!/usr/bin/env python3

import math

import rclpy
from rclpy.node import Node

from px4_msgs.msg import OffboardControlMode
from px4_msgs.msg import TrajectorySetpoint
from px4_msgs.msg import VehicleCommand


class SpiralMission(Node):
    """
    PX4 ROS 2 offboard mission:
      1. Pre-stream offboard heartbeat + takeoff setpoint
      2. Switch to Offboard
      3. Arm
      4. Climb to 10 m
      5. Fly outward spiral
      6. Go to x=100 m, y=0 m
      7. Land
    """

    def __init__(self):
        super().__init__("spiral_mission")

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

        self.timer_period = 0.05  # 20 Hz
        self.timer = self.create_timer(self.timer_period, self.timer_callback)

        self.counter = 0
        self.mission_started = False
        self.mission_start_time = None
        self.land_command_sent = False

        # Mission parameters.
        self.altitude_m = 10.0          # positive altitude above ground
        self.spiral_duration_s = 40.0
        self.climb_hold_s = 10.0
        self.transition_duration_s = 25.0
        self.final_hold_s = 3.0

        self.spiral_revolutions = 3.0
        self.spiral_final_radius_m = 30.0

        self.final_x_m = 100.0
        self.final_y_m = 0.0

        self.get_logger().info("Spiral mission node started.")

    def now_us(self) -> int:
        return int(self.get_clock().now().nanoseconds / 1000)

    def publish_offboard_control_mode(self):
        msg = OffboardControlMode()
        msg.timestamp = self.now_us()

        # Position-control offboard mode.
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.thrust_and_torque = False
        msg.direct_actuator = False

        self.offboard_pub.publish(msg)

    def publish_trajectory_setpoint(self, x: float, y: float, z: float, yaw: float = 0.0):
        msg = TrajectorySetpoint()
        msg.timestamp = self.now_us()

        # PX4 local position setpoints are NED:
        #   x = North / forward in this simple world assumption
        #   y = East / right
        #   z = Down, so negative z means up.
        msg.position = [float(x), float(y), float(z)]
        msg.yaw = float(yaw)

        self.trajectory_pub.publish(msg)

    def publish_vehicle_command(
        self,
        command: int,
        param1: float = 0.0,
        param2: float = 0.0,
        param3: float = 0.0,
        param4: float = 0.0,
        param5: float = 0.0,
        param6: float = 0.0,
        param7: float = 0.0,
    ):
        msg = VehicleCommand()
        msg.timestamp = self.now_us()

        msg.command = command
        msg.param1 = float(param1)
        msg.param2 = float(param2)
        msg.param3 = float(param3)
        msg.param4 = float(param4)
        msg.param5 = float(param5)
        msg.param6 = float(param6)
        msg.param7 = float(param7)

        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True

        self.command_pub.publish(msg)

    def arm(self):
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
            param1=1.0,
        )
        self.get_logger().info("Arm command sent.")

    def set_offboard_mode(self):
        # PX4 custom main mode 6 = OFFBOARD.
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
            param1=1.0,
            param2=6.0,
        )
        self.get_logger().info("Offboard mode command sent.")

    def land(self):
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_NAV_LAND,
        )
        self.get_logger().info("Land command sent.")

    def mission_setpoint(self, t: float):
        """
        Return x, y, z, yaw for mission time t.
        NED frame: z is negative for altitude.
        """

        z = -self.altitude_m

        # Phase 1: climb / stabilize at 10 m.
        if t < self.climb_hold_s:
            return 0.0, 0.0, z, 0.0

        # Phase 2: outward Archimedean spiral around the start point.
        spiral_t = t - self.climb_hold_s
        if spiral_t < self.spiral_duration_s:
            s = spiral_t / self.spiral_duration_s
            theta = 2.0 * math.pi * self.spiral_revolutions * s
            radius = self.spiral_final_radius_m * s

            x = radius * math.cos(theta)
            y = radius * math.sin(theta)
            yaw = theta + math.pi / 2.0

            return x, y, z, yaw

        # Phase 3: transition from spiral endpoint to x=100, y=0.
        transition_t = spiral_t - self.spiral_duration_s
        if transition_t < self.transition_duration_s:
            s = transition_t / self.transition_duration_s

            start_x = self.spiral_final_radius_m
            start_y = 0.0

            x = start_x + s * (self.final_x_m - start_x)
            y = start_y + s * (self.final_y_m - start_y)

            return x, y, z, 0.0

        # Phase 4: hold final position before landing.
        return self.final_x_m, self.final_y_m, z, 0.0

    def timer_callback(self):
        self.publish_offboard_control_mode()

        # Pre-stream setpoints for 2 seconds before switching to Offboard.
        # PX4 requires OffboardControlMode to be streamed before mode switch/arming.
        if self.counter < 40:
            self.publish_trajectory_setpoint(0.0, 0.0, -self.altitude_m, 0.0)
            self.counter += 1
            return

        if not self.mission_started:
            self.set_offboard_mode()
            self.arm()
            self.mission_started = True
            self.mission_start_time = self.get_clock().now()
            self.get_logger().info("Mission timer started.")

        elapsed = (
            self.get_clock().now().nanoseconds
            - self.mission_start_time.nanoseconds
        ) / 1e9

        x, y, z, yaw = self.mission_setpoint(elapsed)
        self.publish_trajectory_setpoint(x, y, z, yaw)

        total_before_land = (
            self.climb_hold_s
            + self.spiral_duration_s
            + self.transition_duration_s
            + self.final_hold_s
        )

        if elapsed > total_before_land and not self.land_command_sent:
            self.land()
            self.land_command_sent = True


def main(args=None):
    rclpy.init(args=args)
    node = SpiralMission()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
