#!/usr/bin/env python3

import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from std_msgs.msg import Bool, Float32
from geometry_msgs.msg import Point

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleStatus,
)


class FireMission(Node):
    def __init__(self):
        super().__init__("fire_mission")

        # ============================================================
        # Mission settings
        # PX4 local frame is NED:
        # x forward/north, y right/east, z down.
        # Altitude above ground = negative z.
        # ============================================================

        self.takeoff_z = -3.0
        self.search_z = -3.0

        self.home_x = 0.0
        self.home_y = 0.0

        self.search_x = 5.0
        self.search_y = 0.0

        # Known Gazebo fire location.
        # Match this with the spawned pixel_fire_billboard pose.
        self.fire_world_x = 12.0
        self.fire_world_y = 0.0

        # For now hover 6m above ground.
        # Later, if fire highest point is 3.4m, 10m above highest point would be z=-13.4.
        self.fire_hover_z = -6.0

        self.position_tolerance = 0.8
        self.hover_tolerance = 1.0

        # Spiral search settings - slower for stability
        self.search_radius = 0.7
        self.search_angle = 0.0
        self.radius_growth = 0.006
        self.angular_speed = 0.06
        self.max_search_radius = 8.0

        # Fire lock settings
        self.fire_detected = False
        self.fire_center_x = 0.0
        self.fire_center_y = 0.0
        self.fire_area = 0.0
        self.fire_confidence = 0.0

        self.fire_locked = False
        self.last_fire_seen_time = None
        self.fire_lock_timeout_sec = 5.0
        self.min_confidence = 0.20

        # Hover before release
        self.required_hover_cycles = 40  # 2 seconds at 20 Hz
        self.hover_cycles = 0

        self.release_sent = False

        # Mission state
        self.state = "WAITING_FOR_OFFBOARD_START"
        self.offboard_counter = 0

        # Current vehicle state
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_z = 0.0

        # ============================================================
        # PX4 QoS
        # ============================================================

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # ============================================================
        # Publishers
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

        self.release_pub = self.create_publisher(
            Bool,
            "/release_extinguisher",
            10,
        )

        # ============================================================
        # PX4 Subscribers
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

        # ============================================================
        # Fire detector subscribers
        # ============================================================

        self.fire_detected_sub = self.create_subscription(
            Bool,
            "/fire_detected",
            self.fire_detected_callback,
            10,
        )

        self.fire_center_sub = self.create_subscription(
            Point,
            "/fire_center",
            self.fire_center_callback,
            10,
        )

        self.fire_area_sub = self.create_subscription(
            Float32,
            "/fire_area",
            self.fire_area_callback,
            10,
        )

        self.fire_confidence_sub = self.create_subscription(
            Float32,
            "/fire_confidence",
            self.fire_confidence_callback,
            10,
        )

        self.timer = self.create_timer(0.05, self.control_loop)

        self.get_logger().info("Fire mission started.")
        self.get_logger().info(
            "Mission: takeoff → search → lock fire → face fire → fly above fire → release → return → land"
        )

    # ============================================================
    # Callbacks
    # ============================================================

    def local_position_callback(self, msg):
        self.current_x = msg.x
        self.current_y = msg.y
        self.current_z = msg.z

    def vehicle_status_callback(self, msg):
        pass

    def fire_detected_callback(self, msg):
        self.fire_detected = msg.data

        if msg.data:
            self.last_fire_seen_time = self.get_clock().now()

    def fire_center_callback(self, msg):
        self.fire_center_x = msg.x
        self.fire_center_y = msg.y

    def fire_area_callback(self, msg):
        self.fire_area = msg.data

    def fire_confidence_callback(self, msg):
        self.fire_confidence = msg.data

    # ============================================================
    # PX4 helpers
    # ============================================================

    def now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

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

    def publish_vehicle_command(self, command, param1=0.0, param2=0.0):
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

    # ============================================================
    # Mission helpers
    # ============================================================

    def distance_to(self, x, y, z):
        dx = self.current_x - x
        dy = self.current_y - y
        dz = self.current_z - z
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def reached(self, x, y, z, tolerance=None):
        if tolerance is None:
            tolerance = self.position_tolerance
        return self.distance_to(x, y, z) < tolerance

    def yaw_to_fire(self):
        return math.atan2(
            self.fire_world_y - self.current_y,
            self.fire_world_x - self.current_x,
        )

    def fire_detection_is_valid(self):
        return (
            self.fire_detected
            and self.fire_confidence >= self.min_confidence
            and self.fire_area > 0.0
        )

    def fire_lock_is_active(self):
        if self.fire_detection_is_valid():
            self.fire_locked = True
            self.last_fire_seen_time = self.get_clock().now()
            return True

        if not self.fire_locked:
            return False

        if self.last_fire_seen_time is None:
            return False

        elapsed = (
            self.get_clock().now() - self.last_fire_seen_time
        ).nanoseconds / 1e9

        if elapsed < self.fire_lock_timeout_sec:
            return True

        self.fire_locked = False
        return False

    def publish_release(self):
        if self.release_sent:
            return

        msg = Bool()
        msg.data = True
        self.release_pub.publish(msg)

        self.release_sent = True
        self.get_logger().warn("Published /release_extinguisher = true")

    # ============================================================
    # Main control loop
    # ============================================================

    def control_loop(self):
        self.publish_offboard_control_mode()

        # PX4 needs initial setpoints before Offboard mode
        if self.offboard_counter < 20:
            self.publish_position_setpoint(0.0, 0.0, self.takeoff_z)
            self.offboard_counter += 1
            return

        if self.state == "WAITING_FOR_OFFBOARD_START":
            self.set_offboard_mode()
            self.arm()
            self.state = "TAKEOFF"
            self.get_logger().info("State: TAKEOFF")
            return

        if self.state == "TAKEOFF":
            self.publish_position_setpoint(0.0, 0.0, self.takeoff_z)

            if self.reached(0.0, 0.0, self.takeoff_z):
                self.state = "GO_TO_SEARCH_POINT"
                self.get_logger().info("State: GO_TO_SEARCH_POINT")
            return

        if self.state == "GO_TO_SEARCH_POINT":
            yaw = self.yaw_to_fire()
            self.publish_position_setpoint(self.search_x, self.search_y, self.search_z, yaw=yaw)

            if self.reached(self.search_x, self.search_y, self.search_z):
                self.state = "SPIRAL_SEARCH"
                self.get_logger().info("Reached search point.")
                self.get_logger().info("State: SPIRAL_SEARCH")
            return

        if self.state == "SPIRAL_SEARCH":
            if self.fire_lock_is_active():
                self.state = "LOCKED_ON_FIRE"
                self.get_logger().warn("Fire lock acquired.")
                self.get_logger().info("State: LOCKED_ON_FIRE")
                return

            x = self.search_x + self.search_radius * math.cos(self.search_angle)
            y = self.search_y + self.search_radius * math.sin(self.search_angle)
            yaw = self.yaw_to_fire()

            self.publish_position_setpoint(x, y, self.search_z, yaw=yaw)

            self.search_angle += self.angular_speed
            self.search_radius += self.radius_growth

            if self.search_radius > self.max_search_radius:
                self.search_radius = self.max_search_radius

            return

        if self.state == "LOCKED_ON_FIRE":
            # Once fire is detected, do not chase noisy image center.
            # Use known Gazebo fire location as stable navigation target.
            yaw = self.yaw_to_fire()

            self.publish_position_setpoint(
                self.fire_world_x,
                self.fire_world_y,
                self.fire_hover_z,
                yaw=yaw,
            )

            self.get_logger().info(
                f"LOCKED | fire_detected={self.fire_detected} "
                f"conf={self.fire_confidence:.2f} area={self.fire_area:.0f} "
                f"target=({self.fire_world_x:.1f},{self.fire_world_y:.1f},{self.fire_hover_z:.1f}) "
                f"current=({self.current_x:.1f},{self.current_y:.1f},{self.current_z:.1f})"
            )

            if self.reached(
                self.fire_world_x,
                self.fire_world_y,
                self.fire_hover_z,
                tolerance=self.hover_tolerance,
            ):
                self.state = "HOVER_ABOVE_FIRE"
                self.hover_cycles = 0
                self.get_logger().warn("Reached hover point above fire.")
                self.get_logger().info("State: HOVER_ABOVE_FIRE")

            return

        if self.state == "HOVER_ABOVE_FIRE":
            yaw = self.yaw_to_fire()

            self.publish_position_setpoint(
                self.fire_world_x,
                self.fire_world_y,
                self.fire_hover_z,
                yaw=yaw,
            )

            self.hover_cycles += 1

            if self.hover_cycles % 10 == 0:
                self.get_logger().info(
                    f"Hovering above fire: {self.hover_cycles}/{self.required_hover_cycles}"
                )

            if self.hover_cycles >= self.required_hover_cycles:
                self.state = "RELEASE_EXTINGUISHER"
                self.get_logger().warn("State: RELEASE_EXTINGUISHER")

            return

        if self.state == "RELEASE_EXTINGUISHER":
            yaw = self.yaw_to_fire()

            self.publish_position_setpoint(
                self.fire_world_x,
                self.fire_world_y,
                self.fire_hover_z,
                yaw=yaw,
            )

            self.publish_release()
            self.state = "RETURN_HOME"
            self.get_logger().info("State: RETURN_HOME")
            return

        if self.state == "RETURN_HOME":
            self.publish_position_setpoint(self.home_x, self.home_y, self.takeoff_z, yaw=0.0)

            if self.reached(self.home_x, self.home_y, self.takeoff_z):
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
            self.publish_position_setpoint(self.home_x, self.home_y, self.takeoff_z)
            return


def main(args=None):
    rclpy.init(args=args)
    node = FireMission()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
