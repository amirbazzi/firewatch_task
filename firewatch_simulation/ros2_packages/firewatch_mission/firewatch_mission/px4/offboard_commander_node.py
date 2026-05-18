from __future__ import annotations

import math
from typing import Any

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy
from rclpy.qos import HistoryPolicy
from rclpy.qos import QoSProfile
from rclpy.qos import ReliabilityPolicy
from std_msgs.msg import String

from px4_msgs.msg import OffboardControlMode
from px4_msgs.msg import TrajectorySetpoint
from px4_msgs.msg import VehicleCommand
from px4_msgs.msg import VehicleLandDetected
from px4_msgs.msg import VehicleLocalPosition
from px4_msgs.msg import VehicleStatus

from firewatch_mission.common.frames import enu_position_to_ned
from firewatch_mission.common.frames import enu_velocity_to_ned
from firewatch_mission.msg_like.types import VehicleState
from firewatch_mission.msg_like.types import decode_std
from firewatch_mission.msg_like.types import encode_std
from firewatch_mission.px4.px4_state import Px4State


class OffboardCommanderNode(Node):
    """The only FireWatch node allowed to publish PX4 command topics."""

    def __init__(self) -> None:
        super().__init__("firewatch_offboard_commander")
        self.declare_parameter("heartbeat_hz", 20.0)
        self.declare_parameter("command_retry_s", 2.0)
        self.declare_parameter("px4_feedback_timeout_s", 5.0)
        self.declare_parameter("velocity_command_timeout_s", 0.75)
        self.declare_parameter("target_system", 1)
        self.declare_parameter("target_component", 1)

        self._state = Px4State()
        self._home_ned: tuple[float, float, float] | None = None
        self._last_arm_command_s = -1.0
        self._last_offboard_command_s = -1.0
        self._last_land_command_s = -1.0
        self._last_position_update_s = -1.0
        self._last_feedback_stale_log_s = -1.0
        self._logged_offboard_retry = False
        self._logged_arm_retry = False
        self._want_arm = False
        self._want_land = False
        self._last_setpoint_s = -1.0
        self._last_velocity_s = -1.0
        self._current_setpoint: dict[str, Any] = {
            "type": "position",
            "frame": "relative_ned",
            "position": [0.0, 0.0, -4.5],
            "yaw_ned_rad": 0.0,
        }

        self._offboard_pub = self.create_publisher(
            OffboardControlMode, "/fmu/in/offboard_control_mode", 10
        )
        self._setpoint_pub = self.create_publisher(
            TrajectorySetpoint, "/fmu/in/trajectory_setpoint", 10
        )
        self._command_pub = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", 10)
        self._vehicle_state_pub = self.create_publisher(String, "/firewatch/vehicle/state", 10)

        px4_sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.create_subscription(
            VehicleLocalPosition,
            "/fmu/out/vehicle_local_position",
            self._local_position_callback,
            px4_sensor_qos,
        )
        self.create_subscription(
            VehicleLandDetected,
            "/fmu/out/vehicle_land_detected",
            self._land_detected_callback,
            px4_sensor_qos,
        )
        self.create_subscription(
            VehicleStatus,
            "/fmu/out/vehicle_status_v1",
            self._vehicle_status_callback,
            px4_sensor_qos,
        )
        self.create_subscription(String, "/firewatch/nav/setpoint", self._setpoint_callback, 10)
        self.create_subscription(String, "/firewatch/nav/velocity", self._velocity_callback, 10)
        self.create_subscription(String, "/firewatch/vehicle/arm", self._arm_callback, 10)
        self.create_subscription(String, "/firewatch/vehicle/land", self._land_callback, 10)

        period = 1.0 / max(2.0, float(self.get_parameter("heartbeat_hz").value))
        self.create_timer(period, self._timer_callback)
        self.get_logger().info("FireWatch offboard commander ready.")

    def _local_position_callback(self, msg: VehicleLocalPosition) -> None:
        self._last_position_update_s = self.get_clock().now().nanoseconds / 1e9
        self._state.valid_position = bool(msg.xy_valid and msg.z_valid)
        self._state.x_ned = float(msg.x)
        self._state.y_ned = float(msg.y)
        self._state.z_ned = float(msg.z)
        self._state.vx_ned = float(msg.vx)
        self._state.vy_ned = float(msg.vy)
        self._state.vz_ned = float(msg.vz)
        self._state.heading_ned_rad = float(msg.heading)
        if self._home_ned is None and self._state.valid_position:
            self._home_ned = (self._state.x_ned, self._state.y_ned, self._state.z_ned)

    def _land_detected_callback(self, msg: VehicleLandDetected) -> None:
        self._state.landed = bool(msg.landed)

    def _vehicle_status_callback(self, msg: VehicleStatus) -> None:
        self._state.armed = msg.arming_state == VehicleStatus.ARMING_STATE_ARMED
        self._state.nav_offboard = msg.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
        self._state.failsafe = bool(msg.failsafe)

    def _setpoint_callback(self, msg: String) -> None:
        self._current_setpoint = decode_std(msg)
        self._last_setpoint_s = self.get_clock().now().nanoseconds / 1e9

    def _velocity_callback(self, msg: String) -> None:
        self._current_setpoint = decode_std(msg)
        self._last_velocity_s = self.get_clock().now().nanoseconds / 1e9

    def _arm_callback(self, msg: String) -> None:
        data = decode_std(msg)
        self._want_arm = bool(data.get("arm", True))

    def _land_callback(self, msg: String) -> None:
        data = decode_std(msg)
        self._want_land = bool(data.get("land", True))

    def _timer_callback(self) -> None:
        now_s = self.get_clock().now().nanoseconds / 1e9
        self._publish_offboard_control_mode()
        self._publish_setpoint()
        self._publish_vehicle_state(now_s)
        self._send_mode_and_arm_if_needed(now_s)
        self._send_land_if_needed(now_s)

    def _publish_offboard_control_mode(self) -> None:
        msg = OffboardControlMode()
        msg.timestamp = self._timestamp_us()
        setpoint_type = self._active_setpoint().get("type", "position")
        msg.position = setpoint_type == "position"
        msg.velocity = setpoint_type == "velocity"
        self._offboard_pub.publish(msg)

    def _publish_setpoint(self) -> None:
        data = self._active_setpoint()
        msg = TrajectorySetpoint()
        msg.timestamp = self._timestamp_us()
        nan = math.nan
        msg.position = [nan, nan, nan]
        msg.velocity = [nan, nan, nan]
        msg.acceleration = [nan, nan, nan]
        msg.jerk = [nan, nan, nan]
        if "yaw_ned_rad" in data:
            msg.yaw = float(data["yaw_ned_rad"])
        elif "yaw_rate_rad_s" in data:
            msg.yaw = nan
        else:
            msg.yaw = self._state.heading_ned_rad
        msg.yawspeed = float(data.get("yaw_rate_rad_s", nan))

        if data.get("type", "position") == "velocity":
            vx, vy, vz = self._vector_to_ned(data.get("velocity", [0.0, 0.0, 0.0]), data.get("frame", "ned"))
            msg.velocity = [vx, vy, vz]
            if "z_ned" in data:
                msg.position = [nan, nan, float(data["z_ned"])]
            elif "altitude_m" in data:
                msg.position = [nan, nan, -float(data["altitude_m"])]
        else:
            x, y, z = self._position_to_ned(data.get("position", [0.0, 0.0, -4.5]), data.get("frame", "relative_ned"))
            msg.position = [x, y, z]
        self._setpoint_pub.publish(msg)

    def _active_setpoint(self) -> dict[str, Any]:
        if self._current_setpoint.get("type", "position") != "velocity":
            return self._current_setpoint
        now_s = self.get_clock().now().nanoseconds / 1e9
        timeout_s = float(self.get_parameter("velocity_command_timeout_s").value)
        if self._last_velocity_s >= 0.0 and now_s - self._last_velocity_s <= timeout_s:
            return self._current_setpoint
        return {
            "type": "position",
            "frame": "ned",
            "position": [self._state.x_ned, self._state.y_ned, self._state.z_ned],
            "yaw_ned_rad": self._state.heading_ned_rad,
        }

    def _vector_to_ned(self, values: object, frame: object) -> tuple[float, float, float]:
        vector = list(values) if isinstance(values, (list, tuple)) else [0.0, 0.0, 0.0]
        while len(vector) < 3:
            vector.append(0.0)
        if frame == "enu":
            return enu_velocity_to_ned(float(vector[0]), float(vector[1]), float(vector[2]))
        return float(vector[0]), float(vector[1]), float(vector[2])

    def _position_to_ned(self, values: object, frame: object) -> tuple[float, float, float]:
        position = list(values) if isinstance(values, (list, tuple)) else [0.0, 0.0, -4.5]
        while len(position) < 3:
            position.append(0.0)
        x, y, z = float(position[0]), float(position[1]), float(position[2])
        if frame == "enu":
            return enu_position_to_ned(x, y, z)
        if frame == "relative_ned":
            home = self._home_ned or (0.0, 0.0, 0.0)
            return home[0] + x, home[1] + y, home[2] + z
        return x, y, z

    def _publish_vehicle_state(self, now_s: float) -> None:
        feedback_age_s = (
            now_s - self._last_position_update_s if self._last_position_update_s >= 0.0 else math.inf
        )
        feedback_fresh = feedback_age_s <= float(self.get_parameter("px4_feedback_timeout_s").value)
        if not feedback_fresh and now_s - self._last_feedback_stale_log_s > 2.0:
            self._last_feedback_stale_log_s = now_s
            self.get_logger().warn(
                "PX4 local-position feedback is stale; restart MicroXRCEAgent/PX4 if this persists "
                f"(age_s={feedback_age_s:.1f})."
            )
        self._vehicle_state_pub.publish(
            encode_std(
                VehicleState(
                    valid=self._state.valid_position and feedback_fresh,
                    armed=self._state.armed,
                    nav_offboard=self._state.nav_offboard,
                    landed=self._state.landed,
                    failsafe=self._state.failsafe,
                    x_ned=self._state.x_ned,
                    y_ned=self._state.y_ned,
                    z_ned=self._state.z_ned,
                    vx_ned=self._state.vx_ned,
                    vy_ned=self._state.vy_ned,
                    vz_ned=self._state.vz_ned,
                    heading_ned_rad=self._state.heading_ned_rad,
                    stamp=now_s,
                    feedback_age_s=feedback_age_s,
                )
            )
        )

    def _send_mode_and_arm_if_needed(self, now_s: float) -> None:
        retry_s = float(self.get_parameter("command_retry_s").value)
        if not self._state.nav_offboard and now_s - self._last_offboard_command_s >= retry_s:
            self._publish_vehicle_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
            self._last_offboard_command_s = now_s
            if not self._logged_offboard_retry:
                self._logged_offboard_retry = True
                self.get_logger().info("Offboard mode command stream active.")
        if self._want_arm and not self._state.armed and now_s - self._last_arm_command_s >= retry_s:
            self._publish_vehicle_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
            self._last_arm_command_s = now_s
            if not self._logged_arm_retry:
                self._logged_arm_retry = True
                self.get_logger().info("Arm command stream active.")

    def _send_land_if_needed(self, now_s: float) -> None:
        if not self._want_land or self._state.landed:
            return
        if now_s - self._last_land_command_s < float(self.get_parameter("command_retry_s").value):
            return
        self._publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self._last_land_command_s = now_s
        self.get_logger().info("Land command sent.")

    def _publish_vehicle_command(self, command: int, **params: float) -> None:
        msg = VehicleCommand()
        msg.timestamp = self._timestamp_us()
        msg.command = int(command)
        msg.param1 = float(params.get("param1", 0.0))
        msg.param2 = float(params.get("param2", 0.0))
        msg.param3 = float(params.get("param3", 0.0))
        msg.param4 = float(params.get("param4", 0.0))
        msg.param5 = float(params.get("param5", 0.0))
        msg.param6 = float(params.get("param6", 0.0))
        msg.param7 = float(params.get("param7", 0.0))
        msg.target_system = int(self.get_parameter("target_system").value)
        msg.target_component = int(self.get_parameter("target_component").value)
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self._command_pub.publish(msg)

    def _timestamp_us(self) -> int:
        return int(self.get_clock().now().nanoseconds / 1000)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = OffboardCommanderNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
