from __future__ import annotations

import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from firewatch_mission.common.frames import wrap_pi
from firewatch_mission.msg_like.types import decode_std
from firewatch_mission.msg_like.types import encode_std
from firewatch_mission.mission.state_machine import MissionState
from firewatch_mission.perception.visual_servo import fire_lock_to_body_velocity


class MissionManagerNode(Node):
    """High-level mission FSM.

    This node never talks to PX4 topics, never reads raw images or LiDAR, and
    never uses ground-truth fire/corridor coordinates.
    """

    def __init__(self) -> None:
        super().__init__("firewatch_mission_manager")
        self.declare_parameter("search_altitude_m", 6.75)
        self.declare_parameter("smoke_follow_speed_m_s", 0.9)
        self.declare_parameter("visual_servo_speed_scale", 1.0)
        self.declare_parameter("search_yaw_rate_rad_s", 0.35)
        self.declare_parameter("airborne_altitude_fraction", 0.85)
        self.declare_parameter("smoke_memory_s", 22.0)
        self.declare_parameter("smoke_bearing_update_alpha", 0.12)
        self.declare_parameter("smoke_bearing_update_gate_deg", 18.0)
        self.declare_parameter("smoke_confirm_count", 2)
        self.declare_parameter("smoke_confirm_window_s", 12.0)
        self.declare_parameter("fire_confirm_count", 2)
        self.declare_parameter("fire_confirm_window_s", 3.0)
        self.declare_parameter("fire_center_error_threshold", 0.22)
        self.declare_parameter("hover_hold_s", 1.2)
        self.declare_parameter("payload_release_timeout_s", 8.0)
        self.declare_parameter("complete_land_timeout_s", 8.0)

        self._state = MissionState.INIT
        self._state_started_s = self._now_s()
        self._vehicle: dict = {}
        self._smoke: dict = {}
        self._last_valid_smoke: dict = {}
        self._last_valid_smoke_s = -1.0
        self._smoke_seen_times: list[float] = []
        self._locked_smoke_bearing_rad: float | None = None
        self._last_smoke_bearing_reject_log_s = -1.0
        self._fire: dict = {}
        self._fire_seen_times: list[float] = []
        self._overhead: dict = {}
        self._payload: dict = {}
        self._payload_requested = False
        self._hover_started_s = -1.0

        self._arm_pub = self.create_publisher(String, "/firewatch/vehicle/arm", 10)
        self._land_pub = self.create_publisher(String, "/firewatch/vehicle/land", 10)
        self._setpoint_pub = self.create_publisher(String, "/firewatch/nav/setpoint", 10)
        self._velocity_pub = self.create_publisher(String, "/firewatch/nav/velocity", 10)
        self._bearing_pub = self.create_publisher(String, "/firewatch/nav/desired_bearing", 10)
        self._gimbal_pub = self.create_publisher(String, "/firewatch/gimbal/request", 10)
        self._payload_pub = self.create_publisher(String, "/firewatch/payload/release_request", 10)
        self._state_pub = self.create_publisher(String, "/firewatch/mission/state", 10)

        self.create_subscription(String, "/firewatch/vehicle/state", self._vehicle_callback, 10)
        self.create_subscription(String, "/firewatch/target/smoke_bearing", self._smoke_callback, 10)
        self.create_subscription(String, "/firewatch/target/fire_lock", self._fire_callback, 10)
        self.create_subscription(String, "/firewatch/target/overhead_alignment", self._overhead_callback, 10)
        self.create_subscription(String, "/firewatch/payload/status", self._payload_callback, 10)
        self.create_timer(0.1, self._timer_callback)
        self.get_logger().info("Modular FireWatch mission manager ready.")

    def _vehicle_callback(self, msg: String) -> None:
        self._vehicle = decode_std(msg)

    def _smoke_callback(self, msg: String) -> None:
        self._smoke = decode_std(msg)
        if bool(self._smoke.get("valid", False)):
            self._last_valid_smoke = dict(self._smoke)
            self._last_valid_smoke_s = self._now_s()
            self._smoke_seen_times.append(self._last_valid_smoke_s)
            self._trim_seen_times(
                self._smoke_seen_times,
                float(self.get_parameter("smoke_confirm_window_s").value),
            )

    def _fire_callback(self, msg: String) -> None:
        self._fire = decode_std(msg)
        if bool(self._fire.get("valid", False)):
            self._fire_seen_times.append(self._now_s())
            self._trim_seen_times(
                self._fire_seen_times,
                float(self.get_parameter("fire_confirm_window_s").value),
            )

    def _overhead_callback(self, msg: String) -> None:
        self._overhead = decode_std(msg)

    def _payload_callback(self, msg: String) -> None:
        self._payload = decode_std(msg)

    def _timer_callback(self) -> None:
        self._publish_state()
        if self._state == MissionState.INIT:
            self._transition(MissionState.TAKEOFF)
        elif self._state == MissionState.TAKEOFF:
            self._takeoff_step()
        elif self._state == MissionState.SEARCH_SMOKE:
            self._search_smoke_step()
        elif self._state == MissionState.FOLLOW_SMOKE_BEARING:
            self._follow_smoke_step()
        elif self._state == MissionState.ACQUIRE_FIRE:
            self._acquire_fire_step()
        elif self._state == MissionState.VISUAL_SERVO_TO_FIRE:
            self._visual_servo_step()
        elif self._state == MissionState.HOVER_OVER_FIRE:
            self._hover_step()
        elif self._state == MissionState.RELEASE_PAYLOAD:
            self._release_payload_step()
        elif self._state == MissionState.VERIFY_SUPPRESSION:
            self._verify_suppression_step()
        elif self._state == MissionState.LAND:
            self._land_step()

    def _takeoff_step(self) -> None:
        altitude = float(self.get_parameter("search_altitude_m").value)
        self._arm_pub.publish(encode_std({"arm": True}))
        self._setpoint_pub.publish(
            encode_std(
                {
                    "type": "position",
                    "frame": "relative_ned",
                    "position": [0.0, 0.0, -altitude],
                    "yaw_ned_rad": float(self._vehicle.get("heading_ned_rad", 0.0)),
                }
            )
        )
        z_ned = float(self._vehicle.get("z_ned", 0.0))
        if bool(self._vehicle.get("armed", False)) and -z_ned >= altitude * float(self.get_parameter("airborne_altitude_fraction").value):
            self._transition(MissionState.SEARCH_SMOKE)

    def _search_smoke_step(self) -> None:
        self._gimbal_pub.publish(encode_std({"mode": "SEARCH_SMOKE"}))
        self._bearing_pub.publish(encode_std({"valid": False}))
        self._velocity_pub.publish(
            encode_std(
                {
                    "type": "velocity",
                    "frame": "ned",
                    "velocity": [0.0, 0.0, 0.0],
                    "altitude_m": float(self.get_parameter("search_altitude_m").value),
                    "yaw_rate_rad_s": float(self.get_parameter("search_yaw_rate_rad_s").value),
                }
            )
        )
        if self._confirmed_fire():
            self._transition(MissionState.ACQUIRE_FIRE)
            return
        if self._confirmed_smoke() and self._recent_smoke() is not None:
            self._transition(MissionState.FOLLOW_SMOKE_BEARING)

    def _follow_smoke_step(self) -> None:
        if self._confirmed_fire():
            self._bearing_pub.publish(encode_std({"valid": False}))
            self._transition(MissionState.ACQUIRE_FIRE)
            return
        smoke = self._recent_smoke()
        bearing = self._locked_or_recent_smoke_bearing(smoke)
        if bearing is None:
            self._transition(MissionState.SEARCH_SMOKE)
            return
        self._gimbal_pub.publish(encode_std({"mode": "TRACK_SMOKE"}))
        self._bearing_pub.publish(
            encode_std(
                {
                    "valid": True,
                    "bearing_ned_rad": bearing,
                    "speed_m_s": float(self.get_parameter("smoke_follow_speed_m_s").value),
                    "altitude_m": float(self.get_parameter("search_altitude_m").value),
                    "source": "smoke_locked",
                    "stamp": self._now_s(),
                }
            )
        )

    def _acquire_fire_step(self) -> None:
        self._bearing_pub.publish(encode_std({"valid": False}))
        self._gimbal_pub.publish(encode_std({"mode": "TRACK_FIRE"}))
        if not self._confirmed_fire():
            self._transition(MissionState.FOLLOW_SMOKE_BEARING)
            return
        threshold = float(self.get_parameter("fire_center_error_threshold").value)
        if abs(float(self._fire.get("image_error_x", 1.0))) <= threshold:
            self._transition(MissionState.VISUAL_SERVO_TO_FIRE)
        else:
            self._visual_servo_step()

    def _visual_servo_step(self) -> None:
        self._bearing_pub.publish(encode_std({"valid": False}))
        self._gimbal_pub.publish(encode_std({"mode": "TRACK_FIRE"}))
        if not self._confirmed_fire():
            self._transition(MissionState.FOLLOW_SMOKE_BEARING)
            return
        if bool(self._overhead.get("valid", False)):
            self._transition(MissionState.HOVER_OVER_FIRE)
            return
        command = fire_lock_to_body_velocity(
            image_error_x=float(self._fire.get("image_error_x", 0.0)),
            bbox_bottom_y=float(self._fire.get("bbox_bottom_y", 0.0)),
            image_height=int(self._fire.get("image_height", 1)),
        )
        scale = float(self.get_parameter("visual_servo_speed_scale").value)
        heading = float(self._vehicle.get("heading_ned_rad", 0.0))
        vx = scale * (command.forward_m_s * math.cos(heading) - command.right_m_s * math.sin(heading))
        vy = scale * (command.forward_m_s * math.sin(heading) + command.right_m_s * math.cos(heading))
        self._velocity_pub.publish(
            encode_std(
                {
                    "type": "velocity",
                    "frame": "ned",
                    "velocity": [vx, vy, 0.0],
                    "altitude_m": float(self.get_parameter("search_altitude_m").value),
                    "yaw_ned_rad": heading,
                }
            )
        )

    def _hover_step(self) -> None:
        self._gimbal_pub.publish(encode_std({"mode": "LOOK_DOWN"}))
        self._velocity_pub.publish(
            encode_std(
                {
                    "type": "velocity",
                    "frame": "ned",
                    "velocity": [0.0, 0.0, 0.0],
                    "altitude_m": float(self.get_parameter("search_altitude_m").value),
                    "yaw_ned_rad": float(self._vehicle.get("heading_ned_rad", 0.0)),
                }
            )
        )
        if self._hover_started_s < 0.0:
            self._hover_started_s = self._now_s()
        if self._now_s() - self._hover_started_s >= float(self.get_parameter("hover_hold_s").value):
            self._transition(MissionState.RELEASE_PAYLOAD)

    def _release_payload_step(self) -> None:
        if not self._payload_requested:
            self._payload_requested = True
            heading = float(self._vehicle.get("heading_ned_rad", 0.0))
            fire_angle = float(self._fire.get("image_error_x", 0.0)) * math.radians(45.0)
            self._payload_pub.publish(
                encode_std(
                    {
                        "release": True,
                        "x_ned": float(self._vehicle.get("x_ned", 0.0)),
                        "y_ned": float(self._vehicle.get("y_ned", 0.0)),
                        "z_ned": float(self._vehicle.get("z_ned", -float(self.get_parameter("search_altitude_m").value))),
                        "burst_bearing_rad": wrap_pi(heading + fire_angle),
                    }
                )
            )
            self.get_logger().info("Payload release requested.")
        state = str(self._payload.get("state", ""))
        if state in ("released", "success") or self._state_elapsed_s() > float(self.get_parameter("payload_release_timeout_s").value):
            self._transition(MissionState.VERIFY_SUPPRESSION)

    def _verify_suppression_step(self) -> None:
        if bool(self._payload.get("success", False)):
            self._transition(MissionState.LAND)

    def _land_step(self) -> None:
        self._land_pub.publish(encode_std({"land": True}))
        if bool(self._vehicle.get("landed", False)) or self._state_elapsed_s() > float(self.get_parameter("complete_land_timeout_s").value):
            self._transition(MissionState.COMPLETE)

    def _transition(self, next_state: MissionState) -> None:
        if next_state == self._state:
            return
        self._state = next_state
        self._state_started_s = self._now_s()
        if next_state != MissionState.HOVER_OVER_FIRE:
            self._hover_started_s = -1.0
        if next_state == MissionState.SEARCH_SMOKE:
            self._clear_smoke_course()
        elif next_state == MissionState.FOLLOW_SMOKE_BEARING:
            self._locked_or_recent_smoke_bearing(self._recent_smoke())
        self.get_logger().info(f"Mission state: {self._state.value}")

    def _publish_state(self) -> None:
        self._state_pub.publish(
            encode_std({"state": self._state.value, "elapsed_s": self._state_elapsed_s()})
        )

    def _recent_smoke(self) -> dict | None:
        if bool(self._smoke.get("valid", False)):
            return self._smoke
        if self._last_valid_smoke_s < 0.0:
            return None
        if self._now_s() - self._last_valid_smoke_s <= float(self.get_parameter("smoke_memory_s").value):
            return self._last_valid_smoke
        return None

    def _locked_or_recent_smoke_bearing(self, smoke: dict | None) -> float | None:
        """Latch the smoke course and only refine it with close, stable updates.

        Smoke is a weak cue: the plume can be partially visible, asymmetric, or
        temporarily occluded by walls.  The mission should therefore follow a
        locked bearing instead of letting every valid smoke box continuously pull
        the vehicle sideways.
        """
        now_s = self._now_s()
        current_valid = bool(self._smoke.get("valid", False))
        if smoke is None:
            return self._locked_smoke_bearing_rad
        measured = wrap_pi(float(smoke.get("bearing_ned_rad", 0.0)))
        if self._locked_smoke_bearing_rad is None:
            self._locked_smoke_bearing_rad = measured
            return self._locked_smoke_bearing_rad
        if not current_valid:
            return self._locked_smoke_bearing_rad

        error = wrap_pi(measured - self._locked_smoke_bearing_rad)
        gate = math.radians(float(self.get_parameter("smoke_bearing_update_gate_deg").value))
        if abs(error) > gate:
            if now_s - self._last_smoke_bearing_reject_log_s > 1.5:
                self._last_smoke_bearing_reject_log_s = now_s
                self.get_logger().info(
                    "Ignoring smoke bearing update outside locked-course gate: "
                    f"locked={math.degrees(self._locked_smoke_bearing_rad):.1f}deg, "
                    f"measured={math.degrees(measured):.1f}deg, "
                    f"error={math.degrees(error):.1f}deg"
                )
            return self._locked_smoke_bearing_rad

        alpha = max(0.0, min(1.0, float(self.get_parameter("smoke_bearing_update_alpha").value)))
        self._locked_smoke_bearing_rad = wrap_pi(self._locked_smoke_bearing_rad + alpha * error)
        return self._locked_smoke_bearing_rad

    def _clear_smoke_course(self) -> None:
        self._locked_smoke_bearing_rad = None
        self._last_valid_smoke = {}
        self._last_valid_smoke_s = -1.0
        self._smoke_seen_times.clear()
        self._smoke = {}

    def _confirmed_smoke(self) -> bool:
        self._trim_seen_times(
            self._smoke_seen_times,
            float(self.get_parameter("smoke_confirm_window_s").value),
        )
        return len(self._smoke_seen_times) >= int(self.get_parameter("smoke_confirm_count").value)

    def _confirmed_fire(self) -> bool:
        self._trim_seen_times(
            self._fire_seen_times,
            float(self.get_parameter("fire_confirm_window_s").value),
        )
        return len(self._fire_seen_times) >= int(self.get_parameter("fire_confirm_count").value)

    def _trim_seen_times(self, seen_times: list[float], window_s: float) -> None:
        cutoff = self._now_s() - window_s
        while seen_times and seen_times[0] < cutoff:
            seen_times.pop(0)

    def _state_elapsed_s(self) -> float:
        return self._now_s() - self._state_started_s

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionManagerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
