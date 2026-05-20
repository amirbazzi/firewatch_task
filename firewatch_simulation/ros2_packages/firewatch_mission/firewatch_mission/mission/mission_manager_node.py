"""High-level autonomous FireWatch mission manager.

The node coordinates mission phases from takeoff through smoke search, LiDAR
navigation, thermal fire centering, payload release, cooldown verification, and
landing. It consumes only onboard-style perception and navigation topics; any
Gazebo-specific effects stay behind the suppression simulation adapter.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from firewatch_mission.common.frames import body_to_ned_velocity
from firewatch_mission.common.frames import bearing_to_ned_velocity
from firewatch_mission.common.frames import wrap_pi
from firewatch_mission.common.geometry import clamp
from firewatch_mission.common.geometry import horizontal_image_angle
from firewatch_mission.common.geometry import image_error_to_ned_bearing
from firewatch_mission.msg_like.types import decode_std
from firewatch_mission.msg_like.types import encode_std
from firewatch_mission.mission.state_machine import MissionState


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
        self.declare_parameter("search_step_deg", 5.0)
        self.declare_parameter("search_step_settle_s", 0.8)
        self.declare_parameter("search_heading_tolerance_deg", 3.0)
        self.declare_parameter("smoke_center_error_threshold", 0.12)
        self.declare_parameter("smoke_center_hold_s", 0.8)
        self.declare_parameter("smoke_center_max_correction_deg", 8.0)
        self.declare_parameter("smoke_recovery_step_deg", 3.0)
        self.declare_parameter("smoke_recovery_timeout_s", 10.0)
        self.declare_parameter("smoke_detection_max_age_s", 1.5)
        self.declare_parameter("detector_request_interval_s", 1.2)
        self.declare_parameter("camera_hfov_deg", 90.0)
        self.declare_parameter("airborne_altitude_fraction", 0.85)
        self.declare_parameter("takeoff_timeout_s", 45.0)
        self.declare_parameter("search_timeout_s", 180.0)
        self.declare_parameter("blocked_path_timeout_s", 18.0)
        self.declare_parameter("smoke_memory_s", 22.0)
        self.declare_parameter("smoke_bearing_update_alpha", 0.12)
        self.declare_parameter("smoke_bearing_update_gate_deg", 18.0)
        self.declare_parameter("smoke_source_estimate_min_observations", 4)
        self.declare_parameter("smoke_source_estimate_min_baseline_m", 2.0)
        self.declare_parameter("smoke_source_estimate_min_bearing_span_deg", 10.0)
        self.declare_parameter("smoke_source_estimate_min_current_distance_m", 8.0)
        self.declare_parameter("smoke_source_estimate_max_residual_m", 4.0)
        self.declare_parameter("smoke_source_estimate_max_observations", 24)
        self.declare_parameter("smoke_confirm_count", 2)
        self.declare_parameter("smoke_confirm_window_s", 12.0)
        self.declare_parameter("smoke_source_direct_clearance_m", 12.0)
        self.declare_parameter("smoke_source_bottom_fraction", 0.45)
        self.declare_parameter("smoke_source_area_fraction", 0.018)
        self.declare_parameter("smoke_source_hold_s", 1.0)
        self.declare_parameter("fire_confirm_count", 2)
        self.declare_parameter("fire_confirm_window_s", 3.0)
        self.declare_parameter("fire_search_fallback_count", 2)
        self.declare_parameter("fire_search_fallback_window_s", 30.0)
        self.declare_parameter("fire_memory_s", 6.0)
        self.declare_parameter("fire_detection_max_age_s", 1.5)
        self.declare_parameter("fire_center_error_threshold", 0.22)
        self.declare_parameter("fire_center_max_correction_deg", 8.0)
        self.declare_parameter("look_down_fire_servo_memory_s", 1.2)
        self.declare_parameter("look_down_no_fire_hold_s", 1.5)
        self.declare_parameter("look_down_bearing_step_s", 1.0)
        self.declare_parameter("look_down_bearing_step_speed_m_s", 0.35)
        self.declare_parameter("thermal_alignment_max_age_s", 0.8)
        self.declare_parameter("fire_visual_servo_min_bottom_fraction", 0.70)
        self.declare_parameter("fire_release_altitude_m", 5.75)
        self.declare_parameter("fire_release_altitude_tolerance_m", 0.25)
        self.declare_parameter("hover_hold_s", 1.2)
        self.declare_parameter("payload_release_timeout_s", 8.0)
        self.declare_parameter("suppression_cool_max_temperature_k", 380.0)
        self.declare_parameter("suppression_cool_delta_k", 180.0)
        self.declare_parameter("suppression_cool_hold_s", 1.2)
        self.declare_parameter("suppression_verify_timeout_s", 12.0)
        self.declare_parameter("complete_land_timeout_s", 8.0)
        self.declare_parameter("summary_log_dir", "/home/adamhaz/firewatch_debug/mission_summaries")

        self._state = MissionState.INIT
        self._state_started_s = self._now_s()
        self._mission_started_s = self._state_started_s
        self._vehicle: dict = {}
        self._smoke: dict = {}
        self._last_valid_smoke: dict = {}
        self._last_valid_smoke_s = -1.0
        self._last_smoke_candidate_s = -1.0
        self._smoke_seen_times: list[float] = []
        self._locked_smoke_bearing_rad: float | None = None
        self._locked_course_origin_xy_ned: tuple[float, float] | None = None
        self._locked_course_source = "smoke_centered_heading"
        self._smoke_source_observations: list[tuple[float, float, float]] = []
        self._smoke_source_xy_ned: tuple[float, float] | None = None
        self._last_smoke_source_log_s = -1.0
        self._last_smoke_bearing_reject_log_s = -1.0
        self._last_fire_bearing_log_s = -1.0
        self._last_look_down_servo_log_s = -1.0
        self._last_look_down_step_log_s = -1.0
        self._search_target_yaw_rad: float | None = None
        self._search_step_settle_started_s = -1.0
        self._search_direction = 1.0
        self._position_hold_xy_ned: tuple[float, float] | None = None
        self._smoke_center_started_s = -1.0
        self._smoke_recovery_started_s = -1.0
        self._smoke_acquire_target_yaw_rad: float | None = None
        self._smoke_acquire_settle_started_s = -1.0
        self._smoke_recovery_direction = -self._search_direction
        self._last_smoke_sighting_heading_rad: float | None = None
        self._smoke_source_started_s = -1.0
        self._last_smoke_acquire_debug_s = -1.0
        self._last_detector_request_s = -1.0
        self._detector_request_id = 0
        self._active_detection_request_id: int | None = None
        self._active_detection_context = ""
        self._active_detection_requested_s = -1.0
        self._fire_acquire_target_yaw_rad: float | None = None
        self._fire_acquire_settle_started_s = -1.0
        self._last_smoke_response_id = 0
        self._last_fire_response_id = 0
        self._last_detection_response_s = -1.0
        self._fire: dict = {}
        self._last_valid_fire: dict = {}
        self._last_fire_s = -1.0
        self._last_look_down_fire_measurement: dict = {}
        self._last_look_down_fire_measurement_s = -1.0
        self._fire_seen_times: list[float] = []
        self._fire_search_seen_times: list[float] = []
        self._thermal: dict = {}
        self._last_thermal_s = -1.0
        self._payload: dict = {}
        self._payload_requested = False
        self._hover_started_s = -1.0
        self._suppression_verify_started_s = -1.0
        self._suppression_cool_started_s = -1.0
        self._release_temperature_baseline_k: float | None = None
        self._look_down_no_fire_started_s = -1.0
        self._look_down_step_until_s = -1.0
        self._last_takeoff_wait_log_s = -1.0
        self._avoidance: dict = {}
        self._blocked_path_started_s = -1.0
        self._failed_reason = ""
        self._terminal_summary_written = False

        self._arm_pub = self.create_publisher(String, "/firewatch/vehicle/arm", 10)
        self._land_pub = self.create_publisher(String, "/firewatch/vehicle/land", 10)
        self._setpoint_pub = self.create_publisher(String, "/firewatch/nav/setpoint", 10)
        self._velocity_pub = self.create_publisher(String, "/firewatch/nav/velocity", 10)
        self._bearing_pub = self.create_publisher(String, "/firewatch/nav/desired_bearing", 10)
        self._gimbal_pub = self.create_publisher(String, "/firewatch/gimbal/request", 10)
        self._payload_pub = self.create_publisher(String, "/firewatch/payload/release_request", 10)
        self._detector_request_pub = self.create_publisher(String, "/firewatch/perception/detect_once", 10)
        self._state_pub = self.create_publisher(String, "/firewatch/mission/state", 10)
        self._summary_pub = self.create_publisher(String, "/firewatch/mission/summary", 10)

        self.create_subscription(String, "/firewatch/vehicle/state", self._vehicle_callback, 10)
        self.create_subscription(String, "/firewatch/target/smoke_bearing", self._smoke_callback, 10)
        self.create_subscription(String, "/firewatch/target/fire_lock", self._fire_callback, 10)
        self.create_subscription(String, "/firewatch/target/thermal_alignment", self._thermal_callback, 10)
        self.create_subscription(String, "/firewatch/nav/avoidance_status", self._avoidance_callback, 10)
        self.create_subscription(String, "/firewatch/payload/status", self._payload_callback, 10)
        self.create_timer(0.1, self._timer_callback)
        self.get_logger().info("Modular FireWatch mission manager ready.")

    def _vehicle_callback(self, msg: String) -> None:
        self._vehicle = decode_std(msg)

    def _smoke_callback(self, msg: String) -> None:
        data = decode_std(msg)
        if not self._accept_detection_response(data, kind="smoke"):
            return
        self._smoke = data
        if bool(self._smoke.get("accepted_candidate", False)):
            self._last_smoke_candidate_s = self._now_s()
        if bool(self._smoke.get("valid", False)):
            self._last_valid_smoke = dict(self._smoke)
            self._last_valid_smoke_s = self._now_s()
            self._update_smoke_source_estimate(self._smoke)
            self._smoke_seen_times.append(self._last_valid_smoke_s)
            self._trim_seen_times(
                self._smoke_seen_times,
                float(self.get_parameter("smoke_confirm_window_s").value),
            )

    def _fire_callback(self, msg: String) -> None:
        data = decode_std(msg)
        if not self._accept_detection_response(data, kind="fire"):
            return
        self._fire = data
        if self._is_look_down_fire_measurement(self._fire):
            self._last_look_down_fire_measurement = dict(self._fire)
            self._last_look_down_fire_measurement_s = self._now_s()
        if bool(self._fire.get("valid", False)):
            self._last_fire_s = self._now_s()
            self._last_valid_fire = dict(self._fire)
            self._fire_seen_times.append(self._last_fire_s)
            self._fire_search_seen_times.append(self._last_fire_s)
            self._trim_seen_times(
                self._fire_seen_times,
                float(self.get_parameter("fire_confirm_window_s").value),
            )
            self._trim_seen_times(
                self._fire_search_seen_times,
                float(self.get_parameter("fire_search_fallback_window_s").value),
            )

    def _thermal_callback(self, msg: String) -> None:
        self._thermal = decode_std(msg)
        self._last_thermal_s = self._now_s()

    def _avoidance_callback(self, msg: String) -> None:
        self._avoidance = decode_std(msg)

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
        elif self._state == MissionState.ACQUIRE_SMOKE:
            self._acquire_smoke_step()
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
        elif self._state == MissionState.FAILED:
            self._failed_step()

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
        reached_altitude = -z_ned >= altitude * float(self.get_parameter("airborne_altitude_fraction").value)
        if bool(self._vehicle.get("armed", False)) and reached_altitude:
            self._transition(MissionState.SEARCH_SMOKE)
            return
        if self._state_elapsed_s() > float(self.get_parameter("takeoff_timeout_s").value):
            self._fail("takeoff timed out before reaching commanded altitude")
            return
        if not bool(self._vehicle.get("valid", False)):
            self._log_takeoff_wait("waiting for fresh PX4 local-position feedback")

    def _search_smoke_step(self) -> None:
        if self._state_elapsed_s() > float(self.get_parameter("search_timeout_s").value):
            self._fail("smoke search timed out")
            return
        self._gimbal_pub.publish(encode_std({"mode": "SEARCH_SMOKE"}))
        self._bearing_pub.publish(encode_std({"valid": False}))

        now_s = self._now_s()
        if self._search_target_yaw_rad is None:
            self._search_target_yaw_rad = self._current_heading()
            self._search_step_settle_started_s = -1.0
        self._command_stationary_yaw(self._search_target_yaw_rad)

        tolerance = math.radians(float(self.get_parameter("search_heading_tolerance_deg").value))
        if abs(wrap_pi(self._search_target_yaw_rad - self._current_heading())) > tolerance:
            self._search_step_settle_started_s = -1.0
            self._clear_detection_request()
            return

        if self._search_step_settle_started_s < 0.0:
            self._search_step_settle_started_s = now_s
            return
        if now_s - self._search_step_settle_started_s < float(self.get_parameter("search_step_settle_s").value):
            return

        if self._active_detection_request_id is None:
            self._request_detector_frame(
                force=True,
                context="search_smoke",
                requested_heading_ned_rad=self._search_target_yaw_rad,
            )
            return
        if not self._active_detection_response_ready():
            if self._detection_request_timed_out():
                self._clear_detection_request()
                self._advance_search_yaw_step()
            return

        if self._stable_smoke_visible():
            self._last_smoke_sighting_heading_rad = self._current_heading()
            if self._try_lock_centered_smoke(self._current_heading()):
                self._clear_detection_request()
                return
            self._clear_detection_request()
            self._transition(MissionState.ACQUIRE_SMOKE)
            return
        if self._smoke_visible():
            self._last_smoke_sighting_heading_rad = self._current_heading()
            self._clear_detection_request()
            self._transition(MissionState.ACQUIRE_SMOKE)
            return
        if self._fire_search_fallback_ready():
            self._clear_detection_request()
            self.get_logger().info("Smoke not detected; acquiring close fire cue.")
            self._transition(MissionState.ACQUIRE_FIRE)
            return

        self._clear_detection_request()
        self._advance_search_yaw_step()

    def _advance_search_yaw_step(self) -> None:
        step = math.radians(float(self.get_parameter("search_step_deg").value))
        self._search_target_yaw_rad = wrap_pi(self._search_target_yaw_rad + self._search_direction * step)
        self._search_step_settle_started_s = -1.0
        self.get_logger().info(
            "Search yaw step: "
            f"target={math.degrees(self._search_target_yaw_rad):.1f}deg, "
            f"current={math.degrees(self._current_heading()):.1f}deg"
        )

    def _acquire_smoke_step(self) -> None:
        self._bearing_pub.publish(encode_std({"valid": False}))
        self._gimbal_pub.publish(encode_std({"mode": "TRACK_SMOKE"}))

        now_s = self._now_s()
        heading = self._current_heading()
        target_yaw = self._smoke_acquire_target_yaw_rad
        if target_yaw is None:
            target_yaw = heading
            self._smoke_acquire_target_yaw_rad = target_yaw
        self._command_stationary_yaw(target_yaw)

        tolerance = math.radians(float(self.get_parameter("search_heading_tolerance_deg").value))
        if abs(wrap_pi(target_yaw - heading)) > tolerance:
            self._smoke_acquire_settle_started_s = -1.0
            self._clear_detection_request()
            return
        if self._smoke_acquire_settle_started_s < 0.0:
            self._smoke_acquire_settle_started_s = now_s
            return
        if now_s - self._smoke_acquire_settle_started_s < float(self.get_parameter("search_step_settle_s").value):
            return

        if self._active_detection_request_id is None:
            self._request_detector_frame(
                context="acquire_smoke",
                requested_heading_ned_rad=target_yaw,
            )
            return
        if not self._active_detection_response_ready():
            if self._detection_request_timed_out():
                self._clear_detection_request()
                self._smoke_acquire_settle_started_s = -1.0
            return

        if not self._smoke_visible():
            self._smoke_center_started_s = -1.0
            if self._smoke_recovery_started_s < 0.0:
                self._smoke_recovery_started_s = now_s
            if now_s - self._smoke_recovery_started_s > float(self.get_parameter("smoke_recovery_timeout_s").value):
                self._clear_detection_request()
                self._transition(MissionState.SEARCH_SMOKE)
                return
            step = math.radians(float(self.get_parameter("smoke_recovery_step_deg").value))
            self._smoke_acquire_target_yaw_rad = wrap_pi(heading + self._smoke_recovery_direction * step)
            self._smoke_acquire_settle_started_s = -1.0
            self._clear_detection_request()
            return

        self._smoke_recovery_started_s = -1.0
        self._last_smoke_sighting_heading_rad = heading
        error_x = float(self._smoke.get("image_error_x", 0.0))
        threshold = float(self.get_parameter("smoke_center_error_threshold").value)
        hfov_rad = math.radians(float(self.get_parameter("camera_hfov_deg").value))
        camera_angle = horizontal_image_angle(error_x, hfov_rad)
        tracker_bearing = wrap_pi(float(self._smoke.get("bearing_ned_rad", heading)))
        measured_bearing = wrap_pi(
            float(
                self._smoke.get(
                    "measured_bearing_ned_rad",
                    image_error_to_ned_bearing(heading, error_x, hfov_rad),
                )
            )
        )
        if not self._stable_smoke_visible() and abs(error_x) > threshold:
            self._smoke_center_started_s = -1.0
            self._clear_detection_request()
            return
        if abs(error_x) <= threshold:
            stable_smoke = self._stable_smoke_visible()
            self._command_stationary_yaw(heading)
            self._log_smoke_acquire_debug(
                heading=heading,
                error_x=error_x,
                camera_angle=camera_angle,
                tracker_bearing=tracker_bearing,
                command_yaw=heading,
                centered=True,
                stable=stable_smoke,
            )
            if stable_smoke:
                self._lock_smoke_bearing(
                    heading=heading,
                    image_error_x=error_x,
                    measured_bearing=heading,
                    tracker_bearing=tracker_bearing,
                )
                return
            if self._smoke_center_started_s < 0.0:
                self._smoke_center_started_s = now_s
            if now_s - self._smoke_center_started_s >= float(self.get_parameter("smoke_center_hold_s").value):
                self._lock_smoke_bearing(
                    heading=heading,
                    image_error_x=error_x,
                    measured_bearing=heading,
                    tracker_bearing=tracker_bearing,
                )
                return
            self._clear_detection_request()
            return

        self._log_smoke_acquire_debug(
            heading=heading,
            error_x=error_x,
            camera_angle=camera_angle,
            tracker_bearing=tracker_bearing,
            command_yaw=wrap_pi(heading + camera_angle),
            centered=False,
            stable=False,
        )
        max_correction = math.radians(float(self.get_parameter("smoke_center_max_correction_deg").value))
        correction = max(-max_correction, min(max_correction, camera_angle))
        self._smoke_acquire_target_yaw_rad = wrap_pi(heading + correction)
        self._smoke_acquire_settle_started_s = -1.0
        self._clear_detection_request()

    def _follow_smoke_step(self) -> None:
        if self._path_blocked_too_long():
            self._fail("LiDAR planner remained blocked while following smoke bearing")
            return
        self._request_detector_frame(
            context="follow_smoke_bearing",
            requested_heading_ned_rad=self._current_heading(),
        )
        if self._active_detection_response_ready():
            if self._live_fire_visible():
                self._lock_fire_course_from_current_lock(reason="follow_fire_detected")
            if self._live_fire_visible() and self._confirmed_fire():
                self._clear_detection_request()
                self.get_logger().info("Fire confirmed during bearing follow; switching to look-down fire centering.")
                self._transition(MissionState.VISUAL_SERVO_TO_FIRE)
                return
            self._clear_detection_request()
        elif self._detection_request_timed_out():
            self._clear_detection_request()
        bearing = self._locked_or_recent_smoke_bearing(self._recent_smoke())
        if bearing is None:
            self._transition(MissionState.SEARCH_SMOKE)
            return
        self._gimbal_pub.publish(encode_std({"mode": "FOLLOW_SMOKE"}))
        self._bearing_pub.publish(
            encode_std(
                {
                    "valid": True,
                    "bearing_ned_rad": bearing,
                    "speed_m_s": float(self.get_parameter("smoke_follow_speed_m_s").value),
                    "altitude_m": float(self.get_parameter("search_altitude_m").value),
                    "source": self._locked_course_source,
                    "stamp": self._now_s(),
                    **self._locked_course_origin_payload(),
                }
            )
        )

    def _acquire_fire_step(self) -> None:
        self._bearing_pub.publish(encode_std({"valid": False}))
        self._gimbal_pub.publish(encode_std({"mode": "TRACK_FIRE"}))
        now_s = self._now_s()
        heading = self._current_heading()
        target_yaw = self._fire_acquire_target_yaw_rad
        if target_yaw is None:
            target_yaw = heading
            self._fire_acquire_target_yaw_rad = target_yaw
        self._command_stationary_yaw(target_yaw)

        tolerance = math.radians(float(self.get_parameter("search_heading_tolerance_deg").value))
        if abs(wrap_pi(target_yaw - heading)) > tolerance:
            self._fire_acquire_settle_started_s = -1.0
            self._clear_detection_request()
            return
        if self._fire_acquire_settle_started_s < 0.0:
            self._fire_acquire_settle_started_s = now_s
            return
        if now_s - self._fire_acquire_settle_started_s < float(self.get_parameter("search_step_settle_s").value):
            return

        if self._active_detection_request_id is None:
            self._request_detector_frame(
                context="acquire_fire",
                requested_heading_ned_rad=target_yaw,
            )
            return
        if not self._active_detection_response_ready():
            if self._detection_request_timed_out():
                self._clear_detection_request()
                self._fire_acquire_settle_started_s = -1.0
            return
        fire = self._live_fire_lock()
        if fire is None:
            self._clear_detection_request()
            self._transition(self._fire_loss_recovery_state())
            return
        error_x = float(fire.get("image_error_x", 0.0))
        if abs(error_x) > float(self.get_parameter("fire_center_error_threshold").value):
            hfov_rad = math.radians(float(self.get_parameter("camera_hfov_deg").value))
            correction = horizontal_image_angle(error_x, hfov_rad)
            max_correction = math.radians(float(self.get_parameter("fire_center_max_correction_deg").value))
            correction = max(-max_correction, min(max_correction, correction))
            self._fire_acquire_target_yaw_rad = wrap_pi(heading - correction)
            self._fire_acquire_settle_started_s = -1.0
            self._clear_detection_request()
            return
        self._clear_detection_request()
        if self._live_fire_ready_for_visual_servo():
            self._transition(MissionState.VISUAL_SERVO_TO_FIRE)
            return
        self._lock_fire_course_from_current_lock(reason="fire_centered_distant")
        self.get_logger().info("Fire cue is centered but distant; continuing along fire bearing.")
        self._transition(MissionState.FOLLOW_SMOKE_BEARING)

    def _visual_servo_step(self) -> None:
        self._bearing_pub.publish(encode_std({"valid": False}))
        self._gimbal_pub.publish(encode_std({"mode": "LOOK_DOWN"}))
        now_s = self._now_s()
        if self._look_down_step_until_s > now_s:
            self._publish_look_down_bearing_step_velocity()
            return
        thermal = self._live_thermal_alignment()
        if self._thermal_release_ready():
            self._transition(MissionState.HOVER_OVER_FIRE)
            return
        if thermal is not None:
            self._look_down_no_fire_started_s = -1.0
            self._publish_look_down_fire_centering_velocity(thermal)
            return
        if self._look_down_no_fire_started_s < 0.0:
            self._look_down_no_fire_started_s = now_s
        elif (
            now_s - self._look_down_no_fire_started_s
            >= float(self.get_parameter("look_down_no_fire_hold_s").value)
            and self._locked_smoke_bearing_rad is not None
        ):
            self._look_down_step_until_s = now_s + float(self.get_parameter("look_down_bearing_step_s").value)
            self._look_down_no_fire_started_s = -1.0
            self._publish_look_down_bearing_step_velocity()
            return
        self._publish_zero_velocity()

    def _publish_zero_velocity(self) -> None:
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

    def _hold_release_altitude(self) -> None:
        self._velocity_pub.publish(
            encode_std(
                {
                    "type": "velocity",
                    "frame": "ned",
                    "velocity": [0.0, 0.0, 0.0],
                    "altitude_m": self._release_altitude_m(),
                    "yaw_ned_rad": float(self._vehicle.get("heading_ned_rad", 0.0)),
                }
            )
        )

    def _release_altitude_m(self) -> float:
        return max(
            float(self.get_parameter("search_altitude_m").value),
            float(self.get_parameter("fire_release_altitude_m").value),
        )

    def _at_release_altitude(self) -> bool:
        altitude = -float(self._vehicle.get("z_ned", -self._release_altitude_m()))
        tolerance = max(0.05, float(self.get_parameter("fire_release_altitude_tolerance_m").value))
        return abs(altitude - self._release_altitude_m()) <= tolerance

    def _publish_look_down_fire_centering_velocity(self, fire: dict) -> None:
        max_speed = 0.35 * float(self.get_parameter("visual_servo_speed_scale").value)
        forward = clamp(-0.35 * float(fire.get("image_error_y", 0.0)), -max_speed, max_speed)
        right = clamp(0.35 * float(fire.get("image_error_x", 0.0)), -max_speed, max_speed)
        heading = float(self._vehicle.get("heading_ned_rad", 0.0))
        vx, vy = body_to_ned_velocity(heading, forward, right)
        now_s = self._now_s()
        if now_s - self._last_look_down_servo_log_s > 0.8:
            self._last_look_down_servo_log_s = now_s
            self.get_logger().info(
                f"Look-down {fire.get('source', 'fire')} centering: "
                f"image_error_x={float(fire.get('image_error_x', 0.0)):.3f}, "
                f"image_error_y={float(fire.get('image_error_y', 0.0)):.3f}, "
                f"body_forward={forward:.2f}m/s, body_right={right:.2f}m/s"
            )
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

    def _publish_look_down_bearing_step_velocity(self) -> None:
        bearing = self._locked_smoke_bearing_rad
        if bearing is None:
            self._publish_zero_velocity()
            return
        speed = float(self.get_parameter("look_down_bearing_step_speed_m_s").value)
        vx, vy = bearing_to_ned_velocity(bearing, speed)
        heading = float(self._vehicle.get("heading_ned_rad", 0.0))
        now_s = self._now_s()
        if now_s - self._last_look_down_step_log_s > 0.8:
            self._last_look_down_step_log_s = now_s
            self.get_logger().info(
                "Look-down no-fire step: "
                f"bearing={math.degrees(bearing):.1f}deg, speed={speed:.2f}m/s"
            )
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
                    "altitude_m": self._release_altitude_m(),
                    "yaw_ned_rad": float(self._vehicle.get("heading_ned_rad", 0.0)),
                }
            )
        )
        if not self._at_release_altitude() or not self._release_ready():
            self._hover_started_s = -1.0
            return
        if self._hover_started_s < 0.0:
            self._hover_started_s = self._now_s()
        if self._now_s() - self._hover_started_s >= float(self.get_parameter("hover_hold_s").value):
            self._transition(MissionState.RELEASE_PAYLOAD)

    def _release_payload_step(self) -> None:
        self._gimbal_pub.publish(encode_std({"mode": "LOOK_DOWN"}))
        self._hold_release_altitude()
        if not self._release_ready():
            self._transition(MissionState.HOVER_OVER_FIRE)
            return
        if not self._payload_requested:
            self._payload_requested = True
            self._release_temperature_baseline_k = self._current_thermal_max_temperature()
            heading = float(self._vehicle.get("heading_ned_rad", 0.0))
            self._payload_pub.publish(
                encode_std(
                    {
                        "release": True,
                        "x_ned": float(self._vehicle.get("x_ned", 0.0)),
                        "y_ned": float(self._vehicle.get("y_ned", 0.0)),
                        "z_ned": float(self._vehicle.get("z_ned", -float(self.get_parameter("search_altitude_m").value))),
                        "burst_bearing_rad": heading,
                    }
                )
            )
            self.get_logger().info("Payload release requested.")
        state = str(self._payload.get("state", ""))
        if state == "failed":
            self._fail(str(self._payload.get("detail", "payload release failed")))
            return
        if state in ("cooling", "success"):
            self._transition(MissionState.VERIFY_SUPPRESSION)
            return
        if self._state_elapsed_s() > float(self.get_parameter("payload_release_timeout_s").value):
            self._fail("payload release timed out before contact")

    def _verify_suppression_step(self) -> None:
        self._gimbal_pub.publish(encode_std({"mode": "LOOK_DOWN"}))
        self._hold_release_altitude()
        if self._suppression_verify_started_s < 0.0:
            self._suppression_verify_started_s = self._now_s()
        if self._thermal_cooldown_confirmed():
            self.get_logger().info("Suppression verified by thermal cooldown.")
            self._transition(MissionState.LAND)
            return
        if self._now_s() - self._suppression_verify_started_s > float(
            self.get_parameter("suppression_verify_timeout_s").value
        ):
            self._fail("suppression thermal verification timed out")

    def _land_step(self) -> None:
        self._land_pub.publish(encode_std({"land": True}))
        if bool(self._vehicle.get("landed", False)):
            self._transition(MissionState.COMPLETE)
            return
        if self._state_elapsed_s() > float(self.get_parameter("complete_land_timeout_s").value):
            self._fail("landing timed out")

    def _failed_step(self) -> None:
        self._bearing_pub.publish(encode_std({"valid": False}))
        self._publish_zero_velocity()
        self._land_pub.publish(encode_std({"land": True}))
        self._write_terminal_summary()

    def _transition(self, next_state: MissionState) -> None:
        if next_state == self._state:
            return
        self._state = next_state
        self._state_started_s = self._now_s()
        if next_state != MissionState.HOVER_OVER_FIRE:
            self._hover_started_s = -1.0
        if next_state == MissionState.SEARCH_SMOKE:
            self._clear_detection_request()
            self._clear_smoke_course()
            self._reset_search_step()
            self._smoke_acquire_target_yaw_rad = None
            self._smoke_acquire_settle_started_s = -1.0
            self._position_hold_xy_ned = self._current_xy()
        elif next_state == MissionState.ACQUIRE_SMOKE:
            self._clear_detection_request()
            self._smoke_center_started_s = -1.0
            self._smoke_recovery_started_s = -1.0
            self._smoke_acquire_target_yaw_rad = self._current_heading()
            self._smoke_acquire_settle_started_s = -1.0
            self._smoke_recovery_direction = -self._search_direction
            self._position_hold_xy_ned = self._current_xy()
        elif next_state == MissionState.ACQUIRE_FIRE:
            self._clear_detection_request()
            self._fire_acquire_target_yaw_rad = self._current_heading()
            self._fire_acquire_settle_started_s = -1.0
            self._position_hold_xy_ned = self._current_xy()
        elif next_state == MissionState.FOLLOW_SMOKE_BEARING:
            self._clear_detection_request()
            self._position_hold_xy_ned = None
            self._smoke_source_started_s = -1.0
            self._blocked_path_started_s = -1.0
        elif next_state == MissionState.VISUAL_SERVO_TO_FIRE:
            self._clear_detection_request()
            self._position_hold_xy_ned = None
            self._look_down_no_fire_started_s = -1.0
            self._look_down_step_until_s = -1.0
        elif next_state == MissionState.HOVER_OVER_FIRE:
            self._clear_detection_request()
            self._position_hold_xy_ned = self._current_xy()
            self._look_down_no_fire_started_s = -1.0
            self._look_down_step_until_s = -1.0
            self._suppression_verify_started_s = -1.0
            self._suppression_cool_started_s = -1.0
        elif next_state == MissionState.RELEASE_PAYLOAD:
            self._suppression_verify_started_s = -1.0
            self._suppression_cool_started_s = -1.0
        elif next_state == MissionState.VERIFY_SUPPRESSION:
            self._suppression_verify_started_s = -1.0
            self._suppression_cool_started_s = -1.0
        elif next_state == MissionState.COMPLETE:
            self._bearing_pub.publish(encode_std({"valid": False}))
            self._land_pub.publish(encode_std({"land": False}))
            self._write_terminal_summary()
        elif next_state == MissionState.FAILED:
            self._bearing_pub.publish(encode_std({"valid": False}))
            self._write_terminal_summary()
        self.get_logger().info(f"Mission state: {self._state.value}")

    def _fail(self, reason: str) -> None:
        if self._state in (MissionState.COMPLETE, MissionState.FAILED):
            return
        self._failed_reason = reason
        self.get_logger().error(f"Mission failed: {reason}")
        self._transition(MissionState.FAILED)

    def _publish_state(self) -> None:
        self._state_pub.publish(
            encode_std(
                {
                    "state": self._state.value,
                    "elapsed_s": self._state_elapsed_s(),
                    "failed_reason": self._failed_reason,
                }
            )
        )

    def _write_terminal_summary(self) -> None:
        if self._terminal_summary_written:
            return
        if self._state not in (MissionState.COMPLETE, MissionState.FAILED):
            return
        self._terminal_summary_written = True
        summary = {
            "result": "failed" if self._state == MissionState.FAILED else "complete",
            "state": self._state.value,
            "failed_reason": self._failed_reason,
            "mission_elapsed_s": self._now_s() - self._mission_started_s,
            "locked_bearing_deg": (
                math.degrees(self._locked_smoke_bearing_rad)
                if self._locked_smoke_bearing_rad is not None
                else None
            ),
            "course_source": self._locked_course_source,
            "release_temperature_baseline_k": self._release_temperature_baseline_k,
            "latest_thermal_max_temperature_k": self._current_thermal_max_temperature(),
            "payload": self._payload,
            "vehicle": {
                "x_ned": self._vehicle.get("x_ned"),
                "y_ned": self._vehicle.get("y_ned"),
                "z_ned": self._vehicle.get("z_ned"),
                "landed": self._vehicle.get("landed"),
            },
        }
        self._summary_pub.publish(encode_std(summary))
        summary_dir = Path(str(self.get_parameter("summary_log_dir").value)).expanduser()
        if not str(summary_dir):
            return
        try:
            summary_dir.mkdir(parents=True, exist_ok=True)
            stamp_ms = int(self._now_s() * 1000)
            (summary_dir / f"mission_summary_{stamp_ms}.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        except OSError as exc:
            self.get_logger().warning(f"Could not write mission summary: {exc}")

    def _request_detector_frame(
        self,
        *,
        force: bool = False,
        context: str,
        requested_heading_ned_rad: float,
        camera_mode: str = "FORWARD",
    ) -> None:
        now_s = self._now_s()
        interval = float(self.get_parameter("detector_request_interval_s").value)
        if not force and now_s - self._last_detector_request_s < interval:
            return
        if self._active_detection_request_id is not None:
            return
        self._detector_request_id += 1
        self._active_detection_request_id = self._detector_request_id
        self._active_detection_context = context
        self._active_detection_requested_s = now_s
        self._last_detector_request_s = now_s
        self._last_smoke_response_id = 0
        self._last_fire_response_id = 0
        self._detector_request_pub.publish(
            encode_std(
                {
                    "detect": True,
                    "stamp": now_s,
                    "request_id": self._active_detection_request_id,
                    "context": context,
                    "requested_heading_ned_rad": wrap_pi(requested_heading_ned_rad),
                    "camera_mode": camera_mode,
                }
            )
        )

    def _accept_detection_response(self, data: dict, *, kind: str) -> bool:
        request_id = int(data.get("request_id", 0))
        active_id = self._active_detection_request_id
        if request_id <= 0 or active_id is None or request_id != active_id:
            return False
        if kind == "smoke":
            self._last_smoke_response_id = request_id
        elif kind == "fire":
            self._last_fire_response_id = request_id
        self._last_detection_response_s = self._now_s()
        return True

    def _active_detection_response_ready(self) -> bool:
        active_id = self._active_detection_request_id
        return (
            active_id is not None
            and self._last_smoke_response_id == active_id
            and self._last_fire_response_id == active_id
        )

    def _detection_request_timed_out(self) -> bool:
        if self._active_detection_request_id is None:
            return False
        return self._now_s() - self._active_detection_requested_s > 4.0

    def _clear_detection_request(self) -> None:
        self._active_detection_request_id = None
        self._active_detection_context = ""
        self._active_detection_requested_s = -1.0
        self._last_smoke_response_id = 0
        self._last_fire_response_id = 0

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
        source_bearing = self._bearing_to_smoke_source_estimate()
        if source_bearing is not None:
            return source_bearing
        if smoke is None:
            return self._locked_smoke_bearing_rad
        measured = wrap_pi(float(smoke.get("bearing_ned_rad", 0.0)))
        if self._locked_smoke_bearing_rad is None:
            self._locked_smoke_bearing_rad = measured
            self._locked_course_origin_xy_ned = self._current_xy()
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

    def _update_smoke_source_estimate(self, smoke: dict) -> None:
        if not bool(self._vehicle.get("valid", False)):
            return
        bearing = wrap_pi(
            float(
                smoke.get(
                    "measured_bearing_ned_rad",
                    smoke.get("bearing_ned_rad", self._current_heading()),
                )
            )
        )
        x_ned, y_ned = self._current_xy()
        if self._smoke_source_observations:
            last_x, last_y, last_bearing = self._smoke_source_observations[-1]
            if math.hypot(x_ned - last_x, y_ned - last_y) < 0.4 and abs(wrap_pi(bearing - last_bearing)) < math.radians(3.0):
                return
        self._smoke_source_observations.append((x_ned, y_ned, bearing))
        max_observations = max(2, int(self.get_parameter("smoke_source_estimate_max_observations").value))
        if len(self._smoke_source_observations) > max_observations:
            self._smoke_source_observations = self._smoke_source_observations[-max_observations:]
        estimate = self._solve_smoke_source_estimate()
        if estimate is not None:
            self._smoke_source_xy_ned = estimate
        else:
            self._smoke_source_xy_ned = None

    def _solve_smoke_source_estimate(self) -> tuple[float, float] | None:
        observations = self._smoke_source_observations
        minimum_observations = max(2, int(self.get_parameter("smoke_source_estimate_min_observations").value))
        if len(observations) < minimum_observations:
            return None
        bearings = [item[2] for item in observations]
        mean_bearing = self._circular_mean(bearings)
        bearing_span = max(abs(wrap_pi(item - mean_bearing)) for item in bearings)
        if bearing_span < math.radians(float(self.get_parameter("smoke_source_estimate_min_bearing_span_deg").value)):
            return None
        min_x = min(item[0] for item in observations)
        max_x = max(item[0] for item in observations)
        min_y = min(item[1] for item in observations)
        max_y = max(item[1] for item in observations)
        baseline = math.hypot(max_x - min_x, max_y - min_y)
        if baseline < float(self.get_parameter("smoke_source_estimate_min_baseline_m").value):
            return None

        a00 = a01 = a11 = b0 = b1 = 0.0
        for x_ned, y_ned, bearing in observations:
            normal_x = -math.sin(bearing)
            normal_y = math.cos(bearing)
            rhs = normal_x * x_ned + normal_y * y_ned
            a00 += normal_x * normal_x
            a01 += normal_x * normal_y
            a11 += normal_y * normal_y
            b0 += normal_x * rhs
            b1 += normal_y * rhs
        determinant = a00 * a11 - a01 * a01
        if abs(determinant) < 1e-6:
            return None
        estimate_x = (b0 * a11 - b1 * a01) / determinant
        estimate_y = (a00 * b1 - a01 * b0) / determinant

        residual_sq = 0.0
        ahead_count = 0
        for x_ned, y_ned, bearing in observations:
            unit_x = math.cos(bearing)
            unit_y = math.sin(bearing)
            dx = estimate_x - x_ned
            dy = estimate_y - y_ned
            if dx * unit_x + dy * unit_y > 0.0:
                ahead_count += 1
            residual_sq += (dx * -unit_y + dy * unit_x) ** 2
        residual = math.sqrt(residual_sq / len(observations))
        if residual > float(self.get_parameter("smoke_source_estimate_max_residual_m").value):
            return None
        if ahead_count < max(2, int(0.65 * len(observations))):
            return None
        current_x, current_y = self._current_xy()
        current_distance = math.hypot(estimate_x - current_x, estimate_y - current_y)
        if current_distance < float(self.get_parameter("smoke_source_estimate_min_current_distance_m").value):
            return None
        now_s = self._now_s()
        if now_s - self._last_smoke_source_log_s > 2.0:
            self._last_smoke_source_log_s = now_s
            self.get_logger().info(
                "Smoke source estimate: "
                f"x_ned={estimate_x:.2f}, y_ned={estimate_y:.2f}, "
                f"observations={len(observations)}, baseline={baseline:.1f}m, "
                f"bearing_span={math.degrees(bearing_span):.1f}deg, "
                f"distance={current_distance:.1f}m, residual={residual:.1f}m"
            )
        return estimate_x, estimate_y

    def _circular_mean(self, angles_rad: list[float]) -> float:
        if not angles_rad:
            return 0.0
        sin_sum = sum(math.sin(item) for item in angles_rad)
        cos_sum = sum(math.cos(item) for item in angles_rad)
        return wrap_pi(math.atan2(sin_sum, cos_sum))

    def _bearing_to_smoke_source_estimate(self) -> float | None:
        if self._smoke_source_xy_ned is None:
            return None
        x_ned, y_ned = self._current_xy()
        dx = self._smoke_source_xy_ned[0] - x_ned
        dy = self._smoke_source_xy_ned[1] - y_ned
        if math.hypot(dx, dy) < 1.0:
            return None
        return wrap_pi(math.atan2(dy, dx))

    def _try_lock_centered_smoke(self, heading: float) -> bool:
        error_x = float(self._smoke.get("image_error_x", 0.0))
        if abs(error_x) > float(self.get_parameter("smoke_center_error_threshold").value):
            return False
        hfov_rad = math.radians(float(self.get_parameter("camera_hfov_deg").value))
        measured_bearing = wrap_pi(
            float(
                self._smoke.get(
                    "measured_bearing_ned_rad",
                    image_error_to_ned_bearing(heading, error_x, hfov_rad),
                )
            )
        )
        tracker_bearing = wrap_pi(float(self._smoke.get("bearing_ned_rad", measured_bearing)))
        self._lock_smoke_bearing(
            heading=heading,
            image_error_x=error_x,
            measured_bearing=heading,
            tracker_bearing=tracker_bearing,
        )
        return True

    def _lock_smoke_bearing(
        self,
        *,
        heading: float,
        image_error_x: float,
        measured_bearing: float,
        tracker_bearing: float,
    ) -> None:
        self._locked_smoke_bearing_rad = measured_bearing
        self._locked_course_origin_xy_ned = self._current_xy()
        self._locked_course_source = "smoke_centered_heading"
        self.get_logger().info(
            "Smoke bearing locked: "
            f"locked={math.degrees(self._locked_smoke_bearing_rad):.1f}deg, "
            f"heading={math.degrees(heading):.1f}deg, "
            f"image_error_x={image_error_x:.3f}, "
            f"measured_bearing={math.degrees(measured_bearing):.1f}deg, "
            f"tracker_bearing={math.degrees(tracker_bearing):.1f}deg"
        )
        self._clear_detection_request()
        self._transition(MissionState.FOLLOW_SMOKE_BEARING)

    def _clear_smoke_course(self) -> None:
        self._locked_smoke_bearing_rad = None
        self._locked_course_origin_xy_ned = None
        self._locked_course_source = "smoke_centered_heading"
        self._smoke_source_observations.clear()
        self._smoke_source_xy_ned = None
        self._last_smoke_source_log_s = -1.0
        self._last_valid_smoke = {}
        self._last_valid_smoke_s = -1.0
        self._last_smoke_candidate_s = -1.0
        self._smoke_seen_times.clear()
        self._smoke = {}
        self._smoke_center_started_s = -1.0
        self._smoke_recovery_started_s = -1.0
        self._last_smoke_sighting_heading_rad = None
        self._smoke_source_started_s = -1.0

    def _lock_fire_course_from_current_lock(self, *, reason: str) -> bool:
        fire = self._live_fire_lock()
        if fire is None:
            return False
        measured = wrap_pi(
            float(
                fire.get(
                    "measured_bearing_ned_rad",
                    image_error_to_ned_bearing(
                        self._current_heading(),
                        float(fire.get("image_error_x", 0.0)),
                        math.radians(float(self.get_parameter("camera_hfov_deg").value)),
                    ),
                )
            )
        )
        self._locked_smoke_bearing_rad = measured
        self._locked_course_origin_xy_ned = self._current_xy()
        self._locked_course_source = "fire_search_bearing"
        now_s = self._now_s()
        if now_s - self._last_fire_bearing_log_s > 2.0:
            self._last_fire_bearing_log_s = now_s
            self.get_logger().info(
                "Fire bearing course update: "
                f"reason={reason}, locked={math.degrees(self._locked_smoke_bearing_rad):.1f}deg, "
                f"measured={math.degrees(measured):.1f}deg, "
                f"image_error_x={float(fire.get('image_error_x', 0.0)):.3f}"
            )
        return True

    def _locked_course_origin_payload(self) -> dict:
        if self._locked_course_origin_xy_ned is None:
            return {}
        x_ned, y_ned = self._locked_course_origin_xy_ned
        return {
            "origin_x_ned": x_ned,
            "origin_y_ned": y_ned,
        }

    def _fire_loss_recovery_state(self) -> MissionState:
        if self._locked_smoke_bearing_rad is not None:
            return MissionState.FOLLOW_SMOKE_BEARING
        return MissionState.SEARCH_SMOKE

    def _reset_search_step(self) -> None:
        self._search_target_yaw_rad = self._current_heading()
        self._search_step_settle_started_s = -1.0

    def _smoke_visible(self) -> bool:
        if not bool(self._smoke.get("accepted_candidate", False)):
            return False
        age_s = float(self._smoke.get("age_s", float("inf")))
        if age_s > float(self.get_parameter("smoke_detection_max_age_s").value):
            return False
        if self._last_smoke_candidate_s < 0.0:
            return False
        return self._now_s() - self._last_smoke_candidate_s <= float(self.get_parameter("smoke_detection_max_age_s").value)

    def _stable_smoke_visible(self) -> bool:
        if not bool(self._smoke.get("valid", False)):
            return False
        age_s = float(self._smoke.get("age_s", float("inf")))
        if age_s > float(self.get_parameter("smoke_detection_max_age_s").value):
            return False
        return self._confirmed_smoke()

    def _log_smoke_acquire_debug(
        self,
        *,
        heading: float,
        error_x: float,
        camera_angle: float,
        tracker_bearing: float,
        command_yaw: float,
        centered: bool,
        stable: bool,
    ) -> None:
        now_s = self._now_s()
        if now_s - self._last_smoke_acquire_debug_s < 0.8:
            return
        self._last_smoke_acquire_debug_s = now_s
        expected_bearing = image_error_to_ned_bearing(
            heading,
            error_x,
            math.radians(float(self.get_parameter("camera_hfov_deg").value)),
        )
        self.get_logger().info(
            "Smoke acquire debug: "
            f"image_error_x={error_x:.3f}, "
            f"camera_angle={math.degrees(camera_angle):.1f}deg, "
            f"heading={math.degrees(heading):.1f}deg, "
            f"expected_bearing={math.degrees(expected_bearing):.1f}deg, "
            f"tracker_bearing={math.degrees(tracker_bearing):.1f}deg, "
            f"command_yaw={math.degrees(command_yaw):.1f}deg, "
            f"centered={centered}, stable={stable}, "
            f"tracker_action={self._smoke.get('action')}, "
            f"samples={self._smoke.get('sample_count')}"
        )

    def _command_stationary_yaw(self, yaw_ned_rad: float) -> None:
        if self._position_hold_xy_ned is None:
            self._position_hold_xy_ned = self._current_xy()
        x_ned, y_ned = self._position_hold_xy_ned
        z_ned = -float(self.get_parameter("search_altitude_m").value)
        self._setpoint_pub.publish(
            encode_std(
                {
                    "type": "position",
                    "frame": "ned",
                    "position": [x_ned, y_ned, z_ned],
                    "yaw_ned_rad": wrap_pi(yaw_ned_rad),
                }
            )
        )

    def _current_heading(self) -> float:
        return float(self._vehicle.get("heading_ned_rad", 0.0))

    def _current_xy(self) -> tuple[float, float]:
        return (
            float(self._vehicle.get("x_ned", 0.0)),
            float(self._vehicle.get("y_ned", 0.0)),
        )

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

    def _fire_search_fallback_ready(self) -> bool:
        if not self._live_fire_ready_for_visual_servo():
            return False
        self._trim_seen_times(
            self._fire_search_seen_times,
            float(self.get_parameter("fire_search_fallback_window_s").value),
        )
        return len(self._fire_search_seen_times) >= int(self.get_parameter("fire_search_fallback_count").value)

    def _path_blocked_too_long(self) -> bool:
        """Fail only on sustained planner blockage, not normal planning holds."""

        status = str(self._avoidance.get("status", ""))
        blocked = bool(self._avoidance.get("hold_position", False)) and status == "blocked_hold"
        if not blocked:
            self._blocked_path_started_s = -1.0
            return False
        now_s = self._now_s()
        if self._blocked_path_started_s < 0.0:
            self._blocked_path_started_s = now_s
            return False
        return now_s - self._blocked_path_started_s >= float(
            self.get_parameter("blocked_path_timeout_s").value
        )

    def _smoke_source_ready(self) -> bool:
        smoke = self._recent_smoke()
        if smoke is None or not bool(smoke.get("valid", False)):
            self._smoke_source_started_s = -1.0
            return False
        if float(self._avoidance.get("direct_clearance_m", 0.0)) < float(
            self.get_parameter("smoke_source_direct_clearance_m").value
        ):
            self._smoke_source_started_s = -1.0
            return False
        bottom_fraction = float(smoke.get("bottom_fraction", 0.0))
        area_fraction = float(smoke.get("area_fraction", 0.0))
        close_visual_cue = (
            bottom_fraction >= float(self.get_parameter("smoke_source_bottom_fraction").value)
            or area_fraction >= float(self.get_parameter("smoke_source_area_fraction").value)
        )
        if not close_visual_cue:
            self._smoke_source_started_s = -1.0
            return False
        now_s = self._now_s()
        if self._smoke_source_started_s < 0.0:
            self._smoke_source_started_s = now_s
            return False
        return now_s - self._smoke_source_started_s >= float(self.get_parameter("smoke_source_hold_s").value)

    def _fire_visible(self) -> bool:
        fire = self._current_fire_lock()
        if fire is None:
            return False
        if not bool(fire.get("valid", False)):
            return False
        age_s = float(fire.get("age_s", float("inf")))
        if age_s > float(self.get_parameter("fire_memory_s").value):
            return False
        if self._last_fire_s < 0.0:
            return False
        return self._now_s() - self._last_fire_s <= float(self.get_parameter("fire_memory_s").value)

    def _current_fire_lock(self) -> dict | None:
        if bool(self._fire.get("valid", False)):
            return self._fire
        if self._last_fire_s < 0.0:
            return None
        if self._now_s() - self._last_fire_s <= float(self.get_parameter("fire_memory_s").value):
            return self._last_valid_fire
        return None

    def _recent_look_down_fire_lock(self) -> dict | None:
        fire = self._current_fire_lock()
        if fire is None:
            return None
        if str(fire.get("camera_mode", "FORWARD")).upper() != "LOOK_DOWN":
            return None
        if self._last_fire_s < 0.0:
            return None
        if self._now_s() - self._last_fire_s > float(self.get_parameter("look_down_fire_servo_memory_s").value):
            return None
        return fire

    def _is_look_down_fire_measurement(self, fire: dict) -> bool:
        if str(fire.get("camera_mode", "FORWARD")).upper() != "LOOK_DOWN":
            return False
        if float(fire.get("confidence", 0.0)) <= 0.0:
            return False
        if int(fire.get("image_width", 0)) <= 0 or int(fire.get("image_height", 0)) <= 0:
            return False
        return float(fire.get("age_s", float("inf"))) <= float(
            self.get_parameter("fire_detection_max_age_s").value
        )

    def _look_down_fire_measurement_for_request(self, request_id: int | None) -> dict | None:
        fire = self._last_look_down_fire_measurement
        if not fire or request_id is None:
            return None
        if int(fire.get("request_id", 0)) != int(request_id):
            return None
        return self._recent_look_down_fire_measurement()

    def _recent_look_down_fire_measurement(self) -> dict | None:
        fire = self._last_look_down_fire_measurement
        if not fire or not self._is_look_down_fire_measurement(fire):
            return None
        if self._last_look_down_fire_measurement_s < 0.0:
            return None
        if self._now_s() - self._last_look_down_fire_measurement_s > float(
            self.get_parameter("look_down_fire_servo_memory_s").value
        ):
            return None
        return fire

    def _live_fire_lock(self) -> dict | None:
        if not bool(self._fire.get("valid", False)):
            return None
        max_age_s = float(self.get_parameter("fire_detection_max_age_s").value)
        if float(self._fire.get("age_s", float("inf"))) > max_age_s:
            return None
        if self._last_fire_s < 0.0:
            return None
        if self._now_s() - self._last_fire_s > max_age_s:
            return None
        return self._fire

    def _live_fire_visible(self) -> bool:
        return self._live_fire_lock() is not None

    def _live_fire_ready_for_visual_servo(self) -> bool:
        fire = self._live_fire_lock()
        if fire is None:
            return False
        image_height = max(1.0, float(fire.get("image_height", 1)))
        bottom_fraction = float(fire.get("bbox_bottom_y", 0.0)) / image_height
        return bottom_fraction >= float(self.get_parameter("fire_visual_servo_min_bottom_fraction").value)

    def _release_ready(self) -> bool:
        return self._thermal_release_ready()

    def _live_thermal_alignment(self) -> dict | None:
        if not bool(self._thermal.get("detected", False)):
            return None
        if self._last_thermal_s < 0.0:
            return None
        if self._now_s() - self._last_thermal_s > float(self.get_parameter("thermal_alignment_max_age_s").value):
            return None
        thermal = dict(self._thermal)
        thermal["source"] = "thermal"
        return thermal

    def _thermal_release_ready(self) -> bool:
        thermal = self._live_thermal_alignment()
        return thermal is not None and bool(thermal.get("valid", False))

    def _current_thermal_max_temperature(self) -> float | None:
        if self._last_thermal_s < 0.0:
            return None
        if self._now_s() - self._last_thermal_s > float(self.get_parameter("thermal_alignment_max_age_s").value):
            return None
        value = self._thermal.get("max_temperature_k")
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _thermal_cooldown_confirmed(self) -> bool:
        max_temp = self._current_thermal_max_temperature()
        if max_temp is None:
            self._suppression_cool_started_s = -1.0
            return False
        absolute_cool = max_temp <= float(self.get_parameter("suppression_cool_max_temperature_k").value)
        baseline = self._release_temperature_baseline_k
        relative_cool = (
            baseline is not None
            and baseline - max_temp >= float(self.get_parameter("suppression_cool_delta_k").value)
        )
        hot_region_gone = not bool(self._thermal.get("detected", False))
        if not (absolute_cool or (relative_cool and hot_region_gone)):
            self._suppression_cool_started_s = -1.0
            return False
        now_s = self._now_s()
        if self._suppression_cool_started_s < 0.0:
            self._suppression_cool_started_s = now_s
            self.get_logger().info(
                "Thermal cooldown candidate: "
                f"max={max_temp:.1f}K, "
                f"release_baseline={baseline if baseline is not None else 'unknown'}"
            )
            return False
        return now_s - self._suppression_cool_started_s >= float(
            self.get_parameter("suppression_cool_hold_s").value
        )

    def _trim_seen_times(self, seen_times: list[float], window_s: float) -> None:
        cutoff = self._now_s() - window_s
        while seen_times and seen_times[0] < cutoff:
            seen_times.pop(0)

    def _state_elapsed_s(self) -> float:
        return self._now_s() - self._state_started_s

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def _log_takeoff_wait(self, reason: str) -> None:
        now_s = self._now_s()
        if now_s - self._last_takeoff_wait_log_s < 2.0:
            return
        self._last_takeoff_wait_log_s = now_s
        self.get_logger().warn(
            "Takeoff hold: "
            f"{reason}; "
            f"armed={self._vehicle.get('armed')}, "
            f"nav_offboard={self._vehicle.get('nav_offboard')}, "
            f"z_ned={self._vehicle.get('z_ned')}, "
            f"feedback_age_s={self._vehicle.get('feedback_age_s')}"
        )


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
