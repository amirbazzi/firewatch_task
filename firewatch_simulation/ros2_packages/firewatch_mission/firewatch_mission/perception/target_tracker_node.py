from __future__ import annotations

import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from firewatch_mission.common.geometry import horizontal_image_angle
from firewatch_mission.common.geometry import image_error
from firewatch_mission.common.geometry import image_error_to_ned_bearing
from firewatch_mission.msg_like.types import FireLock
from firewatch_mission.msg_like.types import OverheadAlignment
from firewatch_mission.msg_like.types import decode_std
from firewatch_mission.msg_like.types import detections_from_dict
from firewatch_mission.msg_like.types import encode_std
from firewatch_mission.perception.detection_filter import best_by_label
from firewatch_mission.perception.smoke_bearing import SmokeBearingStabilizer
from firewatch_mission.perception.smoke_bearing import select_smoke_bearing_candidate


class TargetTrackerNode(Node):
    def __init__(self) -> None:
        super().__init__("firewatch_target_tracker")
        self.declare_parameter("camera_hfov_deg", 90.0)
        self.declare_parameter("smoke_filter_alpha", 0.25)
        self.declare_parameter("smoke_gate_deg", 35.0)
        self.declare_parameter("smoke_stability_window_s", 2.0)
        self.declare_parameter("smoke_stability_min_samples", 3)
        self.declare_parameter("smoke_stability_max_spread_deg", 22.0)
        self.declare_parameter("smoke_edge_reject_fraction", 0.08)
        self.declare_parameter("smoke_min_bottom_fraction", 0.05)
        self.declare_parameter("smoke_min_area_fraction", 0.002)
        self.declare_parameter("fire_edge_reject_fraction", 0.08)
        self.declare_parameter("fire_min_confidence", 0.20)
        self.declare_parameter("fire_min_height_fraction", 0.10)
        self.declare_parameter("fire_min_area_fraction", 0.0015)
        self.declare_parameter("max_detection_age_s", 1.5)
        self.declare_parameter("overhead_error_threshold", 0.18)
        self.declare_parameter("overhead_hold_s", 1.2)

        self._vehicle_heading_ned = 0.0
        self._smoke_stabilizer = SmokeBearingStabilizer(
            window_s=float(self.get_parameter("smoke_stability_window_s").value),
            min_samples=int(self.get_parameter("smoke_stability_min_samples").value),
            max_spread_rad=math.radians(float(self.get_parameter("smoke_stability_max_spread_deg").value)),
            filter_alpha=float(self.get_parameter("smoke_filter_alpha").value),
            update_gate_rad=math.radians(float(self.get_parameter("smoke_gate_deg").value)),
        )
        self._overhead_started_s = -1.0
        self._last_diagnostic_s = 0.0
        self._smoke_pub = self.create_publisher(String, "/firewatch/target/smoke_bearing", 10)
        self._fire_pub = self.create_publisher(String, "/firewatch/target/fire_lock", 10)
        self._overhead_pub = self.create_publisher(String, "/firewatch/target/overhead_alignment", 10)
        self.create_subscription(String, "/firewatch/perception/detections", self._detections_callback, 10)
        self.create_subscription(String, "/firewatch/vehicle/state", self._vehicle_state_callback, 10)
        self.get_logger().info("Target tracker ready.")

    def _vehicle_state_callback(self, msg: String) -> None:
        data = decode_std(msg)
        if bool(data.get("valid", False)):
            self._vehicle_heading_ned = float(data.get("heading_ned_rad", 0.0))

    def _detections_callback(self, msg: String) -> None:
        now_s = self.get_clock().now().nanoseconds / 1e9
        data = detections_from_dict(decode_std(msg))
        request_id = int(data.request_id)
        frame_heading_ned = float(data.requested_heading_ned_rad)
        camera_mode = data.camera_mode.upper()
        smoke = best_by_label(data.detections, "smoke")
        fire = best_by_label(data.detections, "fire")
        self._maybe_log_diagnostic(now_s, len(data.detections), smoke is not None, fire is not None, data.inference_ms)
        smoke_count = sum(1 for detection in data.detections if detection.label == "smoke")

        smoke_candidate = select_smoke_bearing_candidate(
            data.detections,
            edge_reject_fraction=float(self.get_parameter("smoke_edge_reject_fraction").value),
            min_bottom_fraction=float(self.get_parameter("smoke_min_bottom_fraction").value),
            min_area_fraction=float(self.get_parameter("smoke_min_area_fraction").value),
        )
        if smoke_candidate is not None:
            hfov_rad = math.radians(float(self.get_parameter("camera_hfov_deg").value))
            angle = horizontal_image_angle(
                smoke_candidate.image_error_x,
                hfov_rad,
            )
            measured_bearing = image_error_to_ned_bearing(
                frame_heading_ned,
                smoke_candidate.image_error_x,
                hfov_rad,
            )
            estimate = self._smoke_stabilizer.update(
                measured_bearing_rad=measured_bearing,
                confidence=smoke_candidate.detection.confidence,
                image_error_x=smoke_candidate.image_error_x,
                score=smoke_candidate.score,
                observed_s=smoke_candidate.detection.stamp,
            )
            self._smoke_pub.publish(
                encode_std(
                    {
                        "valid": estimate.valid,
                        "bearing_ned_rad": estimate.bearing_ned_rad,
                        "confidence": estimate.confidence,
                        "image_error_x": estimate.image_error_x,
                        "age_s": max(0.0, now_s - smoke_candidate.detection.stamp),
                        "sample_count": estimate.sample_count,
                        "spread_deg": math.degrees(estimate.spread_rad) if math.isfinite(estimate.spread_rad) else 999.0,
                        "action": estimate.action,
                        "score": estimate.score,
                        "camera_angle_rad": angle,
                        "vehicle_heading_ned_rad": frame_heading_ned,
                        "measured_bearing_ned_rad": measured_bearing,
                        "bottom_fraction": smoke_candidate.bottom_fraction,
                        "area_fraction": smoke_candidate.area_fraction,
                        "raw_smoke_count": smoke_count,
                        "accepted_candidate": True,
                        "request_id": request_id,
                    }
                )
            )
        else:
            self._smoke_pub.publish(
                encode_std(
                    {
                        "valid": False,
                        "bearing_ned_rad": 0.0,
                        "confidence": 0.0,
                        "image_error_x": 0.0,
                        "age_s": float("inf"),
                        "sample_count": 0,
                        "spread_deg": 999.0,
                        "action": "candidate_rejected" if smoke_count > 0 else "no_smoke_box",
                        "score": 0.0,
                        "bottom_fraction": 0.0,
                        "area_fraction": 0.0,
                        "raw_smoke_count": smoke_count,
                        "accepted_candidate": False,
                        "request_id": request_id,
                    }
                )
            )

        if fire is None:
            self._fire_pub.publish(
                encode_std(
                    {
                        **FireLock(False, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, False, float("inf")).__dict__,
                        "request_id": request_id,
                        "camera_mode": camera_mode,
                        "context": data.context,
                    }
                )
            )
            if camera_mode == "LOOK_DOWN" and smoke_candidate is not None:
                self._publish_overhead(
                    True,
                    smoke_candidate.image_error_x,
                    smoke_candidate.image_error_y,
                    True,
                    now_s,
                    source_label="smoke",
                )
            else:
                self._publish_overhead(False, 0.0, 0.0, False, now_s)
            return

        x1, y1, x2, y2 = fire.bbox_xyxy
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        err_x = image_error(cx, fire.image_width)
        err_y = image_error(cy, fire.image_height)
        hfov_rad = math.radians(float(self.get_parameter("camera_hfov_deg").value))
        measured_bearing = image_error_to_ned_bearing(frame_heading_ned, err_x, hfov_rad)
        width = max(1.0, float(fire.image_width))
        height = max(1.0, float(fire.image_height))
        edge = float(self.get_parameter("fire_edge_reject_fraction").value)
        height_fraction = max(0.0, y2 - y1) / height
        area_fraction = max(0.0, x2 - x1) * max(0.0, y2 - y1) / (width * height)
        base_visible = y2 >= 0.55 * fire.image_height
        quality_valid = (
            fire.confidence >= float(self.get_parameter("fire_min_confidence").value)
            and x1 >= edge * width
            and x2 <= (1.0 - edge) * width
            and height_fraction >= float(self.get_parameter("fire_min_height_fraction").value)
            and area_fraction >= float(self.get_parameter("fire_min_area_fraction").value)
        )
        lock = FireLock(
            valid=quality_valid and max(0.0, now_s - fire.stamp) <= float(self.get_parameter("max_detection_age_s").value),
            confidence=fire.confidence,
            bbox_center_x=cx,
            bbox_center_y=cy,
            bbox_bottom_y=y2,
            image_width=fire.image_width,
            image_height=fire.image_height,
            image_error_x=err_x,
            image_error_y=err_y,
            fire_base_visible=base_visible,
            age_s=max(0.0, now_s - fire.stamp),
        )
        self._fire_pub.publish(
            encode_std(
                {
                    **lock.__dict__,
                    "request_id": request_id,
                    "camera_mode": camera_mode,
                    "context": data.context,
                    "height_fraction": height_fraction,
                    "area_fraction": area_fraction,
                    "quality_valid": quality_valid,
                    "vehicle_heading_ned_rad": frame_heading_ned,
                    "measured_bearing_ned_rad": measured_bearing,
                    "bearing_ned_rad": measured_bearing,
                }
            )
        )
        if camera_mode == "LOOK_DOWN":
            self._publish_overhead(lock.valid, err_x, err_y, True, now_s, source_label="fire")
        else:
            self._publish_overhead(False, err_x, err_y, False, now_s)

    def _publish_overhead(
        self,
        valid: bool,
        err_x: float,
        err_y: float,
        base_visible: bool,
        now_s: float,
        *,
        source_label: str = "",
    ) -> None:
        threshold = float(self.get_parameter("overhead_error_threshold").value)
        stable_condition = valid and base_visible and abs(err_x) <= threshold and abs(err_y) <= threshold
        if stable_condition:
            if self._overhead_started_s < 0.0:
                self._overhead_started_s = now_s
            stable_s = now_s - self._overhead_started_s
        else:
            self._overhead_started_s = -1.0
            stable_s = 0.0
        self._overhead_pub.publish(
            encode_std(
                {
                    **OverheadAlignment(
                        valid=stable_s >= float(self.get_parameter("overhead_hold_s").value),
                        image_error_x=err_x,
                        image_error_y=err_y,
                        fire_base_visible=base_visible,
                        stable_s=stable_s,
                    ).__dict__,
                    "source_label": source_label,
                }
            )
        )

    def _maybe_log_diagnostic(
        self,
        now_s: float,
        detection_count: int,
        has_smoke: bool,
        has_fire: bool,
        inference_ms: float,
    ) -> None:
        if now_s - self._last_diagnostic_s < 5.0:
            return
        self._last_diagnostic_s = now_s
        self.get_logger().info(
            "Tracker status: "
            f"detections={detection_count}, smoke={has_smoke}, fire={has_fire}, "
            f"inference_ms={inference_ms:.1f}"
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TargetTrackerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
