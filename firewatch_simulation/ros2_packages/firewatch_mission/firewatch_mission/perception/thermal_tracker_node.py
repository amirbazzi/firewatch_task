"""Thermal image alignment node for final fire centering and cooldown checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

from firewatch_mission.common.geometry import image_error
from firewatch_mission.msg_like.types import decode_std
from firewatch_mission.msg_like.types import encode_std


class ThermalTrackerNode(Node):
    """Find the hottest downward-looking thermal region and publish alignment."""

    def __init__(self) -> None:
        super().__init__("firewatch_thermal_tracker")
        self.declare_parameter("image_topic", "/firewatch/thermal/image_raw")
        self.declare_parameter("alignment_topic", "/firewatch/target/thermal_alignment")
        self.declare_parameter("mission_state_topic", "/firewatch/mission/state")
        self.declare_parameter("debug_save_dir", "/home/adamhaz/firewatch_debug/thermal_frames")
        self.declare_parameter("debug_save_interval_s", 0.0)
        self.declare_parameter("debug_save_max_images", 500)
        self.declare_parameter("thermal_resolution_k_per_unit", 0.02)
        self.declare_parameter("min_temperature_k", 500.0)
        self.declare_parameter("min_contrast_k", 80.0)
        self.declare_parameter("hot_threshold_fraction", 0.70)
        self.declare_parameter("hot_threshold_min_delta_k", 60.0)
        self.declare_parameter("min_area_fraction", 0.001)
        self.declare_parameter("max_area_fraction", 0.35)
        self.declare_parameter("center_error_threshold", 0.16)
        self.declare_parameter("overhead_hold_s", 1.0)

        self._alignment_pub = self.create_publisher(
            String,
            str(self.get_parameter("alignment_topic").value),
            10,
        )
        self.create_subscription(
            Image,
            str(self.get_parameter("image_topic").value),
            self._image_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            String,
            str(self.get_parameter("mission_state_topic").value),
            self._mission_state_callback,
            10,
        )
        self._mission_state = ""
        self._centered_started_s = -1.0
        self._last_debug_save_s = -1.0
        self._debug_saved_count = 0
        self._last_log_s = -1.0
        self.get_logger().info(
            "Thermal tracker ready: "
            f"image_topic={self.get_parameter('image_topic').value}, "
            f"debug_dir={self.get_parameter('debug_save_dir').value}"
        )

    def _image_callback(self, msg: Image) -> None:
        now_s = self.get_clock().now().nanoseconds / 1e9
        temperatures = self._image_to_kelvin(msg)
        if temperatures is None:
            self._publish_alignment(False, now_s)
            return
        stats = self._temperature_stats(temperatures)
        result = self._detect_hot_region(temperatures, now_s)
        self._publish_alignment(result is not None, now_s, result, stats)
        self._maybe_save_debug_frame(temperatures, now_s, result)

    def _mission_state_callback(self, msg: String) -> None:
        try:
            data = decode_std(msg)
        except (ValueError, TypeError):
            return
        self._mission_state = str(data.get("state", ""))

    def _image_to_kelvin(self, msg: Image) -> np.ndarray | None:
        if msg.width <= 0 or msg.height <= 0:
            return None
        encoding = msg.encoding.lower()
        try:
            if "16" in encoding or msg.step >= msg.width * 2:
                values = np.frombuffer(msg.data, dtype=np.uint16)
                row_width = max(msg.width, msg.step // 2)
                values = values.reshape((msg.height, row_width))[:, : msg.width]
                return values.astype(np.float32) * float(
                    self.get_parameter("thermal_resolution_k_per_unit").value
                )
            values = np.frombuffer(msg.data, dtype=np.uint8)
            channels = 1 if msg.step <= msg.width else max(1, msg.step // msg.width)
            values = values.reshape((msg.height, msg.step))[:, : msg.width * channels]
            values = values.reshape((msg.height, msg.width, channels))
            gray = values[:, :, 0].astype(np.float32)
            return 280.0 + (gray / 255.0) * 720.0
        except ValueError:
            self.get_logger().warning("Rejected malformed thermal image frame.")
            return None

    def _detect_hot_region(self, temperatures: np.ndarray, now_s: float) -> dict | None:
        height, width = temperatures.shape[:2]
        max_temp = float(np.max(temperatures))
        background_temp = float(np.percentile(temperatures, 50.0))
        contrast = max_temp - background_temp
        if (
            max_temp < float(self.get_parameter("min_temperature_k").value)
            or contrast < float(self.get_parameter("min_contrast_k").value)
        ):
            self._centered_started_s = -1.0
            return None

        threshold = max(
            float(self.get_parameter("min_temperature_k").value),
            background_temp + float(self.get_parameter("hot_threshold_min_delta_k").value),
            background_temp + float(self.get_parameter("hot_threshold_fraction").value) * contrast,
        )
        mask = temperatures >= threshold
        area = float(np.count_nonzero(mask))
        min_area = float(self.get_parameter("min_area_fraction").value) * width * height
        max_area = float(self.get_parameter("max_area_fraction").value) * width * height
        if area < min_area or area > max_area:
            self._centered_started_s = -1.0
            return None

        mean_temp = float(np.mean(temperatures[mask]))
        weights = np.maximum(temperatures - threshold, 0.0) * mask
        total_weight = float(np.sum(weights))
        if total_weight <= 0.0:
            self._centered_started_s = -1.0
            return None
        ys, xs = np.indices(temperatures.shape)
        cx = float(np.sum(xs * weights) / total_weight)
        cy = float(np.sum(ys * weights) / total_weight)
        err_x = image_error(cx, width)
        err_y = image_error(cy, height)
        threshold_error = float(self.get_parameter("center_error_threshold").value)
        centered = abs(err_x) <= threshold_error and abs(err_y) <= threshold_error
        if centered:
            if self._centered_started_s < 0.0:
                self._centered_started_s = now_s
            stable_s = now_s - self._centered_started_s
        else:
            self._centered_started_s = -1.0
            stable_s = 0.0
        valid = centered and stable_s >= float(self.get_parameter("overhead_hold_s").value)
        hot_y, hot_x = np.nonzero(mask)
        x = int(np.min(hot_x))
        y = int(np.min(hot_y))
        x2 = int(np.max(hot_x)) + 1
        y2 = int(np.max(hot_y)) + 1
        if now_s - self._last_log_s > 1.0:
            self._last_log_s = now_s
            self.get_logger().info(
                "Thermal hot region: "
                f"valid={valid}, centered={centered}, err_x={err_x:.3f}, err_y={err_y:.3f}, "
                f"max={max_temp:.1f}K, area={area / (width * height):.3f}"
            )
        return {
            "valid": valid,
            "centered": centered,
            "image_error_x": err_x,
            "image_error_y": err_y,
            "stable_s": stable_s,
            "fire_base_visible": True,
            "max_temperature_k": max_temp,
            "mean_temperature_k": mean_temp,
            "background_temperature_k": background_temp,
            "threshold_temperature_k": threshold,
            "area_fraction": area / (width * height),
            "bbox_xyxy": [x, y, x2, y2],
            "centroid_x": cx,
            "centroid_y": cy,
        }

    def _temperature_stats(self, temperatures: np.ndarray) -> dict:
        return {
            "min_temperature_k": float(np.min(temperatures)),
            "max_temperature_k": float(np.max(temperatures)),
            "mean_temperature_k": float(np.mean(temperatures)),
            "background_temperature_k": float(np.percentile(temperatures, 50.0)),
        }

    def _publish_alignment(
        self,
        detected: bool,
        stamp_s: float,
        result: dict | None = None,
        stats: dict | None = None,
    ) -> None:
        data = {
            "detected": detected,
            "valid": False,
            "centered": False,
            "image_error_x": 0.0,
            "image_error_y": 0.0,
            "stable_s": 0.0,
            "fire_base_visible": detected,
            "stamp": stamp_s,
            "age_s": 0.0,
            "source": "thermal",
        }
        if stats is not None:
            data.update(stats)
        if result is not None:
            data.update(result)
        self._alignment_pub.publish(encode_std(data))

    def _maybe_save_debug_frame(self, temperatures: np.ndarray, stamp_s: float, result: dict | None) -> None:
        if self._mission_state not in {
            "visual_servo_to_fire",
            "hover_over_fire",
            "release_payload",
            "verify_suppression",
        }:
            return
        save_dir_param = str(self.get_parameter("debug_save_dir").value).strip()
        max_images = int(self.get_parameter("debug_save_max_images").value)
        if not save_dir_param or max_images <= 0 or self._debug_saved_count >= max_images:
            return
        interval_s = max(0.0, float(self.get_parameter("debug_save_interval_s").value))
        if self._last_debug_save_s >= 0.0 and stamp_s - self._last_debug_save_s < interval_s:
            return
        save_dir = Path(save_dir_param).expanduser()
        try:
            save_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.get_logger().warning(f"Could not create thermal debug directory {save_dir}: {exc}")
            return

        index = self._debug_saved_count + 1
        stem = f"thermal_{index:04d}_{int(stamp_s * 1000):013d}"
        heat = _temperature_to_heatmap(temperatures)
        annotated = heat.copy()
        height, width = temperatures.shape[:2]
        _draw_line(annotated, width // 2, 0, width // 2, height - 1, (255, 255, 255))
        _draw_line(annotated, 0, height // 2, width - 1, height // 2, (255, 255, 255))
        if result is not None:
            x1, y1, x2, y2 = [int(v) for v in result["bbox_xyxy"]]
            cx = int(round(float(result["centroid_x"])))
            cy = int(round(float(result["centroid_y"])))
            _draw_rect(annotated, x1, y1, x2, y2, (0, 255, 255), thickness=2)
            _draw_cross(annotated, cx, cy, (255, 255, 255), radius=5)
        meta = {
            "stamp_s": stamp_s,
            "image_width": int(width),
            "image_height": int(height),
            "min_temperature_k": float(np.min(temperatures)),
            "max_temperature_k": float(np.max(temperatures)),
            "alignment": result,
            "annotated_image": f"{stem}_annotated.jpg",
            "heat_image": f"{stem}_heat.jpg",
        }
        try:
            _write_ppm(save_dir / f"{stem}_heat.ppm", heat)
            _write_ppm(save_dir / f"{stem}_annotated.ppm", annotated)
            meta["annotated_image"] = f"{stem}_annotated.ppm"
            meta["heat_image"] = f"{stem}_heat.ppm"
            (save_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        except OSError as exc:
            self.get_logger().warning(f"Could not write thermal debug output: {exc}")
            return
        self._last_debug_save_s = stamp_s
        self._debug_saved_count = index


def _temperature_to_heatmap(temperatures: np.ndarray) -> np.ndarray:
    low = float(np.percentile(temperatures, 5.0))
    high = float(np.percentile(temperatures, 99.5))
    if high <= low:
        high = low + 1.0
    normalized = np.clip((temperatures - low) / (high - low), 0.0, 1.0)
    gray = (normalized * 255.0).astype(np.uint8)
    return _inferno_like(gray)


def _inferno_like(gray: np.ndarray) -> np.ndarray:
    anchors = np.array(
        [
            [0, 0, 4],
            [31, 12, 72],
            [85, 15, 109],
            [136, 34, 106],
            [186, 54, 85],
            [227, 89, 51],
            [249, 140, 10],
            [249, 201, 50],
            [252, 255, 164],
        ],
        dtype=np.float32,
    )
    x = gray.astype(np.float32) / 255.0 * (len(anchors) - 1)
    low = np.floor(x).astype(np.int32)
    high = np.clip(low + 1, 0, len(anchors) - 1)
    t = (x - low)[..., None]
    rgb = anchors[low] * (1.0 - t) + anchors[high] * t
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _draw_line(image: np.ndarray, x1: int, y1: int, x2: int, y2: int, color: tuple[int, int, int]) -> None:
    steps = max(abs(x2 - x1), abs(y2 - y1)) + 1
    xs = np.linspace(x1, x2, steps).round().astype(np.int32)
    ys = np.linspace(y1, y2, steps).round().astype(np.int32)
    valid = (xs >= 0) & (xs < image.shape[1]) & (ys >= 0) & (ys < image.shape[0])
    image[ys[valid], xs[valid]] = color


def _draw_rect(
    image: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    *,
    thickness: int = 1,
) -> None:
    for offset in range(thickness):
        _draw_line(image, x1, y1 + offset, x2, y1 + offset, color)
        _draw_line(image, x1, y2 - offset, x2, y2 - offset, color)
        _draw_line(image, x1 + offset, y1, x1 + offset, y2, color)
        _draw_line(image, x2 - offset, y1, x2 - offset, y2, color)


def _draw_cross(image: np.ndarray, x: int, y: int, color: tuple[int, int, int], *, radius: int = 4) -> None:
    _draw_line(image, x - radius, y, x + radius, y, color)
    _draw_line(image, x, y - radius, x, y + radius, color)


def _write_ppm(path: Path, rgb: np.ndarray) -> None:
    image = np.ascontiguousarray(rgb.astype(np.uint8))
    header = f"P6\n{image.shape[1]} {image.shape[0]}\n255\n".encode("ascii")
    path.write_bytes(header + image.tobytes())


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ThermalTrackerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
