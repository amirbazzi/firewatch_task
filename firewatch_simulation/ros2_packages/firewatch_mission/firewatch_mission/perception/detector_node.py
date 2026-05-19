from __future__ import annotations

import json
import math
from pathlib import Path
import os
import sys
import threading
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

from firewatch_mission.common.geometry import horizontal_image_angle
from firewatch_mission.common.geometry import image_error
from firewatch_mission.common.geometry import image_error_to_ned_bearing
from firewatch_mission.msg_like.types import Detection
from firewatch_mission.msg_like.types import DetectionArray
from firewatch_mission.msg_like.types import decode_std
from firewatch_mission.msg_like.types import encode_std


class DetectorNode(Node):
    def __init__(self) -> None:
        super().__init__("firewatch_detector")
        self.declare_parameter("model_id", "LK-ROBOTICS/nxp-sf-yolo11n-balanced")
        self.declare_parameter("model_path", "")
        self.declare_parameter("image_size", 416)
        self.declare_parameter("max_fps", 3.0)
        self.declare_parameter("confidence_smoke", 0.15)
        self.declare_parameter("confidence_fire", 0.25)
        self.declare_parameter("iou", 0.45)
        self.declare_parameter("device", "cpu")
        self.declare_parameter("debug_save_dir", "")
        self.declare_parameter("debug_save_interval_s", 1.0)
        self.declare_parameter("debug_save_max_images", 0)
        self.declare_parameter("debug_save_raw_images", True)
        self.declare_parameter("debug_draw_bearing", True)
        self.declare_parameter("camera_hfov_deg", 90.0)
        self.declare_parameter("torch_num_threads", 1)
        self.declare_parameter("opencv_num_threads", 1)
        self.declare_parameter("camera_topic", "/firewatch/camera/image_raw")
        self.declare_parameter("camera_subscription", "one_shot")

        cv2.setNumThreads(max(0, int(self.get_parameter("opencv_num_threads").value)))
        _ensure_detector_import_path()
        from firewatch_yolo.model import FireDetector

        _set_torch_threads(int(self.get_parameter("torch_num_threads").value))
        model_path_param = str(self.get_parameter("model_path").value)
        self._detector = FireDetector(
            model_id=str(self.get_parameter("model_id").value),
            model_path=Path(model_path_param).expanduser() if model_path_param else None,
            confidence=min(
                float(self.get_parameter("confidence_smoke").value),
                float(self.get_parameter("confidence_fire").value),
            ),
            iou=float(self.get_parameter("iou").value),
            image_size=int(self.get_parameter("image_size").value),
            device=str(self.get_parameter("device").value),
        )
        self._busy = False
        self._lock = threading.Lock()
        self._last_started_s = -1.0
        self._frames_seen = 0
        self._frames_started = 0
        self._frames_published = 0
        self._last_diagnostic_s = 0.0
        self._last_debug_save_s = -1.0
        self._debug_saved_count = 0
        self._min_interval_s = 1.0 / max(0.1, float(self.get_parameter("max_fps").value))
        self._pending_request: dict[str, float | int] | None = None
        self._image_subscription = None
        self._pub = self.create_publisher(type(encode_std({})), "/firewatch/perception/detections", 10)
        if self._persistent_camera_subscription:
            self._open_image_subscription()
        self.create_subscription(String, "/firewatch/perception/detect_once", self._detect_once_callback, 10)
        self.get_logger().info(
            "Detector ready: "
            f"model={self._detector.model_path}, device={self._detector.device}, "
            f"imgsz={self._detector.image_size}, max_fps={1.0 / self._min_interval_s:.1f}, "
            f"camera_subscription={self.get_parameter('camera_subscription').value}"
        )
        debug_save_dir = str(self.get_parameter("debug_save_dir").value).strip()
        if debug_save_dir:
            self.get_logger().info(
                "Detector debug image capture enabled: "
                f"dir={Path(debug_save_dir).expanduser()}, "
                f"max_images={int(self.get_parameter('debug_save_max_images').value)}, "
                f"raw={bool(self.get_parameter('debug_save_raw_images').value)}"
            )

    @property
    def _persistent_camera_subscription(self) -> bool:
        return str(self.get_parameter("camera_subscription").value).strip().lower() == "persistent"

    def _detect_once_callback(self, msg: String) -> None:
        data = decode_std(msg)
        if not bool(data.get("detect", True)):
            return
        now_s = self.get_clock().now().nanoseconds / 1e9
        if now_s - self._last_started_s < self._min_interval_s:
            return
        with self._lock:
            if self._busy or self._pending_request is not None:
                return
            self._pending_request = {
                "request_id": int(data.get("request_id", 0)),
                "requested_heading_ned_rad": float(data.get("requested_heading_ned_rad", 0.0)),
                "camera_mode": str(data.get("camera_mode", "FORWARD")),
                "context": str(data.get("context", "")),
            }
            self._open_image_subscription()

    def _image_callback(self, msg: Image) -> None:
        now_s = self.get_clock().now().nanoseconds / 1e9
        with self._lock:
            self._frames_seen += 1
            if self._busy or self._pending_request is None or now_s - self._last_started_s < self._min_interval_s:
                return
            pending_request = self._pending_request
            self._pending_request = None
            frame = self._image_to_bgr(msg)
            if frame is None:
                self._pending_request = pending_request
                return
            if not self._persistent_camera_subscription:
                self._close_image_subscription()
            self._busy = True
            self._last_started_s = now_s
            self._frames_started += 1
            request_id = int(pending_request.get("request_id", 0))
            requested_heading_ned_rad = float(pending_request.get("requested_heading_ned_rad", 0.0))
            camera_mode = str(pending_request.get("camera_mode", "FORWARD"))
            context = str(pending_request.get("context", ""))
        threading.Thread(
            target=self._run_detector,
            args=(frame, now_s, request_id, requested_heading_ned_rad, camera_mode, context),
            daemon=True,
        ).start()

    def _open_image_subscription(self) -> None:
        if self._image_subscription is not None:
            return
        self._image_subscription = self.create_subscription(
            Image,
            str(self.get_parameter("camera_topic").value),
            self._image_callback,
            qos_profile_sensor_data,
        )
        if not self._persistent_camera_subscription:
            self.get_logger().info("Detector camera subscription opened for one frame.")

    def _close_image_subscription(self) -> None:
        if self._image_subscription is None:
            return
        subscription = self._image_subscription
        self._image_subscription = None
        self.destroy_subscription(subscription)

    def _image_to_bgr(self, msg: Image) -> np.ndarray | None:
        if msg.height <= 0 or msg.width <= 0:
            return None
        encoding = msg.encoding.lower()
        channels = 4 if encoding in ("rgba8", "bgra8") else 3
        try:
            arr = np.frombuffer(msg.data, dtype=np.uint8)
            arr = arr.reshape((msg.height, msg.step))[:, : msg.width * channels]
            arr = arr.reshape((msg.height, msg.width, channels)).copy()
        except ValueError:
            self.get_logger().warning("Rejected malformed image frame from ROS bridge.")
            return None
        if encoding == "rgb8":
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if encoding == "rgba8":
            return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        if encoding == "bgra8":
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        return arr

    def _run_detector(
        self,
        frame_bgr: np.ndarray,
        stamp_s: float,
        request_id: int,
        requested_heading_ned_rad: float,
        camera_mode: str,
        context: str,
    ) -> None:
        started = perf_counter()
        try:
            prediction = self._detector.predict(frame_bgr)
            detections = []
            smoke_threshold = float(self.get_parameter("confidence_smoke").value)
            fire_threshold = float(self.get_parameter("confidence_fire").value)
            height, width = frame_bgr.shape[:2]
            for raw in prediction.detections:
                label = _normalize_label(raw.label)
                threshold = smoke_threshold if label == "smoke" else fire_threshold
                if label not in ("smoke", "fire") or raw.confidence < threshold:
                    continue
                detections.append(
                    Detection(
                        label=label,
                        confidence=float(raw.confidence),
                        bbox_xyxy=tuple(float(v) for v in raw.xyxy),
                        image_width=width,
                        image_height=height,
                        stamp=stamp_s,
                        request_id=request_id,
                    )
                )
            self._pub.publish(
                encode_std(
                    DetectionArray(
                        detections=tuple(detections),
                        image_width=frame_bgr.shape[1],
                        image_height=frame_bgr.shape[0],
                        stamp=stamp_s,
                        inference_ms=(perf_counter() - started) * 1000.0,
                        request_id=request_id,
                        requested_heading_ned_rad=requested_heading_ned_rad,
                        camera_mode=camera_mode,
                        context=context,
                    )
                )
            )
            self._frames_published += 1
            self._maybe_save_debug_frame(
                frame_bgr,
                detections,
                stamp_s,
                (perf_counter() - started) * 1000.0,
                request_id=request_id,
                requested_heading_ned_rad=requested_heading_ned_rad,
                camera_mode=camera_mode,
                context=context,
            )
            self._maybe_log_diagnostic(stamp_s, detections, (perf_counter() - started) * 1000.0)
        except Exception as exc:
            self.get_logger().error(f"Detector inference failed: {exc}")
        finally:
            with self._lock:
                self._busy = False

    def _maybe_log_diagnostic(self, now_s: float, detections: list[Detection], inference_ms: float) -> None:
        if now_s - self._last_diagnostic_s < 5.0:
            return
        self._last_diagnostic_s = now_s
        labels = ",".join(sorted({item.label for item in detections})) or "none"
        self.get_logger().info(
            "Detector status: "
            f"frames_seen={self._frames_seen}, inference_started={self._frames_started}, "
            f"published={self._frames_published}, detections={len(detections)} ({labels}), "
            f"last_inference_ms={inference_ms:.1f}"
        )

    def _maybe_save_debug_frame(
        self,
        frame_bgr: np.ndarray,
        detections: list[Detection],
        stamp_s: float,
        inference_ms: float,
        *,
        request_id: int,
        requested_heading_ned_rad: float,
        camera_mode: str,
        context: str,
    ) -> None:
        save_dir_param = str(self.get_parameter("debug_save_dir").value).strip()
        if not save_dir_param:
            return
        max_images = int(self.get_parameter("debug_save_max_images").value)
        if max_images <= 0 or self._debug_saved_count >= max_images:
            return
        interval_s = max(0.0, float(self.get_parameter("debug_save_interval_s").value))
        if self._last_debug_save_s >= 0.0 and stamp_s - self._last_debug_save_s < interval_s:
            return

        save_dir = Path(save_dir_param).expanduser()
        try:
            save_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.get_logger().warning(f"Could not create detector debug directory {save_dir}: {exc}")
            return

        hfov_rad = math.radians(float(self.get_parameter("camera_hfov_deg").value))
        draw_bearing = bool(self.get_parameter("debug_draw_bearing").value)
        annotated = _annotate_debug_frame(
            frame_bgr,
            detections,
            requested_heading_ned_rad=requested_heading_ned_rad,
            camera_mode=camera_mode,
            context=context,
            hfov_rad=hfov_rad,
            draw_bearing=draw_bearing,
        )

        index = self._debug_saved_count + 1
        stem = f"detector_{index:04d}_{int(stamp_s * 1000):013d}"
        raw_image_path = save_dir / f"{stem}_raw.jpg"
        annotated_image_path = save_dir / f"{stem}_annotated.jpg"
        meta_path = save_dir / f"{stem}.json"
        bearing_source = _select_bearing_detection(detections)
        metadata = {
            "stamp_s": stamp_s,
            "inference_ms": inference_ms,
            "request_id": request_id,
            "camera_mode": camera_mode,
            "context": context,
            "requested_heading_ned_rad": requested_heading_ned_rad,
            "requested_heading_ned_deg": math.degrees(requested_heading_ned_rad),
            "camera_hfov_deg": math.degrees(hfov_rad),
            "raw_image": raw_image_path.name if bool(self.get_parameter("debug_save_raw_images").value) else None,
            "annotated_image": annotated_image_path.name,
            "image_width": int(frame_bgr.shape[1]),
            "image_height": int(frame_bgr.shape[0]),
            "detections": [
                _detection_metadata(
                    item,
                    requested_heading_ned_rad=requested_heading_ned_rad,
                    hfov_rad=hfov_rad,
                    is_bearing_source=item is bearing_source,
                )
                for item in detections
            ],
        }
        try:
            if bool(self.get_parameter("debug_save_raw_images").value) and not cv2.imwrite(str(raw_image_path), frame_bgr):
                self.get_logger().warning(f"Could not write detector raw debug image {raw_image_path}")
                return
            if not cv2.imwrite(str(annotated_image_path), annotated):
                self.get_logger().warning(f"Could not write detector annotated debug image {annotated_image_path}")
                return
            meta_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
        except OSError as exc:
            self.get_logger().warning(f"Could not write detector debug output: {exc}")
            return

        self._last_debug_save_s = stamp_s
        self._debug_saved_count = index


def _annotate_debug_frame(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    *,
    requested_heading_ned_rad: float,
    camera_mode: str,
    context: str,
    hfov_rad: float,
    draw_bearing: bool,
) -> np.ndarray:
    annotated = frame_bgr.copy()
    height, width = annotated.shape[:2]
    center_x = width // 2
    cv2.line(annotated, (center_x, 0), (center_x, height - 1), (255, 180, 0), 1)
    cv2.putText(
        annotated,
        f"camera {math.degrees(requested_heading_ned_rad):.1f}deg {camera_mode} {context}".strip(),
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 180, 0),
        1,
        cv2.LINE_AA,
    )

    bearing_source = _select_bearing_detection(detections)
    for detection in detections:
        x1, y1, x2, y2 = _clamped_bbox(detection, width, height)
        color = (180, 180, 180) if detection.label == "smoke" else (0, 80, 255)
        thickness = 3 if detection is bearing_source else 2
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(
            annotated,
            f"{detection.label} {detection.confidence:.2f}",
            (x1, max(34, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    if draw_bearing and bearing_source is not None:
        center = _bbox_center(bearing_source)
        target = (int(round(center[0])), int(round(center[1])))
        origin = (center_x, height - 1)
        cv2.arrowedLine(annotated, origin, target, (0, 255, 255), 2, tipLength=0.08)
        error_x = image_error(center[0], width)
        bearing = image_error_to_ned_bearing(requested_heading_ned_rad, error_x, hfov_rad)
        cv2.line(annotated, (target[0], 0), (target[0], height - 1), (0, 255, 255), 1)
        cv2.putText(
            annotated,
            f"{bearing_source.label} bearing {math.degrees(bearing):.1f}deg err_x={error_x:.3f}",
            (8, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return annotated


def _detection_metadata(
    detection: Detection,
    *,
    requested_heading_ned_rad: float,
    hfov_rad: float,
    is_bearing_source: bool,
) -> dict[str, float | int | str | bool | list[float]]:
    center_x, center_y = _bbox_center(detection)
    error_x = image_error(center_x, detection.image_width)
    horizontal_angle_rad = horizontal_image_angle(error_x, hfov_rad)
    bearing_ned_rad = image_error_to_ned_bearing(requested_heading_ned_rad, error_x, hfov_rad)
    return {
        "label": detection.label,
        "confidence": detection.confidence,
        "bbox_xyxy": list(detection.bbox_xyxy),
        "bbox_center_x": center_x,
        "bbox_center_y": center_y,
        "image_error_x": error_x,
        "horizontal_angle_rad": horizontal_angle_rad,
        "horizontal_angle_deg": math.degrees(horizontal_angle_rad),
        "measured_bearing_ned_rad": bearing_ned_rad,
        "measured_bearing_ned_deg": math.degrees(bearing_ned_rad),
        "is_bearing_source": is_bearing_source,
    }


def _select_bearing_detection(detections: list[Detection]) -> Detection | None:
    candidates = [item for item in detections if item.label in ("fire", "smoke")]
    if not candidates:
        return None
    return max(candidates, key=lambda item: ((1 if item.label == "fire" else 0), item.confidence))


def _bbox_center(detection: Detection) -> tuple[float, float]:
    x1, y1, x2, y2 = detection.bbox_xyxy
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def _clamped_bbox(detection: Detection, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(round(v)) for v in detection.bbox_xyxy)
    return (
        max(0, min(width - 1, x1)),
        max(0, min(height - 1, y1)),
        max(0, min(width - 1, x2)),
        max(0, min(height - 1, y2)),
    )


def _normalize_label(label: str) -> str:
    lower = label.lower()
    if "smoke" in lower:
        return "smoke"
    if "fire" in lower or "flame" in lower:
        return "fire"
    return lower


def _ensure_detector_import_path() -> None:
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    venv = Path(os.environ.get("FIREWATCH_VENV", str(Path.home() / "ws_px4_ros2" / ".venv-firewatch")))
    detector_src = os.environ.get("FIREWATCH_YOLO_SRC", "")
    site_packages = venv / "lib" / version / "site-packages"
    candidates = [
        Path(detector_src).expanduser() if detector_src else None,
        site_packages,
        Path.cwd() / "firewatch_yolo" / "src",
        Path.home() / "ros_lab_fire_push" / "firewatch_simulation" / "firewatch_yolo" / "src",
        Path("/home/adamhaz/ros_lab_fire_push/firewatch_simulation/firewatch_yolo/src"),
        Path(__file__).resolve().parents[5] / "firewatch_yolo" / "src",
    ]
    candidates.extend(_editable_paths(site_packages, "firewatch_yolo"))
    for candidate in candidates:
        if candidate is None:
            continue
        if (
            (candidate / "firewatch_yolo").is_dir()
            or (candidate / "ultralytics").is_dir()
            or (candidate / "torch").is_dir()
        ) and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))


def _editable_paths(site_packages: Path, package_name: str) -> list[Path]:
    paths: list[Path] = []
    for pth in site_packages.glob(f"__editable__.{package_name}-*.pth"):
        try:
            for line in pth.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("import "):
                    paths.append(Path(stripped).expanduser())
        except OSError:
            continue
    return paths


def _set_torch_threads(num_threads: int) -> None:
    if num_threads <= 0:
        return
    try:
        import torch

        torch.set_num_threads(num_threads)
        torch.set_num_interop_threads(max(1, min(2, num_threads)))
    except Exception:
        return


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DetectorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
