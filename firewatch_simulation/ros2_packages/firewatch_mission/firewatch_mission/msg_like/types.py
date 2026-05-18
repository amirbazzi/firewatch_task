from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
import json
from typing import Any


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    image_width: int
    image_height: int
    stamp: float
    request_id: int = 0


@dataclass(frozen=True)
class DetectionArray:
    detections: tuple[Detection, ...]
    image_width: int
    image_height: int
    stamp: float
    inference_ms: float = 0.0
    request_id: int = 0
    requested_heading_ned_rad: float = 0.0
    camera_mode: str = "FORWARD"
    context: str = ""


@dataclass(frozen=True)
class SmokeBearing:
    valid: bool
    bearing_ned_rad: float
    confidence: float
    image_error_x: float
    age_s: float


@dataclass(frozen=True)
class FireLock:
    valid: bool
    confidence: float
    bbox_center_x: float
    bbox_center_y: float
    bbox_bottom_y: float
    image_width: int
    image_height: int
    image_error_x: float
    image_error_y: float
    fire_base_visible: bool
    age_s: float


@dataclass(frozen=True)
class OverheadAlignment:
    valid: bool
    image_error_x: float
    image_error_y: float
    fire_base_visible: bool
    stable_s: float


@dataclass(frozen=True)
class VehicleState:
    valid: bool
    armed: bool
    nav_offboard: bool
    landed: bool
    failsafe: bool
    x_ned: float
    y_ned: float
    z_ned: float
    vx_ned: float
    vy_ned: float
    vz_ned: float
    heading_ned_rad: float
    stamp: float
    feedback_age_s: float = 0.0


@dataclass(frozen=True)
class DesiredBearing:
    valid: bool
    bearing_ned_rad: float
    speed_m_s: float
    altitude_m: float
    source: str
    stamp: float


@dataclass(frozen=True)
class AvoidanceStatus:
    active: bool
    status: str
    body_angle_rad: float
    selected_clearance_m: float
    goal_clearance_m: float
    direct_clearance_m: float
    hold_position: bool


@dataclass(frozen=True)
class PayloadStatus:
    state: str
    success: bool
    attempts: int
    detail: str


def to_json(value: Any) -> str:
    return json.dumps(_to_plain(value), separators=(",", ":"), sort_keys=True)


def from_json(data: str) -> dict[str, Any]:
    parsed = json.loads(data)
    if not isinstance(parsed, dict):
        raise ValueError("FireWatch JSON message must be an object")
    return parsed


def encode_std(value: Any):
    from std_msgs.msg import String

    msg = String()
    msg.data = to_json(value)
    return msg


def decode_std(msg) -> dict[str, Any]:
    return from_json(msg.data)


def detections_from_dict(data: dict[str, Any]) -> DetectionArray:
    detections = tuple(
        Detection(
            label=str(item["label"]),
            confidence=float(item["confidence"]),
            bbox_xyxy=tuple(float(v) for v in item["bbox_xyxy"]),  # type: ignore[arg-type]
            image_width=int(item["image_width"]),
            image_height=int(item["image_height"]),
            stamp=float(item["stamp"]),
            request_id=int(item.get("request_id", data.get("request_id", 0))),
        )
        for item in data.get("detections", [])
    )
    return DetectionArray(
        detections=detections,
        image_width=int(data.get("image_width", 0)),
        image_height=int(data.get("image_height", 0)),
        stamp=float(data.get("stamp", 0.0)),
        inference_ms=float(data.get("inference_ms", 0.0)),
        request_id=int(data.get("request_id", 0)),
        requested_heading_ned_rad=float(data.get("requested_heading_ned_rad", 0.0)),
        camera_mode=str(data.get("camera_mode", "FORWARD")),
        context=str(data.get("context", "")),
    )


def _to_plain(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return _to_plain(asdict(value))
    if isinstance(value, tuple):
        return [_to_plain(item) for item in value]
    if isinstance(value, list):
        return [_to_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _to_plain(item) for key, item in value.items()}
    return value
