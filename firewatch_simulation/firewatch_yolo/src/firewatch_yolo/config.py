from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


DEFAULT_MODEL_ID = "LK-ROBOTICS/nxp-sf-yolo11n-balanced"
DEFAULT_CONFIDENCE = 0.4
DEFAULT_IOU = 0.45
DEFAULT_IMAGE_SIZE = 640
DEFAULT_CAMERA_INDEX = 0


@dataclass(frozen=True)
class RuntimeConfig:
    model_id: str = DEFAULT_MODEL_ID
    model_path: Path | None = None
    confidence: float = DEFAULT_CONFIDENCE
    iou: float = DEFAULT_IOU
    image_size: int = DEFAULT_IMAGE_SIZE
    camera_index: int = DEFAULT_CAMERA_INDEX
    max_fps: float = 30.0
