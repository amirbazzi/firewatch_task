from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Iterable

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download, list_repo_files

def _configure_ultralytics_cache() -> None:
    configured = os.environ.get("FIREWATCH_YOLO_CONFIG_DIR")
    candidates = [
        Path(configured).expanduser() if configured else None,
        Path.cwd() / ".firewatch-cache" / "ultralytics",
        Path.home() / ".cache" / "firewatch-yolo" / "ultralytics",
        Path(tempfile.gettempdir()) / "firewatch-yolo" / "ultralytics",
    ]
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            candidate.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        os.environ.setdefault("YOLO_CONFIG_DIR", str(candidate))
        return


_configure_ultralytics_cache()

from ultralytics import YOLO

from firewatch_yolo.config import DEFAULT_MODEL_ID


COMMON_WEIGHT_NAMES = (
    "revisions/v1/best.pt",
    "best.pt",
    "model.pt",
    "weights/best.pt",
    "yolo11n.pt",
)


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    xyxy: tuple[int, int, int, int]


@dataclass(frozen=True)
class ConfirmedRegion:
    label: str
    confidence: float
    evidence: float
    xyxy: tuple[int, int, int, int]


@dataclass(frozen=True)
class Prediction:
    detections: list[Detection]
    inference_ms: float


def select_device(preferred: str = "auto") -> str:
    if preferred != "auto":
        return preferred
    devices = available_devices()
    if "cuda" in devices:
        return "cuda"
    if "mps" in devices:
        return "mps"
    return "cpu"


def available_devices() -> list[str]:
    devices = ["auto", "cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append("mps")
    return devices


def resolve_model_path(model_id: str = DEFAULT_MODEL_ID, model_path: Path | None = None) -> Path:
    if model_path is not None:
        path = Path(model_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        return path

    cached_path = _first_available_weight(model_id, COMMON_WEIGHT_NAMES, local_files_only=True)
    if cached_path is not None:
        return cached_path

    known_path = _first_available_weight(model_id, COMMON_WEIGHT_NAMES, local_files_only=False)
    if known_path is not None:
        return known_path

    repo_files = set(list_repo_files(model_id))
    candidates = [name for name in COMMON_WEIGHT_NAMES if name in repo_files]
    candidates.extend(sorted(name for name in repo_files if name.endswith(".pt")))
    if not candidates:
        raise FileNotFoundError(f"No .pt weights found in Hugging Face repo {model_id!r}")

    return Path(hf_hub_download(repo_id=model_id, filename=candidates[0]))


def _first_available_weight(model_id: str, filenames: Iterable[str], local_files_only: bool) -> Path | None:
    for filename in filenames:
        try:
            return Path(hf_hub_download(repo_id=model_id, filename=filename, local_files_only=local_files_only))
        except Exception:
            continue
    return None


class FireDetector:
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        model_path: Path | None = None,
        confidence: float = 0.25,
        iou: float = 0.45,
        image_size: int = 640,
        device: str = "auto",
    ) -> None:
        self.model_path = resolve_model_path(model_id=model_id, model_path=model_path)
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.device = select_device(device)
        self.model = YOLO(str(self.model_path))
        self.names = self.model.names

    def predict(self, frame_bgr: np.ndarray) -> Prediction:
        started = perf_counter()
        results = self.model.predict(
            source=frame_bgr,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )
        inference_ms = (perf_counter() - started) * 1000.0
        return Prediction(
            detections=list(self._parse_detections(results[0])),
            inference_ms=inference_ms,
        )

    def _parse_detections(self, result: object) -> Iterable[Detection]:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        detections: list[Detection] = []
        for box in boxes:
            xyxy = box.xyxy[0].detach().cpu().numpy().astype(int).tolist()
            cls_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            label = str(self.names.get(cls_id, cls_id))
            detections.append(
                Detection(
                    label=label,
                    confidence=confidence,
                    xyxy=(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
                )
            )
        return detections


class EvidenceTracker:
    def __init__(
        self,
        *,
        map_size: tuple[int, int] = (320, 180),
        decay: float = 0.8,
        high_threshold: float = 0.7,
        low_threshold: float = 0.5,
        deposit_gain: float = 1.0,
        dilation_iterations: int = 5,
        blur_kernel: int = 15,
        min_component_area: int = 10,
        output_margin: int = 10,
    ) -> None:
        self.map_width, self.map_height = map_size
        self.decay = decay
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.deposit_gain = deposit_gain
        self.dilation_iterations = dilation_iterations
        self.blur_kernel = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
        self.min_component_area = min_component_area
        self.output_margin = output_margin
        self._evidence: dict[str, np.ndarray] = {}
        self._active: dict[str, np.ndarray] = {}

    def configure(
        self,
        *,
        decay: float,
        high_threshold: float,
        low_threshold: float,
        deposit_gain: float,
        dilation_iterations: int,
        blur_kernel: int,
        min_component_area: int,
    ) -> None:
        self.decay = decay
        self.high_threshold = high_threshold
        self.low_threshold = min(low_threshold, high_threshold - 0.05)
        self.deposit_gain = deposit_gain
        self.dilation_iterations = dilation_iterations
        self.blur_kernel = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
        self.min_component_area = min_component_area

    def reset(self) -> None:
        self._evidence.clear()
        self._active.clear()

    def update(self, detections: Iterable[Detection], frame_shape: tuple[int, ...]) -> list[ConfirmedRegion]:
        frame_height, frame_width = frame_shape[:2]
        current = list(detections)
        labels = set(self._evidence)
        labels.update(detection.label for detection in current)

        for label in labels:
            self._evidence_for(label)[:] *= self.decay

        additions: dict[str, np.ndarray] = {}
        for detection in current:
            x1, y1, x2, y2 = self._scale_box(detection.xyxy, frame_width, frame_height)
            if x2 <= x1 or y2 <= y1:
                continue
            addition = additions.setdefault(detection.label, self._empty_map())
            addition[y1:y2, x1:x2] = np.maximum(
                addition[y1:y2, x1:x2],
                np.float32(max(0.0, min(1.0, detection.confidence)) * self.deposit_gain),
            )

        kernel = np.ones((3, 3), dtype=np.uint8)
        for label, addition in additions.items():
            if self.dilation_iterations > 0:
                addition = cv2.dilate(addition, kernel, iterations=self.dilation_iterations)
            if self.blur_kernel > 1:
                addition = cv2.GaussianBlur(addition, (self.blur_kernel, self.blur_kernel), 0)
            evidence = self._evidence_for(label)
            np.clip(evidence + addition, 0.0, 1.0, out=evidence)

        regions: list[ConfirmedRegion] = []
        for label in sorted(labels):
            evidence = self._evidence_for(label)
            was_active = self._active_for(label)
            active = ((was_active > 0) & (evidence >= self.low_threshold)) | (evidence >= self.high_threshold)
            self._active[label] = active.astype(np.uint8)
            regions.extend(self._regions_for(label, evidence, self._active[label], frame_width, frame_height))
        return regions

    def _empty_map(self) -> np.ndarray:
        return np.zeros((self.map_height, self.map_width), dtype=np.float32)

    def _evidence_for(self, label: str) -> np.ndarray:
        if label not in self._evidence:
            self._evidence[label] = self._empty_map()
        return self._evidence[label]

    def _active_for(self, label: str) -> np.ndarray:
        if label not in self._active:
            self._active[label] = np.zeros((self.map_height, self.map_width), dtype=np.uint8)
        return self._active[label]

    def _scale_box(self, box: tuple[int, int, int, int], frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = box
        sx = self.map_width / max(frame_width, 1)
        sy = self.map_height / max(frame_height, 1)
        mx1 = max(0, min(self.map_width - 1, int(np.floor(x1 * sx))))
        my1 = max(0, min(self.map_height - 1, int(np.floor(y1 * sy))))
        mx2 = max(mx1 + 1, min(self.map_width, int(np.ceil(x2 * sx))))
        my2 = max(my1 + 1, min(self.map_height, int(np.ceil(y2 * sy))))
        return mx1, my1, mx2, my2

    def _regions_for(
        self,
        label: str,
        evidence: np.ndarray,
        active: np.ndarray,
        frame_width: int,
        frame_height: int,
    ) -> list[ConfirmedRegion]:
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(active, connectivity=8)
        regions: list[ConfirmedRegion] = []
        sx = frame_width / max(self.map_width, 1)
        sy = frame_height / max(self.map_height, 1)
        for component_id in range(1, count):
            x, y, width, height, area = stats[component_id]
            if area < self.min_component_area:
                continue
            component_mask = _labels == component_id
            component_evidence = evidence[component_mask]
            max_evidence = float(component_evidence.max()) if component_evidence.size else 0.0
            mean_evidence = float(component_evidence.mean()) if component_evidence.size else 0.0
            fx1 = max(0, int(np.floor(x * sx)) - self.output_margin)
            fy1 = max(0, int(np.floor(y * sy)) - self.output_margin)
            fx2 = min(frame_width, int(np.ceil((x + width) * sx)) + self.output_margin)
            fy2 = min(frame_height, int(np.ceil((y + height) * sy)) + self.output_margin)
            regions.append(
                ConfirmedRegion(
                    label=label,
                    confidence=max_evidence,
                    evidence=mean_evidence,
                    xyxy=(fx1, fy1, fx2, fy2),
                )
            )
        return regions


def draw_detections(frame_bgr: np.ndarray, detections: Iterable[Detection]) -> np.ndarray:
    output = frame_bgr.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection.xyxy
        label = f"{detection.label} {detection.confidence:.0%}"
        color = (35, 92, 245)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        text_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        text_w, text_h = text_size
        y_text = max(y1, text_h + 8)
        cv2.rectangle(
            output,
            (x1, y_text - text_h - 8),
            (x1 + text_w + 10, y_text + baseline - 2),
            color,
            -1,
        )
        cv2.putText(
            output,
            label,
            (x1 + 5, y_text - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return output


def draw_monitoring_overlay(
    frame_bgr: np.ndarray,
    *,
    detections: Iterable[Detection],
    confirmed_regions: Iterable[ConfirmedRegion],
    model_name: str,
    device: str,
    display_fps: float,
    inference_ms: float,
    image_size: int,
    confidence_threshold: float,
    evidence_high: float,
    evidence_low: float,
    events: Iterable[str],
    show_grid: bool = True,
) -> np.ndarray:
    output = frame_bgr.copy()
    height, width = output.shape[:2]
    detections = list(detections)
    confirmed_regions = list(confirmed_regions)
    fire_regions = [region for region in confirmed_regions if _is_fire_label(region.label)]
    smoke_regions = [region for region in confirmed_regions if _is_smoke_label(region.label)]
    alert_state = "FIRE" if fire_regions else "SMOKE" if smoke_regions else "CLEAR"

    if show_grid:
        _draw_grid(output)

    _draw_tentative_detections(output, detections)
    _draw_confirmed_regions(output, confirmed_regions)
    _draw_alert_border(output, alert_state)
    _draw_hud_panels(
        output,
        model_name=model_name,
        device=device,
        display_fps=display_fps,
        inference_ms=inference_ms,
        image_size=image_size,
        confidence_threshold=confidence_threshold,
        evidence_high=evidence_high,
        evidence_low=evidence_low,
        active_regions=len(confirmed_regions),
        fire_regions=len(fire_regions),
        smoke_regions=len(smoke_regions),
        alert_state=alert_state,
        events=list(events),
    )
    return output


def _is_fire_label(label: str) -> bool:
    return "fire" in label.lower() or "flame" in label.lower()


def _is_smoke_label(label: str) -> bool:
    return "smoke" in label.lower()


def _draw_grid(frame: np.ndarray) -> None:
    height, width = frame.shape[:2]
    overlay = frame.copy()
    color = (95, 160, 145)
    for x in range(0, width, 80):
        cv2.line(overlay, (x, 0), (x, height), color, 1, cv2.LINE_AA)
    for y in range(0, height, 80):
        cv2.line(overlay, (0, y), (width, y), color, 1, cv2.LINE_AA)
    center = (width // 2, height // 2)
    cv2.line(overlay, (center[0] - 20, center[1]), (center[0] + 20, center[1]), color, 1, cv2.LINE_AA)
    cv2.line(overlay, (center[0], center[1] - 20), (center[0], center[1] + 20), color, 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, dst=frame)


def _draw_tentative_detections(frame: np.ndarray, detections: list[Detection]) -> None:
    overlay = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection.xyxy
        color = _label_color(detection.label)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        _draw_corner_ticks(overlay, (x1, y1, x2, y2), color, tick=12, thickness=1)
        label = f"TENTATIVE {detection.label.upper()} {detection.confidence:.0%}"
        cv2.putText(overlay, label, (x1 + 4, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, dst=frame)


def _draw_confirmed_regions(frame: np.ndarray, regions: list[ConfirmedRegion]) -> None:
    pulse = 0.62 + 0.28 * np.sin(perf_counter() * 5.0)
    for index, region in enumerate(regions):
        x1, y1, x2, y2 = region.xyxy
        color = _label_color(region.label)
        glow = frame.copy()
        for thickness, alpha in ((13, 0.12), (8, 0.18), (4, 0.32)):
            cv2.rectangle(glow, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
            cv2.addWeighted(glow, alpha, frame, 1.0 - alpha, 0, dst=frame)
            glow = frame.copy()
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4, cv2.LINE_AA)
        _draw_corner_ticks(frame, (x1, y1, x2, y2), color, tick=28, thickness=3 + int(pulse > 0.75))
        label = f"CONFIRMED {region.label.upper()} {index + 1}"
        _draw_label(frame, label, x1, y1, color)


def _draw_alert_border(frame: np.ndarray, alert_state: str) -> None:
    color = {"FIRE": (0, 54, 255), "SMOKE": (0, 190, 255), "CLEAR": (84, 210, 108)}[alert_state]
    height, width = frame.shape[:2]
    overlay = frame.copy()
    thickness = 12 if alert_state == "FIRE" else 3
    cv2.rectangle(overlay, (6, 6), (width - 7, height - 7), color, thickness, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.82 if alert_state == "FIRE" else 0.6, frame, 0.18 if alert_state == "FIRE" else 0.4, 0, dst=frame)
    if alert_state == "FIRE":
        _draw_alert_banner(frame)


def _draw_alert_banner(frame: np.ndarray) -> None:
    text = "!ALERT!"
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(1.1, min(2.2, width / 620))
    thickness = max(3, int(scale * 3))
    text_size, baseline = cv2.getTextSize(text, font, scale, thickness)
    text_w, text_h = text_size
    x = max(12, (width - text_w) // 2)
    y = max(text_h + 18, int(height * 0.08))
    padding_x = 22
    padding_y = 14
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x - padding_x, y - text_h - padding_y),
        (x + text_w + padding_x, y + baseline + padding_y),
        (8, 8, 18),
        -1,
        cv2.LINE_AA,
    )
    cv2.rectangle(
        overlay,
        (x - padding_x, y - text_h - padding_y),
        (x + text_w + padding_x, y + baseline + padding_y),
        (0, 0, 255),
        3,
        cv2.LINE_AA,
    )
    cv2.addWeighted(overlay, 0.74, frame, 0.26, 0, dst=frame)
    cv2.putText(frame, text, (x, y), font, scale, (0, 0, 255), thickness, cv2.LINE_AA)


def _draw_hud_panels(
    frame: np.ndarray,
    *,
    model_name: str,
    device: str,
    display_fps: float,
    inference_ms: float,
    image_size: int,
    confidence_threshold: float,
    evidence_high: float,
    evidence_low: float,
    active_regions: int,
    fire_regions: int,
    smoke_regions: int,
    alert_state: str,
    events: list[str],
) -> None:
    height, width = frame.shape[:2]
    top_h = 160
    if width < 720:
        panel_w = max(140, width // 2 - 24)
    else:
        panel_w = min(430, max(330, width // 3))
    _draw_panel(
        frame,
        (18, 18, panel_w, top_h),
        "MODEL",
        [
            f"MODEL {model_name}",
            f"BACKEND {device.upper()}",
            f"FPS {display_fps:05.1f}",
            f"LATENCY {inference_ms:05.0f} MS",
            f"INPUT SIZE {image_size}",
        ],
    )
    _draw_panel(
        frame,
        (width - panel_w - 18, 18, panel_w, 142),
        "ALERT",
        [
            f"ALERT STATE {alert_state}",
            f"ACTIVE REGIONS {active_regions}",
            f"ACTIVE FIRE REGIONS {fire_regions}",
            f"SMOKE REGIONS {smoke_regions}",
        ],
        accent=(0, 54, 255) if alert_state == "FIRE" else (0, 190, 255) if alert_state == "SMOKE" else (84, 210, 108),
    )
    _draw_panel(frame, (18, height - 188, panel_w, 156), "EVENT FEED", events[-5:] or ["NO CONFIRMED EVENTS"])
    _draw_panel(
        frame,
        (width - panel_w - 18, height - 162, panel_w, 130),
        "SENSORS",
        [
            f"CONF THRESH {confidence_threshold:.2f}",
            f"EVIDENCE ON {evidence_high:.2f}",
            f"EVIDENCE OFF {evidence_low:.2f}",
        ],
    )
    _draw_status_strip(frame, display_fps, inference_ms, confidence_threshold)


def _draw_panel(
    frame: np.ndarray,
    rect: tuple[int, int, int, int],
    title: str,
    lines: list[str],
    accent: tuple[int, int, int] = (0, 210, 255),
) -> None:
    x, y, width, height = rect
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + height), (10, 19, 24), -1, cv2.LINE_AA)
    cv2.rectangle(overlay, (x, y), (x + width, y + height), accent, 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.68, frame, 0.32, 0, dst=frame)
    cv2.putText(frame, title, (x + 14, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, accent, 1, cv2.LINE_AA)
    for index, line in enumerate(lines):
        cv2.putText(
            frame,
            line[:42],
            (x + 14, y + 56 + index * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (225, 246, 248),
            1,
            cv2.LINE_AA,
        )


def _draw_status_strip(frame: np.ndarray, display_fps: float, inference_ms: float, confidence_threshold: float) -> None:
    height, width = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, height - 34), (width, height), (8, 16, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, dst=frame)
    inference_fps = 1000.0 / inference_ms if inference_ms > 0 else 0.0
    text = f"SYSTEM STATUS  INFERENCE FPS {inference_fps:05.1f}  CAMERA FPS {display_fps:05.1f}  CONFIDENCE {confidence_threshold:.2f}"
    cv2.putText(frame, text, (18, height - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 236, 238), 1, cv2.LINE_AA)


def _draw_corner_ticks(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    *,
    tick: int,
    thickness: int,
) -> None:
    x1, y1, x2, y2 = box
    cv2.line(frame, (x1, y1), (x1 + tick, y1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y1), (x1, y1 + tick), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2 - tick, y1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2, y1 + tick), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1 + tick, y2), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1, y2 - tick), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2 - tick, y2), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2, y2 - tick), color, thickness, cv2.LINE_AA)


def _draw_label(frame: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    text_size, baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.66, 2)
    text_w, text_h = text_size
    y_text = max(y, text_h + 12)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y_text - text_h - 10), (x + text_w + 14, y_text + baseline), (8, 14, 18), -1)
    cv2.rectangle(overlay, (x, y_text - text_h - 10), (x + text_w + 14, y_text + baseline), color, 1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, dst=frame)
    cv2.putText(frame, text, (x + 7, y_text - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.66, color, 2, cv2.LINE_AA)


def _label_color(label: str) -> tuple[int, int, int]:
    lowered = label.lower()
    if "fire" in lowered or "flame" in lowered:
        return (0, 75, 255)
    if "smoke" in lowered:
        return (0, 210, 255)
    return (80, 230, 190)
