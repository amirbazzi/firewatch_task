from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

from firewatch_mission.common.frames import wrap_pi
from firewatch_mission.msg_like.types import Detection


@dataclass(frozen=True)
class SmokeBearingCandidate:
    detection: Detection
    center_x: float
    center_y: float
    image_error_x: float
    image_error_y: float
    bottom_fraction: float
    area_fraction: float
    score: float


@dataclass(frozen=True)
class SmokeBearingEstimate:
    valid: bool
    bearing_ned_rad: float
    confidence: float
    image_error_x: float
    sample_count: int
    spread_rad: float
    action: str
    score: float


class SmokeBearingStabilizer:
    """Converts noisy smoke boxes into a stable world/NED bearing.

    Smoke is deliberately treated as a bearing cue, not a 3-D target.  The
    stabilizer requires several recent measurements whose *world bearing* is
    consistent before publishing a valid cue.  This prevents a single plume lobe
    or wall/sky false positive from pulling the mission sideways.
    """

    def __init__(
        self,
        *,
        window_s: float = 2.0,
        min_samples: int = 3,
        max_spread_rad: float = math.radians(22.0),
        filter_alpha: float = 0.25,
        update_gate_rad: float = math.radians(35.0),
    ) -> None:
        self.window_s = max(0.1, float(window_s))
        self.min_samples = max(1, int(min_samples))
        self.max_spread_rad = max(0.0, float(max_spread_rad))
        self.filter_alpha = min(1.0, max(0.0, float(filter_alpha)))
        self.update_gate_rad = max(0.0, float(update_gate_rad))
        self._samples: deque[tuple[float, float, float, float, float]] = deque()
        self._bearing_rad: float | None = None

    def reset(self) -> None:
        self._samples.clear()
        self._bearing_rad = None

    def update(
        self,
        *,
        measured_bearing_rad: float,
        confidence: float,
        image_error_x: float,
        score: float,
        observed_s: float,
    ) -> SmokeBearingEstimate:
        measured = wrap_pi(measured_bearing_rad)
        self._samples.append((observed_s, measured, confidence, image_error_x, score))
        self._trim(observed_s)

        stable = self._stable_measurement()
        if stable is None:
            return SmokeBearingEstimate(
                valid=False,
                bearing_ned_rad=self._bearing_rad if self._bearing_rad is not None else measured,
                confidence=confidence,
                image_error_x=image_error_x,
                sample_count=len(self._samples),
                spread_rad=math.inf,
                action="collecting_stable_smoke_samples",
                score=score,
            )

        stable_bearing, mean_confidence, mean_error_x, spread_rad, mean_score = stable
        if self._bearing_rad is None:
            self._bearing_rad = stable_bearing
            action = "locked"
        else:
            error = wrap_pi(stable_bearing - self._bearing_rad)
            if abs(error) > self.update_gate_rad:
                return SmokeBearingEstimate(
                    valid=True,
                    bearing_ned_rad=self._bearing_rad,
                    confidence=mean_confidence,
                    image_error_x=mean_error_x,
                    sample_count=len(self._samples),
                    spread_rad=spread_rad,
                    action="ignored_stable_but_large_jump",
                    score=mean_score,
                )
            self._bearing_rad = wrap_pi(self._bearing_rad + self.filter_alpha * error)
            action = "refined"

        return SmokeBearingEstimate(
            valid=True,
            bearing_ned_rad=self._bearing_rad,
            confidence=mean_confidence,
            image_error_x=mean_error_x,
            sample_count=len(self._samples),
            spread_rad=spread_rad,
            action=action,
            score=mean_score,
        )

    def _trim(self, now_s: float) -> None:
        cutoff = now_s - self.window_s
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    def _stable_measurement(self) -> tuple[float, float, float, float, float] | None:
        if len(self._samples) < self.min_samples:
            return None
        bearings = [item[1] for item in self._samples]
        mean_bearing = circular_mean(bearings)
        spread = max(abs(wrap_pi(item - mean_bearing)) for item in bearings)
        if spread > self.max_spread_rad:
            return None
        confidence = sum(item[2] for item in self._samples) / len(self._samples)
        image_error_x = sum(item[3] for item in self._samples) / len(self._samples)
        score = sum(item[4] for item in self._samples) / len(self._samples)
        return mean_bearing, confidence, image_error_x, spread, score


def select_smoke_bearing_candidate(
    detections: tuple[Detection, ...],
    *,
    edge_reject_fraction: float = 0.08,
    min_bottom_fraction: float = 0.05,
    min_area_fraction: float = 0.002,
) -> SmokeBearingCandidate | None:
    """Pick the smoke box most useful for bearing guidance.

    Highest confidence alone is a bad selector for smoke plumes: the detector may
    prefer a high crown/lobe while the navigational cue should be the stable plume
    column.  This score therefore prefers confidence, lower-visible plume boxes,
    and useful area, while rejecting edge boxes that would produce extreme yaw
    jumps.
    """

    edge = max(0.0, min(0.45, float(edge_reject_fraction)))
    min_bottom = max(0.0, min(1.0, float(min_bottom_fraction)))
    min_area = max(0.0, float(min_area_fraction))
    candidates: list[SmokeBearingCandidate] = []

    for detection in detections:
        if detection.label != "smoke":
            continue
        width = max(1.0, float(detection.image_width))
        height = max(1.0, float(detection.image_height))
        x1, y1, x2, y2 = detection.bbox_xyxy
        box_w = max(0.0, x2 - x1)
        box_h = max(0.0, y2 - y1)
        if box_w < 3.0 or box_h < 3.0:
            continue
        center_x = 0.5 * (x1 + x2)
        center_y = 0.5 * (y1 + y2)
        center_fraction = center_x / width
        if center_fraction < edge or center_fraction > 1.0 - edge:
            continue
        bottom_fraction = max(0.0, min(1.0, y2 / height))
        if bottom_fraction < min_bottom:
            continue
        area_fraction = (box_w * box_h) / (width * height)
        if area_fraction < min_area:
            continue
        image_error_x = (center_x - 0.5 * width) / (0.5 * width)
        image_error_y = (center_y - 0.5 * height) / (0.5 * height)
        centrality = 1.0 - min(1.0, abs(image_error_x))
        area_term = min(1.0, area_fraction * 18.0)
        score = (
            1.8 * float(detection.confidence)
            + 0.55 * bottom_fraction
            + 0.25 * area_term
            + 0.10 * centrality
        )
        candidates.append(
            SmokeBearingCandidate(
                detection=detection,
                center_x=center_x,
                center_y=center_y,
                image_error_x=image_error_x,
                image_error_y=image_error_y,
                bottom_fraction=bottom_fraction,
                area_fraction=area_fraction,
                score=score,
            )
        )

    if not candidates:
        return None
    return max(candidates, key=lambda item: item.score)


def circular_mean(angles_rad: list[float]) -> float:
    if not angles_rad:
        return 0.0
    sin_sum = sum(math.sin(item) for item in angles_rad)
    cos_sum = sum(math.cos(item) for item in angles_rad)
    return wrap_pi(math.atan2(sin_sum, cos_sum))
