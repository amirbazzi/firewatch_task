from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class LidarScan2D:
    ranges: tuple[float, ...]
    angle_min: float
    angle_step: float
    range_min: float
    range_max: float


@dataclass(frozen=True)
class LidarNavigatorConfig:
    front_width_rad: float = math.radians(36.0)
    sector_width_rad: float = math.radians(18.0)
    sector_step_rad: float = math.radians(10.0)
    clear_distance_m: float = 5.4
    release_distance_m: float = 6.2
    direct_path_width_rad: float = math.radians(16.0)
    direct_path_clearance_m: float = 3.6
    max_body_angle_rad: float = math.radians(85.0)
    min_safe_clearance_m: float = 2.4
    hysteresis_clearance_margin_m: float = 0.6


@dataclass(frozen=True)
class LidarNavigationDecision:
    status: str
    mode: str
    body_angle_rad: float
    selected_clearance_m: float
    goal_clearance_m: float
    direct_clearance_m: float
    hold_position: bool = False


class LidarReactiveNavigator:
    """Small, sensor-only obstacle policy.

    Angles are in the scan/body frame. The caller converts the chosen body
    angle to a world setpoint using the current vehicle heading.
    """

    def __init__(self, config: LidarNavigatorConfig | None = None) -> None:
        self.config = config or LidarNavigatorConfig()
        self.mode = "goal_seek"
        self._side_sign = 0
        self._last_body_angle: float | None = None

    def reset(self) -> None:
        self.mode = "goal_seek"
        self._side_sign = 0
        self._last_body_angle = None

    def decide(self, scan: LidarScan2D, goal_angle_body_rad: float) -> LidarNavigationDecision:
        goal_angle = _wrap_pi(goal_angle_body_rad)
        goal_clearance = min_range(scan, goal_angle, self.config.front_width_rad)
        direct_clearance = min_range(scan, goal_angle, self.config.direct_path_width_rad)

        if self._direct_path_clear(goal_angle, direct_clearance, goal_clearance):
            self.reset()
            return LidarNavigationDecision(
                status="direct_path_clear",
                mode=self.mode,
                body_angle_rad=goal_angle,
                selected_clearance_m=direct_clearance,
                goal_clearance_m=goal_clearance,
                direct_clearance_m=direct_clearance,
            )

        self.mode = "avoid"
        candidates = self._sector_candidates(scan, goal_angle)
        if not candidates:
            return LidarNavigationDecision(
                status="hold_no_lidar_candidates",
                mode=self.mode,
                body_angle_rad=0.0,
                selected_clearance_m=0.0,
                goal_clearance_m=goal_clearance,
                direct_clearance_m=direct_clearance,
                hold_position=True,
            )

        safe = [
            candidate for candidate in candidates
            if candidate[1] >= self.config.min_safe_clearance_m
        ]
        if not safe:
            best_angle, best_clearance = max(candidates, key=lambda item: item[1])
            self._last_body_angle = best_angle
            return LidarNavigationDecision(
                status="hold_no_safe_sector",
                mode=self.mode,
                body_angle_rad=best_angle,
                selected_clearance_m=best_clearance,
                goal_clearance_m=goal_clearance,
                direct_clearance_m=direct_clearance,
                hold_position=True,
            )

        chosen_angle, chosen_clearance = max(
            safe,
            key=lambda item: self._candidate_score(item, goal_angle),
        )
        self._side_sign = _sign_or_keep(chosen_angle, self._side_sign)
        self._last_body_angle = chosen_angle
        return LidarNavigationDecision(
            status="avoid",
            mode=self.mode,
            body_angle_rad=chosen_angle,
            selected_clearance_m=chosen_clearance,
            goal_clearance_m=goal_clearance,
            direct_clearance_m=direct_clearance,
        )

    def _direct_path_clear(
        self,
        goal_angle: float,
        direct_clearance: float,
        goal_clearance: float,
    ) -> bool:
        required = self.config.release_distance_m if self.mode == "avoid" else self.config.clear_distance_m
        return (
            abs(goal_angle) <= math.radians(40.0)
            and direct_clearance >= self.config.direct_path_clearance_m
            and goal_clearance >= min(required, self.config.clear_distance_m)
        )

    def _sector_candidates(
        self,
        scan: LidarScan2D,
        goal_angle: float,
    ) -> list[tuple[float, float]]:
        step = max(self.config.sector_step_rad, scan.angle_step, math.radians(2.0))
        max_angle = min(self.config.max_body_angle_rad, scan_half_width(scan))
        candidates: list[tuple[float, float]] = []
        angle = -max_angle
        while angle <= max_angle + 1e-6:
            clearance = min_range(scan, angle, self.config.sector_width_rad)
            if self._preserves_progress(angle, goal_angle):
                candidates.append((angle, clearance))
            angle += step
        if candidates:
            return candidates

        angle = -max_angle
        while angle <= max_angle + 1e-6:
            candidates.append((angle, min_range(scan, angle, self.config.sector_width_rad)))
            angle += step
        return candidates

    def _preserves_progress(self, angle: float, goal_angle: float) -> bool:
        return math.cos(_wrap_pi(angle - goal_angle)) >= -0.1

    def _candidate_score(self, item: tuple[float, float], goal_angle: float) -> tuple[float, float, float]:
        angle, clearance = item
        capped_clearance = min(clearance, self.config.release_distance_m)
        progress = math.cos(_wrap_pi(angle - goal_angle))
        continuity = 0.0
        if self._last_body_angle is not None:
            continuity = math.cos(_wrap_pi(angle - self._last_body_angle))
        side_bias = 0.0
        if self._side_sign != 0 and abs(angle) > math.radians(5.0):
            side_bias = 0.4 if angle * self._side_sign > 0.0 else -0.4
        return (
            capped_clearance + 2.0 * progress + 0.5 * continuity + side_bias,
            clearance,
            -abs(angle),
        )


class SmokeBearingTracker:
    def __init__(self, alpha: float, gate_rad: float) -> None:
        self.alpha = min(1.0, max(0.0, alpha))
        self.gate_rad = max(0.0, gate_rad)
        self.bearing_rad: float | None = None
        self.last_observed_s = -1.0

    def reset(self) -> None:
        self.bearing_rad = None
        self.last_observed_s = -1.0

    def update(self, measured_rad: float, observed_s: float) -> tuple[float, str, float]:
        if observed_s <= self.last_observed_s and self.bearing_rad is not None:
            return self.bearing_rad, "stale", 0.0
        self.last_observed_s = observed_s
        measured = _wrap_pi(measured_rad)
        if self.bearing_rad is None:
            self.bearing_rad = measured
            return self.bearing_rad, "locked", 0.0
        error = _wrap_pi(measured - self.bearing_rad)
        if abs(error) > self.gate_rad:
            return self.bearing_rad, "ignored_jump", error
        self.bearing_rad = _wrap_pi(self.bearing_rad + error * self.alpha)
        return self.bearing_rad, "refined", error


def min_range(scan: LidarScan2D, center_angle: float, width_rad: float) -> float:
    half_width = max(width_rad / 2.0, scan.angle_step)
    best = math.inf
    for index, distance in enumerate(scan.ranges):
        if not math.isfinite(distance):
            distance = scan.range_max
        if distance <= scan.range_min:
            continue
        angle = _wrap_pi(scan.angle_min + index * scan.angle_step)
        if abs(_wrap_pi(angle - center_angle)) <= half_width:
            best = min(best, min(max(distance, scan.range_min), scan.range_max))
    return scan.range_max if best == math.inf else best


def scan_half_width(scan: LidarScan2D) -> float:
    left = abs(_wrap_pi(scan.angle_min + (len(scan.ranges) - 1) * scan.angle_step))
    right = abs(scan.angle_min)
    return min(left, right)


def _sign_or_keep(angle: float, previous: int) -> int:
    if abs(angle) < math.radians(5.0):
        return previous
    return 1 if angle > 0.0 else -1


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi
