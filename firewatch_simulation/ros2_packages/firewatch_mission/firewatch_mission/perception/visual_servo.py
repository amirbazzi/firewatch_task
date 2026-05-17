from __future__ import annotations

from dataclasses import dataclass

from firewatch_mission.common.geometry import clamp


@dataclass(frozen=True)
class VisualServoConfig:
    forward_gain: float = 0.75
    lateral_gain: float = 0.55
    max_speed_m_s: float = 1.2
    centered_error: float = 0.16
    base_target_y: float = 0.70


@dataclass(frozen=True)
class VisualServoCommand:
    forward_m_s: float
    right_m_s: float
    centered: bool


def fire_lock_to_body_velocity(
    image_error_x: float,
    bbox_bottom_y: float,
    image_height: int,
    config: VisualServoConfig | None = None,
) -> VisualServoCommand:
    cfg = config or VisualServoConfig()
    bottom_norm = bbox_bottom_y / max(1.0, float(image_height))
    forward_error = cfg.base_target_y - bottom_norm
    forward = clamp(cfg.forward_gain * forward_error, -cfg.max_speed_m_s, cfg.max_speed_m_s)
    right = clamp(cfg.lateral_gain * image_error_x, -cfg.max_speed_m_s, cfg.max_speed_m_s)
    centered = abs(image_error_x) <= cfg.centered_error and abs(forward_error) <= cfg.centered_error
    return VisualServoCommand(forward_m_s=forward, right_m_s=right, centered=centered)
