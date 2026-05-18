from __future__ import annotations

import math


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def image_error(center_px: float, size_px: int) -> float:
    if size_px <= 0:
        return 0.0
    return clamp((center_px - 0.5 * size_px) / (0.5 * size_px), -1.0, 1.0)


def horizontal_image_angle(error_x: float, hfov_rad: float) -> float:
    return clamp(error_x, -1.0, 1.0) * hfov_rad / 2.0


def image_error_to_ned_bearing(heading_ned_rad: float, error_x: float, hfov_rad: float) -> float:
    """Convert horizontal image error into a NED bearing.

    Positive image x error means the target is to the rendered camera's right.
    In this PX4/Gazebo camera mount that corresponds to a negative correction
    in NED yaw.
    """
    return wrap_pi(heading_ned_rad - horizontal_image_angle(error_x, hfov_rad))


def norm2(x: float, y: float) -> float:
    return math.hypot(x, y)


def wrap_pi(angle_rad: float) -> float:
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi
