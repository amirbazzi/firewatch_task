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


def norm2(x: float, y: float) -> float:
    return math.hypot(x, y)
