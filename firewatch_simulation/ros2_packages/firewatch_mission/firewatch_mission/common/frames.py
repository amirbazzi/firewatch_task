from __future__ import annotations

import math


def enu_position_to_ned(x_east: float, y_north: float, z_up: float) -> tuple[float, float, float]:
    return y_north, x_east, -z_up


def ned_position_to_enu(x_north: float, y_east: float, z_down: float) -> tuple[float, float, float]:
    return y_east, x_north, -z_down


def enu_velocity_to_ned(vx_east: float, vy_north: float, vz_up: float) -> tuple[float, float, float]:
    return vy_north, vx_east, -vz_up


def ned_velocity_to_enu(vx_north: float, vy_east: float, vz_down: float) -> tuple[float, float, float]:
    return vy_east, vx_north, -vz_down


def enu_yaw_to_ned(yaw_enu_rad: float) -> float:
    return wrap_pi((math.pi / 2.0) - yaw_enu_rad)


def ned_yaw_to_enu(yaw_ned_rad: float) -> float:
    return wrap_pi((math.pi / 2.0) - yaw_ned_rad)


def bearing_to_ned_velocity(bearing_ned_rad: float, speed_m_s: float) -> tuple[float, float]:
    return speed_m_s * math.cos(bearing_ned_rad), speed_m_s * math.sin(bearing_ned_rad)


def wrap_pi(angle_rad: float) -> float:
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi
