from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class Px4State:
    valid_position: bool = False
    armed: bool = False
    nav_offboard: bool = False
    landed: bool = True
    failsafe: bool = False
    x_ned: float = math.nan
    y_ned: float = math.nan
    z_ned: float = math.nan
    vx_ned: float = 0.0
    vy_ned: float = 0.0
    vz_ned: float = 0.0
    heading_ned_rad: float = 0.0
