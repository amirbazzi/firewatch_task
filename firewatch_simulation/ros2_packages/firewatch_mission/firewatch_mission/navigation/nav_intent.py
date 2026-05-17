from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NavIntent:
    bearing_ned_rad: float
    speed_m_s: float
    altitude_m: float
    source: str
