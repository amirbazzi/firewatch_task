from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RateLimiter:
    min_interval_s: float
    last_s: float = -1.0

    def ready(self, now_s: float) -> bool:
        if self.last_s < 0.0 or now_s - self.last_s >= self.min_interval_s:
            self.last_s = now_s
            return True
        return False


@dataclass
class StableTimer:
    required_s: float
    started_s: float = -1.0

    def update(self, condition: bool, now_s: float) -> float:
        if not condition:
            self.started_s = -1.0
            return 0.0
        if self.started_s < 0.0:
            self.started_s = now_s
        return max(0.0, now_s - self.started_s)

    def stable(self, condition: bool, now_s: float) -> bool:
        return self.update(condition, now_s) >= self.required_s
