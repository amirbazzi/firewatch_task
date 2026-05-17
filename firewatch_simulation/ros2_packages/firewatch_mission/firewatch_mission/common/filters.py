from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LowPass:
    alpha: float
    value: float | None = None

    def reset(self) -> None:
        self.value = None

    def update(self, measured: float) -> float:
        if self.value is None:
            self.value = measured
        else:
            self.value += max(0.0, min(1.0, self.alpha)) * (measured - self.value)
        return self.value
