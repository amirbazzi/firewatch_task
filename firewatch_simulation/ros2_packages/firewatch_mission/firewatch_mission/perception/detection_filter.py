from __future__ import annotations

from firewatch_mission.msg_like.types import Detection


def best_by_label(detections: tuple[Detection, ...], label: str) -> Detection | None:
    candidates = [item for item in detections if item.label == label]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.confidence)
