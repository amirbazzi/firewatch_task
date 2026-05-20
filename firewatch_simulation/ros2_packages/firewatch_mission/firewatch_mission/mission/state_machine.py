"""Mission state names and a compact pure transition helper for unit tests."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class MissionState(str, Enum):
    INIT = "init"
    TAKEOFF = "takeoff"
    SEARCH_SMOKE = "search_smoke"
    ACQUIRE_SMOKE = "acquire_smoke"
    FOLLOW_SMOKE_BEARING = "follow_smoke_bearing"
    ACQUIRE_FIRE = "acquire_fire"
    VISUAL_SERVO_TO_FIRE = "visual_servo_to_fire"
    HOVER_OVER_FIRE = "hover_over_fire"
    RELEASE_PAYLOAD = "release_payload"
    VERIFY_SUPPRESSION = "verify_suppression"
    LAND = "land"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass(frozen=True)
class MissionInputs:
    airborne: bool = False
    smoke_valid: bool = False
    smoke_centered: bool = False
    fire_valid: bool = False
    fire_centered: bool = False
    overhead_stable: bool = False
    payload_released: bool = False
    suppression_success: bool = False
    landed: bool = False


def next_state(state: MissionState, inputs: MissionInputs) -> MissionState:
    if state == MissionState.INIT:
        return MissionState.TAKEOFF
    if state == MissionState.TAKEOFF and inputs.airborne:
        return MissionState.SEARCH_SMOKE
    if state == MissionState.SEARCH_SMOKE and inputs.smoke_valid:
        return MissionState.ACQUIRE_SMOKE
    if state == MissionState.ACQUIRE_SMOKE and inputs.smoke_centered:
        return MissionState.FOLLOW_SMOKE_BEARING
    if state == MissionState.FOLLOW_SMOKE_BEARING and inputs.fire_valid:
        return MissionState.ACQUIRE_FIRE
    if state == MissionState.ACQUIRE_FIRE and inputs.fire_centered:
        return MissionState.VISUAL_SERVO_TO_FIRE
    if state == MissionState.VISUAL_SERVO_TO_FIRE and inputs.overhead_stable:
        return MissionState.HOVER_OVER_FIRE
    if state == MissionState.HOVER_OVER_FIRE and inputs.overhead_stable:
        return MissionState.RELEASE_PAYLOAD
    if state == MissionState.RELEASE_PAYLOAD and inputs.payload_released:
        return MissionState.VERIFY_SUPPRESSION
    if state == MissionState.VERIFY_SUPPRESSION and inputs.suppression_success:
        return MissionState.LAND
    if state == MissionState.LAND and inputs.landed:
        return MissionState.COMPLETE
    return state
