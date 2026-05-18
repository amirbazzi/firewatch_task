from firewatch_mission.mission.state_machine import MissionInputs
from firewatch_mission.mission.state_machine import MissionState
from firewatch_mission.mission.state_machine import next_state


def test_nominal_state_progression():
    assert next_state(MissionState.INIT, MissionInputs()) == MissionState.TAKEOFF
    assert next_state(MissionState.TAKEOFF, MissionInputs(airborne=True)) == MissionState.SEARCH_SMOKE
    assert next_state(MissionState.SEARCH_SMOKE, MissionInputs(smoke_valid=True)) == MissionState.ACQUIRE_SMOKE
    assert next_state(MissionState.ACQUIRE_SMOKE, MissionInputs(smoke_centered=True)) == MissionState.FOLLOW_SMOKE_BEARING
    assert next_state(MissionState.FOLLOW_SMOKE_BEARING, MissionInputs(fire_valid=True)) == MissionState.ACQUIRE_FIRE
    assert next_state(MissionState.ACQUIRE_FIRE, MissionInputs(fire_centered=True)) == MissionState.VISUAL_SERVO_TO_FIRE
    assert next_state(MissionState.VISUAL_SERVO_TO_FIRE, MissionInputs(overhead_stable=True)) == MissionState.HOVER_OVER_FIRE
    assert next_state(MissionState.RELEASE_PAYLOAD, MissionInputs(payload_released=True)) == MissionState.VERIFY_SUPPRESSION
    assert next_state(MissionState.VERIFY_SUPPRESSION, MissionInputs(suppression_success=True)) == MissionState.LAND
    assert next_state(MissionState.LAND, MissionInputs(landed=True)) == MissionState.COMPLETE
