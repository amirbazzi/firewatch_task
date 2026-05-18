import math

from firewatch_mission.common.frames import bearing_to_ned_velocity
from firewatch_mission.common.frames import body_to_ned_velocity
from firewatch_mission.common.frames import enu_position_to_ned
from firewatch_mission.common.frames import enu_velocity_to_ned
from firewatch_mission.common.frames import enu_yaw_to_ned
from firewatch_mission.common.frames import ned_position_to_enu
from firewatch_mission.common.frames import ned_velocity_to_enu
from firewatch_mission.common.frames import ned_yaw_to_enu


def test_position_round_trip():
    ned = enu_position_to_ned(2.0, 3.0, 4.0)

    assert ned == (3.0, 2.0, -4.0)
    assert ned_position_to_enu(*ned) == (2.0, 3.0, 4.0)


def test_velocity_round_trip():
    ned = enu_velocity_to_ned(0.2, 0.3, -0.4)

    assert ned == (0.3, 0.2, 0.4)
    assert ned_velocity_to_enu(*ned) == (0.2, 0.3, -0.4)


def test_yaw_round_trip():
    yaw_enu = math.radians(30.0)

    assert abs(ned_yaw_to_enu(enu_yaw_to_ned(yaw_enu)) - yaw_enu) < 1e-9


def test_bearing_velocity_mapping_matches_ned_axes():
    vx, vy = bearing_to_ned_velocity(math.radians(90.0), 2.0)

    assert math.isclose(vx, 0.0, abs_tol=1e-9)
    assert math.isclose(vy, 2.0, abs_tol=1e-9)


def test_body_velocity_uses_px4_heading_frame():
    vx, vy = body_to_ned_velocity(math.radians(90.0), 1.0, 0.5)

    assert math.isclose(vx, -0.5, abs_tol=1e-9)
    assert math.isclose(vy, 1.0, abs_tol=1e-9)
