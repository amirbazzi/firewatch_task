import math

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
