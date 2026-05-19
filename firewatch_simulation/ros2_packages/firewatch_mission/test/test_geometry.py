import math

from firewatch_mission.common.geometry import horizontal_image_angle
from firewatch_mission.common.geometry import image_error_to_ned_bearing


def test_right_image_error_is_negative_ned_bearing_correction():
    heading = 1.0
    bearing = image_error_to_ned_bearing(heading, 0.5, math.radians(90.0))

    assert bearing < heading


def test_left_image_error_is_positive_ned_bearing_correction():
    heading = 1.0
    bearing = image_error_to_ned_bearing(heading, -0.5, math.radians(90.0))

    assert bearing > heading


def test_horizontal_image_angle_scales_by_half_fov():
    assert math.isclose(horizontal_image_angle(1.0, math.radians(90.0)), math.radians(45.0))


def test_horizontal_image_angle_uses_perspective_projection():
    linear = 0.5 * 3.0 / 2.0
    projected = horizontal_image_angle(0.5, 3.0)

    assert projected > linear
    assert math.isclose(projected, math.atan(0.5 * math.tan(1.5)))
