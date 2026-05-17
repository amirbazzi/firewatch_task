from firewatch_mission.perception.visual_servo import fire_lock_to_body_velocity


def test_centered_fire_near_target_bottom_stops():
    command = fire_lock_to_body_velocity(0.01, 280.0, 400)

    assert command.centered is True
    assert abs(command.forward_m_s) < 0.05
    assert abs(command.right_m_s) < 0.05


def test_left_fire_commands_left_correction():
    command = fire_lock_to_body_velocity(-0.5, 200.0, 400)

    assert command.right_m_s < 0.0


def test_high_fire_commands_forward_motion():
    command = fire_lock_to_body_velocity(0.0, 120.0, 400)

    assert command.forward_m_s > 0.0
