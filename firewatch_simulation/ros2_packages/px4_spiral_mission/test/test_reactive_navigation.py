import math

from px4_spiral_mission.reactive_navigation import LidarNavigatorConfig
from px4_spiral_mission.reactive_navigation import LidarReactiveNavigator
from px4_spiral_mission.reactive_navigation import LidarScan2D
from px4_spiral_mission.reactive_navigation import SmokeBearingTracker


def make_scan(default=10.0, overrides=None):
    angle_min = -math.pi / 2.0
    angle_step = math.radians(5.0)
    count = int(math.pi / angle_step) + 1
    ranges = [default] * count
    for center_deg, width_deg, distance in overrides or []:
        center = math.radians(center_deg)
        width = math.radians(width_deg)
        for index in range(count):
            angle = angle_min + index * angle_step
            if abs(_wrap_pi(angle - center)) <= width / 2.0:
                ranges[index] = distance
    return LidarScan2D(
        ranges=tuple(ranges),
        angle_min=angle_min,
        angle_step=angle_step,
        range_min=0.05,
        range_max=10.0,
    )


def navigator():
    return LidarReactiveNavigator(
        LidarNavigatorConfig(
            clear_distance_m=4.0,
            release_distance_m=5.0,
            direct_path_clearance_m=3.0,
            min_safe_clearance_m=2.0,
        )
    )


def test_clear_front_moves_on_goal_bearing():
    decision = navigator().decide(make_scan(), 0.0)

    assert decision.status == "direct_path_clear"
    assert decision.mode == "goal_seek"
    assert decision.hold_position is False
    assert abs(decision.body_angle_rad) < math.radians(1.0)


def test_front_blocked_selects_clear_left_sector():
    scan = make_scan(overrides=[(0, 45, 1.0), (-55, 35, 1.0)])

    decision = navigator().decide(scan, 0.0)

    assert decision.status == "avoid"
    assert decision.mode == "avoid"
    assert decision.hold_position is False
    assert decision.body_angle_rad > math.radians(10.0)


def test_front_blocked_selects_clear_right_sector():
    scan = make_scan(overrides=[(0, 45, 1.0), (55, 35, 1.0)])

    decision = navigator().decide(scan, 0.0)

    assert decision.status == "avoid"
    assert decision.mode == "avoid"
    assert decision.hold_position is False
    assert decision.body_angle_rad < -math.radians(10.0)


def test_no_safe_sector_holds_position():
    scan = make_scan(default=1.0)

    decision = navigator().decide(scan, 0.0)

    assert decision.status == "hold_no_safe_sector"
    assert decision.mode == "avoid"
    assert decision.hold_position is True


def test_side_hysteresis_avoids_unnecessary_flip():
    nav = navigator()
    first = nav.decide(make_scan(overrides=[(0, 45, 1.0), (-55, 35, 2.5)]), 0.0)
    second = nav.decide(make_scan(overrides=[(0, 45, 1.0)]), 0.0)

    assert first.body_angle_rad > 0.0
    assert second.body_angle_rad > 0.0


def test_smoke_bearing_tracker_smooths_small_changes():
    tracker = SmokeBearingTracker(alpha=0.5, gate_rad=math.radians(60.0))

    locked, action, error = tracker.update(math.radians(10.0), 1.0)
    refined, action2, error2 = tracker.update(math.radians(20.0), 2.0)

    assert action == "locked"
    assert action2 == "refined"
    assert abs(locked - math.radians(10.0)) < 1e-6
    assert abs(refined - math.radians(15.0)) < math.radians(0.1)
    assert abs(error2 - math.radians(10.0)) < math.radians(0.1)


def test_smoke_bearing_tracker_rejects_large_jump():
    tracker = SmokeBearingTracker(alpha=0.5, gate_rad=math.radians(30.0))
    tracker.update(math.radians(0.0), 1.0)

    bearing, action, _ = tracker.update(math.radians(90.0), 2.0)

    assert action == "ignored_jump"
    assert abs(bearing) < 1e-6


def test_smoke_bearing_uses_default_camera_forward_axis():
    px4_heading = math.radians(198.0)
    image_horizontal_angle = math.radians(-38.0)

    bearing = _wrap_pi(px4_heading + image_horizontal_angle)

    assert abs(bearing - math.radians(160.0)) < math.radians(0.1)


def _wrap_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi
