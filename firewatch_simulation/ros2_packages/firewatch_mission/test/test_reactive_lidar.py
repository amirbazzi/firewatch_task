import math

from firewatch_mission.navigation.reactive_lidar import LidarNavigatorConfig
from firewatch_mission.navigation.reactive_lidar import LidarReactiveNavigator
from firewatch_mission.navigation.reactive_lidar import LidarScan2D
from firewatch_mission.navigation.reactive_lidar import SmokeBearingTracker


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
    return LidarScan2D(tuple(ranges), angle_min, angle_step, 0.05, 10.0)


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
    assert decision.hold_position is False
    assert abs(decision.body_angle_rad) < math.radians(1.0)


def test_front_blocked_selects_clear_side():
    decision = navigator().decide(make_scan(overrides=[(0, 45, 1.0), (-55, 35, 1.0)]), 0.0)

    assert decision.status == "avoid"
    assert decision.hold_position is False
    assert decision.body_angle_rad > math.radians(10.0)


def test_no_safe_sector_holds_position():
    decision = navigator().decide(make_scan(default=1.0), 0.0)

    assert decision.status == "hold_no_safe_sector"
    assert decision.hold_position is True


def test_smoke_bearing_tracker_rejects_large_jump():
    tracker = SmokeBearingTracker(alpha=0.5, gate_rad=math.radians(30.0))
    tracker.update(0.0, 1.0)

    bearing, action, _ = tracker.update(math.radians(90.0), 2.0)

    assert action == "ignored_jump"
    assert abs(bearing) < 1e-6


def _wrap_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi
