import math

from firewatch_mission.navigation.reactive_lidar import LidarNavigatorConfig
from firewatch_mission.navigation.reactive_lidar import LidarReactiveNavigator
from firewatch_mission.navigation.reactive_lidar import LidarScan2D
from firewatch_mission.navigation.reactive_lidar import SmokeBearingTracker


def make_scan_360(default=10.0, overrides=None):
    angle_min = -math.pi
    angle_step = math.radians(2.0)
    count = int((2.0 * math.pi) / angle_step) + 1
    ranges = [default] * count
    for center_deg, width_deg, distance in overrides or []:
        center = math.radians(center_deg)
        width = math.radians(width_deg)
        for index in range(count):
            angle = angle_min + index * angle_step
            if abs(_wrap_pi(angle - center)) <= width / 2.0:
                ranges[index] = distance
    return LidarScan2D(tuple(ranges), angle_min, angle_step, 0.05, 10.0)


def navigator(**overrides):
    config = {
        "grid_resolution_m": 0.25,
        "local_goal_distance_m": 5.0,
        "grid_horizon_m": 8.0,
        "grid_half_width_m": 5.0,
        "vehicle_radius_m": 0.45,
        "clearance_margin_m": 0.35,
        "waypoint_tolerance_m": 0.45,
        "path_lookahead_m": 1.0,
    }
    config.update(overrides)
    return LidarReactiveNavigator(LidarNavigatorConfig(**config))


def test_open_space_plans_straight_to_temporary_goal():
    decision = navigator().decide(make_scan_360(), 0.0)

    assert decision.status == "direct_path_clear"
    assert decision.hold_position is False
    assert abs(decision.body_angle_rad) < math.radians(1.0)
    assert decision.path_body
    assert decision.path_body[-1][0] >= 4.8
    assert abs(decision.path_body[-1][1]) <= 0.25


def test_blocked_direct_goal_routes_to_reachable_side_corridor():
    decision = navigator().decide(make_scan_360(overrides=[(0, 60, 3.0)]), 0.0)

    assert decision.status in ("path_follow", "frontier_path")
    assert decision.hold_position is False
    assert abs(decision.body_angle_rad) > math.radians(30.0)
    assert decision.path_body[-1][0] > 2.0
    assert abs(decision.path_body[-1][1]) > 1.0


def test_gap_wider_than_inflated_footprint_is_used():
    scan = make_scan_360(overrides=[(0, 80, 3.0), (0, 38, 10.0)])

    decision = navigator().decide(scan, 0.0)

    assert decision.status in ("direct_path_clear", "path_follow", "passage_center")
    assert abs(decision.body_angle_rad) <= math.radians(10.0)
    assert decision.path_body[-1][0] >= 4.0


def test_gap_narrower_than_inflated_footprint_is_rejected():
    scan = make_scan_360(overrides=[(0, 90, 3.0), (0, 8, 10.0)])

    decision = navigator().decide(scan, 0.0)

    assert decision.status == "frontier_path"
    assert abs(decision.body_angle_rad) > math.radians(30.0)


def test_bounded_passage_uses_gap_center_not_edge_of_bearing():
    scan = make_scan_360(overrides=[(0, 90, 3.0), (0, 42, 10.0)])

    decision = navigator().decide(scan, math.radians(12.0))

    assert decision.status in ("direct_path_clear", "path_follow", "passage_center")
    assert abs(decision.body_angle_rad) <= math.radians(3.0)
    assert decision.selected_clearance_m >= 4.0


def test_bounded_passage_closest_to_goal_is_selected():
    scan = make_scan_360(
        overrides=[
            (0, 140, 4.0),
            (-35, 32, 10.0),
            (35, 32, 10.0),
        ]
    )

    decision = navigator().decide(scan, math.radians(30.0))

    assert decision.status in ("path_follow", "passage_center")
    assert decision.body_angle_rad > math.radians(10.0)
    assert decision.path_body[-1][1] > 1.0


def test_unreachable_target_selects_forward_frontier_not_hidden_space():
    scan = make_scan_360(default=10.0, overrides=[(0, 90, 2.5)])

    decision = navigator().decide(scan, 0.0)

    assert decision.status in ("path_follow", "frontier_path")
    assert decision.path_body[-1][0] > 0.0
    assert abs(decision.path_body[-1][1]) > 0.5


def test_no_observed_free_space_holds_position():
    decision = navigator().decide(make_scan_360(default=0.2), 0.0)

    assert decision.status == "blocked_hold"
    assert decision.hold_position is True
    assert decision.path_body == ()


def test_smoke_bearing_tracker_rejects_large_jump():
    tracker = SmokeBearingTracker(alpha=0.5, gate_rad=math.radians(30.0))
    tracker.update(0.0, 1.0)

    bearing, action, _ = tracker.update(math.radians(90.0), 2.0)

    assert action == "ignored_jump"
    assert abs(bearing) < 1e-6


def _wrap_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi
