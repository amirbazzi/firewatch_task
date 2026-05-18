import rclpy
from rclpy.parameter import Parameter

from firewatch_mission.mission.mission_manager_node import MissionManagerNode
from firewatch_mission.mission.state_machine import MissionState
from firewatch_mission.msg_like.types import encode_std


def test_fire_search_fallback_keeps_sparse_fire_sightings():
    rclpy.init()
    node = MissionManagerNode()
    try:
        node.set_parameters(
            [
                Parameter(
                    "fire_confirm_window_s",
                    Parameter.Type.DOUBLE,
                    3.0,
                ),
                Parameter(
                    "fire_search_fallback_window_s",
                    Parameter.Type.DOUBLE,
                    30.0,
                ),
                Parameter(
                    "fire_search_fallback_count",
                    Parameter.Type.INTEGER,
                    2,
                ),
            ]
        )

        fake_time_s = 0.0
        node._now_s = lambda: fake_time_s
        node._active_detection_request_id = 1
        node._fire_callback(
            encode_std(
                {
                    "request_id": 1,
                    "valid": True,
                    "age_s": 0.0,
                    "bbox_bottom_y": 10.0,
                    "image_height": 100,
                }
            )
        )

        fake_time_s = 6.0
        node._active_detection_request_id = 2
        node._fire_callback(
            encode_std(
                {
                    "request_id": 2,
                    "valid": True,
                    "age_s": 0.0,
                    "bbox_bottom_y": 10.0,
                    "image_height": 100,
                }
            )
        )

        assert node._fire_seen_times == [6.0]
        assert node._fire_search_seen_times == [0.0, 6.0]
        assert not node._fire_search_fallback_ready()
        node._fire["bbox_bottom_y"] = 80.0
        assert node._fire_search_fallback_ready()
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_waypoint_status_does_not_trigger_terminal_release():
    rclpy.init()
    node = MissionManagerNode()
    try:
        node._state = MissionState.FOLLOW_SMOKE_BEARING
        node._locked_smoke_bearing_rad = 0.0
        node._last_valid_smoke_s = node._now_s()
        node._last_valid_smoke = {"valid": True, "bearing_ned_rad": 0.0}
        node._avoidance_callback(
            encode_std(
                {
                    "active": True,
                    "status": "waypoint_complete",
                    "hold_position": True,
                }
            )
        )

        node._follow_smoke_step()

        assert node._state == MissionState.FOLLOW_SMOKE_BEARING
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_centered_valid_smoke_locks_course_without_second_frame():
    rclpy.init()
    node = MissionManagerNode()
    try:
        fake_time_s = 20.0
        node._now_s = lambda: fake_time_s
        node._state = MissionState.ACQUIRE_SMOKE
        node._vehicle = {
            "valid": True,
            "heading_ned_rad": 1.6,
            "x_ned": 0.0,
            "y_ned": 0.0,
        }
        node._smoke_acquire_target_yaw_rad = 1.6
        node._smoke_acquire_settle_started_s = fake_time_s - 2.0
        node._active_detection_request_id = 4
        node._last_smoke_response_id = 4
        node._last_fire_response_id = 4
        node._smoke = {
            "accepted_candidate": True,
            "valid": True,
            "age_s": 0.0,
            "image_error_x": 0.02,
            "bearing_ned_rad": 1.75,
            "measured_bearing_ned_rad": 1.75,
        }
        node._last_smoke_candidate_s = fake_time_s
        node._last_valid_smoke_s = fake_time_s
        node._smoke_seen_times = [fake_time_s - 0.5, fake_time_s]

        node._acquire_smoke_step()

        assert node._state == MissionState.FOLLOW_SMOKE_BEARING
        assert node._locked_smoke_bearing_rad == 1.6
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_follow_refines_locked_course_from_live_smoke():
    rclpy.init()
    node = MissionManagerNode()
    try:
        node.set_parameters(
            [
                Parameter("smoke_bearing_update_alpha", Parameter.Type.DOUBLE, 0.5),
                Parameter("smoke_bearing_update_gate_deg", Parameter.Type.DOUBLE, 60.0),
            ]
        )
        fake_time_s = 30.0
        node._now_s = lambda: fake_time_s
        node._state = MissionState.FOLLOW_SMOKE_BEARING
        node._vehicle = {"valid": True, "heading_ned_rad": 1.0, "x_ned": 0.0, "y_ned": 0.0}
        node._locked_smoke_bearing_rad = 1.0
        node._locked_course_origin_xy_ned = (0.0, 0.0)
        node._active_detection_request_id = 2
        node._last_smoke_response_id = 2
        node._last_fire_response_id = 2
        node._smoke = {
            "valid": True,
            "accepted_candidate": True,
            "age_s": 0.0,
            "bearing_ned_rad": 1.2,
        }
        node._last_valid_smoke = dict(node._smoke)
        node._last_valid_smoke_s = fake_time_s

        node._follow_smoke_step()

        assert abs(node._locked_smoke_bearing_rad - 1.1) < 1e-9
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_hover_requires_downward_overhead_alignment_before_release():
    rclpy.init()
    node = MissionManagerNode()
    try:
        fake_time_s = 10.0
        node._now_s = lambda: fake_time_s
        node.set_parameters([Parameter("hover_hold_s", Parameter.Type.DOUBLE, 1.0)])
        node._state = MissionState.HOVER_OVER_FIRE
        node._hover_started_s = 8.0
        node._overhead = {"valid": False}

        node._hover_step()

        assert node._state == MissionState.HOVER_OVER_FIRE

        node._overhead = {"valid": True}
        node._hover_step()

        assert node._state == MissionState.RELEASE_PAYLOAD
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_complete_clears_latched_land_request():
    rclpy.init()
    node = MissionManagerNode()
    try:
        land_requests = []
        node._land_pub.publish = lambda msg: land_requests.append(msg)

        node._transition(MissionState.COMPLETE)

        assert land_requests
        assert '"land":false' in land_requests[-1].data
    finally:
        node.destroy_node()
        rclpy.shutdown()
