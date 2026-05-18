import math

import rclpy
from rclpy.parameter import Parameter
from sensor_msgs.msg import LaserScan

from firewatch_mission.msg_like.types import decode_std
from firewatch_mission.msg_like.types import encode_std
from firewatch_mission.navigation.obstacle_avoidance_node import ObstacleAvoidanceNode


def scan_msg(default=10.0):
    msg = LaserScan()
    msg.angle_min = -math.pi
    msg.angle_increment = math.radians(5.0)
    msg.range_min = 0.05
    msg.range_max = 10.0
    count = int((2.0 * math.pi) / msg.angle_increment) + 1
    msg.ranges = [default] * count
    return msg


def make_node():
    rclpy.init()
    node = ObstacleAvoidanceNode()
    node.set_parameters(
        [
            Parameter("plan_hold_s", Parameter.Type.DOUBLE, 0.5),
            Parameter("path_follow_speed_m_s", Parameter.Type.DOUBLE, 0.6),
            Parameter("local_goal_distance_m", Parameter.Type.DOUBLE, 5.0),
            Parameter("grid_resolution_m", Parameter.Type.DOUBLE, 0.25),
            Parameter("grid_horizon_m", Parameter.Type.DOUBLE, 8.0),
            Parameter("grid_half_width_m", Parameter.Type.DOUBLE, 5.0),
        ]
    )
    return node


def test_valid_bearing_holds_before_planning_then_executes_path():
    node = make_node()
    try:
        fake_time = 10.0
        node._now_s = lambda: fake_time
        velocities = []
        statuses = []
        node._velocity_pub.publish = lambda msg: velocities.append(decode_std(msg))
        node._status_pub.publish = lambda msg: statuses.append(decode_std(msg))
        node._scan_callback(scan_msg())
        node._vehicle_state_callback(
            encode_std({"valid": True, "x_ned": 0.0, "y_ned": 0.0, "heading_ned_rad": 0.0})
        )
        node._bearing_callback(
            encode_std(
                {
                    "valid": True,
                    "bearing_ned_rad": 0.0,
                    "speed_m_s": 0.9,
                    "altitude_m": 4.75,
                }
            )
        )

        node._timer_callback()
        assert statuses[-1]["status"] == "planning_hold"
        assert velocities[-1]["velocity"] == [0.0, 0.0, 0.0]

        fake_time = 11.0
        node._timer_callback()
        assert statuses[-1]["status"] in ("direct_path_clear", "frontier_path")
        assert velocities[-1]["velocity"][0] > 0.0
        assert abs(velocities[-1]["velocity"][1]) < 1e-6
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_invalid_bearing_resets_planner_to_idle():
    node = make_node()
    try:
        node._phase = "execute_plan"
        node._plan_waypoints_ned = [(1.0, 0.0)]
        node._bearing_callback(encode_std({"valid": False}))

        assert node._phase == "idle"
        assert node._plan_waypoints_ned == []
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_course_line_correction_does_not_override_lidar_path_planning():
    node = make_node()
    try:
        node._vehicle_state_callback(
            encode_std({"valid": True, "x_ned": 3.0, "y_ned": 0.0, "heading_ned_rad": math.pi / 2.0})
        )
        node._bearing_callback(
            encode_std(
                {
                    "valid": True,
                    "bearing_ned_rad": math.pi / 2.0,
                    "origin_x_ned": 0.0,
                    "origin_y_ned": 0.0,
                }
            )
        )

        corrected = node._course_corrected_bearing(math.pi / 2.0)
        assert corrected == math.pi / 2.0

        node._vehicle_state_callback(
            encode_std({"valid": True, "x_ned": -3.0, "y_ned": 0.0, "heading_ned_rad": math.pi / 2.0})
        )
        corrected = node._course_corrected_bearing(math.pi / 2.0)
        assert corrected == math.pi / 2.0
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_passage_center_execution_is_not_replanned_by_course_correction():
    node = make_node()
    try:
        node._phase = "execute_plan"
        node._plan_bearing_ned = 0.0
        node._plan_decision = type("Decision", (), {"status": "passage_center"})()
        assert not node._should_start_planning(math.radians(80.0))
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_path_follower_projects_onto_path_instead_of_chasing_missed_waypoint():
    node = make_node()
    try:
        node._plan_origin_xy_ned = (0.0, 0.0)
        node._plan_waypoints_ned = [(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)]
        node._plan_index = 0
        node._vehicle_state_callback(
            encode_std({"valid": True, "x_ned": 1.4, "y_ned": 0.7, "heading_ned_rad": 0.0})
        )

        target = node._path_follow_target()

        assert target is not None
        assert target[0] > 1.4
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_plan_score_favors_dominant_source_progress_over_original_ray_drift():
    node = make_node()
    try:
        locked_bearing = math.radians(110.0)
        node._vehicle_state_callback(
            encode_std({"valid": True, "x_ned": -10.0, "y_ned": 7.0, "heading_ned_rad": locked_bearing})
        )

        along_original_ray = node._score_plan_endpoint(
            (-28.0, 8.5),
            locked_bearing,
            locked_bearing,
            locked_bearing,
        )
        toward_next_corridor = node._score_plan_endpoint(
            (5.0, 11.0),
            locked_bearing,
            math.pi / 2.0,
            locked_bearing,
        )

        assert along_original_ray is not None
        assert toward_next_corridor is not None
        assert toward_next_corridor > along_original_ray
    finally:
        node.destroy_node()
        rclpy.shutdown()
