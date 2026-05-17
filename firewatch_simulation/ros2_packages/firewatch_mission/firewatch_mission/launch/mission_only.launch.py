from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

import os


def generate_launch_description():
    share = get_package_share_directory("firewatch_mission")
    mission_config = os.path.join(share, "config", "mission.yaml")
    detector_config = os.path.join(share, "config", "detector.yaml")
    return LaunchDescription(
        [
            Node(package="firewatch_mission", executable="firewatch_offboard_commander", output="screen"),
            Node(package="firewatch_mission", executable="firewatch_detector", parameters=[detector_config], output="screen"),
            Node(package="firewatch_mission", executable="firewatch_target_tracker", parameters=[mission_config], output="screen"),
            Node(package="firewatch_mission", executable="firewatch_obstacle_avoidance", parameters=[mission_config], output="screen"),
            Node(package="firewatch_mission", executable="firewatch_gimbal_controller", output="screen"),
            Node(package="firewatch_mission", executable="firewatch_suppression", parameters=[mission_config], output="screen"),
            Node(package="firewatch_mission", executable="firewatch_mission_manager", parameters=[mission_config], output="screen"),
        ]
    )
