"""Launch the FireWatch ROS mission graph without the Gazebo sensor bridge."""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    share = get_package_share_directory("firewatch_mission")
    mission_config = os.path.join(share, "config", "mission.yaml")
    detector_config = os.path.join(share, "config", "detector.yaml")
    debug_visualizer = LaunchConfiguration("debug_visualizer")
    simulation_suppression = LaunchConfiguration("simulation_suppression")
    detector_python = os.environ.get(
        "FIREWATCH_DETECTOR_PYTHON",
        "/home/adamhaz/ws_px4_ros2/.venv-firewatch/bin/python",
    )
    detector_prefix = f"{detector_python} " if os.path.exists(detector_python) else ""
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "debug_visualizer",
                default_value="true",
                description="Draw desired-bearing and LiDAR steering arrows in Gazebo.",
            ),
            DeclareLaunchArgument(
                "simulation_suppression",
                default_value="true",
                description="Use the Gazebo payload/contact adapter for simulated suppression.",
            ),
            Node(package="firewatch_mission", executable="firewatch_offboard_commander", output="screen"),
            Node(package="firewatch_mission", executable="firewatch_mission_manager", parameters=[mission_config], output="screen"),
            Node(
                package="firewatch_mission",
                executable="firewatch_detector",
                parameters=[detector_config],
                output="screen",
                prefix=detector_prefix,
            ),
            Node(package="firewatch_mission", executable="firewatch_target_tracker", parameters=[mission_config], output="screen"),
            Node(package="firewatch_mission", executable="firewatch_thermal_tracker", parameters=[mission_config], output="screen"),
            Node(package="firewatch_mission", executable="firewatch_obstacle_avoidance", parameters=[mission_config], output="screen"),
            Node(
                package="firewatch_mission",
                executable="firewatch_gazebo_bearing_visualizer",
                parameters=[mission_config],
                output="screen",
                condition=IfCondition(debug_visualizer),
            ),
            Node(package="firewatch_mission", executable="firewatch_gimbal_controller", parameters=[mission_config], output="screen"),
            Node(
                package="firewatch_mission",
                executable="firewatch_suppression",
                parameters=[mission_config],
                output="screen",
                condition=IfCondition(simulation_suppression),
            ),
        ]
    )
