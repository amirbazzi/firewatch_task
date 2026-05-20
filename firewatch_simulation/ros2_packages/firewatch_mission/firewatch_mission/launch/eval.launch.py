"""Evaluation launch profile with simulator-only helpers disabled by default."""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    share = get_package_share_directory("firewatch_mission")
    debug_visualizer = LaunchConfiguration("debug_visualizer")
    simulation_suppression = LaunchConfiguration("simulation_suppression")
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "debug_visualizer",
                default_value="false",
                description="Draw desired-bearing and LiDAR steering arrows in Gazebo.",
            ),
            DeclareLaunchArgument(
                "simulation_suppression",
                default_value="false",
                description="Use the Gazebo payload/contact adapter for simulated suppression.",
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(share, "launch", "firewatch.launch.py")),
                launch_arguments={
                    "debug_visualizer": debug_visualizer,
                    "simulation_suppression": simulation_suppression,
                }.items(),
            )
        ]
    )
