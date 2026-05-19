from glob import glob
import os

from setuptools import find_packages, setup

package_name = "firewatch_mission"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("firewatch_mission/config/*.yaml")),
        (os.path.join("share", package_name, "launch"), glob("firewatch_mission/launch/*.py")),
        (
            os.path.join("share", package_name, "simulation"),
            glob("firewatch_mission/simulation/*.yaml"),
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="haz-ad",
    maintainer_email="haz-ad@users.noreply.github.com",
    description="Modular PX4/Gazebo/ROS 2 FireWatch mission stack.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "firewatch_offboard_commander = firewatch_mission.px4.offboard_commander_node:main",
            "firewatch_detector = firewatch_mission.perception.detector_node:main",
            "firewatch_target_tracker = firewatch_mission.perception.target_tracker_node:main",
            "firewatch_thermal_tracker = firewatch_mission.perception.thermal_tracker_node:main",
            "firewatch_obstacle_avoidance = firewatch_mission.navigation.obstacle_avoidance_node:main",
            "firewatch_gimbal_controller = firewatch_mission.gimbal.gimbal_controller_node:main",
            "firewatch_mission_manager = firewatch_mission.mission.mission_manager_node:main",
            "firewatch_suppression = firewatch_mission.simulation.suppression_node:main",
            "firewatch_gazebo_sensor_bridge = firewatch_mission.simulation.gazebo_sensor_bridge_node:main",
            "firewatch_gazebo_bearing_visualizer = firewatch_mission.simulation.bearing_visualizer_node:main",
        ],
    },
)
