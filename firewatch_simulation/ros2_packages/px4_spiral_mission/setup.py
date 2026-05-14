from setuptools import find_packages, setup

package_name = "px4_spiral_mission"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="adamhaz",
    maintainer_email="adamhaz@example.com",
    description="PX4 ROS 2 spiral offboard mission",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "spiral_mission = px4_spiral_mission.spiral_mission:main",
            "fire_search_mission = px4_spiral_mission.fire_search_mission:main",
        ],
    },
)
