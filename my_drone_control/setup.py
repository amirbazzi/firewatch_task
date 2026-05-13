from setuptools import find_packages, setup

package_name = 'my_drone_control'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='amirtec',
    maintainer_email='amirtec@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
    'console_scripts': [
        'reactive_mission = my_drone_control.reactive_mission:main',
        'orange_detector = my_drone_control.orange_detector:main',
        'fire_detector = my_drone_control.fire_detector:main',
        'extinguisher = my_drone_control.extinguisher:main',
	'fire_mission = my_drone_control.fire_mission:main',
	'stability_test = my_drone_control.stability_test:main',
	'obstacle_avoidance = my_drone_control.obstacle_avoidance:main',
	'avoidance_test = my_drone_control.avoidance_test:main',
],
},
)
