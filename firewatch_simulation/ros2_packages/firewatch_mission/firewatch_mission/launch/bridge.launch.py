from launch_ros.actions import Node
from launch import LaunchDescription


def generate_launch_description():
    camera_gz_topic = "/world/firewatch/model/x500_gimbal_0/link/camera_link/sensor/camera/image"
    lidar_gz_topic = "/world/firewatch/model/x500_gimbal_0/link/lidar_link/sensor/lidar_2d_v2/scan"
    return LaunchDescription(
        [
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                arguments=[
                    f"{camera_gz_topic}@sensor_msgs/msg/Image[gz.msgs.Image",
                    f"{lidar_gz_topic}@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
                ],
                remappings=[
                    (camera_gz_topic, "/firewatch/camera/image_raw"),
                    (lidar_gz_topic, "/firewatch/lidar/scan"),
                ],
                output="screen",
            )
        ]
    )
