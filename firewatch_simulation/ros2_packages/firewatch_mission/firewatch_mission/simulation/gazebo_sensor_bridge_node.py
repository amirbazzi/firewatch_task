from __future__ import annotations

import math
from time import perf_counter

from gz.msgs10 import image_pb2
from gz.msgs10 import laserscan_pb2
from gz.transport13 import Node as GzNode
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image
from sensor_msgs.msg import LaserScan


class GazeboSensorBridgeNode(Node):
    """Minimal Gazebo Transport to ROS bridge for FireWatch camera and LiDAR.

    This is a simulation adapter. It keeps Gazebo Transport subscriptions out of
    the detector, tracker, navigation, and mission nodes.
    """

    def __init__(self) -> None:
        super().__init__("firewatch_gazebo_sensor_bridge")
        self.declare_parameter("image_topic", "auto")
        self.declare_parameter("lidar_topic", "auto")
        self.declare_parameter("camera_frame_id", "firewatch_camera")
        self.declare_parameter("lidar_frame_id", "firewatch_lidar")

        self._gz_node = GzNode()
        self._image_topic: str | None = None
        self._lidar_topic: str | None = None
        self._last_scan_s = 0.0
        self._last_warn_s = 0.0
        self._image_pub = self.create_publisher(Image, "/firewatch/camera/image_raw", 2)
        self._lidar_pub = self.create_publisher(LaserScan, "/firewatch/lidar/scan", 5)
        self.create_timer(1.0, self._poll_subscriptions)
        self.get_logger().info("Gazebo sensor bridge ready.")

    def _poll_subscriptions(self) -> None:
        now_s = perf_counter()
        if now_s - self._last_scan_s < 0.8:
            return
        self._last_scan_s = now_s
        topics = self._gz_node.topic_list()
        if self._image_topic is None:
            topic = self._select_image_topic(topics)
            if topic and self._gz_node.subscribe(image_pb2.Image, topic, self._image_callback):
                self._image_topic = topic
                self.get_logger().info(f"Bridging Gazebo camera topic: {topic}")
        if self._lidar_topic is None:
            topic = self._select_lidar_topic(topics)
            if topic and self._gz_node.subscribe(laserscan_pb2.LaserScan, topic, self._scan_callback):
                self._lidar_topic = topic
                self.get_logger().info(f"Bridging Gazebo lidar topic: {topic}")
        if (self._image_topic is None or self._lidar_topic is None) and now_s - self._last_warn_s > 5.0:
            self._last_warn_s = now_s
            self.get_logger().warning("Waiting for Gazebo camera/lidar topics to appear.")

    def _select_image_topic(self, topics: list[str]) -> str | None:
        preferred = str(self.get_parameter("image_topic").value)
        if preferred != "auto":
            return preferred if preferred in topics else None
        image_topics = [topic for topic in topics if topic.endswith("/image") and "/sensor/" in topic]
        matches = [
            topic for topic in image_topics
            if "x500_gimbal" in topic or "camera_link" in topic or "x500_mono_cam" in topic
        ]
        return sorted(matches or image_topics)[0] if image_topics else None

    def _select_lidar_topic(self, topics: list[str]) -> str | None:
        preferred = str(self.get_parameter("lidar_topic").value)
        if preferred != "auto":
            return preferred if preferred in topics else None
        scan_topics = [topic for topic in topics if topic.endswith("/scan") and "/sensor/" in topic]
        matches = [
            topic for topic in scan_topics
            if "x500_gimbal" in topic and "lidar_2d_v2" in topic
        ]
        if not matches:
            matches = [topic for topic in scan_topics if "lidar_2d_v2" in topic or "/lidar" in topic]
        return sorted(matches or scan_topics)[0] if scan_topics else None

    def _image_callback(self, msg: image_pb2.Image) -> None:
        ros_msg = self._convert_image(msg)
        if ros_msg is not None:
            self._image_pub.publish(ros_msg)

    def _convert_image(self, msg: image_pb2.Image) -> Image | None:
        height = int(msg.height)
        width = int(msg.width)
        if height <= 0 or width <= 0:
            return None
        fmt = int(msg.pixel_format_type)
        if fmt == image_pb2.RGB_INT8:
            encoding, channels = "rgb8", 3
        elif fmt == image_pb2.BGR_INT8:
            encoding, channels = "bgr8", 3
        elif fmt == image_pb2.RGBA_INT8:
            encoding, channels = "rgba8", 4
        elif fmt == image_pb2.BGRA_INT8:
            encoding, channels = "bgra8", 4
        elif fmt == image_pb2.L_INT8:
            encoding, channels = "mono8", 1
        else:
            self.get_logger().warning(f"Unsupported Gazebo image pixel format: {fmt}")
            return None
        step = int(msg.step) if int(msg.step) > 0 else width * channels
        ros_msg = Image()
        ros_msg.header.stamp = self.get_clock().now().to_msg()
        ros_msg.header.frame_id = str(self.get_parameter("camera_frame_id").value)
        ros_msg.height = height
        ros_msg.width = width
        ros_msg.encoding = encoding
        ros_msg.is_bigendian = 0
        ros_msg.step = step
        ros_msg.data = bytes(msg.data)
        return ros_msg

    def _scan_callback(self, msg: laserscan_pb2.LaserScan) -> None:
        if not msg.ranges:
            return
        angle_step = float(msg.angle_step)
        if not math.isfinite(angle_step) or abs(angle_step) < 1e-6:
            return
        ros_msg = LaserScan()
        ros_msg.header.stamp = self.get_clock().now().to_msg()
        ros_msg.header.frame_id = str(self.get_parameter("lidar_frame_id").value)
        ros_msg.angle_min = float(msg.angle_min)
        ros_msg.angle_max = float(msg.angle_min + angle_step * (len(msg.ranges) - 1))
        ros_msg.angle_increment = angle_step
        ros_msg.time_increment = 0.0
        ros_msg.scan_time = 0.0
        ros_msg.range_min = float(msg.range_min)
        ros_msg.range_max = float(msg.range_max)
        ros_msg.ranges = [float(value) for value in msg.ranges]
        ros_msg.intensities = []
        self._lidar_pub.publish(ros_msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GazeboSensorBridgeNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
