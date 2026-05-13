#!/usr/bin/env python3

import numpy as np

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32, String
from cv_bridge import CvBridge


class ObstacleAvoidance(Node):
    def __init__(self):
        super().__init__("obstacle_avoidance")

        self.bridge = CvBridge()

        # More reactive for this test
        self.safe_distance = 2.5
        self.clear_distance = 2.8
        self.obstacle_state = False

        # Check central region only, but not too narrow
        self.center_width_ratio = 0.40
        self.center_height_ratio = 0.40

        self.sub_depth = self.create_subscription(
            Image,
            "/depth_camera",
            self.depth_callback,
            10,
        )

        self.pub_obstacle = self.create_publisher(Bool, "/obstacle_detected", 10)
        self.pub_distance = self.create_publisher(Float32, "/obstacle_distance", 10)
        self.pub_direction = self.create_publisher(String, "/avoidance_direction", 10)

        self.get_logger().info("Obstacle avoidance started using /depth_camera")

    def depth_callback(self, msg):
        try:
            depth_image = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="32FC1",
            )
        except Exception as e:
            self.get_logger().error(f"Depth conversion failed: {e}")
            return

        h, w = depth_image.shape

        x1 = int(w * (0.5 - self.center_width_ratio / 2.0))
        x2 = int(w * (0.5 + self.center_width_ratio / 2.0))
        y1 = int(h * (0.5 - self.center_height_ratio / 2.0))
        y2 = int(h * (0.5 + self.center_height_ratio / 2.0))

        center_region = depth_image[y1:y2, x1:x2]

        valid_depths = center_region[
            np.isfinite(center_region)
            & (center_region > 0.2)
            & (center_region < 30.0)
        ]

        if valid_depths.size == 0:
            distance_value = -1.0
            min_distance = -1.0
            mean_distance = -1.0
            obstacle_detected = False
        else:
            min_distance = float(np.min(valid_depths))
            mean_distance = float(np.mean(valid_depths))

            # p10 is stable but still reacts to close objects
            distance_value = float(np.percentile(valid_depths, 10))

            # Hysteresis: prevents True/False flickering
            if self.obstacle_state:
                obstacle_detected = distance_value < self.clear_distance
            else:
                obstacle_detected = distance_value < self.safe_distance

        self.obstacle_state = obstacle_detected

        if obstacle_detected:
            direction = "MOVE_SIDEWAYS"
        else:
            direction = "CLEAR"

        self.pub_obstacle.publish(Bool(data=obstacle_detected))
        self.pub_distance.publish(Float32(data=float(distance_value)))
        self.pub_direction.publish(String(data=direction))

        self.get_logger().info(
            f"Obstacle: {obstacle_detected} | "
            f"Distance_p10: {distance_value:.2f} m | "
            f"Min: {min_distance:.2f} m | "
            f"Mean: {mean_distance:.2f} m | "
            f"Direction: {direction}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = ObstacleAvoidance()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
