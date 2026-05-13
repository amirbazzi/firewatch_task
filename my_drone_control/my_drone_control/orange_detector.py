#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from std_msgs.msg import Bool

from cv_bridge import CvBridge
import cv2
import numpy as np


class OrangeDetector(Node):
    def __init__(self):
        super().__init__('orange_detector')

        self.bridge = CvBridge()

        # Subscribe to camera image topic
        self.image_sub = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )

        # Publish detection result
        self.detection_pub = self.create_publisher(
            Bool,
            '/brick_roof_detected',
            10
        )

        self.get_logger().info("Orange detector started. Waiting for camera images...")

    def image_callback(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"Failed to convert image: {e}")
            return

        # Convert BGR image to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Orange color range in HSV
        lower_orange = np.array([5, 100, 100])
        upper_orange = np.array([25, 255, 255])

        # Create mask for orange pixels
        mask = cv2.inRange(hsv, lower_orange, upper_orange)

        # Clean noise
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)

        # Count orange pixels
        orange_pixels = cv2.countNonZero(mask)

        # Detection threshold
        detected = orange_pixels > 850

        detection_msg = Bool()
        detection_msg.data = detected
        self.detection_pub.publish(detection_msg)

        if detected:
            self.get_logger().info(f"ORANGE DETECTED | pixels={orange_pixels}")
        else:
            self.get_logger().info(f"No orange detected | pixels={orange_pixels}")


def main(args=None):
    rclpy.init(args=args)
    node = OrangeDetector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
