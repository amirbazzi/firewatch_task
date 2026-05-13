#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32
from geometry_msgs.msg import Point

from cv_bridge import CvBridge

from firewatch_yolo.model import FireDetector


class FireDetectorNode(Node):
    def __init__(self):
        super().__init__("fire_detector")

        self.bridge = CvBridge()

        # Run YOLO less frequently to reduce CPU load and stabilize Gazebo/PX4
        self.frame_counter = 0
        self.process_every_n_frames = 10

        # Lower confidence because model detected asset fire/smoke around 0.30–0.35
        self.detector = FireDetector(
            confidence=0.20,
            iou=0.45,
            image_size=640,
            device="cpu",
        )

        self.image_sub = self.create_subscription(
            Image,
            "/camera/image_raw",
            self.image_callback,
            10,
        )

        self.fire_detected_pub = self.create_publisher(Bool, "/fire_detected", 10)
        self.fire_center_pub = self.create_publisher(Point, "/fire_center", 10)
        self.fire_area_pub = self.create_publisher(Float32, "/fire_area", 10)
        self.fire_confidence_pub = self.create_publisher(Float32, "/fire_confidence", 10)

        self.get_logger().info("FireWatch YOLO detector started.")
        self.get_logger().info(f"Using model: {self.detector.model_path}")
        self.get_logger().info(f"Device: {self.detector.device}")
        self.get_logger().info(
            f"Processing every {self.process_every_n_frames} camera frames."
        )

    def image_callback(self, msg):
        self.frame_counter += 1

        if self.frame_counter % self.process_every_n_frames != 0:
            return

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().error(f"Image conversion failed: {e}")
            return

        h, w = frame.shape[:2]

        try:
            prediction = self.detector.predict(frame)
        except Exception as e:
            self.get_logger().error(f"YOLO inference failed: {e}")
            return

        best_detection = None
        best_score = 0.0

        for detection in prediction.detections:
            label = detection.label.lower()

            is_relevant = (
                "fire" in label
                or "flame" in label
                or "smoke" in label
            )

            if not is_relevant:
                continue

            x1, y1, x2, y2 = detection.xyxy
            area = max(0, x2 - x1) * max(0, y2 - y1)
            score = detection.confidence * area

            if score > best_score:
                best_score = score
                best_detection = detection

        detected_msg = Bool()

        if best_detection is None:
            detected_msg.data = False
            self.fire_detected_pub.publish(detected_msg)

            self.get_logger().info(
                f"No fire/smoke detected | raw detections={len(prediction.detections)}"
            )
            return

        x1, y1, x2, y2 = best_detection.xyxy

        center_x = float((x1 + x2) / 2.0)
        center_y = float((y1 + y2) / 2.0)
        area = float((x2 - x1) * (y2 - y1))
        confidence = float(best_detection.confidence)

        detected_msg.data = True
        self.fire_detected_pub.publish(detected_msg)

        center_msg = Point()
        center_msg.x = center_x
        center_msg.y = center_y
        center_msg.z = 0.0
        self.fire_center_pub.publish(center_msg)

        area_msg = Float32()
        area_msg.data = area
        self.fire_area_pub.publish(area_msg)

        confidence_msg = Float32()
        confidence_msg.data = confidence
        self.fire_confidence_pub.publish(confidence_msg)

        error_x = center_x - (w / 2.0)
        error_y = center_y - (h / 2.0)

        self.get_logger().info(
            f"FIRE/SMOKE DETECTED | label={best_detection.label} | "
            f"conf={confidence:.2f} | center=({center_x:.1f}, {center_y:.1f}) | "
            f"error=({error_x:.1f}, {error_y:.1f}) | area={area:.0f}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = FireDetectorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
