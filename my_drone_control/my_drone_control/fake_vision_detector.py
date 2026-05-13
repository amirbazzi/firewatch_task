import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool


class FakeVisionDetector(Node):
    def __init__(self):
        super().__init__("fake_vision_detector")

        self.publisher = self.create_publisher(
            Bool,
            "/brick_roof_detected",
            10
        )

        self.start_time = time.time()
        self.timer = self.create_timer(0.5, self.timer_callback)

        self.get_logger().info("Fake vision detector started")

    def timer_callback(self):
        msg = Bool()

        elapsed = time.time() - self.start_time

        if elapsed > 8.0:
            msg.data = True
            self.get_logger().info("Brick roof detected: TRUE")
        else:
            msg.data = False
            self.get_logger().info("Brick roof detected: FALSE")

        self.publisher.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = FakeVisionDetector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
