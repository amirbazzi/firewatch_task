from __future__ import annotations

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from firewatch_mission.msg_like.types import decode_std


class GimbalControllerNode(Node):
    """Gimbal mode adapter.

    The current x500_gimbal model uses fixed camera joints, so this node keeps
    the mission interface realistic without pretending to move a nonexistent
    actuator. If the SDF model later exposes Gazebo or PX4 gimbal commands,
    only this adapter should change.
    """

    def __init__(self) -> None:
        super().__init__("firewatch_gimbal_controller")
        self._mode = "SEARCH_SMOKE"
        self.create_subscription(String, "/firewatch/gimbal/request", self._request_callback, 10)
        self.get_logger().info("Gimbal controller ready in fixed-camera adapter mode.")

    def _request_callback(self, msg: String) -> None:
        data = decode_std(msg)
        mode = str(data.get("mode", self._mode))
        if mode != self._mode:
            self._mode = mode
            self.get_logger().info(f"Gimbal mode: {self._mode}")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GimbalControllerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
