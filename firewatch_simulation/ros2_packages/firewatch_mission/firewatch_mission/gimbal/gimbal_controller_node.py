from __future__ import annotations

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from firewatch_mission.msg_like.types import decode_std
from gz.msgs10 import double_pb2
from gz.transport13 import Node as GzNode


class GimbalControllerNode(Node):
    """Translate mission camera modes into Gazebo gimbal pitch commands."""

    def __init__(self) -> None:
        super().__init__("firewatch_gimbal_controller")
        self.declare_parameter("pitch_topic", "/model/x500_gimbal_0/command/gimbal_pitch")
        self.declare_parameter("search_smoke_pitch_rad", 0.0)
        self.declare_parameter("track_smoke_pitch_rad", 0.0)
        self.declare_parameter("follow_smoke_pitch_rad", 0.65)
        self.declare_parameter("track_fire_pitch_rad", 0.65)
        self.declare_parameter("look_down_pitch_rad", 1.5708)
        self.declare_parameter("command_hz", 5.0)

        self._mode = "SEARCH_SMOKE"
        self._gz_node = GzNode()
        self._pitch_pub = self._gz_node.advertise(
            str(self.get_parameter("pitch_topic").value),
            double_pb2.Double,
        )
        self.create_subscription(String, "/firewatch/gimbal/request", self._request_callback, 10)
        self.create_timer(1.0 / max(1.0, float(self.get_parameter("command_hz").value)), self._publish_pitch)
        self.get_logger().info(
            "Gimbal controller ready: "
            f"pitch_topic={self.get_parameter('pitch_topic').value}"
        )

    def _request_callback(self, msg: String) -> None:
        data = decode_std(msg)
        mode = str(data.get("mode", self._mode))
        if mode != self._mode:
            self._mode = mode
            self.get_logger().info(f"Gimbal mode: {self._mode}")
        self._publish_pitch()

    def _publish_pitch(self) -> None:
        pitch = self._mode_pitch(self._mode)
        msg = double_pb2.Double()
        msg.data = pitch
        self._pitch_pub.publish(msg)

    def _mode_pitch(self, mode: str) -> float:
        key = mode.upper()
        if key == "LOOK_DOWN":
            return float(self.get_parameter("look_down_pitch_rad").value)
        if key == "TRACK_FIRE":
            return float(self.get_parameter("track_fire_pitch_rad").value)
        if key == "FOLLOW_SMOKE":
            return float(self.get_parameter("follow_smoke_pitch_rad").value)
        if key == "TRACK_SMOKE":
            return float(self.get_parameter("track_smoke_pitch_rad").value)
        return float(self.get_parameter("search_smoke_pitch_rad").value)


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
