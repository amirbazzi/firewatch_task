"""Simulated payload release and fire-contact verification node."""

from __future__ import annotations

import itertools

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from firewatch_mission.common.frames import ned_position_to_enu
from firewatch_mission.common.frames import ned_yaw_to_enu
from firewatch_mission.msg_like.types import PayloadStatus
from firewatch_mission.msg_like.types import decode_std
from firewatch_mission.msg_like.types import encode_std
from firewatch_mission.simulation.gazebo_services import GazeboSuppressionAdapter


class SuppressionNode(Node):
    """Spawn a simulated payload and publish contact/cooldown status."""

    def __init__(self) -> None:
        super().__init__("firewatch_suppression")
        self.declare_parameter("world_name", "firewatch")
        self.declare_parameter("fire_model_name", "firewatch_fire")
        self.declare_parameter("payload_sphere_radius_m", 0.35)
        self.declare_parameter("payload_sphere_mass_kg", 0.6)
        self.declare_parameter("payload_drop_offset_m", 0.65)
        self.declare_parameter("payload_powder_burst_length_m", 5.0)
        self.declare_parameter("payload_powder_burst_lateral_spread_m", 0.75)
        self.declare_parameter("suppressed_fire_world_x", 18.0)
        self.declare_parameter("suppressed_fire_world_y", 0.0)
        self.declare_parameter("suppressed_fire_world_z", 0.0)
        self.declare_parameter("verify_timeout_s", 8.0)

        self._adapter = GazeboSuppressionAdapter(
            self.get_logger(),
            world_name=str(self.get_parameter("world_name").value),
            fire_model_name=str(self.get_parameter("fire_model_name").value),
            suppressed_fire_pose=(
                float(self.get_parameter("suppressed_fire_world_x").value),
                float(self.get_parameter("suppressed_fire_world_y").value),
                float(self.get_parameter("suppressed_fire_world_z").value),
            ),
        )
        self._attempts = 0
        self._state = "idle"
        self._release_started_s = -1.0
        self._name_counter = itertools.count(1)
        self._status_pub = self.create_publisher(String, "/firewatch/payload/status", 10)
        self.create_subscription(String, "/firewatch/payload/release_request", self._release_callback, 10)
        self.create_timer(0.2, self._timer_callback)
        self.get_logger().info("Simulation suppression node ready.")

    def _release_callback(self, msg: String) -> None:
        data = decode_std(msg)
        if not bool(data.get("release", False)) or self._state in ("released", "waiting_contact", "cooling", "success"):
            return
        self._attempts += 1
        name = f"firewatch_payload_{next(self._name_counter)}"
        world_x, world_y, world_z = ned_position_to_enu(
            float(data.get("x_ned", 0.0)),
            float(data.get("y_ned", 0.0)),
            float(data.get("z_ned", -5.0)),
        )
        world_z -= float(self.get_parameter("payload_drop_offset_m").value)
        ok = self._adapter.spawn_payload_sphere(
            name=name,
            world_x=world_x,
            world_y=world_y,
            world_z=world_z,
            radius_m=float(self.get_parameter("payload_sphere_radius_m").value),
            mass_kg=float(self.get_parameter("payload_sphere_mass_kg").value),
            burst_bearing_rad=ned_yaw_to_enu(float(data.get("burst_bearing_rad", 0.0))),
            burst_length_m=float(self.get_parameter("payload_powder_burst_length_m").value),
            burst_lateral_spread_m=float(self.get_parameter("payload_powder_burst_lateral_spread_m").value),
        )
        self._release_started_s = self._now_s()
        self._state = "waiting_contact" if ok else "failed"
        self._publish_status(False, "payload spawned" if ok else "payload spawn failed")

    def _timer_callback(self) -> None:
        if self._state == "waiting_contact":
            self._adapter.poll_contact_subscription()
            hit, position = self._adapter.contact_result()
            if hit:
                self._adapter.mark_fire_suppressed_blue(position)
                self._state = "cooling"
                self._publish_status(False, "payload contacted fire body; waiting for thermal cooldown")
                return
            if self._now_s() - self._release_started_s > float(self.get_parameter("verify_timeout_s").value):
                self._state = "failed"
                self._publish_status(False, "contact verification timed out")
                return
        self._publish_status(self._state == "success", self._state)

    def _publish_status(self, success: bool, detail: str) -> None:
        self._status_pub.publish(
            encode_std(PayloadStatus(state=self._state, success=success, attempts=self._attempts, detail=detail))
        )

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SuppressionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
