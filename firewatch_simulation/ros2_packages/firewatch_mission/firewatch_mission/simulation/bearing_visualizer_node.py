from __future__ import annotations

import base64
import math
import os
import subprocess
import sys

from gz.msgs10 import boolean_pb2
from gz.msgs10 import entity_factory_pb2
from gz.msgs10 import pose_pb2
from gz.transport13 import Node as GzNode
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from firewatch_mission.common.frames import ned_yaw_to_enu
from firewatch_mission.common.frames import wrap_pi
from firewatch_mission.msg_like.types import decode_std


class GazeboBearingVisualizerNode(Node):
    def __init__(self) -> None:
        super().__init__("firewatch_gazebo_bearing_visualizer")
        self.declare_parameter("world_name", "firewatch")
        self.declare_parameter("enabled", True)
        self.declare_parameter("update_hz", 4.0)
        self.declare_parameter("visual_z_offset_m", 0.6)
        self.declare_parameter("locked_arrow_length_m", 12.0)
        self.declare_parameter("lidar_arrow_length_m", 8.0)
        self.declare_parameter("arrow_radius_m", 0.08)
        self.declare_parameter("lidar_positive_angle_is_left", True)

        self._world_name = str(self.get_parameter("world_name").value)
        self._gz = GzNode()
        self._vehicle: dict | None = None
        self._bearing: dict | None = None
        self._avoidance: dict | None = None
        self._locked_spawned = False
        self._lidar_spawned = False
        self._spawn_warned = False

        self.create_subscription(String, "/firewatch/vehicle/state", self._vehicle_callback, 10)
        self.create_subscription(String, "/firewatch/nav/desired_bearing", self._bearing_callback, 10)
        self.create_subscription(String, "/firewatch/nav/avoidance_status", self._avoidance_callback, 10)
        self.create_timer(1.0 / max(1.0, float(self.get_parameter("update_hz").value)), self._timer_callback)
        self.get_logger().info("Gazebo bearing visualizer ready.")

    def _vehicle_callback(self, msg: String) -> None:
        data = decode_std(msg)
        self._vehicle = data if bool(data.get("valid", False)) else None

    def _bearing_callback(self, msg: String) -> None:
        data = decode_std(msg)
        self._bearing = data if bool(data.get("valid", False)) else None

    def _avoidance_callback(self, msg: String) -> None:
        data = decode_std(msg)
        self._avoidance = data if bool(data.get("active", False)) else None

    def _timer_callback(self) -> None:
        if not bool(self.get_parameter("enabled").value):
            return
        if self._vehicle is None:
            return

        x_ned = float(self._vehicle.get("x_ned", 0.0))
        y_ned = float(self._vehicle.get("y_ned", 0.0))
        z_up = -float(self._vehicle.get("z_ned", 0.0)) + float(self.get_parameter("visual_z_offset_m").value)
        x_enu = y_ned
        y_enu = x_ned

        if self._bearing is not None:
            if not self._locked_spawned:
                self._locked_spawned = self._spawn_arrow(
                    name="firewatch_locked_bearing_vector",
                    length_m=max(1.0, float(self.get_parameter("locked_arrow_length_m").value)),
                    radius_m=max(0.02, float(self.get_parameter("arrow_radius_m").value)),
                    rgba=(0.05, 1.0, 0.12, 0.78),
                )
                if not self._locked_spawned:
                    return
            bearing_ned = float(self._bearing.get("bearing_ned_rad", 0.0))
            self._set_model_pose("firewatch_locked_bearing_vector", x_enu, y_enu, z_up, ned_yaw_to_enu(bearing_ned))

        if self._avoidance is not None and not bool(self._avoidance.get("hold_position", False)):
            if not self._lidar_spawned:
                self._lidar_spawned = self._spawn_arrow(
                    name="firewatch_lidar_opening_vector",
                    length_m=max(1.0, float(self.get_parameter("lidar_arrow_length_m").value)),
                    radius_m=max(0.02, float(self.get_parameter("arrow_radius_m").value)),
                    rgba=(0.0, 0.48, 1.0, 0.78),
                )
                if not self._lidar_spawned:
                    return
            body_angle = float(self._avoidance.get("body_angle_rad", 0.0))
            heading = float(self._vehicle.get("heading_ned_rad", 0.0))
            positive_left = bool(self.get_parameter("lidar_positive_angle_is_left").value)
            steering_ned = wrap_pi(heading - body_angle if positive_left else heading + body_angle)
            self._set_model_pose("firewatch_lidar_opening_vector", x_enu, y_enu, z_up + 0.18, ned_yaw_to_enu(steering_ned))

    def _spawn_arrow(self, *, name: str, length_m: float, radius_m: float, rgba: tuple[float, float, float, float]) -> bool:
        red, green, blue, alpha = rgba
        shaft_length = max(0.5, length_m * 0.82)
        head_length = max(0.35, length_m * 0.18)
        shaft_center_x = shaft_length / 2.0
        head_center_x = shaft_length + head_length / 2.0
        sdf = f"""<?xml version="1.0" ?>
<sdf version="1.9">
  <model name="{name}">
    <static>true</static>
    <link name="arrow_link">
      <visual name="shaft">
        <pose>{shaft_center_x:.4f} 0 0 0 1.5708 0</pose>
        <geometry><cylinder><radius>{radius_m:.4f}</radius><length>{shaft_length:.4f}</length></cylinder></geometry>
        <material><ambient>{red:.3f} {green:.3f} {blue:.3f} {alpha:.3f}</ambient><diffuse>{red:.3f} {green:.3f} {blue:.3f} {alpha:.3f}</diffuse><emissive>{red * 0.25:.3f} {green * 0.25:.3f} {blue * 0.25:.3f} 1</emissive></material>
      </visual>
      <visual name="head">
        <pose>{head_center_x:.4f} 0 0 0 1.5708 0</pose>
        <geometry><cone><radius>{radius_m * 2.6:.4f}</radius><length>{head_length:.4f}</length></cone></geometry>
        <material><ambient>{red:.3f} {green:.3f} {blue:.3f} {alpha:.3f}</ambient><diffuse>{red:.3f} {green:.3f} {blue:.3f} {alpha:.3f}</diffuse><emissive>{red * 0.32:.3f} {green * 0.32:.3f} {blue * 0.32:.3f} 1</emissive></material>
      </visual>
    </link>
  </model>
</sdf>"""
        request = entity_factory_pb2.EntityFactory()
        request.sdf = sdf
        request.name = name
        request.allow_renaming = False
        request.pose.position.z = -1000.0
        if self._request_create(name, request):
            return True
        return self._request_create_with_helper(name, sdf)

    def _request_create(self, name: str, request: entity_factory_pb2.EntityFactory) -> bool:
        try:
            ok, response = self._gz.request(
                f"/world/{self._world_name}/create/blocking",
                request,
                entity_factory_pb2.EntityFactory,
                boolean_pb2.Boolean,
                1000,
            )
        except Exception:
            return False
        if ok and response.data:
            self.get_logger().info(f"Spawned Gazebo debug vector {name}.")
            return True
        if not self._spawn_warned:
            self._spawn_warned = True
            self.get_logger().warning("Gazebo debug vector spawn is waiting for world create service.")
        return False

    def _request_create_with_helper(self, name: str, sdf: str) -> bool:
        helper = """
import base64
import sys
from gz.msgs10 import boolean_pb2, entity_factory_pb2
from gz.transport13 import Node as GzNode
world_name, name, sdf_b64 = sys.argv[1:4]
request = entity_factory_pb2.EntityFactory()
request.sdf = base64.b64decode(sdf_b64.encode("ascii")).decode("utf-8")
request.name = name
request.allow_renaming = False
ok, response = GzNode().request(f"/world/{world_name}/create/blocking", request, entity_factory_pb2.EntityFactory, boolean_pb2.Boolean, 1000)
raise SystemExit(0 if ok and response.data else 2)
"""
        env = os.environ.copy()
        env.setdefault("GZ_IP", "127.0.0.1")
        result = subprocess.run(
            [sys.executable, "-c", helper, self._world_name, name, base64.b64encode(sdf.encode("utf-8")).decode("ascii")],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
            env=env,
        )
        if result.returncode == 0:
            self.get_logger().info(f"Spawned Gazebo debug vector {name}.")
            return True
        return False

    def _set_model_pose(self, name: str, x_enu: float, y_enu: float, z_up: float, yaw_enu: float) -> bool:
        request = pose_pb2.Pose()
        request.name = name
        request.position.x = float(x_enu)
        request.position.y = float(y_enu)
        request.position.z = float(z_up)
        half_yaw = yaw_enu / 2.0
        request.orientation.w = math.cos(half_yaw)
        request.orientation.z = math.sin(half_yaw)
        try:
            ok, response = self._gz.request(
                f"/world/{self._world_name}/set_pose",
                request,
                pose_pb2.Pose,
                boolean_pb2.Boolean,
                200,
            )
        except Exception:
            return False
        return bool(ok and response.data)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GazeboBearingVisualizerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
