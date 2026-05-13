#!/usr/bin/env python3

import os
import subprocess
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from std_msgs.msg import Bool
from px4_msgs.msg import VehicleLocalPosition


class ExtinguisherNode(Node):
    def __init__(self):
        super().__init__("extinguisher")

        self.released = False

        self.current_x = 0.0
        self.current_y = 0.0
        self.current_z = 0.0

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.position_sub = self.create_subscription(
            VehicleLocalPosition,
            "/fmu/out/vehicle_local_position_v1",
            self.position_callback,
            px4_qos,
        )

        self.release_sub = self.create_subscription(
            Bool,
            "/release_extinguisher",
            self.release_callback,
            10,
        )

        self.released_pub = self.create_publisher(
            Bool,
            "/extinguisher_released",
            10,
        )

        self.get_logger().info("Extinguisher node started.")
        self.get_logger().info("Waiting for /release_extinguisher = true")

    def position_callback(self, msg):
        self.current_x = msg.x
        self.current_y = msg.y
        self.current_z = msg.z

    def release_callback(self, msg):
        if not msg.data:
            return

        if self.released:
            self.get_logger().warn("Extinguisher already released. Ignoring repeated command.")
            return

        self.released = True

        self.get_logger().warn("EXTINGUISHER RELEASE TRIGGERED")
        self.get_logger().warn("Simulated servo opened. Powder released.")

        self.spawn_powder_cloud()

        released_msg = Bool()
        released_msg.data = True
        self.released_pub.publish(released_msg)

    def spawn_powder_cloud(self):
        """
        PX4 local frame:
        x, y are horizontal.
        z is negative upward.

        Gazebo visual/world z is positive upward.
        So gazebo_z = -px4_z.
        """

        gazebo_x = self.current_x
        gazebo_y = self.current_y
        gazebo_z = max(0.2, -self.current_z - 1.0)

        sdf_path = "/tmp/powder_cloud.sdf"

        powder_sdf = f"""
<sdf version="1.9">
  <model name="powder_cloud">
    <static>true</static>
    <pose>{gazebo_x:.2f} {gazebo_y:.2f} {gazebo_z:.2f} 0 0 0</pose>

    <link name="powder_link">

      <visual name="powder_main">
        <pose>0 0 0 0 0 0</pose>
        <geometry>
          <sphere>
            <radius>1.2</radius>
          </sphere>
        </geometry>
        <material>
          <ambient>0.9 0.9 0.85 0.65</ambient>
          <diffuse>0.9 0.9 0.85 0.65</diffuse>
        </material>
      </visual>

      <visual name="powder_1">
        <pose>0.8 0.2 -0.2 0 0 0</pose>
        <geometry>
          <sphere>
            <radius>0.8</radius>
          </sphere>
        </geometry>
        <material>
          <ambient>0.95 0.95 0.9 0.6</ambient>
          <diffuse>0.95 0.95 0.9 0.6</diffuse>
        </material>
      </visual>

      <visual name="powder_2">
        <pose>-0.7 -0.3 -0.1 0 0 0</pose>
        <geometry>
          <sphere>
            <radius>0.9</radius>
          </sphere>
        </geometry>
        <material>
          <ambient>0.85 0.85 0.8 0.6</ambient>
          <diffuse>0.85 0.85 0.8 0.6</diffuse>
        </material>
      </visual>

      <visual name="powder_3">
        <pose>0.1 -0.9 -0.4 0 0 0</pose>
        <geometry>
          <sphere>
            <radius>0.75</radius>
          </sphere>
        </geometry>
        <material>
          <ambient>0.9 0.9 0.85 0.55</ambient>
          <diffuse>0.9 0.9 0.85 0.55</diffuse>
        </material>
      </visual>

    </link>
  </model>
</sdf>
"""

        with open(sdf_path, "w") as f:
            f.write(powder_sdf)

        cmd = [
            "gz", "service",
            "-s", "/world/default/create",
            "--reqtype", "gz.msgs.EntityFactory",
            "--reptype", "gz.msgs.Boolean",
            "--timeout", "3000",
            "--req", f'sdf_filename: "{sdf_path}", name: "powder_cloud", allow_renaming: true'
        ]

        try:
            subprocess.run(cmd, check=True)
            self.get_logger().warn(
                f"Powder cloud spawned at Gazebo position x={gazebo_x:.2f}, y={gazebo_y:.2f}, z={gazebo_z:.2f}"
            )
        except Exception as e:
            self.get_logger().error(f"Failed to spawn powder cloud: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = ExtinguisherNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
