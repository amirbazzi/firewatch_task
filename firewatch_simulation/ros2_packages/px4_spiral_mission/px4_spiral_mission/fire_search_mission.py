#!/usr/bin/env python3

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
import os
from pathlib import Path
import shlex
import threading
import subprocess
from time import perf_counter
import sys

import cv2
from gz.msgs10 import boolean_pb2
from gz.msgs10 import contacts_pb2
from gz.msgs10 import double_pb2
from gz.msgs10 import entity_factory_pb2
from gz.msgs10 import entity_pb2
from gz.msgs10 import image_pb2
from gz.msgs10 import laserscan_pb2
from gz.transport13 import Node as GzNode
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy
from rclpy.qos import HistoryPolicy
from rclpy.qos import QoSProfile
from rclpy.qos import ReliabilityPolicy

from px4_msgs.msg import OffboardControlMode
from px4_msgs.msg import TrajectorySetpoint
from px4_msgs.msg import VehicleCommand
from px4_msgs.msg import VehicleLandDetected
from px4_msgs.msg import VehicleLocalPosition

DEFAULT_MODEL_ID = "LK-ROBOTICS/nxp-sf-yolo11n-balanced"
DEFAULT_IOU = 0.45
DEFAULT_IMAGE_SIZE = 640
DEFAULT_FIREWATCH_VENV = Path(
    os.environ.get(
        "FIREWATCH_VENV",
        str(Path.home() / "ws_px4_ros2" / ".venv-firewatch"),
    )
)


class MissionState(Enum):
    PRESTREAM = "prestream"
    ARM_AND_CLIMB = "arm_and_climb"
    SEARCH = "search"
    SMOKE_APPROACH = "smoke_approach"
    VISUAL_LOCK = "visual_lock"
    APPROACH_SERVO = "approach_servo"
    OVERHEAD_SERVO = "overhead_servo"
    HOVER_VERIFY = "hover_verify"
    HOVER_ABOVE = "hover_above"
    PAYLOAD_RELEASE = "payload_release"
    SUPPRESSION_VERIFY = "suppression_verify"
    LAND = "land"
    COMPLETE = "complete"


@dataclass
class FireObservation:
    label: str
    confidence: float
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float
    bbox_center_x: float
    bbox_center_y: float
    frame_width: int
    frame_height: int
    observed_s: float
    source: str = "detector"


@dataclass
class GroundTarget:
    x: float
    y: float
    confidence: float
    observed_s: float
    range_m: float
    source_label: str


@dataclass
class ProjectionSample:
    x: float
    y: float
    observed_s: float


@dataclass
class PoseSnapshot:
    x: float
    y: float
    z: float
    heading: float


@dataclass
class LidarSnapshot:
    ranges: tuple[float, ...]
    angle_min: float
    angle_step: float
    range_min: float
    range_max: float
    observed_s: float


class GazeboImageSubscriber:
    def __init__(self, logger, preferred_topic: str) -> None:
        self._logger = logger
        self._preferred_topic = preferred_topic
        self._node = GzNode()
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_frame_id = 0
        self._topic: str | None = None
        self._last_topic_scan_s = 0.0
        self._last_no_topic_warn_s = 0.0

    @property
    def topic(self) -> str | None:
        return self._topic

    def poll_subscription(self) -> None:
        if self._topic is not None:
            return

        now_s = perf_counter()
        if now_s - self._last_topic_scan_s < 1.0:
            return
        self._last_topic_scan_s = now_s

        topics = self._node.topic_list()
        topic = self._select_topic(topics)
        if topic is None:
            self._warn_no_topic_if_due(now_s, topics)
            return

        subscribed = self._node.subscribe(image_pb2.Image, topic, self._image_callback)
        if not subscribed:
            self._logger.warning(f"Gazebo image subscription failed for {topic}")
            return

        self._topic = topic
        self._logger.info(f"Subscribed to Gazebo camera topic: {topic}")

    def latest_frame(self) -> tuple[np.ndarray | None, int]:
        with self._lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            return frame, self._latest_frame_id

    def _select_topic(self, topics: list[str]) -> str | None:
        if self._preferred_topic != "auto":
            return self._preferred_topic if self._preferred_topic in topics else None

        image_topics = [
            topic for topic in topics
            if topic.endswith("/image") and "/sensor/" in topic
        ]
        if not image_topics:
            return None

        preferred = [
            topic for topic in image_topics
            if "x500_gimbal" in topic or "x500_mono_cam" in topic or "camera_link" in topic
        ]
        return sorted(preferred or image_topics)[0]

    def _warn_no_topic_if_due(self, now_s: float, topics: list[str]) -> None:
        if now_s - self._last_no_topic_warn_s < 5.0:
            return
        self._last_no_topic_warn_s = now_s

        image_topics = sorted(topic for topic in topics if topic.endswith("/image"))
        if image_topics:
            self._logger.warning(
                "Gazebo image topics are visible, but no x500 camera topic matched; "
                f"available image topics: {', '.join(image_topics[:5])}"
            )
            return

        self._logger.warning(
            "No Gazebo camera image topic is visible yet. The detector cannot run until "
            "the mission subscribes to /world/.../x500_gimbal.../image. If PX4/Gazebo "
            "was started with sudo, restart it as the normal user so Gazebo Transport "
            "topics are visible to this mission process."
        )

    def _image_callback(self, msg: image_pb2.Image) -> None:
        frame = self._convert_image(msg)
        if frame is None:
            return

        with self._lock:
            self._latest_frame = frame
            self._latest_frame_id += 1

    def _convert_image(self, msg: image_pb2.Image) -> np.ndarray | None:
        height = int(msg.height)
        width = int(msg.width)
        if height <= 0 or width <= 0:
            return None

        fmt = int(msg.pixel_format_type)
        if fmt in (image_pb2.RGB_INT8, image_pb2.BGR_INT8):
            channels = 3
            dtype = np.uint8
        elif fmt in (image_pb2.RGBA_INT8, image_pb2.BGRA_INT8):
            channels = 4
            dtype = np.uint8
        elif fmt == image_pb2.L_INT8:
            channels = 1
            dtype = np.uint8
        else:
            self._logger.warning(f"Unsupported Gazebo image pixel format: {fmt}")
            return None

        raw = np.frombuffer(msg.data, dtype=dtype)
        step = int(msg.step) if int(msg.step) > 0 else width * channels
        expected = height * step
        if raw.size < expected:
            self._logger.warning(
                f"Short Gazebo image buffer: got {raw.size} bytes, expected {expected}"
            )
            return None

        rows = raw[:expected].reshape((height, step))
        packed = rows[:, : width * channels].reshape((height, width, channels))

        if fmt == image_pb2.RGB_INT8:
            return cv2.cvtColor(packed, cv2.COLOR_RGB2BGR)
        if fmt == image_pb2.RGBA_INT8:
            return cv2.cvtColor(packed, cv2.COLOR_RGBA2BGR)
        if fmt == image_pb2.BGRA_INT8:
            return cv2.cvtColor(packed, cv2.COLOR_BGRA2BGR)
        if fmt == image_pb2.L_INT8:
            return cv2.cvtColor(packed, cv2.COLOR_GRAY2BGR)
        return packed.copy()


class GazeboLidarSubscriber:
    def __init__(self, logger, preferred_topic: str) -> None:
        self._logger = logger
        self._preferred_topic = preferred_topic
        self._node = GzNode()
        self._lock = threading.Lock()
        self._latest_scan: LidarSnapshot | None = None
        self._topic: str | None = None
        self._last_topic_scan_s = 0.0
        self._last_no_topic_warn_s = 0.0

    @property
    def topic(self) -> str | None:
        return self._topic

    def poll_subscription(self) -> None:
        if self._topic is not None:
            return

        now_s = perf_counter()
        if now_s - self._last_topic_scan_s < 1.0:
            return
        self._last_topic_scan_s = now_s

        topics = self._node.topic_list()
        topic = self._select_topic(topics)
        if topic is None:
            self._warn_no_topic_if_due(now_s, topics)
            return

        subscribed = self._node.subscribe(laserscan_pb2.LaserScan, topic, self._scan_callback)
        if not subscribed:
            self._logger.warning(f"Gazebo lidar subscription failed for {topic}")
            return

        self._topic = topic
        self._logger.info(f"Subscribed to Gazebo lidar topic: {topic}")

    def latest_scan(self) -> LidarSnapshot | None:
        with self._lock:
            return self._latest_scan

    def _select_topic(self, topics: list[str]) -> str | None:
        if self._preferred_topic != "auto":
            return self._preferred_topic if self._preferred_topic in topics else None

        scan_topics = [
            topic for topic in topics
            if topic.endswith("/scan") and "/sensor/" in topic
        ]
        if not scan_topics:
            return None

        preferred = [
            topic for topic in scan_topics
            if "x500_gimbal" in topic and "lidar_2d_v2" in topic
        ]
        if not preferred:
            preferred = [
                topic for topic in scan_topics
                if "lidar_2d_v2" in topic or "/lidar" in topic
            ]
        return sorted(preferred or scan_topics)[0]

    def _warn_no_topic_if_due(self, now_s: float, topics: list[str]) -> None:
        if now_s - self._last_no_topic_warn_s < 5.0:
            return
        self._last_no_topic_warn_s = now_s

        scan_topics = sorted(topic for topic in topics if topic.endswith("/scan"))
        if scan_topics:
            self._logger.warning(
                "Gazebo scan topics are visible, but no x500 planar lidar topic matched; "
                f"available scan topics: {', '.join(scan_topics[:5])}"
            )
            return

        self._logger.warning(
            "No Gazebo lidar scan topic is visible yet. Obstacle avoidance will be "
            "conservative until /world/.../x500_gimbal.../lidar_2d_v2/scan appears."
        )

    def _scan_callback(self, msg: laserscan_pb2.LaserScan) -> None:
        ranges = tuple(float(distance) for distance in msg.ranges)
        if not ranges:
            return
        angle_step = float(msg.angle_step)
        if not math.isfinite(angle_step) or abs(angle_step) < 1e-6:
            return
        snapshot = LidarSnapshot(
            ranges=ranges,
            angle_min=float(msg.angle_min),
            angle_step=angle_step,
            range_min=float(msg.range_min),
            range_max=float(msg.range_max),
            observed_s=perf_counter(),
        )
        with self._lock:
            self._latest_scan = snapshot


class GazeboGimbalController:
    def __init__(self, logger, model_name: str) -> None:
        self._logger = logger
        self._node = GzNode()
        self._model_name = model_name
        self._pitch_pub = self._node.advertise(
            f"/model/{model_name}/command/gimbal_pitch",
            double_pb2.Double,
        )
        self._yaw_pub = self._node.advertise(
            f"/model/{model_name}/command/gimbal_yaw",
            double_pb2.Double,
        )
        self._valid = self._pitch_pub.valid() and self._yaw_pub.valid()
        if self._valid:
            self._logger.info(f"Gazebo gimbal command publishers ready for {model_name}.")
        else:
            self._logger.warning(f"Gazebo gimbal command publishers failed for {model_name}.")

    def publish(self, pitch_rad: float, yaw_rad: float) -> None:
        if not self._valid:
            return
        pitch_msg = double_pb2.Double()
        pitch_msg.data = float(pitch_rad)
        yaw_msg = double_pb2.Double()
        yaw_msg.data = float(yaw_rad)
        self._pitch_pub.publish(pitch_msg)
        self._yaw_pub.publish(yaw_msg)


class GazeboSuppressionController:
    def __init__(
        self,
        logger,
        world_name: str,
        fire_model_name: str,
        fire_link_name: str,
        fire_collision_name: str,
        fire_contact_sensor_name: str,
        fire_contact_topic: str,
    ) -> None:
        self._logger = logger
        self._world_name = world_name
        self._fire_model_name = fire_model_name
        self._fire_link_name = fire_link_name
        self._fire_collision_name = fire_collision_name
        self._fire_contact_sensor_name = fire_contact_sensor_name
        self._preferred_contact_topic = fire_contact_topic
        self._node = GzNode()
        self._contact_topic: str | None = None
        self._last_no_contact_topic_warn_s = 0.0
        self._lock = threading.Lock()
        self._payload_name = ""
        self._contact_detected = False
        self._contact_position: tuple[float, float, float] | None = None
        self._last_payload_world_pose: tuple[float, float, float] | None = None

    def poll_contact_subscription(self) -> None:
        if self._contact_topic is not None:
            return
        topics = self._node.topic_list()
        topic = self._select_contact_topic(topics)
        if topic is None:
            self._warn_no_contact_topic_if_due(topics)
            return
        if not self._node.subscribe(contacts_pb2.Contacts, topic, self._contact_callback):
            self._logger.warning(f"Gazebo fire contact subscription failed for {topic}")
            return
        self._contact_topic = topic
        self._logger.info(f"Subscribed to Gazebo fire contact topic: {topic}")

    def reset_for_payload(self, payload_name: str) -> None:
        with self._lock:
            self._payload_name = payload_name
            self._contact_detected = False
            self._contact_position = None

    def contact_result(self) -> tuple[bool, tuple[float, float, float] | None]:
        with self._lock:
            return self._contact_detected, self._contact_position

    def spawn_payload_sphere(
        self,
        name: str,
        world_x: float,
        world_y: float,
        world_z: float,
        radius_m: float,
        mass_kg: float,
        burst_bearing_rad: float | None = None,
        burst_length_m: float = 0.0,
        burst_lateral_spread_m: float = 0.0,
        timeout_ms: int = 2000,
    ) -> bool:
        self.reset_for_payload(name)
        self._last_payload_world_pose = (world_x, world_y, world_z)
        spread_m = max(radius_m * 0.9, 0.30)
        cloud_radius_m = max(radius_m, 0.30)
        effective_radius_m = cloud_radius_m + spread_m + max(0.0, burst_length_m) * 0.5
        inertia = 0.4 * mass_kg * effective_radius_m * effective_radius_m
        cloud_offsets = [
            (0.0, 0.0, 0.0, cloud_radius_m),
            (spread_m, 0.0, -0.06, cloud_radius_m * 0.88),
            (-spread_m, 0.0, -0.06, cloud_radius_m * 0.88),
            (0.0, spread_m, -0.06, cloud_radius_m * 0.88),
            (0.0, -spread_m, -0.06, cloud_radius_m * 0.88),
            (spread_m * 0.70, spread_m * 0.70, -0.12, cloud_radius_m * 0.76),
            (-spread_m * 0.70, spread_m * 0.70, -0.12, cloud_radius_m * 0.76),
            (spread_m * 0.70, -spread_m * 0.70, -0.12, cloud_radius_m * 0.76),
            (-spread_m * 0.70, -spread_m * 0.70, -0.12, cloud_radius_m * 0.76),
        ]
        if burst_bearing_rad is not None and burst_length_m > 0.1:
            forward_x = math.sin(burst_bearing_rad)
            forward_y = math.cos(burst_bearing_rad)
            right_x = math.cos(burst_bearing_rad)
            right_y = -math.sin(burst_bearing_rad)
            lateral = max(burst_lateral_spread_m, spread_m * 1.2)
            for fraction, z_offset, scale in (
                (0.30, -0.04, 1.04),
                (0.50, -0.12, 1.02),
                (0.70, -0.22, 0.96),
                (0.90, -0.34, 0.88),
            ):
                distance = burst_length_m * fraction
                center_x = forward_x * distance
                center_y = forward_y * distance
                radius = cloud_radius_m * scale
                cloud_offsets.append((center_x, center_y, z_offset, radius))
                side = lateral * (0.35 + fraction * 0.45)
                side_radius = radius * 0.82
                cloud_offsets.append(
                    (
                        center_x + right_x * side,
                        center_y + right_y * side,
                        z_offset - 0.04,
                        side_radius,
                    )
                )
                cloud_offsets.append(
                    (
                        center_x - right_x * side,
                        center_y - right_y * side,
                        z_offset - 0.04,
                        side_radius,
                    )
                )
        collision_sdf = "\n".join(
            f"""      <collision name="payload_cloud_collision_{index}">
        <pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose>
        <geometry>
          <sphere>
            <radius>{radius:.4f}</radius>
          </sphere>
        </geometry>
        <surface>
          <friction>
            <ode>
              <mu>0.8</mu>
              <mu2>0.8</mu2>
            </ode>
          </friction>
          <bounce>
            <restitution_coefficient>0.02</restitution_coefficient>
            <threshold>0.01</threshold>
          </bounce>
        </surface>
      </collision>"""
            for index, (x, y, z, radius) in enumerate(cloud_offsets)
        )
        visual_sdf = "\n".join(
            f"""      <visual name="payload_cloud_visual_{index}">
        <pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose>
        <geometry>
          <sphere>
            <radius>{radius:.4f}</radius>
          </sphere>
        </geometry>
        <material>
          <ambient>0.92 0.92 0.86 0.70</ambient>
          <diffuse>0.98 0.98 0.92 0.70</diffuse>
          <specular>0.10 0.10 0.08 1</specular>
        </material>
      </visual>"""
            for index, (x, y, z, radius) in enumerate(cloud_offsets)
        )
        sdf = f"""<?xml version="1.0" ?>
<sdf version="1.9">
  <model name="{name}">
    <static>false</static>
    <self_collide>false</self_collide>
    <link name="payload_link">
      <inertial>
        <mass>{mass_kg:.4f}</mass>
        <inertia>
          <ixx>{inertia:.6f}</ixx>
          <iyy>{inertia:.6f}</iyy>
          <izz>{inertia:.6f}</izz>
          <ixy>0</ixy>
          <ixz>0</ixz>
          <iyz>0</iyz>
        </inertia>
      </inertial>
{collision_sdf}
{visual_sdf}
    </link>
  </model>
</sdf>"""
        return self._spawn_sdf(name, sdf, world_x, world_y, world_z, timeout_ms)

    def mark_fire_suppressed_blue(
        self,
        contact_position: tuple[float, float, float] | None,
        timeout_ms: int = 2000,
    ) -> bool:
        pose = contact_position or self._last_payload_world_pose
        if pose is None:
            self._logger.warning("Cannot spawn suppressed blue fire marker: no contact pose.")
            return False
        world_x, world_y, _ = pose
        self._remove_fire_model(timeout_ms)
        name = f"{self._fire_model_name}_suppressed_blue"
        sdf = f"""<?xml version="1.0" ?>
<sdf version="1.9">
  <model name="{name}">
    <static>true</static>
    <link name="suppressed_fire_link">
      <visual name="blue_suppression_ground">
        <pose>0 0 0.03 0 0 0</pose>
        <geometry>
          <cylinder>
            <radius>2.55</radius>
            <length>0.06</length>
          </cylinder>
        </geometry>
        <material>
          <ambient>0.015 0.08 0.22 1</ambient>
          <diffuse>0.02 0.18 0.58 1</diffuse>
          <specular>0.08 0.16 0.28 1</specular>
          <emissive>0.00 0.08 0.32 1</emissive>
        </material>
      </visual>
      <visual name="blue_suppression_body">
        <pose>0 0 1.55 0 0 0</pose>
        <geometry>
          <cone>
            <radius>1.95</radius>
            <length>3.10</length>
          </cone>
        </geometry>
        <material>
          <ambient>0.02 0.18 0.55 0.92</ambient>
          <diffuse>0.04 0.34 1.00 0.92</diffuse>
          <specular>0.12 0.42 1.00 1</specular>
          <emissive>0.00 0.18 0.75 1</emissive>
        </material>
      </visual>
      <visual name="blue_suppression_cloud_low">
        <pose>0.15 -0.05 2.65 0 0 0</pose>
        <geometry>
          <sphere>
            <radius>1.35</radius>
          </sphere>
        </geometry>
        <material>
          <ambient>0.10 0.38 0.80 0.68</ambient>
          <diffuse>0.20 0.62 1.00 0.68</diffuse>
          <specular>0.12 0.18 0.22 1</specular>
          <emissive>0.02 0.18 0.50 1</emissive>
        </material>
      </visual>
      <visual name="blue_suppression_cloud_top">
        <pose>-0.22 0.22 3.55 0 0 0</pose>
        <geometry>
          <sphere>
            <radius>1.65</radius>
          </sphere>
        </geometry>
        <material>
          <ambient>0.12 0.35 0.70 0.54</ambient>
          <diffuse>0.24 0.58 1.00 0.54</diffuse>
          <specular>0.10 0.16 0.22 1</specular>
          <emissive>0.02 0.14 0.42 1</emissive>
        </material>
      </visual>
    </link>
  </model>
</sdf>"""
        return self._spawn_sdf(name, sdf, world_x, world_y, 0.0, timeout_ms)

    def _select_contact_topic(self, topics: list[str]) -> str | None:
        if self._preferred_contact_topic != "auto":
            return self._preferred_contact_topic if self._preferred_contact_topic in topics else None
        exact = (
            f"/world/{self._world_name}/model/{self._fire_model_name}/link/"
            f"{self._fire_link_name}/sensor/{self._fire_contact_sensor_name}/contact"
        )
        if exact in topics:
            return exact
        candidates = [
            topic for topic in topics
            if self._fire_model_name in topic
            and self._fire_contact_sensor_name in topic
            and topic.endswith("/contact")
        ]
        return sorted(candidates)[0] if candidates else None

    def _warn_no_contact_topic_if_due(self, topics: list[str]) -> None:
        now_s = perf_counter()
        if now_s - self._last_no_contact_topic_warn_s < 5.0:
            return
        self._last_no_contact_topic_warn_s = now_s
        contact_topics = sorted(topic for topic in topics if topic.endswith("/contact"))
        suffix = f"; available contact topics: {', '.join(contact_topics[:5])}" if contact_topics else ""
        self._logger.warning(
            "No Gazebo fire contact topic is visible yet. Payload hit verification "
            f"will wait until the fire contact sensor is available{suffix}"
        )

    def _contact_callback(self, msg: contacts_pb2.Contacts) -> None:
        with self._lock:
            payload_name = self._payload_name
            contact_detected = self._contact_detected
        if contact_detected:
            return
        if not payload_name:
            return
        for contact in msg.contact:
            names = (contact.collision1.name, contact.collision2.name)
            payload_hit = any(payload_name in name for name in names)
            fire_hit = any(
                self._fire_collision_name in name or self._fire_model_name in name
                for name in names
            )
            if not payload_hit or not fire_hit:
                continue
            position = None
            if len(contact.position) > 0:
                p = contact.position[0]
                position = (float(p.x), float(p.y), float(p.z))
            with self._lock:
                self._contact_detected = True
                self._contact_position = position
            self._logger.info(
                "Extinguisher powder payload contacted fire body: "
                f"collisions=({names[0]}, {names[1]})"
            )
            return

    def _spawn_sdf(
        self,
        name: str,
        sdf: str,
        world_x: float,
        world_y: float,
        world_z: float,
        timeout_ms: int,
    ) -> bool:
        request = entity_factory_pb2.EntityFactory()
        request.sdf = sdf
        request.name = name
        request.allow_renaming = False
        request.pose.position.x = float(world_x)
        request.pose.position.y = float(world_y)
        request.pose.position.z = float(world_z)
        try:
            ok, response = self._node.request(
                f"/world/{self._world_name}/create",
                request,
                entity_factory_pb2.EntityFactory,
                boolean_pb2.Boolean,
                timeout_ms,
            )
        except Exception as exc:
            self._logger.error(f"Gazebo create request failed for {name}: {exc}")
            return False
        if ok and response.data:
            self._logger.info(
                f"Spawned Gazebo model {name} at "
                f"({world_x:.2f}, {world_y:.2f}, {world_z:.2f})."
            )
            return True
        self._logger.error(f"Gazebo create request rejected for {name}.")
        return False

    def _remove_fire_model(self, timeout_ms: int) -> bool:
        request = entity_pb2.Entity()
        request.name = self._fire_model_name
        request.type = entity_pb2.Entity.MODEL
        try:
            ok, response = self._node.request(
                f"/world/{self._world_name}/remove",
                request,
                entity_pb2.Entity,
                boolean_pb2.Boolean,
                timeout_ms,
            )
        except Exception as exc:
            self._logger.warning(f"Gazebo remove request failed for {self._fire_model_name}: {exc}")
            return False
        if ok and response.data:
            self._logger.info(f"Removed active fire model {self._fire_model_name}.")
            return True
        self._logger.warning(f"Gazebo remove request did not remove {self._fire_model_name}.")
        return False


class FireSearchMission(Node):
    def __init__(self) -> None:
        super().__init__("fire_search_mission")

        self.declare_parameter("fire_x", 18.0)
        self.declare_parameter("fire_y", 0.0)
        self.declare_parameter("search_altitude_m", 4.5)
        self.declare_parameter("hover_altitude_m", 5.0)
        self.declare_parameter("approach_speed_m_s", 2.0)
        self.declare_parameter("arrival_radius_m", 1.5)
        self.declare_parameter("search_yaw_rate_deg_s", 18.0)
        self.declare_parameter("camera_horizontal_fov_rad", 2.0)
        self.declare_parameter("alignment_yaw_gain", 0.65)
        self.declare_parameter("alignment_max_yaw_step_rad", 0.30)
        self.declare_parameter("alignment_tolerance_fraction", 0.08)
        self.declare_parameter("alignment_timeout_s", 12.0)
        self.declare_parameter("alignment_hold_s", 1.0)
        self.declare_parameter("alignment_memory_s", 5.0)
        self.declare_parameter("visual_bearing_filter_alpha", 0.35)
        self.declare_parameter("visual_bearing_gate_deg", 35.0)
        self.declare_parameter("target_switch_hold_s", 1.2)
        self.declare_parameter("terminal_center_tolerance_fraction", 0.10)
        self.declare_parameter("camera_yaw_offset_rad", 0.0)
        self.declare_parameter("camera_pitch_down_rad", 0.0)
        self.declare_parameter("min_ground_depression_deg", 4.0)
        self.declare_parameter("max_ground_target_range_m", 45.0)
        self.declare_parameter("initial_projection_min_range_m", 4.0)
        self.declare_parameter("smoke_projection_min_range_m", 4.0)
        self.declare_parameter("smoke_projection_min_bottom_fraction", 0.55)
        self.declare_parameter("target_filter_alpha", 0.45)
        self.declare_parameter("target_stale_timeout_s", 25.0)
        self.declare_parameter("projection_lock_radius_m", 3.0)
        self.declare_parameter("projection_lock_time_s", 0.7)
        self.declare_parameter("fire_bbox_bottom_margin_fraction", 0.02)
        self.declare_parameter("allow_smoke_ground_fallback", False)
        self.declare_parameter("smoke_reference_height_m", 0.0)
        self.declare_parameter("min_smoke_elevation_deg", 2.0)
        self.declare_parameter("smoke_projection_max_error_fraction", 0.35)
        self.declare_parameter("fire_color_min_area_px", 90.0)
        self.declare_parameter("fire_color_roi_expand_fraction", 0.65)
        self.declare_parameter("gimbal_search_pitch_deg", -10.0)
        self.declare_parameter("gimbal_min_pitch_deg", -80.0)
        self.declare_parameter("gimbal_max_pitch_deg", 20.0)
        self.declare_parameter("gimbal_lock_gain", 0.75)
        self.declare_parameter("gimbal_max_step_deg", 8.0)
        self.declare_parameter("gimbal_command_rate_hz", 10.0)
        self.declare_parameter("gimbal_model_name", "x500_gimbal_0")
        self.declare_parameter("visual_servo_max_speed_m_s", 2.0)
        self.declare_parameter("terminal_servo_max_speed_m_s", 0.6)
        self.declare_parameter("terminal_overhead_min_depression_deg", 75.0)
        self.declare_parameter("terminal_overhead_radius_m", 1.0)
        self.declare_parameter("terminal_overhead_hold_s", 1.5)
        self.declare_parameter("terminal_base_servo_start_bottom_fraction", 0.65)
        self.declare_parameter("terminal_base_servo_min_progress_m", 10.0)
        self.declare_parameter("terminal_base_servo_gain_m", 5.0)
        self.declare_parameter("terminal_gimbal_settle_s", 0.8)
        self.declare_parameter("terminal_fill_bottom_fraction", 0.96)
        self.declare_parameter("terminal_fill_center_min_fraction", 0.42)
        self.declare_parameter("terminal_fill_center_max_fraction", 0.64)
        self.declare_parameter("terminal_fill_horizontal_tolerance_fraction", 0.13)
        self.declare_parameter("terminal_fill_min_height_fraction", 0.38)
        self.declare_parameter("terminal_geometry_bottom_fraction", 0.58)
        self.declare_parameter("terminal_geometry_min_height_fraction", 0.20)
        self.declare_parameter("approach_center_gate_fraction", 0.18)
        self.declare_parameter("approach_vertical_gate_fraction", 0.22)
        self.declare_parameter("approach_hard_center_limit_fraction", 0.40)
        self.declare_parameter("approach_hard_vertical_limit_fraction", 0.46)
        self.declare_parameter("approach_min_speed_scale", 0.35)
        self.declare_parameter("visual_approach_timeout_s", 70.0)
        self.declare_parameter("fire_stale_hold_s", 2.5)
        self.declare_parameter("fire_stale_search_s", 4.0)
        self.declare_parameter("smoke_peek_s", 1.5)
        self.declare_parameter("smoke_lock_timeout_s", 8.0)
        self.declare_parameter("smoke_reacquire_cooldown_s", 6.0)
        self.declare_parameter("smoke_approach_speed_m_s", 1.7)
        self.declare_parameter("smoke_coast_timeout_s", 18.0)
        self.declare_parameter("smoke_far_search_pitch_deg", -6.0)
        self.declare_parameter("lidar_topic", "auto")
        self.declare_parameter("lidar_scan_max_age_s", 0.6)
        self.declare_parameter("obstacle_front_width_deg", 42.0)
        self.declare_parameter("obstacle_side_width_deg", 48.0)
        self.declare_parameter("obstacle_trigger_distance_m", 4.2)
        self.declare_parameter("obstacle_clear_distance_m", 5.6)
        self.declare_parameter("obstacle_forward_speed_scale", 0.32)
        self.declare_parameter("obstacle_lateral_speed_m_s", 1.5)
        self.declare_parameter("obstacle_min_side_clearance_m", 1.4)
        self.declare_parameter("target_stability_radius_m", 0.6)
        self.declare_parameter("target_stability_time_s", 2.0)
        self.declare_parameter("enable_tracker", False)
        self.declare_parameter("tracker_max_age_s", 1.0)
        self.declare_parameter("detector_conf", 0.03)
        self.declare_parameter("detector_iou", DEFAULT_IOU)
        self.declare_parameter("detector_imgsz", DEFAULT_IMAGE_SIZE)
        self.declare_parameter("detector_max_fps", 6.0)
        self.declare_parameter("detector_model_id", DEFAULT_MODEL_ID)
        self.declare_parameter("detector_model_path", "")
        self.declare_parameter("detector_device", "cpu")
        self.declare_parameter("image_topic", "auto")
        self.declare_parameter("required_confirmations", 2)
        self.declare_parameter("confirmation_window_s", 4.0)
        self.declare_parameter("gazebo_world_name", "firewatch")
        self.declare_parameter("fire_model_name", "firewatch_fire")
        self.declare_parameter("fire_link_name", "fire_link")
        self.declare_parameter("fire_body_collision_name", "fire_body_collision")
        self.declare_parameter("fire_contact_sensor_name", "fire_body_contact_sensor")
        self.declare_parameter("fire_contact_topic", "auto")
        self.declare_parameter("spawn_payload_sphere", True)
        self.declare_parameter("payload_sphere_radius_m", 0.38)
        self.declare_parameter("payload_sphere_mass_kg", 0.6)
        self.declare_parameter("payload_release_drop_offset_m", 0.65)
        self.declare_parameter("payload_powder_burst_length_m", 5.0)
        self.declare_parameter("payload_powder_burst_lateral_spread_m", 0.75)
        self.declare_parameter("suppression_verify_timeout_s", 5.0)
        self.declare_parameter("payload_max_release_attempts", 3)
        self.declare_parameter("suppression_retry_advance_m", 4.0)
        self.declare_parameter("turn_fire_blue_on_success", True)
        self.declare_parameter("payload_release_command", "")
        self.declare_parameter("payload_release_command_timeout_s", 5.0)
        self.declare_parameter("payload_release_hold_s", 2.0)
        self.declare_parameter("land_after_payload_release", True)
        self.declare_parameter("landing_timeout_s", 25.0)
        self.declare_parameter("successful_suppression_landing_timeout_s", 6.0)
        self.declare_parameter("shutdown_after_complete", True)

        self.fire_x = self._param_float("fire_x")
        self.fire_y = self._param_float("fire_y")
        self.search_altitude_m = self._param_float("search_altitude_m")
        self.hover_altitude_m = self._param_float("hover_altitude_m")
        self.approach_speed_m_s = self._param_float("approach_speed_m_s")
        self.arrival_radius_m = self._param_float("arrival_radius_m")
        self.search_yaw_rate_rad_s = math.radians(self._param_float("search_yaw_rate_deg_s"))
        self.camera_horizontal_fov_rad = self._param_float("camera_horizontal_fov_rad")
        self.alignment_yaw_gain = self._param_float("alignment_yaw_gain")
        self.alignment_max_yaw_step_rad = self._param_float("alignment_max_yaw_step_rad")
        self.alignment_tolerance_fraction = self._param_float("alignment_tolerance_fraction")
        self.alignment_timeout_s = self._param_float("alignment_timeout_s")
        self.alignment_hold_s = self._param_float("alignment_hold_s")
        self.alignment_memory_s = self._param_float("alignment_memory_s")
        self.visual_bearing_filter_alpha = min(
            1.0,
            max(0.0, self._param_float("visual_bearing_filter_alpha")),
        )
        self.visual_bearing_gate_rad = math.radians(
            self._param_float("visual_bearing_gate_deg")
        )
        self.target_switch_hold_s = self._param_float("target_switch_hold_s")
        self.terminal_center_tolerance_fraction = self._param_float(
            "terminal_center_tolerance_fraction"
        )
        self.camera_yaw_offset_rad = self._param_float("camera_yaw_offset_rad")
        self.camera_pitch_down_rad = self._param_float("camera_pitch_down_rad")
        self.min_ground_depression_rad = math.radians(
            self._param_float("min_ground_depression_deg")
        )
        self.max_ground_target_range_m = self._param_float("max_ground_target_range_m")
        self.initial_projection_min_range_m = self._param_float(
            "initial_projection_min_range_m"
        )
        self.smoke_projection_min_range_m = self._param_float(
            "smoke_projection_min_range_m"
        )
        self.smoke_projection_min_bottom_fraction = self._param_float(
            "smoke_projection_min_bottom_fraction"
        )
        self.target_filter_alpha = min(1.0, max(0.0, self._param_float("target_filter_alpha")))
        self.target_stale_timeout_s = self._param_float("target_stale_timeout_s")
        self.projection_lock_radius_m = self._param_float("projection_lock_radius_m")
        self.projection_lock_time_s = self._param_float("projection_lock_time_s")
        self.fire_bbox_bottom_margin_fraction = self._param_float(
            "fire_bbox_bottom_margin_fraction"
        )
        self.allow_smoke_ground_fallback = self._param_bool("allow_smoke_ground_fallback")
        self.smoke_reference_height_m = self._param_float("smoke_reference_height_m")
        self.min_smoke_elevation_rad = math.radians(
            self._param_float("min_smoke_elevation_deg")
        )
        self.smoke_projection_max_error_fraction = self._param_float(
            "smoke_projection_max_error_fraction"
        )
        self.fire_color_min_area_px = self._param_float("fire_color_min_area_px")
        self.fire_color_roi_expand_fraction = self._param_float(
            "fire_color_roi_expand_fraction"
        )
        self.gimbal_search_pitch_rad = math.radians(
            self._param_float("gimbal_search_pitch_deg")
        )
        self.gimbal_min_pitch_rad = math.radians(self._param_float("gimbal_min_pitch_deg"))
        self.gimbal_max_pitch_rad = math.radians(self._param_float("gimbal_max_pitch_deg"))
        self.gimbal_lock_gain = self._param_float("gimbal_lock_gain")
        self.gimbal_max_step_rad = math.radians(self._param_float("gimbal_max_step_deg"))
        self.gimbal_command_period_s = 1.0 / max(
            1.0,
            self._param_float("gimbal_command_rate_hz"),
        )
        self.gimbal_model_name = self.get_parameter(
            "gimbal_model_name"
        ).get_parameter_value().string_value
        self.visual_servo_max_speed_m_s = self._param_float("visual_servo_max_speed_m_s")
        self.terminal_servo_max_speed_m_s = self._param_float(
            "terminal_servo_max_speed_m_s"
        )
        self.terminal_overhead_min_depression_rad = math.radians(
            self._param_float("terminal_overhead_min_depression_deg")
        )
        self.terminal_overhead_radius_m = self._param_float(
            "terminal_overhead_radius_m"
        )
        self.terminal_overhead_hold_s = self._param_float("terminal_overhead_hold_s")
        self.terminal_base_servo_start_bottom_fraction = self._param_float(
            "terminal_base_servo_start_bottom_fraction"
        )
        self.terminal_base_servo_min_progress_m = self._param_float(
            "terminal_base_servo_min_progress_m"
        )
        self.terminal_base_servo_gain_m = self._param_float(
            "terminal_base_servo_gain_m"
        )
        self.terminal_gimbal_settle_s = self._param_float("terminal_gimbal_settle_s")
        self.terminal_fill_bottom_fraction = self._param_float(
            "terminal_fill_bottom_fraction"
        )
        self.terminal_fill_center_min_fraction = self._param_float(
            "terminal_fill_center_min_fraction"
        )
        self.terminal_fill_center_max_fraction = self._param_float(
            "terminal_fill_center_max_fraction"
        )
        self.terminal_fill_horizontal_tolerance_fraction = self._param_float(
            "terminal_fill_horizontal_tolerance_fraction"
        )
        self.terminal_fill_min_height_fraction = self._param_float(
            "terminal_fill_min_height_fraction"
        )
        self.terminal_geometry_bottom_fraction = self._param_float(
            "terminal_geometry_bottom_fraction"
        )
        self.terminal_geometry_min_height_fraction = self._param_float(
            "terminal_geometry_min_height_fraction"
        )
        self.approach_center_gate_fraction = self._param_float(
            "approach_center_gate_fraction"
        )
        self.approach_vertical_gate_fraction = self._param_float(
            "approach_vertical_gate_fraction"
        )
        self.approach_hard_center_limit_fraction = self._param_float(
            "approach_hard_center_limit_fraction"
        )
        self.approach_hard_vertical_limit_fraction = self._param_float(
            "approach_hard_vertical_limit_fraction"
        )
        self.approach_min_speed_scale = self._clamp(
            self._param_float("approach_min_speed_scale"),
            0.05,
            1.0,
        )
        self.visual_approach_timeout_s = self._param_float("visual_approach_timeout_s")
        self.fire_stale_hold_s = self._param_float("fire_stale_hold_s")
        self.fire_stale_search_s = self._param_float("fire_stale_search_s")
        self.smoke_peek_s = self._param_float("smoke_peek_s")
        self.smoke_lock_timeout_s = self._param_float("smoke_lock_timeout_s")
        self.smoke_reacquire_cooldown_s = self._param_float("smoke_reacquire_cooldown_s")
        self.smoke_approach_speed_m_s = self._param_float("smoke_approach_speed_m_s")
        self.smoke_coast_timeout_s = self._param_float("smoke_coast_timeout_s")
        self.smoke_far_search_pitch_rad = math.radians(
            self._param_float("smoke_far_search_pitch_deg")
        )
        self.lidar_scan_max_age_s = self._param_float("lidar_scan_max_age_s")
        self.obstacle_front_width_rad = math.radians(
            self._param_float("obstacle_front_width_deg")
        )
        self.obstacle_side_width_rad = math.radians(
            self._param_float("obstacle_side_width_deg")
        )
        self.obstacle_trigger_distance_m = self._param_float("obstacle_trigger_distance_m")
        self.obstacle_clear_distance_m = self._param_float("obstacle_clear_distance_m")
        self.obstacle_forward_speed_scale = self._clamp(
            self._param_float("obstacle_forward_speed_scale"),
            0.05,
            1.0,
        )
        self.obstacle_lateral_speed_m_s = self._param_float("obstacle_lateral_speed_m_s")
        self.obstacle_min_side_clearance_m = self._param_float(
            "obstacle_min_side_clearance_m"
        )
        self.target_stability_radius_m = self._param_float("target_stability_radius_m")
        self.target_stability_time_s = self._param_float("target_stability_time_s")
        self.enable_tracker = self._param_bool("enable_tracker")
        self.tracker_max_age_s = self._param_float("tracker_max_age_s")
        self.detector_max_fps = max(0.1, self._param_float("detector_max_fps"))
        self.required_confirmations = max(1, self._param_int("required_confirmations"))
        self.confirmation_window_s = self._param_float("confirmation_window_s")
        self.gazebo_world_name = self.get_parameter(
            "gazebo_world_name"
        ).get_parameter_value().string_value
        self.fire_model_name = self.get_parameter(
            "fire_model_name"
        ).get_parameter_value().string_value
        self.fire_link_name = self.get_parameter(
            "fire_link_name"
        ).get_parameter_value().string_value
        self.fire_body_collision_name = self.get_parameter(
            "fire_body_collision_name"
        ).get_parameter_value().string_value
        self.fire_contact_sensor_name = self.get_parameter(
            "fire_contact_sensor_name"
        ).get_parameter_value().string_value
        self.fire_contact_topic = self.get_parameter(
            "fire_contact_topic"
        ).get_parameter_value().string_value
        self.spawn_payload_sphere = self._param_bool("spawn_payload_sphere")
        self.payload_sphere_radius_m = self._param_float("payload_sphere_radius_m")
        self.payload_sphere_mass_kg = self._param_float("payload_sphere_mass_kg")
        self.payload_release_drop_offset_m = self._param_float(
            "payload_release_drop_offset_m"
        )
        self.payload_powder_burst_length_m = self._param_float(
            "payload_powder_burst_length_m"
        )
        self.payload_powder_burst_lateral_spread_m = self._param_float(
            "payload_powder_burst_lateral_spread_m"
        )
        self.suppression_verify_timeout_s = self._param_float(
            "suppression_verify_timeout_s"
        )
        self.payload_max_release_attempts = max(
            1,
            self._param_int("payload_max_release_attempts"),
        )
        self.suppression_retry_advance_m = max(
            0.5,
            self._param_float("suppression_retry_advance_m"),
        )
        self.turn_fire_blue_on_success = self._param_bool("turn_fire_blue_on_success")
        self.payload_release_command = self.get_parameter(
            "payload_release_command"
        ).get_parameter_value().string_value.strip()
        self.payload_release_command_timeout_s = self._param_float(
            "payload_release_command_timeout_s"
        )
        self.payload_release_hold_s = self._param_float("payload_release_hold_s")
        self.land_after_payload_release = self._param_bool("land_after_payload_release")
        self.landing_timeout_s = self._param_float("landing_timeout_s")
        self.successful_suppression_landing_timeout_s = self._param_float(
            "successful_suppression_landing_timeout_s"
        )
        self.shutdown_after_complete = self._param_bool("shutdown_after_complete")
        self.detector_busy = False
        self.detector_lock = threading.Lock()

        self.offboard_pub = self.create_publisher(
            OffboardControlMode, "/fmu/in/offboard_control_mode", 10
        )
        self.trajectory_pub = self.create_publisher(
            TrajectorySetpoint, "/fmu/in/trajectory_setpoint", 10
        )
        self.command_pub = self.create_publisher(
            VehicleCommand, "/fmu/in/vehicle_command", 10
        )

        px4_sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.create_subscription(
            VehicleLocalPosition,
            "/fmu/out/vehicle_local_position",
            self._local_position_callback,
            px4_sensor_qos,
        )
        self.create_subscription(
            VehicleLandDetected,
            "/fmu/out/vehicle_land_detected",
            self._land_detected_callback,
            px4_sensor_qos,
        )

        self.image_subscriber = GazeboImageSubscriber(
            self.get_logger(),
            self.get_parameter("image_topic").get_parameter_value().string_value,
        )
        self.lidar_subscriber = GazeboLidarSubscriber(
            self.get_logger(),
            self.get_parameter("lidar_topic").get_parameter_value().string_value,
        )
        self.gimbal_controller = GazeboGimbalController(
            self.get_logger(),
            self.gimbal_model_name,
        )
        self.suppression_controller = GazeboSuppressionController(
            self.get_logger(),
            self.gazebo_world_name,
            self.fire_model_name,
            self.fire_link_name,
            self.fire_body_collision_name,
            self.fire_contact_sensor_name,
            self.fire_contact_topic,
        )

        model_path_param = self.get_parameter("detector_model_path").get_parameter_value().string_value
        from firewatch_yolo.model import FireDetector

        self.detector = FireDetector(
            model_id=self.get_parameter("detector_model_id").get_parameter_value().string_value,
            model_path=None if not model_path_param else model_path_param,
            confidence=self._param_float("detector_conf"),
            iou=self._param_float("detector_iou"),
            image_size=self._param_int("detector_imgsz"),
            device=self.get_parameter("detector_device").get_parameter_value().string_value,
        )

        self.timer_period_s = 0.05
        self.timer = self.create_timer(self.timer_period_s, self._timer_callback)

        self.state = MissionState.PRESTREAM
        self.counter = 0
        self.state_start_time = self.get_clock().now()
        self.land_command_sent = False
        self.last_land_command_s = -999.0
        self.land_detected = False
        self.payload_release_executed = False
        self.payload_release_failed = False
        self.payload_release_started_s = -1.0
        self.payload_release_attempts = 0
        self.payload_name = ""
        self.suppression_successful = False
        self.suppression_marked_blue = False
        self.suppression_retry_min_progress_m = 0.0
        self.last_suppression_retry_log_s = -999.0
        self.mission_complete = False
        self.local_position: VehicleLocalPosition | None = None
        self.last_setpoint = (0.0, 0.0, -self.search_altitude_m, 0.0)
        self.last_arm_retry_s = -999.0
        self.last_processed_frame_id = 0
        self.last_inference_s = 0.0
        self.observations: list[FireObservation] = []
        self.target_observation: FireObservation | None = None
        self.confirmed_fire: FireObservation | None = None
        self.latest_fire_observation: FireObservation | None = None
        self.estimated_fire_target: GroundTarget | None = None
        self.projection_samples: deque[ProjectionSample] = deque()
        self.align_yaw = 0.0
        self.last_aligned_observation_s = -1.0
        self.last_alignment_error_fraction: float | None = None
        self.first_centered_s = -1.0
        self.last_centered_wait_log_s = -999.0
        self.last_missing_pose_projection_warn_s = -999.0
        self.last_projection_gate_log_s = -999.0
        self.last_projection_lock_wait_log_s = -999.0
        self.last_bearing_approach_log_s = -999.0
        self.last_overhead_wait_log_s = -999.0
        self.approach_start_xy: tuple[float, float] | None = None
        self.overhead_ready_start_s = -1.0
        self.visual_bearing_rad: float | None = None
        self.last_visual_bearing_observation_s = -1.0
        self.target_switch_reject_start_s = -1.0
        self.last_visual_bearing_log_s = -999.0
        self.last_terminal_correction_log_s = -999.0
        self.terminal_gimbal_command_start_s = -1.0
        self.last_terminal_settle_log_s = -999.0
        self.latest_smoke_seen_s = -999.0
        self.last_smoke_cue_log_s = -999.0
        self.last_smoke_approach_log_s = -999.0
        self.ignore_smoke_until_s = -999.0
        self.last_smoke_bearing_seen_s = -999.0
        self.last_lidar_missing_warn_s = -999.0
        self.last_obstacle_avoid_log_s = -999.0
        self.avoid_side: str | None = None
        self.gimbal_configured = False
        self.gimbal_pitch_rad = self.gimbal_search_pitch_rad
        self.gimbal_yaw_rad = 0.0
        self.last_gimbal_command_s = -999.0
        self.last_gimbal_servo_log_s = -999.0
        self.last_visual_lock_s = -1.0
        self.tracker = None
        self.tracker_lock = threading.Lock()
        self.tracker_frame_id = 0
        self.tracker_label = ""
        self.tracker_confidence = 0.0
        self.tracker_last_update_s = -999.0

        self.get_logger().info(
            "Fire search mission ready: "
            f"fire_model={self.fire_model_name}, "
            f"world_reference_enu=({self.fire_x:.1f}, {self.fire_y:.1f}) "
            "(not used for targeting or release), "
            f"search_alt={self.search_altitude_m:.1f}m, hover_alt={self.hover_altitude_m:.1f}m, "
            f"payload_sphere={self.spawn_payload_sphere}, "
            "vehicle_model=gz_x500_gimbal with planar lidar obstacle avoidance, "
            f"detector={self.detector.model_path} on {self.detector.device}"
        )

    def _param_float(self, name: str) -> float:
        return float(self.get_parameter(name).get_parameter_value().double_value)

    def _param_int(self, name: str) -> int:
        return int(self.get_parameter(name).get_parameter_value().integer_value)

    def _param_bool(self, name: str) -> bool:
        return bool(self.get_parameter(name).get_parameter_value().bool_value)

    def _local_position_callback(self, msg: VehicleLocalPosition) -> None:
        self.local_position = msg

    def _land_detected_callback(self, msg: VehicleLandDetected) -> None:
        self.land_detected = bool(msg.landed)

    def _now_us(self) -> int:
        return int(self.get_clock().now().nanoseconds / 1000)

    def _elapsed_state_s(self) -> float:
        return (self.get_clock().now().nanoseconds - self.state_start_time.nanoseconds) / 1e9

    def _transition(self, state: MissionState) -> None:
        if self.state == state:
            return
        self.state = state
        self.state_start_time = self.get_clock().now()
        if state == MissionState.VISUAL_LOCK:
            self.last_visual_lock_s = -1.0
            self.first_centered_s = -1.0
            self.visual_bearing_rad = None
            self.target_switch_reject_start_s = -1.0
            self.get_logger().info("Target detected; stopping search yaw for visual lock.")
        if state == MissionState.SMOKE_APPROACH:
            self.approach_start_xy = self._current_xy()
            self.last_smoke_approach_log_s = -999.0
            self.avoid_side = None
            self.get_logger().info(
                "Smoke cue locked; moving on the smoke bearing while avoiding obstacles."
            )
        if state in (MissionState.SEARCH, MissionState.VISUAL_LOCK, MissionState.SMOKE_APPROACH):
            self.terminal_gimbal_command_start_s = -1.0
            if state != MissionState.SMOKE_APPROACH:
                self.projection_samples.clear()
            if state == MissionState.SEARCH:
                self.target_observation = None
                self.confirmed_fire = None
                self.latest_fire_observation = None
                self.observations = []
                self.estimated_fire_target = None
                self.visual_bearing_rad = None
                self.last_visual_bearing_observation_s = -1.0
                self.last_smoke_bearing_seen_s = -999.0
                self.target_switch_reject_start_s = -1.0
                self.overhead_ready_start_s = -1.0
                self.avoid_side = None
        if state == MissionState.ARM_AND_CLIMB:
            self.last_arm_retry_s = 0.0
        if state == MissionState.APPROACH_SERVO:
            self.approach_start_xy = self._current_xy()
            self.overhead_ready_start_s = -1.0
            self.terminal_gimbal_command_start_s = -1.0
        if state in (MissionState.OVERHEAD_SERVO, MissionState.HOVER_VERIFY):
            self.overhead_ready_start_s = -1.0
        if state == MissionState.OVERHEAD_SERVO:
            self.terminal_gimbal_command_start_s = -1.0
        if state == MissionState.PAYLOAD_RELEASE:
            self.payload_release_executed = False
            self.payload_release_started_s = -1.0
            self.payload_release_failed = False
        if state == MissionState.SUPPRESSION_VERIFY:
            self.suppression_successful = False
            self.suppression_marked_blue = False
        if state == MissionState.LAND:
            self.land_command_sent = False
            self.last_land_command_s = -999.0
        self.get_logger().info(f"Mission state: {state.value}")

    def _publish_offboard_control_mode(self) -> None:
        msg = OffboardControlMode()
        msg.timestamp = self._now_us()
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.thrust_and_torque = False
        msg.direct_actuator = False
        self.offboard_pub.publish(msg)

    def _publish_trajectory_setpoint(self, x: float, y: float, z: float, yaw: float) -> None:
        msg = TrajectorySetpoint()
        msg.timestamp = self._now_us()
        msg.position = [float(x), float(y), float(z)]
        msg.yaw = float(self._wrap_pi(yaw))
        self.trajectory_pub.publish(msg)
        self.last_setpoint = (float(x), float(y), float(z), float(msg.yaw))

    def _publish_vehicle_command(self, command: int, **params: float) -> None:
        msg = VehicleCommand()
        msg.timestamp = self._now_us()
        msg.command = command
        msg.param1 = float(params.get("param1", 0.0))
        msg.param2 = float(params.get("param2", 0.0))
        msg.param3 = float(params.get("param3", 0.0))
        msg.param4 = float(params.get("param4", 0.0))
        msg.param5 = float(params.get("param5", 0.0))
        msg.param6 = float(params.get("param6", 0.0))
        msg.param7 = float(params.get("param7", 0.0))
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.command_pub.publish(msg)

    def _arm(self) -> None:
        self._publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
            param1=1.0,
        )
        self.get_logger().info("Arm command sent.")

    def _set_offboard_mode(self) -> None:
        self._publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
            param1=1.0,
            param2=6.0,
        )
        self.get_logger().info("Offboard mode command sent.")

    def _send_land_command_if_due(self) -> None:
        now_s = perf_counter()
        if self.land_command_sent and now_s - self.last_land_command_s < 1.0:
            return
        self.land_command_sent = True
        self.last_land_command_s = now_s
        self._publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.get_logger().info("Land command sent.")

    def _execute_payload_release_if_needed(self) -> bool:
        if self.payload_release_executed:
            return not self.payload_release_failed
        self.payload_release_executed = True
        self.payload_release_started_s = perf_counter()
        self.payload_release_attempts += 1
        self.get_logger().info(
            "Payload release gate satisfied by visual hover; "
            f"releasing extinguisher powder payload attempt "
            f"{self.payload_release_attempts}/{self.payload_max_release_attempts}."
        )
        sphere_ok = True
        if self.spawn_payload_sphere:
            sphere_ok = self._spawn_extinguisher_payload()

        command_ok = True
        if not self.payload_release_command:
            self.get_logger().info("No payload_release_command configured.")
            self.payload_release_failed = not sphere_ok
            return sphere_ok

        try:
            args = shlex.split(self.payload_release_command)
            if not args:
                self.get_logger().info(
                    "payload_release_command parsed empty; relying on Gazebo payload sphere."
                )
                self.payload_release_failed = not sphere_ok
                return sphere_ok
            result = subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=max(0.1, self.payload_release_command_timeout_s),
                check=False,
            )
        except Exception as exc:
            self.get_logger().error(f"Payload release command failed to start: {exc}")
            command_ok = False
            self.payload_release_failed = not sphere_ok and not command_ok
            return not self.payload_release_failed

        stdout = result.stdout.strip()
        stderr = result.stderr.strip()
        if result.returncode == 0:
            suffix = f" stdout={stdout[:200]!r}" if stdout else ""
            self.get_logger().info(
                f"Payload release command completed successfully.{suffix}"
            )
        else:
            command_ok = False
            self.get_logger().error(
                "Payload release command returned "
                f"{result.returncode}; stderr={stderr[:200]!r}"
            )
        self.payload_release_failed = not sphere_ok and not command_ok
        return not self.payload_release_failed

    def _retry_after_suppression_miss(self) -> bool:
        if self.payload_release_attempts >= self.payload_max_release_attempts:
            self.get_logger().error(
                "Suppression failed after "
                f"{self.payload_release_attempts}/{self.payload_max_release_attempts} "
                "payload attempts."
            )
            return False

        current_progress = self._terminal_base_servo_progress_m()
        self.suppression_retry_min_progress_m = (
            current_progress + self.suppression_retry_advance_m
        )
        self.payload_release_executed = False
        self.payload_release_failed = False
        self.payload_release_started_s = -1.0
        self.payload_name = ""
        self.overhead_ready_start_s = -1.0
        self.terminal_gimbal_command_start_s = -1.0
        self.get_logger().warning(
            "Payload miss is being used as suppression feedback; "
            f"continuing visual approach before retry "
            f"{self.payload_release_attempts + 1}/{self.payload_max_release_attempts}. "
            f"progress={current_progress:.1f}m, "
            f"retry_after={self.suppression_retry_min_progress_m:.1f}m"
        )
        self._transition(MissionState.APPROACH_SERVO)
        return True

    def _spawn_extinguisher_payload(self) -> bool:
        pose = self._pose_snapshot()
        if pose is None:
            current_x, current_y = self._current_xy()
            altitude_m = max(0.5, -self.last_setpoint[2])
        else:
            current_x = pose.x
            current_y = pose.y
            altitude_m = max(0.5, -pose.z)
        world_x, world_y = self._px4_ned_to_world_enu(current_x, current_y)
        world_z = max(
            self.payload_sphere_radius_m + 0.10,
            altitude_m - self.payload_release_drop_offset_m,
        )
        self.payload_name = f"extinguisher_payload_{int(perf_counter() * 1000)}"
        burst_bearing = self._payload_release_burst_bearing()
        ok = self.suppression_controller.spawn_payload_sphere(
            self.payload_name,
            world_x,
            world_y,
            world_z,
            self.payload_sphere_radius_m,
            self.payload_sphere_mass_kg,
            burst_bearing,
            self.payload_powder_burst_length_m,
            self.payload_powder_burst_lateral_spread_m,
        )
        if ok:
            burst_text = (
                f", directed_burst={self.payload_powder_burst_length_m:.1f}m "
                f"at {math.degrees(burst_bearing):.1f}deg"
                if burst_bearing is not None and self.payload_powder_burst_length_m > 0.1
                else ""
            )
            self.get_logger().info(
                "Extinguisher powder cloud released from current vehicle pose: "
                f"name={self.payload_name}, world_enu=({world_x:.2f}, {world_y:.2f}, {world_z:.2f})"
                f"{burst_text}"
            )
        else:
            self.get_logger().error("Failed to spawn extinguisher powder cloud.")
        return ok

    def _payload_release_burst_bearing(self) -> float | None:
        if self.visual_bearing_rad is None:
            yaw = self.last_setpoint[3]
            return yaw if math.isfinite(yaw) else None
        if self.last_visual_bearing_observation_s >= 0.0:
            max_age_s = max(self.fire_stale_hold_s + self.terminal_overhead_hold_s, 4.0)
            if perf_counter() - self.last_visual_bearing_observation_s <= max_age_s:
                return self.visual_bearing_rad
        yaw = self.last_setpoint[3]
        return yaw if math.isfinite(yaw) else self.visual_bearing_rad

    def _mark_suppression_success(
        self,
        contact_position: tuple[float, float, float] | None,
    ) -> None:
        if self.suppression_successful:
            return
        self.suppression_successful = True
        self.get_logger().info("Suppression verified: powder payload contacted the fire body.")
        if self.turn_fire_blue_on_success and not self.suppression_marked_blue:
            self.suppression_marked_blue = True
            if self.suppression_controller.mark_fire_suppressed_blue(contact_position):
                self.get_logger().info("Suppression marker active: fire changed to blue.")
            else:
                self.get_logger().warning("Suppression was verified, but blue marker spawn failed.")

    def _complete_mission(self, reason: str) -> None:
        if self.mission_complete:
            return
        self.mission_complete = True
        self.get_logger().info(f"Mission complete: {reason}.")
        if self.shutdown_after_complete:
            self.get_logger().info("Shutting down fire search mission node.")
            self.timer.cancel()

    def _configure_gimbal_if_needed(self) -> None:
        if self.gimbal_configured:
            return
        self.gimbal_configured = True
        self.get_logger().info("Using direct Gazebo gimbal control for SITL.")

    def _command_gimbal(self, pitch_rad: float, yaw_rad: float, force: bool = False) -> None:
        now_s = perf_counter()
        if not force and now_s - self.last_gimbal_command_s < self.gimbal_command_period_s:
            return
        self.gimbal_pitch_rad = self._clamp(
            pitch_rad,
            self.gimbal_min_pitch_rad,
            self.gimbal_max_pitch_rad,
        )
        self.gimbal_yaw_rad = self._wrap_pi(yaw_rad)
        self.gimbal_controller.publish(self.gimbal_pitch_rad, self.gimbal_yaw_rad)
        self.last_gimbal_command_s = now_s

    def _timer_callback(self) -> None:
        if self.mission_complete:
            return
        if self.state not in (MissionState.LAND, MissionState.COMPLETE):
            self._publish_offboard_control_mode()
        self.image_subscriber.poll_subscription()
        self.lidar_subscriber.poll_subscription()
        self.suppression_controller.poll_contact_subscription()
        self._configure_gimbal_if_needed()
        self._update_tracker_if_due()
        if self.state in (
            MissionState.SEARCH,
            MissionState.SMOKE_APPROACH,
            MissionState.VISUAL_LOCK,
            MissionState.APPROACH_SERVO,
            MissionState.OVERHEAD_SERVO,
            MissionState.HOVER_VERIFY,
            MissionState.HOVER_ABOVE,
        ):
            self._run_detector_if_due()

        if self.state == MissionState.PRESTREAM:
            self._command_gimbal(self.gimbal_search_pitch_rad, 0.0)
            self._publish_trajectory_setpoint(0.0, 0.0, -self.search_altitude_m, 0.0)
            self.counter += 1
            if self.counter >= 40:
                self._set_offboard_mode()
                self._arm()
                self._transition(MissionState.ARM_AND_CLIMB)
            return

        if self.state == MissionState.ARM_AND_CLIMB:
            self._command_gimbal(self.gimbal_search_pitch_rad, 0.0)
            self._publish_trajectory_setpoint(0.0, 0.0, -self.search_altitude_m, 0.0)
            if self._elapsed_state_s() - self.last_arm_retry_s >= 2.0:
                self.last_arm_retry_s = self._elapsed_state_s()
                self._set_offboard_mode()
                self._arm()
            if self._elapsed_state_s() >= 8.0 and self._near_altitude(self.search_altitude_m):
                self._transition(MissionState.SEARCH)
            return

        if self.state == MissionState.SEARCH:
            current_x, current_y = self._current_xy()
            observation = self._fresh_visual_observation(self.fire_stale_hold_s)
            if observation is not None:
                self._servo_gimbal_to_observation(observation)
                yaw = self._visual_body_yaw(observation)
                self._publish_trajectory_setpoint(
                    current_x, current_y, -self.search_altitude_m, yaw
                )
                if self._is_fire_like(observation):
                    self._transition(MissionState.VISUAL_LOCK)
                else:
                    self.last_smoke_bearing_seen_s = perf_counter()
                    self._transition(MissionState.SMOKE_APPROACH)
                return
            if perf_counter() - self.latest_smoke_seen_s <= self.smoke_peek_s:
                yaw = self.last_setpoint[3]
                self._log_smoke_search_cue()
            else:
                yaw = self.search_yaw_rate_rad_s * self._elapsed_state_s()
            self._command_gimbal(self.smoke_far_search_pitch_rad, 0.0)
            self._publish_trajectory_setpoint(current_x, current_y, -self.search_altitude_m, yaw)
            return

        if self.state == MissionState.SMOKE_APPROACH:
            observation = self._fresh_visual_observation(self.fire_stale_hold_s)
            if observation is not None:
                self._servo_gimbal_to_observation(observation)
                yaw = self._visual_body_yaw(observation)
                if self._is_fire_like(observation):
                    x, y, yaw = self._obstacle_avoidance_step_setpoint(
                        self.visual_bearing_rad if self.visual_bearing_rad is not None else yaw,
                        yaw,
                        self.smoke_approach_speed_m_s,
                        "smoke-to-fire handoff",
                    )
                    self._publish_trajectory_setpoint(x, y, -self.search_altitude_m, yaw)
                    self._transition(MissionState.VISUAL_LOCK)
                    return
                self.last_smoke_bearing_seen_s = perf_counter()
            else:
                yaw = self.last_setpoint[3]
                self._command_gimbal(self.smoke_far_search_pitch_rad, 0.0)

            if (
                self.visual_bearing_rad is None
                or perf_counter() - self.last_smoke_bearing_seen_s > self.smoke_coast_timeout_s
            ):
                self.get_logger().warning(
                    "Smoke bearing is stale and no fire has been reacquired; resuming search."
                )
                self._reset_vision_state()
                self._transition(MissionState.SEARCH)
                return

            bearing = self.visual_bearing_rad
            x, y, yaw = self._obstacle_avoidance_step_setpoint(
                bearing,
                yaw,
                self.smoke_approach_speed_m_s,
                "smoke approach",
            )
            self._publish_trajectory_setpoint(x, y, -self.search_altitude_m, yaw)
            self._log_smoke_approach()
            return

        if self.state == MissionState.VISUAL_LOCK:
            observation = self._fresh_visual_observation(self.fire_stale_search_s)
            current_x, current_y = self._current_xy()
            if observation is None:
                if self._elapsed_state_s() >= self.alignment_timeout_s:
                    self._reset_vision_state()
                    self._transition(MissionState.SEARCH)
                else:
                    self._command_gimbal(self.gimbal_search_pitch_rad, 0.0)
                self._publish_trajectory_setpoint(
                    current_x, current_y, -self.search_altitude_m, self.last_setpoint[3]
                )
                return
            self._servo_gimbal_to_observation(observation)
            yaw = self._visual_body_yaw(observation)
            self._publish_trajectory_setpoint(
                current_x, current_y, -self.search_altitude_m, yaw
            )
            approach_ready = self._can_approach_observation(observation)
            if self._is_smoke_only(observation) and self._elapsed_state_s() >= self.smoke_lock_timeout_s:
                self.ignore_smoke_until_s = perf_counter() + self.smoke_reacquire_cooldown_s
                self.get_logger().warning(
                    "Smoke cue did not reveal a fire/color base in time; resuming search."
                )
                self._reset_vision_state()
                self._transition(MissionState.SEARCH)
                return
            if (
                approach_ready
                and self._approach_image_centered(observation)
            ):
                if self.last_visual_lock_s < 0.0:
                    self.last_visual_lock_s = perf_counter()
                    self.get_logger().info("Visual target locked; beginning servo approach.")
                elif perf_counter() - self.last_visual_lock_s >= 0.3:
                    self._transition(MissionState.APPROACH_SERVO)
            else:
                self.last_visual_lock_s = -1.0
            return

        if self.state == MissionState.APPROACH_SERVO:
            observation = self._fresh_fire_observation(self.fire_stale_hold_s)
            if observation is None:
                self._hold_or_reacquire()
                return
            self._servo_gimbal_to_observation(observation)
            if self._elapsed_state_s() >= self.visual_approach_timeout_s:
                self.get_logger().warning(
                    "Visual approach timed out before overhead verification; returning to search."
                )
                self._reset_vision_state()
                self._transition(MissionState.SEARCH)
                return
            if self._visual_overhead_ready(observation):
                self._set_visual_overhead_target(observation)
                self._transition(MissionState.HOVER_VERIFY)
                return
            if self._terminal_base_servo_active(observation):
                x, y, yaw = self._terminal_base_servo_step_setpoint(observation)
            else:
                self.terminal_gimbal_command_start_s = -1.0
                x, y, yaw = self._visual_servo_step_setpoint(observation)
            self._publish_trajectory_setpoint(x, y, -self.hover_altitude_m, yaw)
            return

        if self.state == MissionState.OVERHEAD_SERVO:
            observation = self._fresh_fire_observation(self.fire_stale_hold_s)
            if observation is None:
                self._hold_or_reacquire()
                return
            self._servo_gimbal_to_observation(observation)
            if self._visual_overhead_ready(observation):
                self._set_visual_overhead_target(observation)
                self._transition(MissionState.HOVER_VERIFY)
                return
            x, y, yaw = self._terminal_base_servo_step_setpoint(observation)
            self._publish_trajectory_setpoint(x, y, -self.hover_altitude_m, yaw)
            self._log_visual_overhead_wait(observation)
            return

        if self.state == MissionState.HOVER_VERIFY:
            observation = self._fresh_fire_observation(self.fire_stale_hold_s)
            if observation is not None:
                self._command_gimbal(self.gimbal_min_pitch_rad, 0.0, force=True)
                if not self._visual_overhead_ready(observation):
                    self.get_logger().info(
                        "Hover verify rejected: fire base is not visually overhead; resuming terminal servo."
                    )
                    self._transition(MissionState.OVERHEAD_SERVO)
                    return
                self._set_visual_overhead_target(observation)
            target = self.estimated_fire_target
            if target is None:
                self._transition(MissionState.OVERHEAD_SERVO)
                return
            self._publish_trajectory_setpoint(
                target.x, target.y, -self.hover_altitude_m, self._yaw_to_target(target)
            )
            if self._visual_overhead_held():
                self._log_hover_verification(observation)
                self._transition(MissionState.HOVER_ABOVE)
            return

        if self.state == MissionState.HOVER_ABOVE:
            observation = self._fresh_fire_observation(self.fire_stale_hold_s)
            if observation is not None:
                self._command_gimbal(self.gimbal_min_pitch_rad, 0.0, force=True)
                if not self._visual_overhead_ready(observation):
                    self.get_logger().info(
                        "Hover correction: fire base is not visually overhead; resuming terminal servo."
                    )
                    self._transition(MissionState.OVERHEAD_SERVO)
                    return
                self._set_visual_overhead_target(observation)
            target = self.estimated_fire_target
            if target is None:
                return
            self._publish_trajectory_setpoint(
                target.x, target.y, -self.hover_altitude_m, self._yaw_to_target(target)
            )
            self._transition(MissionState.PAYLOAD_RELEASE)
            return

        if self.state == MissionState.PAYLOAD_RELEASE:
            target = self.estimated_fire_target
            if target is not None:
                self._publish_trajectory_setpoint(
                    target.x, target.y, -self.hover_altitude_m, self._yaw_to_target(target)
                )
            if self._execute_payload_release_if_needed():
                self._transition(MissionState.SUPPRESSION_VERIFY)
                return
            if self.payload_release_failed:
                self.get_logger().error("Payload release failed; ending suppression attempt.")
                if self.land_after_payload_release:
                    self._transition(MissionState.LAND)
                else:
                    self._transition(MissionState.COMPLETE)
                    self._complete_mission("payload release failed")
            return

        if self.state == MissionState.SUPPRESSION_VERIFY:
            target = self.estimated_fire_target
            if target is not None:
                self._publish_trajectory_setpoint(
                    target.x, target.y, -self.hover_altitude_m, self._yaw_to_target(target)
                )
            contact_detected, contact_position = self.suppression_controller.contact_result()
            if contact_detected:
                self._mark_suppression_success(contact_position)
                if self.land_after_payload_release:
                    self._transition(MissionState.LAND)
                else:
                    self._transition(MissionState.COMPLETE)
                    self._complete_mission("suppression successful")
                return
            if self._elapsed_state_s() >= self.suppression_verify_timeout_s:
                self.get_logger().error(
                    "Suppression verification timed out: powder payload did not contact the fire body."
                )
                if self._retry_after_suppression_miss():
                    return
                if self.land_after_payload_release:
                    self._transition(MissionState.LAND)
                else:
                    self._transition(MissionState.COMPLETE)
                    self._complete_mission("suppression failed")
            return

        if self.state == MissionState.LAND:
            self._send_land_command_if_due()
            if self.land_detected:
                self._transition(MissionState.COMPLETE)
                if self.suppression_successful:
                    self._complete_mission("suppression successful; landing detected")
                else:
                    self._complete_mission("suppression failed; landing detected")
                return
            landing_timeout_s = self.landing_timeout_s
            if self.suppression_successful:
                landing_timeout_s = min(
                    self.landing_timeout_s,
                    max(1.0, self.successful_suppression_landing_timeout_s),
                )
            if self._elapsed_state_s() >= landing_timeout_s:
                self.get_logger().warning(
                    "Landing timeout elapsed after payload release; completing mission anyway."
                )
                self._transition(MissionState.COMPLETE)
                if self.suppression_successful:
                    self._complete_mission("suppression successful; landing timeout")
                else:
                    self._complete_mission("suppression failed; landing timeout")
            return

    def _fresh_target_observation(self) -> FireObservation | None:
        observation = self.target_observation
        if observation is None:
            return None
        if perf_counter() - observation.observed_s > self.tracker_max_age_s:
            return None
        return observation

    def _fresh_fire_observation(self, max_age_s: float | None = None) -> FireObservation | None:
        observation = self.target_observation
        if not self._is_fire_like(observation):
            return None
        age_s = perf_counter() - observation.observed_s
        if age_s > (self.fire_stale_hold_s if max_age_s is None else max_age_s):
            return None
        return observation

    def _fresh_visual_observation(self, max_age_s: float) -> FireObservation | None:
        observation = self.target_observation
        if observation is None:
            return None
        if self._is_smoke_only(observation) and perf_counter() < self.ignore_smoke_until_s:
            return None
        if perf_counter() - observation.observed_s > max_age_s:
            return None
        return observation

    def _log_smoke_search_cue(self) -> None:
        now_s = perf_counter()
        if now_s - self.last_smoke_cue_log_s < 1.0:
            return
        self.last_smoke_cue_log_s = now_s
        self.get_logger().info(
            "Smoke cue seen during search; briefly holding yaw while waiting for a fire cue."
        )

    def _update_tracker_if_due(self) -> None:
        if not self.enable_tracker:
            return
        with self.tracker_lock:
            tracker = self.tracker
        if tracker is None:
            return

        frame, frame_id = self.image_subscriber.latest_frame()
        if frame is None or frame_id == self.tracker_frame_id:
            return

        with self.tracker_lock:
            tracker = self.tracker
            if tracker is None:
                return
            ok, bbox = tracker.update(frame)
            if not ok:
                return
            self.tracker_frame_id = frame_id

        x, y, w, h = bbox
        height, width = frame.shape[:2]
        x1 = self._clamp(float(x), 0.0, float(width - 1))
        y1 = self._clamp(float(y), 0.0, float(height - 1))
        x2 = self._clamp(float(x + w), 0.0, float(width - 1))
        y2 = self._clamp(float(y + h), 0.0, float(height - 1))
        if x2 - x1 < 4.0 or y2 - y1 < 4.0:
            return

        observed_s = perf_counter()
        self.target_observation = FireObservation(
            label=self.tracker_label,
            confidence=self.tracker_confidence * 0.8,
            bbox_x1=x1,
            bbox_y1=y1,
            bbox_x2=x2,
            bbox_y2=y2,
            bbox_center_x=(x1 + x2) / 2.0,
            bbox_center_y=(y1 + y2) / 2.0,
            frame_width=width,
            frame_height=height,
            observed_s=observed_s,
            source="tracker",
        )
        self.tracker_last_update_s = observed_s

    def _start_tracker(self, frame: np.ndarray, observation: FireObservation) -> None:
        if not self.enable_tracker:
            return
        tracker = self._make_tracker()
        if tracker is None:
            return
        height, width = frame.shape[:2]
        x1 = self._clamp(observation.bbox_x1, 0.0, float(width - 1))
        y1 = self._clamp(observation.bbox_y1, 0.0, float(height - 1))
        x2 = self._clamp(observation.bbox_x2, 0.0, float(width - 1))
        y2 = self._clamp(observation.bbox_y2, 0.0, float(height - 1))
        bbox = (x1, y1, max(4.0, x2 - x1), max(4.0, y2 - y1))
        try:
            tracker.init(frame, bbox)
        except cv2.error:
            return
        with self.tracker_lock:
            self.tracker = tracker
            self.tracker_frame_id = self.last_processed_frame_id
            self.tracker_label = observation.label
            self.tracker_confidence = observation.confidence
            self.tracker_last_update_s = observation.observed_s

    def _make_tracker(self):
        if hasattr(cv2, "TrackerMIL_create"):
            return cv2.TrackerMIL_create()
        legacy = getattr(cv2, "legacy", None)
        if legacy is not None and hasattr(legacy, "TrackerMOSSE_create"):
            return legacy.TrackerMOSSE_create()
        return None

    def _observation_center_error(self, observation: FireObservation) -> float:
        error_x = (observation.bbox_center_x - observation.frame_width / 2.0) / observation.frame_width
        error_y = (observation.bbox_center_y - observation.frame_height / 2.0) / observation.frame_height
        return math.hypot(error_x, error_y)

    def _observation_horizontal_error(self, observation: FireObservation) -> float:
        return abs(observation.bbox_center_x - observation.frame_width / 2.0) / observation.frame_width

    def _observation_vertical_error(self, observation: FireObservation) -> float:
        return abs(observation.bbox_center_y - observation.frame_height / 2.0) / observation.frame_height

    def _observation_aim_errors(self, observation: FireObservation) -> tuple[float, float]:
        aim_x, aim_y = self._gimbal_aim_pixel(observation)
        horizontal_error = abs(aim_x - observation.frame_width / 2.0) / max(
            float(observation.frame_width),
            1.0,
        )
        vertical_error = abs(aim_y - observation.frame_height / 2.0) / max(
            float(observation.frame_height),
            1.0,
        )
        return horizontal_error, vertical_error

    def _approach_image_centered(self, observation: FireObservation) -> bool:
        horizontal_error, vertical_error = self._observation_aim_errors(observation)
        return (
            horizontal_error <= self.approach_center_gate_fraction
            and vertical_error <= self.approach_vertical_gate_fraction
        )

    def _servo_gimbal_to_observation(self, observation: FireObservation) -> None:
        aim_x, aim_y = self._gimbal_aim_pixel(observation)
        horizontal_angle, vertical_angle = self._pixel_angles(
            aim_x,
            aim_y,
            observation.frame_width,
            observation.frame_height,
        )
        pitch_step = self._clamp(
            -vertical_angle * self.gimbal_lock_gain,
            -self.gimbal_max_step_rad,
            self.gimbal_max_step_rad,
        )
        yaw_step = self._clamp(
            horizontal_angle * self.gimbal_lock_gain,
            -self.gimbal_max_step_rad,
            self.gimbal_max_step_rad,
        )
        pitch = self.gimbal_pitch_rad + pitch_step
        self._command_gimbal(pitch, 0.0)
        now_s = perf_counter()
        if now_s - self.last_gimbal_servo_log_s >= 1.0:
            self.last_gimbal_servo_log_s = now_s
            self.get_logger().info(
                "Gimbal servo: "
                f"center_error={self._observation_center_error(observation):.3f}, "
                f"pixel=({observation.bbox_center_x:.0f}, {observation.bbox_center_y:.0f}), "
                f"aim=({aim_x:.0f}, {aim_y:.0f}), "
                f"step=({math.degrees(pitch_step):.1f}deg pitch, body_yaw {math.degrees(yaw_step):.1f}deg), "
                f"cmd=({math.degrees(self.gimbal_pitch_rad):.1f}deg pitch, "
                f"{math.degrees(self.gimbal_yaw_rad):.1f}deg yaw)"
            )

    def _gimbal_aim_pixel(self, observation: FireObservation) -> tuple[float, float]:
        if not self._is_smoke_only(observation):
            return observation.bbox_center_x, observation.bbox_center_y
        aim_y = max(
            observation.bbox_y2 + observation.frame_height * 0.18,
            observation.frame_height * 0.55,
        )
        return observation.bbox_center_x, min(aim_y, observation.frame_height - 1.0)

    def _visual_body_yaw(self, observation: FireObservation) -> float:
        pose = self._pose_snapshot()
        heading = self.last_setpoint[3] if pose is None else pose.heading
        horizontal_angle, _ = self._pixel_angles(
            observation.bbox_center_x,
            observation.bbox_center_y,
            observation.frame_width,
            observation.frame_height,
        )
        self._update_visual_bearing(observation, pose)
        yaw_step = self._clamp(
            horizontal_angle * self.alignment_yaw_gain,
            -self.alignment_max_yaw_step_rad,
            self.alignment_max_yaw_step_rad,
        )
        return self._wrap_pi(heading + yaw_step)

    def _measured_observation_bearing(
        self,
        observation: FireObservation,
        pose: PoseSnapshot | None = None,
    ) -> float | None:
        if pose is None:
            pose = self._pose_snapshot()
        if pose is None:
            return None
        horizontal_angle, _ = self._pixel_angles(
            observation.bbox_center_x,
            observation.bbox_center_y,
            observation.frame_width,
            observation.frame_height,
        )
        return self._wrap_pi(pose.heading + horizontal_angle)

    def _update_visual_bearing(
        self,
        observation: FireObservation,
        pose: PoseSnapshot | None = None,
    ) -> float | None:
        if observation.source == "hold":
            return self.visual_bearing_rad
        if (
            self.visual_bearing_rad is not None
            and observation.observed_s <= self.last_visual_bearing_observation_s
        ):
            return self.visual_bearing_rad
        measured = self._measured_observation_bearing(observation, pose)
        if measured is None:
            return self.visual_bearing_rad
        self.last_visual_bearing_observation_s = observation.observed_s
        if self.visual_bearing_rad is None:
            self.visual_bearing_rad = measured
            self._log_visual_bearing("locked", measured, 0.0)
            return self.visual_bearing_rad

        error = self._wrap_pi(measured - self.visual_bearing_rad)
        if abs(error) > self.visual_bearing_gate_rad:
            self._log_visual_bearing("ignored_jump", measured, error)
            return self.visual_bearing_rad

        alpha = self.visual_bearing_filter_alpha
        if self.state in (
            MissionState.APPROACH_SERVO,
            MissionState.OVERHEAD_SERVO,
            MissionState.HOVER_VERIFY,
            MissionState.HOVER_ABOVE,
        ):
            alpha = min(alpha, 0.25)
        self.visual_bearing_rad = self._wrap_pi(self.visual_bearing_rad + error * alpha)
        self._log_visual_bearing("refined", measured, error)
        return self.visual_bearing_rad

    def _log_visual_bearing(self, action: str, measured: float, error: float) -> None:
        now_s = perf_counter()
        if now_s - self.last_visual_bearing_log_s < 1.0:
            return
        self.last_visual_bearing_log_s = now_s
        locked = self.visual_bearing_rad if self.visual_bearing_rad is not None else measured
        self.get_logger().info(
            "Visual bearing "
            f"{action}: measured={math.degrees(measured):.1f}deg, "
            f"locked={math.degrees(locked):.1f}deg, "
            f"error={math.degrees(error):.1f}deg"
        )

    def _pixel_angles(
        self,
        pixel_x: float,
        pixel_y: float,
        frame_width: int,
        frame_height: int,
    ) -> tuple[float, float]:
        width = float(frame_width)
        height = float(frame_height)
        fx = (width / 2.0) / math.tan(self.camera_horizontal_fov_rad / 2.0)
        vertical_fov = self._camera_vertical_fov_rad(frame_width, frame_height)
        fy = (height / 2.0) / math.tan(vertical_fov / 2.0)
        horizontal_angle = math.atan((pixel_x - width / 2.0) / fx)
        vertical_down_angle = math.atan((pixel_y - height / 2.0) / fy)
        return horizontal_angle, vertical_down_angle

    def _update_ground_target_from_observation(
        self,
        observation: FireObservation,
    ) -> GroundTarget | None:
        pose_snapshot = self._pose_snapshot()
        projected = self._project_gimbal_observation_to_ground(observation, pose_snapshot)
        if projected is None:
            return None
        target_x, target_y, target_range, source = projected

        previous = self.estimated_fire_target
        if previous is None:
            filtered_x = target_x
            filtered_y = target_y
            action = "accepted"
        else:
            alpha = self.target_filter_alpha
            filtered_x = previous.x * (1.0 - alpha) + target_x * alpha
            filtered_y = previous.y * (1.0 - alpha) + target_y * alpha
            action = "refined"

        target = GroundTarget(
            x=filtered_x,
            y=filtered_y,
            confidence=observation.confidence,
            observed_s=observation.observed_s,
            range_m=target_range,
            source_label=source,
        )
        self.estimated_fire_target = target
        self.projection_samples.append(
            ProjectionSample(filtered_x, filtered_y, observation.observed_s)
        )
        self._prune_projection_samples()
        self.get_logger().info(
            f"Vision ground target {action}: "
            f"target_ned=({filtered_x:.1f}, {filtered_y:.1f}), "
            f"raw=({target_x:.1f}, {target_y:.1f}), range={target_range:.1f}m, "
            f"source={source}, depression={math.degrees(self._current_depression_angle()):.1f}deg"
        )
        return target

    def _project_gimbal_observation_to_ground(
        self,
        observation: FireObservation,
        pose_snapshot: PoseSnapshot | None,
    ) -> tuple[float, float, float, str] | None:
        if pose_snapshot is None:
            return None
        if observation.source == "hold":
            return None
        if "fire" in observation.label.lower():
            return None

        anchor = self._projection_anchor_observation(observation)
        if anchor.source == "hold":
            return None
        if "fire" in anchor.label.lower():
            return None
        pixel_x = anchor.bbox_center_x
        pixel_y = min(
            max(anchor.bbox_y2, 0.0),
            anchor.frame_height * (1.0 - self.fire_bbox_bottom_margin_fraction),
        )
        horizontal_angle, vertical_down_angle = self._pixel_angles(
            pixel_x,
            pixel_y,
            anchor.frame_width,
            anchor.frame_height,
        )
        depression_angle = -self.gimbal_pitch_rad + vertical_down_angle
        if depression_angle < self.min_ground_depression_rad:
            return None

        altitude_m = -pose_snapshot.z
        if altitude_m <= 0.3:
            return None
        ground_range = altitude_m / math.tan(depression_angle)
        if ground_range <= 0.0 or ground_range > self.max_ground_target_range_m:
            return None

        label = anchor.label.lower()
        is_smoke_only = "smoke" in label and "fire" not in label
        if is_smoke_only and not self.allow_smoke_ground_fallback:
            self._log_projection_gate(
                "smoke-only ground projection is disabled until a fire-base cue is visible",
                anchor.label,
                ground_range,
                pixel_y / float(anchor.frame_height),
                depression_angle,
            )
            return None
        bottom_fraction = pixel_y / float(anchor.frame_height)
        if is_smoke_only and bottom_fraction < self.smoke_projection_min_bottom_fraction:
            self._log_projection_gate(
                "smoke bottom is too high in the frame",
                anchor.label,
                ground_range,
                bottom_fraction,
                depression_angle,
            )
            return None
        if self.estimated_fire_target is None:
            min_initial_range = self.initial_projection_min_range_m
            if is_smoke_only:
                min_initial_range = max(min_initial_range, self.smoke_projection_min_range_m)
            if ground_range < min_initial_range and not self._bearing_approach_has_closed():
                self._log_projection_gate(
                    "initial range is too close for a first ground target",
                    anchor.label,
                    ground_range,
                    bottom_fraction,
                    depression_angle,
                )
                return None

        bearing = self._wrap_pi(pose_snapshot.heading + horizontal_angle)
        target_x = pose_snapshot.x + math.cos(bearing) * ground_range
        target_y = pose_snapshot.y + math.sin(bearing) * ground_range
        return target_x, target_y, ground_range, anchor.label

    def _projection_anchor_observation(self, observation: FireObservation) -> FireObservation:
        fire_observation = self.latest_fire_observation
        if (
            fire_observation is not None
            and perf_counter() - fire_observation.observed_s <= self.tracker_max_age_s
        ):
            return fire_observation
        return observation

    def _current_depression_angle(self) -> float:
        return max(0.0, -self.gimbal_pitch_rad)

    def _bearing_step_setpoint(
        self,
        speed_m_s: float,
        altitude_m: float,
        observation: FireObservation | None = None,
    ) -> tuple[float, float, float]:
        pose = self._pose_snapshot()
        current_x, current_y = self._current_xy()
        heading = self.last_setpoint[3] if pose is None else pose.heading
        yaw = self._visual_body_yaw(observation) if observation is not None else heading
        bearing = self.visual_bearing_rad if self.visual_bearing_rad is not None else yaw
        lookahead_m = max(0.5, speed_m_s * 0.75)
        setpoint = (
            current_x + math.cos(bearing) * lookahead_m,
            current_y + math.sin(bearing) * lookahead_m,
            yaw,
        )
        now_s = perf_counter()
        if now_s - self.last_bearing_approach_log_s >= 1.0:
            self.last_bearing_approach_log_s = now_s
            self.get_logger().info(
                "Bearing visual approach: "
                f"pos=({current_x:.1f}, {current_y:.1f}), "
                f"setpoint=({setpoint[0]:.1f}, {setpoint[1]:.1f}), "
                f"bearing={math.degrees(bearing):.1f}deg, "
                f"yaw={math.degrees(yaw):.1f}deg, "
                f"gimbal=({math.degrees(self.gimbal_pitch_rad):.1f}deg pitch, "
                f"{math.degrees(self.gimbal_yaw_rad):.1f}deg yaw)"
            )
        return setpoint

    def _obstacle_avoidance_step_setpoint(
        self,
        bearing: float,
        yaw: float,
        speed_m_s: float,
        context: str,
        default_setpoint: tuple[float, float, float] | None = None,
    ) -> tuple[float, float, float]:
        current_x, current_y = self._current_xy()
        scan = self._fresh_lidar_scan()
        if scan is None:
            self._warn_missing_lidar_if_due(context)
            self.avoid_side = None
            if default_setpoint is not None:
                return default_setpoint
            lookahead_m = max(0.35, speed_m_s * 0.75)
            return (
                current_x + math.cos(bearing) * lookahead_m,
                current_y + math.sin(bearing) * lookahead_m,
                yaw,
            )

        front_clearance = self._lidar_min_range(scan, 0.0, self.obstacle_front_width_rad)
        left_clearance = self._lidar_min_range(scan, math.pi / 2.0, self.obstacle_side_width_rad)
        right_clearance = self._lidar_min_range(scan, -math.pi / 2.0, self.obstacle_side_width_rad)

        blocked = front_clearance < self.obstacle_trigger_distance_m
        if not blocked and front_clearance >= self.obstacle_clear_distance_m:
            self.avoid_side = None

        if not blocked and self.avoid_side is None:
            if default_setpoint is not None:
                return default_setpoint
            lookahead_m = max(0.35, speed_m_s * 0.75)
            return (
                current_x + math.cos(bearing) * lookahead_m,
                current_y + math.sin(bearing) * lookahead_m,
                yaw,
            )

        if self.avoid_side is None:
            self.avoid_side = "left" if left_clearance >= right_clearance else "right"

        selected_clearance = left_clearance if self.avoid_side == "left" else right_clearance
        if selected_clearance < self.obstacle_min_side_clearance_m:
            other_side = "right" if self.avoid_side == "left" else "left"
            other_clearance = right_clearance if other_side == "right" else left_clearance
            if other_clearance > selected_clearance:
                self.avoid_side = other_side
                selected_clearance = other_clearance

        forward_speed = speed_m_s * self.obstacle_forward_speed_scale
        lateral_speed = self.obstacle_lateral_speed_m_s
        lateral_bearing = (
            yaw - math.pi / 2.0
            if self.avoid_side == "left"
            else yaw + math.pi / 2.0
        )
        lookahead_s = 0.75
        x = current_x + (
            math.cos(bearing) * forward_speed
            + math.cos(lateral_bearing) * lateral_speed
        ) * lookahead_s
        y = current_y + (
            math.sin(bearing) * forward_speed
            + math.sin(lateral_bearing) * lateral_speed
        ) * lookahead_s
        self._log_obstacle_avoidance(
            context,
            front_clearance,
            left_clearance,
            right_clearance,
            selected_clearance,
        )
        return x, y, yaw

    def _fresh_lidar_scan(self) -> LidarSnapshot | None:
        scan = self.lidar_subscriber.latest_scan()
        if scan is None:
            return None
        if perf_counter() - scan.observed_s > self.lidar_scan_max_age_s:
            return None
        return scan

    def _lidar_min_range(
        self,
        scan: LidarSnapshot,
        center_angle: float,
        width_rad: float,
    ) -> float:
        half_width = max(width_rad / 2.0, scan.angle_step)
        best = math.inf
        for index, distance in enumerate(scan.ranges):
            if not math.isfinite(distance):
                distance = scan.range_max
            if distance <= scan.range_min:
                continue
            angle = self._wrap_pi(scan.angle_min + index * scan.angle_step)
            if abs(self._wrap_pi(angle - center_angle)) <= half_width:
                best = min(best, self._clamp(distance, scan.range_min, scan.range_max))
        return scan.range_max if best == math.inf else best

    def _warn_missing_lidar_if_due(self, context: str) -> None:
        now_s = perf_counter()
        if now_s - self.last_lidar_missing_warn_s < 2.0:
            return
        self.last_lidar_missing_warn_s = now_s
        self.get_logger().warning(
            f"No fresh lidar scan during {context}; continuing slowly without obstacle avoidance."
        )

    def _log_obstacle_avoidance(
        self,
        context: str,
        front_clearance: float,
        left_clearance: float,
        right_clearance: float,
        selected_clearance: float,
    ) -> None:
        now_s = perf_counter()
        if now_s - self.last_obstacle_avoid_log_s < 0.8:
            return
        self.last_obstacle_avoid_log_s = now_s
        self.get_logger().info(
            "Obstacle avoidance: "
            f"context={context}, side={self.avoid_side}, "
            f"front={front_clearance:.1f}m, left={left_clearance:.1f}m, "
            f"right={right_clearance:.1f}m, selected={selected_clearance:.1f}m"
        )

    def _log_smoke_approach(self) -> None:
        now_s = perf_counter()
        if now_s - self.last_smoke_approach_log_s < 1.0:
            return
        self.last_smoke_approach_log_s = now_s
        current_x, current_y = self._current_xy()
        bearing = self.visual_bearing_rad if self.visual_bearing_rad is not None else self.last_setpoint[3]
        smoke_age_s = max(0.0, now_s - self.last_smoke_bearing_seen_s)
        self.get_logger().info(
            "Smoke-guided approach: "
            f"pos=({current_x:.1f}, {current_y:.1f}), "
            f"bearing={math.degrees(bearing):.1f}deg, "
            f"last_smoke_age={smoke_age_s:.1f}s, avoid_side={self.avoid_side}"
        )

    def _visual_servo_step_setpoint(
        self,
        observation: FireObservation,
        max_speed_m_s: float | None = None,
    ) -> tuple[float, float, float]:
        current_x, current_y = self._current_xy()
        yaw = self._visual_body_yaw(observation)
        horizontal_error, vertical_error = self._observation_aim_errors(observation)
        speed_m_s = self.visual_servo_max_speed_m_s if max_speed_m_s is None else max_speed_m_s

        if (
            horizontal_error > self.approach_hard_center_limit_fraction
            or vertical_error > self.approach_hard_vertical_limit_fraction
        ):
            now_s = perf_counter()
            if now_s - self.last_bearing_approach_log_s >= 1.0:
                self.last_bearing_approach_log_s = now_s
                self.get_logger().info(
                    "Visual approach holding XY because the fire is near the image edge: "
                    f"horizontal_error={horizontal_error:.3f}/{self.approach_hard_center_limit_fraction:.3f}, "
                    f"vertical_error={vertical_error:.3f}/{self.approach_hard_vertical_limit_fraction:.3f}, "
                    f"yaw={math.degrees(yaw):.1f}deg"
                )
            return current_x, current_y, yaw

        error_ratio = max(
            horizontal_error / max(self.approach_center_gate_fraction, 1e-6),
            vertical_error / max(self.approach_vertical_gate_fraction, 1e-6),
        )
        speed_scale = self._clamp(
            1.0 - max(0.0, error_ratio - 1.0) * 0.35,
            self.approach_min_speed_scale,
            1.0,
        )
        lookahead_m = max(0.35, speed_m_s * 0.75 * speed_scale)
        bearing = self.visual_bearing_rad if self.visual_bearing_rad is not None else yaw
        x = current_x + math.cos(bearing) * lookahead_m
        y = current_y + math.sin(bearing) * lookahead_m
        x, y, yaw = self._obstacle_avoidance_step_setpoint(
            bearing,
            yaw,
            speed_m_s * speed_scale,
            "visual approach",
            default_setpoint=(x, y, yaw),
        )

        now_s = perf_counter()
        if now_s - self.last_bearing_approach_log_s >= 1.0:
            self.last_bearing_approach_log_s = now_s
            self.get_logger().info(
                "Visual approach step: "
                f"pos=({current_x:.1f}, {current_y:.1f}), "
                f"setpoint=({x:.1f}, {y:.1f}), "
                f"horizontal_error={horizontal_error:.3f}, "
                f"vertical_error={vertical_error:.3f}, "
                f"speed_scale={speed_scale:.2f}, "
                f"bearing={math.degrees(bearing):.1f}deg, "
                f"yaw={math.degrees(yaw):.1f}deg, "
                f"gimbal={math.degrees(self.gimbal_pitch_rad):.1f}deg pitch"
            )
        return x, y, yaw

    def _terminal_base_servo_active(self, observation: FireObservation) -> bool:
        if self._suppression_retry_advance_pending():
            self._log_suppression_retry_advance()
            return False
        return (
            observation.bbox_y2 / max(float(observation.frame_height), 1.0)
            >= self.terminal_base_servo_start_bottom_fraction
            and self._terminal_base_servo_progress_m()
            >= self.terminal_base_servo_min_progress_m
        )

    def _terminal_base_servo_step_setpoint(
        self,
        observation: FireObservation,
    ) -> tuple[float, float, float]:
        self._command_gimbal(self.gimbal_min_pitch_rad, 0.0, force=True)
        now_s = perf_counter()
        if self.terminal_gimbal_command_start_s < 0.0:
            self.terminal_gimbal_command_start_s = now_s
        current_x, current_y = self._current_xy()
        yaw = self._visual_body_yaw(observation)
        if not self._terminal_gimbal_image_ready(observation):
            self._log_terminal_gimbal_settle(observation)
            return current_x, current_y, yaw

        base_x, base_y = self._observation_fire_base_pixel(observation)
        target_x, target_y = self._target_overhead_pixel(
            observation.frame_width,
            observation.frame_height,
        )
        error_x = (base_x - target_x) / max(float(observation.frame_width), 1.0)
        error_y = (base_y - target_y) / max(float(observation.frame_height), 1.0)
        max_step = max(0.2, self.terminal_servo_max_speed_m_s * 0.75)
        forward_step = self._clamp(
            -error_y * self.terminal_base_servo_gain_m,
            -max_step,
            max_step,
        )
        lateral_step = self._clamp(
            -error_x * self.terminal_base_servo_gain_m,
            -max_step,
            max_step,
        )
        forward_x = math.cos(yaw)
        forward_y = math.sin(yaw)
        right_x = math.cos(yaw + math.pi / 2.0)
        right_y = math.sin(yaw + math.pi / 2.0)
        x = current_x + forward_x * forward_step + right_x * lateral_step
        y = current_y + forward_y * forward_step + right_y * lateral_step

        now_s = perf_counter()
        if now_s - self.last_bearing_approach_log_s >= 1.0:
            self.last_bearing_approach_log_s = now_s
            metrics = self._visual_overhead_metrics(observation)
            self.get_logger().info(
                "Terminal base servo: "
                f"pos=({current_x:.1f}, {current_y:.1f}), "
                f"setpoint=({x:.1f}, {y:.1f}), "
                f"base=({base_x:.0f}, {base_y:.0f}), "
                f"nadir=({target_x:.0f}, {target_y:.0f}), "
                f"base_error={metrics['center_error']:.3f}, "
                f"offset_est={metrics['offset_m']:.2f}m, "
                f"yaw={math.degrees(yaw):.1f}deg"
            )
        return x, y, yaw

    def _initial_projection_ready(self) -> bool:
        if len(self.projection_samples) < 3:
            return False
        samples = list(self.projection_samples)
        recent = [
            sample
            for sample in samples
            if samples[-1].observed_s - sample.observed_s <= self.projection_lock_time_s
        ]
        if len(recent) < 3:
            return False
        if recent[-1].observed_s - recent[0].observed_s < self.projection_lock_time_s:
            return False
        mean_x = sum(sample.x for sample in recent) / len(recent)
        mean_y = sum(sample.y for sample in recent) / len(recent)
        max_spread = max(math.hypot(sample.x - mean_x, sample.y - mean_y) for sample in recent)
        ready = max_spread <= self.projection_lock_radius_m
        now_s = perf_counter()
        if not ready and now_s - self.last_projection_lock_wait_log_s >= 1.0:
            self.last_projection_lock_wait_log_s = now_s
            self.get_logger().info(
                "Waiting for projection lock: "
                f"samples={len(recent)}, spread={max_spread:.1f}m"
            )
        return ready

    def _bearing_approach_has_closed(self) -> bool:
        return self._bearing_approach_progress_m() >= self.initial_projection_min_range_m

    def _bearing_approach_progress_m(self) -> float:
        if self.approach_start_xy is None:
            return 0.0
        current_x, current_y = self._current_xy()
        start_x, start_y = self.approach_start_xy
        return math.hypot(current_x - start_x, current_y - start_y)

    def _terminal_base_servo_progress_m(self) -> float:
        current_x, current_y = self._current_xy()
        return max(
            self._bearing_approach_progress_m(),
            math.hypot(current_x, current_y),
        )

    def _terminal_gimbal_image_ready(self, observation: FireObservation) -> bool:
        if self.terminal_gimbal_command_start_s < 0.0:
            return False
        ready_s = self.terminal_gimbal_command_start_s + self.terminal_gimbal_settle_s
        return perf_counter() >= ready_s and observation.observed_s >= ready_s

    def _log_terminal_gimbal_settle(self, observation: FireObservation) -> None:
        now_s = perf_counter()
        if now_s - self.last_terminal_settle_log_s < 1.0:
            return
        self.last_terminal_settle_log_s = now_s
        ready_s = self.terminal_gimbal_command_start_s + self.terminal_gimbal_settle_s
        image_age_after_ready_s = observation.observed_s - ready_s
        self.get_logger().info(
            "Terminal gimbal settling: "
            f"progress={self._terminal_base_servo_progress_m():.1f}m, "
            f"need_fresh_image_after={self.terminal_gimbal_settle_s:.1f}s, "
            f"image_delta={image_age_after_ready_s:.2f}s"
        )

    def _log_projection_gate(
        self,
        reason: str,
        label: str,
        ground_range: float,
        bottom_fraction: float,
        depression_angle: float,
    ) -> None:
        now_s = perf_counter()
        if now_s - self.last_projection_gate_log_s < 1.0:
            return
        self.last_projection_gate_log_s = now_s
        self.get_logger().info(
            "Projection gated: "
            f"{reason}; label={label}, range={ground_range:.1f}m, "
            f"bottom={bottom_fraction:.2f}, "
            f"depression={math.degrees(depression_angle):.1f}deg"
        )

    def _log_terminal_correction(self, observation: FireObservation) -> None:
        now_s = perf_counter()
        if now_s - self.last_terminal_correction_log_s < 1.0:
            return
        self.last_terminal_correction_log_s = now_s
        self.get_logger().info(
            "Terminal visual correction: "
            f"center_error={self._observation_center_error(observation):.3f}, "
            f"pixel=({observation.bbox_center_x:.0f}, {observation.bbox_center_y:.0f}); "
            "holding projection until the live image is centered"
        )

    def _observation_depression_angle(self, observation: FireObservation) -> float:
        _, vertical_down_angle = self._pixel_angles(
            observation.bbox_center_x,
            observation.bbox_center_y,
            observation.frame_width,
            observation.frame_height,
        )
        return -self.gimbal_pitch_rad + vertical_down_angle

    def _observation_fire_base_pixel(self, observation: FireObservation) -> tuple[float, float]:
        return (
            observation.bbox_center_x,
            min(max(observation.bbox_y2, 0.0), float(observation.frame_height - 1)),
        )

    def _target_overhead_pixel(self, frame_width: int, frame_height: int) -> tuple[float, float]:
        width = float(frame_width)
        height = float(frame_height)
        vertical_fov = self._camera_vertical_fov_rad(frame_width, frame_height)
        fy = (height / 2.0) / math.tan(vertical_fov / 2.0)
        nadir_vertical_angle = math.pi / 2.0 + self.gimbal_pitch_rad
        target_y = height / 2.0 + fy * math.tan(nadir_vertical_angle)
        return width / 2.0, target_y

    def _pixel_center_error(
        self,
        pixel_x: float,
        pixel_y: float,
        target_x: float,
        target_y: float,
        frame_width: int,
        frame_height: int,
    ) -> float:
        error_x = (pixel_x - target_x) / max(float(frame_width), 1.0)
        error_y = (pixel_y - target_y) / max(float(frame_height), 1.0)
        return math.hypot(error_x, error_y)

    def _visual_overhead_ready(self, observation: FireObservation) -> bool:
        if self._suppression_retry_advance_pending():
            self.overhead_ready_start_s = -1.0
            self._log_suppression_retry_advance()
            return False
        if not self._terminal_gimbal_image_ready(observation):
            self.overhead_ready_start_s = -1.0
            return False
        if self._visual_fire_fill_ready(observation):
            now_s = perf_counter()
            if self.overhead_ready_start_s < 0.0:
                self.overhead_ready_start_s = now_s
                self.get_logger().info(
                    "Visual overhead close-fill check accepted: "
                    f"center=({observation.bbox_center_x:.0f}, "
                    f"{observation.bbox_center_y:.0f}), "
                    f"bottom={observation.bbox_y2:.0f}, "
                    f"height={(observation.bbox_y2 - observation.bbox_y1):.0f}"
            )
            return True
        metrics = self._visual_overhead_metrics(observation)
        if metrics["center_error"] > self.terminal_center_tolerance_fraction:
            self.overhead_ready_start_s = -1.0
            return False

        if metrics["depression_rad"] < self.terminal_overhead_min_depression_rad:
            self.overhead_ready_start_s = -1.0
            return False

        if metrics["offset_m"] > self.terminal_overhead_radius_m:
            self.overhead_ready_start_s = -1.0
            return False

        if not self._visual_geometry_release_size_ready(observation):
            self.overhead_ready_start_s = -1.0
            return False

        now_s = perf_counter()
        if self.overhead_ready_start_s < 0.0:
            self.overhead_ready_start_s = now_s
        return True

    def _visual_overhead_metrics(self, observation: FireObservation) -> dict[str, float]:
        pose = self._pose_snapshot()
        altitude_m = self.hover_altitude_m if pose is None else max(0.3, -pose.z)
        base_x, base_y = self._observation_fire_base_pixel(observation)
        target_x, target_y = self._target_overhead_pixel(
            observation.frame_width,
            observation.frame_height,
        )
        horizontal_angle, vertical_down_angle = self._pixel_angles(
            base_x,
            base_y,
            observation.frame_width,
            observation.frame_height,
        )
        depression = -self.gimbal_pitch_rad + vertical_down_angle
        offset_m = math.inf
        tan_depression = math.tan(depression)
        if depression > 0.0 and abs(tan_depression) > 1e-3:
            forward_offset_m = altitude_m / abs(tan_depression)
            lateral_offset_m = (
                altitude_m
                * abs(math.tan(horizontal_angle))
                / max(abs(math.sin(depression)), 0.1)
            )
            offset_m = math.hypot(forward_offset_m, lateral_offset_m)
        return {
            "center_error": self._pixel_center_error(
                base_x,
                base_y,
                target_x,
                target_y,
                observation.frame_width,
                observation.frame_height,
            ),
            "horizontal_error": abs(base_x - target_x) / max(float(observation.frame_width), 1.0),
            "depression_rad": depression,
            "offset_m": offset_m,
            "altitude_m": altitude_m,
            "base_x": base_x,
            "base_y": base_y,
            "target_x": target_x,
            "target_y": target_y,
        }

    def _visual_overhead_held(self) -> bool:
        return (
            self.overhead_ready_start_s >= 0.0
            and perf_counter() - self.overhead_ready_start_s >= self.terminal_overhead_hold_s
        )

    def _visual_fire_fill_ready(self, observation: FireObservation) -> bool:
        if self.gimbal_pitch_rad > math.radians(-70.0):
            return False
        width = max(float(observation.frame_width), 1.0)
        height = max(float(observation.frame_height), 1.0)
        bottom_fraction = observation.bbox_y2 / height
        center_y_fraction = observation.bbox_center_y / height
        height_fraction = (observation.bbox_y2 - observation.bbox_y1) / height
        horizontal_error = abs(observation.bbox_center_x - width / 2.0) / width
        return (
            bottom_fraction >= self.terminal_fill_bottom_fraction
            and self.terminal_fill_center_min_fraction
            <= center_y_fraction
            <= self.terminal_fill_center_max_fraction
            and height_fraction >= self.terminal_fill_min_height_fraction
            and horizontal_error <= self.terminal_fill_horizontal_tolerance_fraction
        )

    def _visual_geometry_release_size_ready(self, observation: FireObservation) -> bool:
        height = max(float(observation.frame_height), 1.0)
        bottom_fraction = observation.bbox_y2 / height
        height_fraction = (observation.bbox_y2 - observation.bbox_y1) / height
        return (
            bottom_fraction >= self.terminal_geometry_bottom_fraction
            and height_fraction >= self.terminal_geometry_min_height_fraction
        )

    def _suppression_retry_advance_pending(self) -> bool:
        return (
            self.suppression_retry_min_progress_m > 0.0
            and self._terminal_base_servo_progress_m()
            < self.suppression_retry_min_progress_m
        )

    def _log_suppression_retry_advance(self) -> None:
        now_s = perf_counter()
        if now_s - self.last_suppression_retry_log_s < 1.0:
            return
        self.last_suppression_retry_log_s = now_s
        self.get_logger().info(
            "Suppression retry advance: "
            f"progress={self._terminal_base_servo_progress_m():.1f}m/"
            f"{self.suppression_retry_min_progress_m:.1f}m before the next hover check"
        )

    def _set_visual_overhead_target(self, observation: FireObservation) -> None:
        current_x, current_y = self._current_xy()

        self.estimated_fire_target = GroundTarget(
            x=current_x,
            y=current_y,
            confidence=observation.confidence,
            observed_s=observation.observed_s,
            range_m=0.0,
            source_label="visual_overhead",
        )

    def _log_visual_overhead_wait(self, observation: FireObservation) -> None:
        now_s = perf_counter()
        if now_s - self.last_overhead_wait_log_s < 1.0:
            return
        self.last_overhead_wait_log_s = now_s
        metrics = self._visual_overhead_metrics(observation)
        self.get_logger().info(
            "Visual overhead wait: "
            f"center_error={metrics['center_error']:.3f}, "
            f"base=({metrics['base_x']:.0f}, {metrics['base_y']:.0f}), "
            f"nadir=({metrics['target_x']:.0f}, {metrics['target_y']:.0f}), "
            f"depression={math.degrees(metrics['depression_rad']):.1f}deg, "
            f"offset_est={metrics['offset_m']:.1f}m, "
            f"thresholds=({math.degrees(self.terminal_overhead_min_depression_rad):.1f}deg, "
            f"{self.terminal_overhead_radius_m:.1f}m)"
        )

    def _log_hover_verification(self, observation: FireObservation | None) -> None:
        if observation is None:
            self.get_logger().info(
                "Stable visual hover verified; live observation unavailable at log time."
            )
            return
        metrics = self._visual_overhead_metrics(observation)
        hold_s = max(0.0, perf_counter() - self.overhead_ready_start_s)
        self.get_logger().info(
            "Stable visual hover verified: "
            f"center_error={metrics['center_error']:.3f}, "
            f"horizontal_error={metrics['horizontal_error']:.3f}, "
            f"base=({metrics['base_x']:.0f}, {metrics['base_y']:.0f}), "
            f"nadir=({metrics['target_x']:.0f}, {metrics['target_y']:.0f}), "
            f"depression={math.degrees(metrics['depression_rad']):.1f}deg, "
            f"offset_est={metrics['offset_m']:.2f}m, "
            f"altitude={metrics['altitude_m']:.1f}m, "
            f"hold={hold_s:.1f}s"
        )

    def _step_to_target(self, target: GroundTarget, speed_m_s: float) -> tuple[float, float]:
        current_x, current_y = self._current_xy()
        dx = target.x - current_x
        dy = target.y - current_y
        distance = math.hypot(dx, dy)
        if distance <= 0.01:
            return target.x, target.y
        step = min(distance, max(0.25, speed_m_s * 0.75))
        return current_x + dx / distance * step, current_y + dy / distance * step

    def _yaw_to_target(self, target: GroundTarget) -> float:
        current_x, current_y = self._current_xy()
        if math.hypot(target.x - current_x, target.y - current_y) < 0.1:
            return self.visual_bearing_rad if self.visual_bearing_rad is not None else self.last_setpoint[3]
        return math.atan2(target.y - current_y, target.x - current_x)

    def _target_projection_stable(self) -> bool:
        self._prune_projection_samples()
        if len(self.projection_samples) < 3:
            return False
        samples = list(self.projection_samples)
        if samples[-1].observed_s - samples[0].observed_s < self.target_stability_time_s:
            return False
        mean_x = sum(sample.x for sample in samples) / len(samples)
        mean_y = sum(sample.y for sample in samples) / len(samples)
        max_spread = max(math.hypot(sample.x - mean_x, sample.y - mean_y) for sample in samples)
        if max_spread > self.target_stability_radius_m:
            return False
        current_x, current_y = self._current_xy()
        return math.hypot(current_x - mean_x, current_y - mean_y) <= self.arrival_radius_m

    def _prune_projection_samples(self) -> None:
        cutoff_s = perf_counter() - self.target_stability_time_s
        while self.projection_samples and self.projection_samples[0].observed_s < cutoff_s:
            self.projection_samples.popleft()

    def _hold_or_reacquire(self) -> None:
        observation = self.target_observation
        if not self._is_fire_like(observation):
            self.get_logger().warning("No fire cue available for visual servo; returning to search.")
            self._reset_vision_state()
            self._transition(MissionState.SEARCH)
            return
        if perf_counter() - observation.observed_s > self.fire_stale_search_s:
            self.get_logger().warning("Fire cue stale; returning to search.")
            self._reset_vision_state()
            self._transition(MissionState.SEARCH)
            return
        x, y = self._current_xy()
        self._publish_trajectory_setpoint(x, y, -self.hover_altitude_m, self.last_setpoint[3])

    def _reset_vision_state(self) -> None:
        self.target_observation = None
        self.confirmed_fire = None
        self.latest_fire_observation = None
        self.estimated_fire_target = None
        self.visual_bearing_rad = None
        self.last_visual_bearing_observation_s = -1.0
        self.target_switch_reject_start_s = -1.0
        self.overhead_ready_start_s = -1.0
        self.observations = []
        self.projection_samples.clear()
        with self.tracker_lock:
            self.tracker = None

    def _run_detector_if_due(self) -> None:
        now_s = perf_counter()
        if now_s - self.last_inference_s < 1.0 / self.detector_max_fps:
            return
        with self.detector_lock:
            if self.detector_busy:
                return

        frame, frame_id = self.image_subscriber.latest_frame()
        if frame is None or frame_id == self.last_processed_frame_id:
            return
        pose_snapshot = self._pose_snapshot()

        self.last_inference_s = now_s
        self.last_processed_frame_id = frame_id
        with self.detector_lock:
            self.detector_busy = True
        threading.Thread(
            target=self._detector_worker,
            args=(frame, pose_snapshot),
            daemon=True,
        ).start()

    def _detector_worker(self, frame: np.ndarray, pose_snapshot: PoseSnapshot | None) -> None:
        try:
            prediction = self.detector.predict(frame)
            self._record_fire_observations(prediction, frame, pose_snapshot)
        finally:
            with self.detector_lock:
                self.detector_busy = False

    def _record_fire_observations(
        self,
        prediction,
        frame: np.ndarray,
        pose_snapshot: PoseSnapshot | None,
    ) -> None:
        now_s = perf_counter()
        height, width = frame.shape[:2]
        labels = {"fire", "smoke"}
        frame_detections = []

        for detection in prediction.detections:
            if not any(label in detection.label.lower() for label in labels):
                continue

            x1, y1, x2, y2 = detection.xyxy
            frame_detections.append((detection.label, detection.confidence, x1, y1, x2, y2))
            self.get_logger().info(
                "Detector hit: "
                f"{detection.label} {detection.confidence:.2f} "
                f"center=({(x1 + x2) / 2.0:.0f}, {(y1 + y2) / 2.0:.0f}) "
                f"state={self.state.value}"
            )

        if any("smoke" in detection[0].lower() for detection in frame_detections):
            self.latest_smoke_seen_s = now_s

        observations = [
            FireObservation(
                label=detection[0],
                confidence=detection[1],
                bbox_x1=detection[2],
                bbox_y1=detection[3],
                bbox_x2=detection[4],
                bbox_y2=detection[5],
                bbox_center_x=(detection[2] + detection[4]) / 2.0,
                bbox_center_y=(detection[3] + detection[5]) / 2.0,
                frame_width=width,
                frame_height=height,
                observed_s=now_s,
            )
            for detection in frame_detections
        ]
        color_observation = self._detect_fire_color_observation(frame, observations, now_s)
        if color_observation is not None:
            observations.append(color_observation)
            self.get_logger().info(
                "Fire color cue: "
                f"area_conf={color_observation.confidence:.2f} "
                f"center=({color_observation.bbox_center_x:.0f}, "
                f"{color_observation.bbox_center_y:.0f}) "
                f"bottom={color_observation.bbox_y2:.0f} state={self.state.value}"
            )

        if observations:
            previous_target = self.target_observation
            fire_observation = self._select_fire_observation(observations)
            if (
                self.state == MissionState.SEARCH
                and fire_observation is None
                and now_s < self.ignore_smoke_until_s
            ):
                return
            observation = self._combined_frame_observation(
                observations,
                now_s,
                pose_snapshot,
            )
            if fire_observation is not None:
                self.latest_fire_observation = fire_observation

            self.observations.append(observation)
            self.target_observation = observation
            self._retarget_bearing_if_fire_took_over(
                previous_target,
                observation,
                pose_snapshot,
            )
            if observation.source != "hold":
                self._start_tracker(frame, observation)
            self.get_logger().info(
                "Detector target bbox: "
                f"{observation.label} {observation.confidence:.2f} "
                f"center=({observation.bbox_center_x:.0f}, {observation.bbox_center_y:.0f}) "
                f"detections={len(frame_detections)} source={observation.source} "
                f"state={self.state.value}"
            )
            if fire_observation is not None:
                self.get_logger().info(
                    "Selected fire footpoint: "
                    f"bottom_center=({fire_observation.bbox_center_x:.0f}, "
                    f"{fire_observation.bbox_y2:.0f}) "
                    f"confidence={fire_observation.confidence:.2f}"
                )

        cutoff_s = now_s - self.confirmation_window_s
        self.observations = [
            observation for observation in self.observations
            if observation.observed_s >= cutoff_s
        ]

        if self.confirmed_fire is None and len(self.observations) >= self.required_confirmations:
            fire_confirmations = [
                observation for observation in self.observations
                if self._is_fire_like(observation)
            ]
            if len(fire_confirmations) >= self.required_confirmations:
                self.confirmed_fire = max(fire_confirmations, key=self._observation_rank)
                self.get_logger().info("Confirmed fire cue while aligning camera.")

    def _detect_fire_color_observation(
        self,
        frame: np.ndarray,
        detector_observations: list[FireObservation],
        now_s: float,
    ) -> FireObservation | None:
        height, width = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        red_low = cv2.inRange(hsv, (0, 95, 120), (18, 255, 255))
        orange_yellow = cv2.inRange(hsv, (18, 80, 130), (45, 255, 255))
        red_high = cv2.inRange(hsv, (170, 95, 120), (179, 255, 255))
        mask = cv2.bitwise_or(cv2.bitwise_or(red_low, orange_yellow), red_high)

        blue, green, red = cv2.split(frame)
        flame_like = (
            (red.astype(np.uint16) > 135)
            & (green.astype(np.uint16) > 45)
            & (red.astype(np.uint16) > blue.astype(np.uint16) + 35)
            & (red.astype(np.float32) > green.astype(np.float32) * 1.04)
        )
        mask = cv2.bitwise_and(mask, flame_like.astype(np.uint8) * 255)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.fire_color_min_area_px:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w < 4 or h < 4:
                continue
            if x <= 3 or x + w >= width - 4:
                continue
            bottom_fraction = float(y + h) / max(float(height), 1.0)
            if bottom_fraction < 0.25:
                continue
            if bottom_fraction < 0.40 and area < self.fire_color_min_area_px * 4.0:
                continue
            if detector_observations and not self._color_candidate_supported(
                x,
                y,
                w,
                h,
                detector_observations,
                width,
                height,
            ):
                continue
            candidates.append((area, x, y, w, h))

        if not candidates:
            return None

        largest_index, largest = max(
            enumerate(candidates),
            key=lambda item: item[1][0],
        )
        max_join_distance_px = max(width, height) * 0.24
        joined_indices = {largest_index}
        changed = True
        while changed:
            changed = False
            for index, candidate in enumerate(candidates):
                if index in joined_indices:
                    continue
                if any(
                    self._box_center_distance_px(candidate[1:], candidates[joined_index][1:])
                    <= max_join_distance_px
                    for joined_index in joined_indices
                ):
                    joined_indices.add(index)
                    changed = True
        joined = [candidates[index] for index in sorted(joined_indices)]
        x1 = max(0, min(candidate[1] for candidate in joined))
        y1 = max(0, min(candidate[2] for candidate in joined))
        x2 = min(width - 1, max(candidate[1] + candidate[3] for candidate in joined))
        y2 = min(height - 1, max(candidate[2] + candidate[4] for candidate in joined))
        total_area = sum(candidate[0] for candidate in joined)
        confidence = self._clamp(total_area / max(self.fire_color_min_area_px * 8.0, 1.0), 0.25, 0.95)
        return FireObservation(
            label="fire_color",
            confidence=confidence,
            bbox_x1=float(x1),
            bbox_y1=float(y1),
            bbox_x2=float(x2),
            bbox_y2=float(y2),
            bbox_center_x=(float(x1) + float(x2)) / 2.0,
            bbox_center_y=(float(y1) + float(y2)) / 2.0,
            frame_width=width,
            frame_height=height,
            observed_s=now_s,
            source="color",
        )

    def _color_candidate_supported(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        observations: list[FireObservation],
        frame_width: int,
        frame_height: int,
    ) -> bool:
        if self._box_overlaps_detector_roi(x, y, w, h, observations):
            return True

        area = float(w * h)
        bottom_fraction = float(y + h) / max(float(frame_height), 1.0)
        if area < self.fire_color_min_area_px * 3.0 or bottom_fraction < 0.25:
            return False

        cx = x + w / 2.0
        for observation in observations:
            if not self._is_smoke_only(observation):
                continue
            horizontal_error = abs(cx - observation.bbox_center_x) / max(float(frame_width), 1.0)
            if horizontal_error <= 0.45:
                return True
        return False

    def _box_overlaps_detector_roi(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        observations: list[FireObservation],
    ) -> bool:
        cx = x + w / 2.0
        cy = y + h / 2.0
        for observation in observations:
            obs_w = observation.bbox_x2 - observation.bbox_x1
            obs_h = observation.bbox_y2 - observation.bbox_y1
            expand_x = obs_w * self.fire_color_roi_expand_fraction
            expand_y = obs_h * self.fire_color_roi_expand_fraction
            if (
                observation.bbox_x1 - expand_x <= cx <= observation.bbox_x2 + expand_x
                and observation.bbox_y1 - expand_y <= cy <= observation.bbox_y2 + expand_y
            ):
                return True
        return False

    @staticmethod
    def _box_center_distance_px(
        box_a: tuple[int, int, int, int],
        box_b: tuple[int, int, int, int],
    ) -> float:
        ax, ay, aw, ah = box_a
        bx, by, bw, bh = box_b
        return math.hypot((ax + aw / 2.0) - (bx + bw / 2.0), (ay + ah / 2.0) - (by + bh / 2.0))

    def _combined_frame_observation(
        self,
        observations: list[FireObservation],
        now_s: float,
        pose_snapshot: PoseSnapshot | None,
    ) -> FireObservation:
        best = self._select_continuous_observation(observations, now_s, pose_snapshot)
        return FireObservation(
            label=best.label,
            confidence=best.confidence,
            bbox_x1=best.bbox_x1,
            bbox_y1=best.bbox_y1,
            bbox_x2=best.bbox_x2,
            bbox_y2=best.bbox_y2,
            bbox_center_x=best.bbox_center_x,
            bbox_center_y=best.bbox_center_y,
            frame_width=best.frame_width,
            frame_height=best.frame_height,
            observed_s=best.observed_s if best.source == "hold" else now_s,
            source=best.source,
        )

    def _select_continuous_observation(
        self,
        observations: list[FireObservation],
        now_s: float,
        pose_snapshot: PoseSnapshot | None,
    ) -> FireObservation:
        previous = self.target_observation
        fire_candidates = [
            observation for observation in observations
            if self._is_fire_like(observation)
        ]

        if fire_candidates:
            self.target_switch_reject_start_s = -1.0
            return max(fire_candidates, key=self._observation_rank)

        if self._is_fire_like(previous):
            self.target_switch_reject_start_s = -1.0
            return self._held_observation(previous)

        self.target_switch_reject_start_s = -1.0
        return max(observations, key=self._observation_rank)

    def _held_observation(self, observation: FireObservation) -> FireObservation:
        return FireObservation(
            label=observation.label,
            confidence=observation.confidence,
            bbox_x1=observation.bbox_x1,
            bbox_y1=observation.bbox_y1,
            bbox_x2=observation.bbox_x2,
            bbox_y2=observation.bbox_y2,
            bbox_center_x=observation.bbox_center_x,
            bbox_center_y=observation.bbox_center_y,
            frame_width=observation.frame_width,
            frame_height=observation.frame_height,
            observed_s=observation.observed_s,
            source="hold",
        )

    def _select_fire_observation(
        self,
        observations: list[FireObservation],
    ) -> FireObservation | None:
        fire_observations = [
            observation for observation in observations
            if self._is_fire_like(observation)
        ]
        if not fire_observations:
            return None
        return max(fire_observations, key=self._observation_rank)

    def _is_fire_like(self, observation: FireObservation | None) -> bool:
        if observation is None:
            return False
        return "fire" in observation.label.lower() or observation.source == "color"

    def _is_smoke_only(self, observation: FireObservation | None) -> bool:
        if observation is None:
            return False
        label = observation.label.lower()
        return "smoke" in label and not self._is_fire_like(observation)

    def _can_approach_observation(self, observation: FireObservation | None) -> bool:
        if not self._is_fire_like(observation):
            return False
        return self.confirmed_fire is not None or observation.confidence >= 0.5

    def _retarget_bearing_if_fire_took_over(
        self,
        previous: FireObservation | None,
        current: FireObservation,
        pose_snapshot: PoseSnapshot | None,
    ) -> None:
        if not self._is_smoke_only(previous) or not self._is_fire_like(current):
            return
        bearing = self._measured_observation_bearing(current, pose_snapshot)
        if bearing is None:
            return
        self.visual_bearing_rad = bearing
        self.last_visual_bearing_observation_s = current.observed_s
        self.target_switch_reject_start_s = -1.0
        self.confirmed_fire = current
        if self.state == MissionState.VISUAL_LOCK:
            self.state_start_time = self.get_clock().now()
            self.last_visual_lock_s = -1.0
        self.get_logger().info(
            "Visual bearing retargeted from smoke to fire cue: "
            f"locked={math.degrees(bearing):.1f}deg"
        )

    def _can_project_smoke_fallback(self, observation: FireObservation) -> bool:
        if not self.allow_smoke_ground_fallback:
            return False
        if "smoke" not in observation.label.lower():
            return False
        if self.state not in (
            MissionState.SEARCH,
            MissionState.SMOKE_APPROACH,
            MissionState.VISUAL_LOCK,
            MissionState.APPROACH_SERVO,
        ):
            return False
        error_px = observation.bbox_center_x - observation.frame_width / 2.0
        error_fraction = abs(error_px) / observation.frame_width
        return error_fraction <= self.smoke_projection_max_error_fraction

    def _update_alignment_yaw(self) -> None:
        observation = self.target_observation
        if observation is None:
            return
        if observation.observed_s <= self.last_aligned_observation_s:
            return

        error_px = observation.bbox_center_x - observation.frame_width / 2.0
        self.last_alignment_error_fraction = abs(error_px) / observation.frame_width
        yaw_correction = (
            error_px
            * self.camera_horizontal_fov_rad
            / observation.frame_width
            * self.alignment_yaw_gain
        )
        yaw_correction = max(
            -self.alignment_max_yaw_step_rad,
            min(self.alignment_max_yaw_step_rad, yaw_correction),
        )
        self.align_yaw = self._wrap_pi(self.align_yaw + yaw_correction)
        self.last_aligned_observation_s = observation.observed_s
        self.get_logger().info(
            "Camera alignment update: "
            f"bbox_error={self.last_alignment_error_fraction:.3f}, "
            f"yaw_correction={yaw_correction:.3f} rad"
        )

    def _target_aligned(self) -> bool:
        if self.target_observation is None:
            return False
        if perf_counter() - self.target_observation.observed_s > 2.0:
            return False
        return (
            self.last_alignment_error_fraction is not None
            and self.last_alignment_error_fraction <= self.alignment_tolerance_fraction
        )

    def _observation_rank(self, observation: FireObservation) -> tuple[int, float, float]:
        label = observation.label.lower()
        is_fire = 1 if "fire" in label else 0
        return is_fire, observation.confidence, observation.observed_s

    def _combined_alignment_observation(
        self,
        now_s: float,
        latest: FireObservation,
    ) -> FireObservation:
        recent = self._recent_alignment_observations(now_s)
        if not recent:
            return latest

        max_center_delta_px = latest.frame_width * 0.12
        recent = [
            observation for observation in recent
            if abs(observation.bbox_center_x - latest.bbox_center_x) <= max_center_delta_px
        ]
        if len(recent) < 2:
            return latest

        confidence = max(observation.confidence for observation in recent)
        frame_width = recent[-1].frame_width
        frame_height = recent[-1].frame_height
        label = "fire" if any("fire" in observation.label.lower() for observation in recent) else "smoke"
        return FireObservation(
            label=label,
            confidence=confidence,
            bbox_x1=min(observation.bbox_x1 for observation in recent),
            bbox_y1=min(observation.bbox_y1 for observation in recent),
            bbox_x2=max(observation.bbox_x2 for observation in recent),
            bbox_y2=max(observation.bbox_y2 for observation in recent),
            bbox_center_x=sum(observation.bbox_center_x for observation in recent) / len(recent),
            bbox_center_y=sum(observation.bbox_center_y for observation in recent) / len(recent),
            frame_width=frame_width,
            frame_height=frame_height,
            observed_s=now_s,
        )

    def _alignment_sample_count(self, now_s: float) -> int:
        return len(self._recent_alignment_observations(now_s))

    def _recent_alignment_observations(self, now_s: float) -> list[FireObservation]:
        cutoff_s = now_s - self.alignment_memory_s
        return [
            observation for observation in self.observations
            if observation.observed_s >= cutoff_s
        ]

    def _update_ground_target(
        self,
        observation: FireObservation | None,
        pose_snapshot: PoseSnapshot | None,
    ) -> None:
        projected = self._project_fire_footpoint_to_ground(observation, pose_snapshot)
        if projected is None:
            return
        target_x, target_y, target_range = projected

        previous = self.estimated_fire_target
        if previous is None:
            filtered_x = target_x
            filtered_y = target_y
            action = "accepted"
        else:
            alpha = self.target_filter_alpha
            filtered_x = previous.x * (1.0 - alpha) + target_x * alpha
            filtered_y = previous.y * (1.0 - alpha) + target_y * alpha
            action = "refined"

        self.estimated_fire_target = GroundTarget(
            x=filtered_x,
            y=filtered_y,
            confidence=observation.confidence,
            observed_s=observation.observed_s,
            range_m=target_range,
            source_label=observation.label,
        )
        self.get_logger().info(
            f"Vision ground target {action}: "
            f"target_ned=({filtered_x:.1f}, {filtered_y:.1f}), "
            f"raw=({target_x:.1f}, {target_y:.1f}), "
            f"range={target_range:.1f}m, source={observation.label}, "
            f"confidence={observation.confidence:.2f}"
        )

    def _project_fire_footpoint_to_ground(
        self,
        observation: FireObservation | None,
        pose_snapshot: PoseSnapshot | None,
    ) -> tuple[float, float, float] | None:
        if observation is None or pose_snapshot is None:
            if observation is not None:
                now_s = perf_counter()
                if now_s - self.last_missing_pose_projection_warn_s >= 2.0:
                    self.last_missing_pose_projection_warn_s = now_s
                    self.get_logger().info(
                        "Ground projection skipped: no valid local pose snapshot yet"
                    )
            return None
        label = observation.label.lower()
        if "fire" not in label and "smoke" not in label:
            return None
        if "smoke" in label and "fire" not in label:
            return self._project_smoke_reference_to_ground(observation, pose_snapshot)

        altitude_m = -pose_snapshot.z
        if altitude_m <= 0.3:
            return None

        width = float(observation.frame_width)
        height = float(observation.frame_height)
        fx = (width / 2.0) / math.tan(self.camera_horizontal_fov_rad / 2.0)
        vertical_fov = self._camera_vertical_fov_rad(
            observation.frame_width,
            observation.frame_height,
        )
        fy = (height / 2.0) / math.tan(vertical_fov / 2.0)

        pixel_x = observation.bbox_center_x
        max_y = height * (1.0 - self.fire_bbox_bottom_margin_fraction)
        pixel_y = min(max(observation.bbox_y2, 0.0), max_y)

        horizontal_angle = math.atan((pixel_x - width / 2.0) / fx)
        depression_angle = self.camera_pitch_down_rad + math.atan((pixel_y - height / 2.0) / fy)
        if depression_angle <= self.min_ground_depression_rad:
            self.get_logger().info(
                "Ground projection skipped: "
                f"depression={math.degrees(depression_angle):.1f}deg below minimum"
            )
            return None

        ground_range = altitude_m / math.tan(depression_angle)
        if ground_range <= 0.0 or ground_range > self.max_ground_target_range_m:
            self.get_logger().info(
                "Ground projection skipped: "
                f"range={ground_range:.1f}m outside 0-{self.max_ground_target_range_m:.1f}m"
            )
            return None

        bearing = self._wrap_pi(
            pose_snapshot.heading + self.camera_yaw_offset_rad + horizontal_angle
        )
        target_x = pose_snapshot.x + math.cos(bearing) * ground_range
        target_y = pose_snapshot.y + math.sin(bearing) * ground_range
        return target_x, target_y, ground_range

    def _project_smoke_reference_to_ground(
        self,
        observation: FireObservation,
        pose_snapshot: PoseSnapshot,
    ) -> tuple[float, float, float] | None:
        altitude_m = -pose_snapshot.z
        height_delta_m = self.smoke_reference_height_m - altitude_m
        if height_delta_m <= 0.2:
            self.get_logger().info(
                "Smoke projection skipped: "
                f"reference_height={self.smoke_reference_height_m:.1f}m "
                f"below camera_altitude={altitude_m:.1f}m"
            )
            return None

        width = float(observation.frame_width)
        height = float(observation.frame_height)
        fx = (width / 2.0) / math.tan(self.camera_horizontal_fov_rad / 2.0)
        vertical_fov = self._camera_vertical_fov_rad(
            observation.frame_width,
            observation.frame_height,
        )
        fy = (height / 2.0) / math.tan(vertical_fov / 2.0)

        horizontal_angle = math.atan((observation.bbox_center_x - width / 2.0) / fx)
        smoke_elevation_angle = (
            math.atan((height / 2.0 - observation.bbox_center_y) / fy)
            - self.camera_pitch_down_rad
        )
        if smoke_elevation_angle <= self.min_smoke_elevation_rad:
            self.get_logger().info(
                "Smoke projection skipped: "
                f"elevation={math.degrees(smoke_elevation_angle):.1f}deg below minimum"
            )
            return None

        ground_range = height_delta_m / math.tan(smoke_elevation_angle)
        if ground_range <= 0.0 or ground_range > self.max_ground_target_range_m:
            self.get_logger().info(
                "Smoke projection skipped: "
                f"range={ground_range:.1f}m outside 0-{self.max_ground_target_range_m:.1f}m"
            )
            return None

        bearing = self._wrap_pi(
            pose_snapshot.heading + self.camera_yaw_offset_rad + horizontal_angle
        )
        target_x = pose_snapshot.x + math.cos(bearing) * ground_range
        target_y = pose_snapshot.y + math.sin(bearing) * ground_range
        self.get_logger().info(
            "Smoke reference projection: "
            f"frame={observation.frame_width}x{observation.frame_height}, "
            f"center=({observation.bbox_center_x:.0f}, {observation.bbox_center_y:.0f}), "
            f"elevation={math.degrees(smoke_elevation_angle):.1f}deg, "
            f"reference_height={self.smoke_reference_height_m:.1f}m"
        )
        return target_x, target_y, ground_range

    def _camera_vertical_fov_rad(self, width: int, height: int) -> float:
        return 2.0 * math.atan(
            math.tan(self.camera_horizontal_fov_rad / 2.0) * float(height) / float(width)
        )

    def _pose_snapshot(self) -> PoseSnapshot | None:
        if self.local_position is None or not self.local_position.xy_valid:
            return None
        heading = self.last_setpoint[3]
        msg_heading = float(self.local_position.heading)
        if math.isfinite(msg_heading):
            heading = msg_heading
        z = (
            float(self.local_position.z)
            if self.local_position.z_valid
            else self.last_setpoint[2]
        )
        return PoseSnapshot(
            x=float(self.local_position.x),
            y=float(self.local_position.y),
            z=z,
            heading=heading,
        )

    def _near_altitude(self, altitude_m: float) -> bool:
        if self.local_position is None or not self.local_position.z_valid:
            return self._elapsed_state_s() >= 10.0
        return abs(float(self.local_position.z) + altitude_m) <= 1.0

    def _current_xy(self) -> tuple[float, float]:
        if self.local_position is not None and self.local_position.xy_valid:
            return float(self.local_position.x), float(self.local_position.y)
        return self.last_setpoint[0], self.last_setpoint[1]

    def _step_towards_fire(self) -> tuple[float, float]:
        if self.estimated_fire_target is None:
            return self._current_xy()
        x, y = self._current_xy()
        dx = self.estimated_fire_target.x - x
        dy = self.estimated_fire_target.y - y
        distance = math.hypot(dx, dy)
        if distance <= 0.01:
            return self.estimated_fire_target.x, self.estimated_fire_target.y

        max_step = self.approach_speed_m_s * self.timer_period_s
        step = min(distance, max_step)
        return x + dx / distance * step, y + dy / distance * step

    def _horizontal_distance_to_fire(self) -> float:
        if self.estimated_fire_target is None:
            return math.inf
        x, y = self._current_xy()
        return math.hypot(self.estimated_fire_target.x - x, self.estimated_fire_target.y - y)

    @staticmethod
    def _world_enu_to_px4_ned(east: float, north: float) -> tuple[float, float]:
        return north, east

    @staticmethod
    def _px4_ned_to_world_enu(north: float, east: float) -> tuple[float, float]:
        return east, north

    @staticmethod
    def _wrap_pi(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    @staticmethod
    def _clamp(value: float, low: float, high: float) -> float:
        return max(low, min(high, value))


def _reexec_in_firewatch_venv() -> None:
    venv_python = DEFAULT_FIREWATCH_VENV / "bin" / "python"
    if os.environ.get("FIREWATCH_RUNTIME_VENV") == "1":
        return
    if not venv_python.exists():
        return
    if Path(sys.prefix).resolve() == DEFAULT_FIREWATCH_VENV.resolve():
        return

    env = dict(os.environ)
    env["FIREWATCH_RUNTIME_VENV"] = "1"
    os.execvpe(
        str(venv_python),
        [str(venv_python), "-m", "px4_spiral_mission.fire_search_mission", *sys.argv[1:]],
        env,
    )


def main(args=None) -> None:
    _reexec_in_firewatch_venv()
    rclpy.init(args=args)
    node = FireSearchMission()

    try:
        while rclpy.ok() and not (node.mission_complete and node.shutdown_after_complete):
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass

    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
