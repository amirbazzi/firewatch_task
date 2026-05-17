#!/usr/bin/env python3

from __future__ import annotations

import base64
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
from typing import Callable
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
from px4_msgs.msg import VehicleStatus
from px4_spiral_mission.reactive_navigation import LidarNavigatorConfig
from px4_spiral_mission.reactive_navigation import LidarReactiveNavigator
from px4_spiral_mission.reactive_navigation import LidarScan2D
from px4_spiral_mission.reactive_navigation import SmokeBearingTracker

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
        timeout_ms: int = 8000,
    ) -> bool:
        self.reset_for_payload(name)
        self._last_payload_world_pose = (world_x, world_y, world_z)
        physical_radius_m = max(radius_m, 0.25)
        inertia = 0.4 * mass_kg * physical_radius_m * physical_radius_m
        burst_collision_sdf = ""
        burst_visual_sdf = ""
        if (
            burst_bearing_rad is not None
            and math.isfinite(burst_bearing_rad)
            and burst_length_m > 0.25
        ):
            powder_radius_m = max(1.2, min(physical_radius_m * 0.75, 2.7))
            powder_step_m = max(powder_radius_m * 0.95, 1.2)
            powder_count = max(1, int(math.ceil(burst_length_m / powder_step_m)))
            spread_m = max(0.0, burst_lateral_spread_m)
            cos_bearing = math.cos(burst_bearing_rad)
            sin_bearing = math.sin(burst_bearing_rad)
            for index in range(1, powder_count + 1):
                distance_m = min(burst_length_m, index * powder_step_m)
                radius_m_i = max(0.9, powder_radius_m * (1.0 - 0.07 * (index - 1)))
                offsets = [(0.0, f"powder_core_{index}")]
                if spread_m > 0.05:
                    offsets.extend(
                        [
                            (spread_m, f"powder_left_{index}"),
                            (-spread_m, f"powder_right_{index}"),
                        ]
                    )
                for lateral_m, suffix in offsets:
                    dx = distance_m * cos_bearing - lateral_m * sin_bearing
                    dy = distance_m * sin_bearing + lateral_m * cos_bearing
                    burst_collision_sdf += f"""
      <collision name="{suffix}_collision">
        <pose>{dx:.4f} {dy:.4f} 0 0 0 0</pose>
        <geometry>
          <sphere>
            <radius>{radius_m_i:.4f}</radius>
          </sphere>
        </geometry>
      </collision>"""
                    burst_visual_sdf += f"""
      <visual name="{suffix}_visual">
        <pose>{dx:.4f} {dy:.4f} 0 0 0 0</pose>
        <geometry>
          <sphere>
            <radius>{radius_m_i:.4f}</radius>
          </sphere>
        </geometry>
        <material>
          <ambient>0.86 0.88 0.82 0.55</ambient>
          <diffuse>0.94 0.95 0.88 0.55</diffuse>
          <specular>0.03 0.03 0.02 0.2</specular>
        </material>
      </visual>"""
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
      <collision name="payload_collision">
        <geometry>
          <sphere>
            <radius>{physical_radius_m:.4f}</radius>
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
      </collision>{burst_collision_sdf}
      <visual name="payload_visual">
        <geometry>
          <sphere>
            <radius>{physical_radius_m:.4f}</radius>
          </sphere>
        </geometry>
        <material>
          <ambient>0.92 0.92 0.86 1</ambient>
          <diffuse>0.98 0.98 0.92 1</diffuse>
          <specular>0.10 0.10 0.08 1</specular>
        </material>
      </visual>{burst_visual_sdf}
    </link>
  </model>
</sdf>"""
        ok = self._spawn_sdf(name, sdf, world_x, world_y, world_z, timeout_ms)
        if ok:
            return True
        self._logger.warning(
            "Gazebo rejected the standard dynamic payload sphere; retrying with "
            "a minimal sphere SDF."
        )
        minimal_sdf = f"""<?xml version="1.0" ?>
<sdf version="1.7">
  <model name="{name}">
    <static>false</static>
    <link name="payload_link">
      <inertial>
        <mass>{mass_kg:.4f}</mass>
        <inertia>
          <ixx>{inertia:.6f}</ixx>
          <iyy>{inertia:.6f}</iyy>
          <izz>{inertia:.6f}</izz>
        </inertia>
      </inertial>
      <collision name="payload_collision">
        <geometry>
          <sphere>
            <radius>{physical_radius_m:.4f}</radius>
          </sphere>
        </geometry>
      </collision>
      <visual name="payload_visual">
        <geometry>
          <sphere>
            <radius>{physical_radius_m:.4f}</radius>
          </sphere>
        </geometry>
        <material>
          <ambient>0.92 0.92 0.86 1</ambient>
          <diffuse>0.98 0.98 0.92 1</diffuse>
        </material>
      </visual>
    </link>
  </model>
</sdf>"""
        return self._spawn_sdf(name, minimal_sdf, world_x, world_y, world_z, timeout_ms)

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
        request.allow_renaming = True
        request.pose.position.x = float(world_x)
        request.pose.position.y = float(world_y)
        request.pose.position.z = float(world_z)
        service = f"/world/{self._world_name}/create/blocking"
        helper_ok = self._spawn_sdf_with_helper(
            service,
            name,
            sdf,
            world_x,
            world_y,
            world_z,
            timeout_ms,
        )
        if helper_ok:
            return True
        try:
            request_node = GzNode()
            ok, response = request_node.request(
                service,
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
        if not ok:
            self._logger.error(
                f"Gazebo create request timed out for {name} after {timeout_ms} ms."
            )
            return False
        self._logger.error(f"Gazebo create request rejected for {name}.")
        return False

    def _spawn_sdf_with_helper(
        self,
        service: str,
        name: str,
        sdf: str,
        world_x: float,
        world_y: float,
        world_z: float,
        timeout_ms: int,
    ) -> bool:
        helper = r"""
import base64
import sys
from gz.msgs10 import boolean_pb2, entity_factory_pb2
from gz.transport13 import Node as GzNode

service, name, sdf_b64, x, y, z, timeout_ms = sys.argv[1:8]
request = entity_factory_pb2.EntityFactory()
request.sdf = base64.b64decode(sdf_b64.encode("ascii")).decode("utf-8")
request.name = name
request.allow_renaming = True
request.pose.position.x = float(x)
request.pose.position.y = float(y)
request.pose.position.z = float(z)
ok, response = GzNode().request(
    service,
    request,
    entity_factory_pb2.EntityFactory,
    boolean_pb2.Boolean,
    int(timeout_ms),
)
print(f"ok={int(bool(ok))} response={int(bool(getattr(response, 'data', False)))}")
raise SystemExit(0 if ok and response.data else 2)
"""
        sdf_b64 = base64.b64encode(sdf.encode("utf-8")).decode("ascii")
        env = os.environ.copy()
        env.setdefault("GZ_IP", "127.0.0.1")
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    helper,
                    service,
                    name,
                    sdf_b64,
                    f"{world_x:.6f}",
                    f"{world_y:.6f}",
                    f"{world_z:.6f}",
                    str(int(timeout_ms)),
                ],
                capture_output=True,
                text=True,
                timeout=max(2.0, timeout_ms / 1000.0 + 3.0),
                check=False,
                env=env,
            )
        except Exception as exc:
            self._logger.warning(f"Gazebo helper create request failed for {name}: {exc}")
            return False
        if result.returncode == 0:
            self._logger.info(
                f"Spawned Gazebo model {name} at "
                f"({world_x:.2f}, {world_y:.2f}, {world_z:.2f}) via helper."
            )
            return True
        stdout = result.stdout.strip()
        stderr = result.stderr.strip()
        self._logger.warning(
            "Gazebo helper create request did not spawn "
            f"{name}: returncode={result.returncode}, stdout={stdout[:160]!r}, "
            f"stderr={stderr[:160]!r}"
        )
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
        self.declare_parameter("search_altitude_m", 5.2)
        self.declare_parameter("hover_altitude_m", 5.0)
        self.declare_parameter("approach_speed_m_s", 2.0)
        self.declare_parameter("arrival_radius_m", 1.5)
        self.declare_parameter("search_yaw_rate_deg_s", 18.0)
        self.declare_parameter("camera_horizontal_fov_rad", 1.74)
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
        self.declare_parameter("smoke_bearing_camera_yaw_offset_rad", 0.0)
        self.declare_parameter("camera_pitch_down_rad", 0.0)
        self.declare_parameter("min_ground_depression_deg", 4.0)
        self.declare_parameter("max_ground_target_range_m", 45.0)
        self.declare_parameter("initial_projection_min_range_m", 1.0)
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
        self.declare_parameter("gimbal_search_pitch_deg", -35.0)
        self.declare_parameter("gimbal_min_pitch_deg", -35.0)
        self.declare_parameter("gimbal_max_pitch_deg", -35.0)
        self.declare_parameter("gimbal_lock_gain", 0.75)
        self.declare_parameter("gimbal_max_step_deg", 8.0)
        self.declare_parameter("gimbal_command_rate_hz", 10.0)
        self.declare_parameter("gimbal_model_name", "x500_gimbal_0")
        self.declare_parameter("enable_gazebo_gimbal_control", False)
        self.declare_parameter("visual_servo_max_speed_m_s", 4.0)
        self.declare_parameter("visual_servo_forward_gain_m", 8.0)
        self.declare_parameter("visual_servo_lateral_gain_m", 5.0)
        self.declare_parameter("terminal_servo_max_speed_m_s", 1.2)
        self.declare_parameter("terminal_overhead_min_depression_deg", 40.0)
        self.declare_parameter("terminal_overhead_radius_m", 2.0)
        self.declare_parameter("terminal_overhead_hold_s", 1.5)
        self.declare_parameter("terminal_base_servo_start_bottom_fraction", 0.65)
        self.declare_parameter("terminal_base_servo_min_progress_m", 10.0)
        self.declare_parameter("terminal_base_servo_gain_m", 5.0)
        self.declare_parameter("terminal_ground_servo_gain", 0.55)
        self.declare_parameter("terminal_gimbal_settle_s", 0.8)
        self.declare_parameter("terminal_fill_bottom_fraction", 0.93)
        self.declare_parameter("terminal_fill_center_min_fraction", 0.42)
        self.declare_parameter("terminal_fill_center_max_fraction", 0.88)
        self.declare_parameter("terminal_fill_horizontal_tolerance_fraction", 0.20)
        self.declare_parameter("terminal_fill_min_height_fraction", 0.18)
        self.declare_parameter("terminal_geometry_bottom_fraction", 0.58)
        self.declare_parameter("terminal_geometry_min_height_fraction", 0.20)
        self.declare_parameter("approach_center_gate_fraction", 0.12)
        self.declare_parameter("approach_vertical_gate_fraction", 0.22)
        self.declare_parameter("approach_hard_center_limit_fraction", 0.40)
        self.declare_parameter("approach_hard_vertical_limit_fraction", 0.46)
        self.declare_parameter("approach_min_speed_scale", 0.35)
        self.declare_parameter("visual_approach_timeout_s", 180.0)
        self.declare_parameter("fire_stale_hold_s", 12.0)
        self.declare_parameter("fire_stale_search_s", 12.0)
        self.declare_parameter("smoke_peek_s", 1.5)
        self.declare_parameter("smoke_lock_timeout_s", 8.0)
        self.declare_parameter("smoke_lock_center_tolerance_fraction", 0.30)
        self.declare_parameter("smoke_lock_center_hold_s", 0.6)
        self.declare_parameter("smoke_approach_settle_s", 2.0)
        self.declare_parameter("smoke_reacquire_cooldown_s", 120.0)
        self.declare_parameter("smoke_approach_speed_m_s", 0.30)
        self.declare_parameter("smoke_coast_timeout_s", 90.0)
        self.declare_parameter("smoke_far_search_pitch_deg", -6.0)
        self.declare_parameter("require_smoke_cue_before_fire_approach", True)
        self.declare_parameter("min_smoke_progress_before_fire_lock_m", 14.0)
        self.declare_parameter("smoke_to_local_search_progress_m", 24.0)
        self.declare_parameter("local_fire_search_duration_s", 35.0)
        self.declare_parameter("local_fire_search_yaw_rate_deg_s", 24.0)
        self.declare_parameter("movement_stall_timeout_s", 75.0)
        self.declare_parameter("movement_stall_radius_m", 0.5)
        self.declare_parameter("max_local_position_speed_m_s", 8.0)
        self.declare_parameter("offboard_ready_timeout_s", 120.0)
        self.declare_parameter("search_altitude_tolerance_m", 1.20)
        self.declare_parameter("search_min_safe_altitude_m", 3.2)
        self.declare_parameter("search_altitude_stable_s", 0.5)
        self.declare_parameter("search_vertical_speed_tolerance_m_s", 2.00)
        self.declare_parameter("search_horizontal_reset_stable_s", 4.0)
        self.declare_parameter("search_heading_reset_stable_s", 4.0)
        self.declare_parameter("search_z_reset_stable_s", 4.0)
        self.declare_parameter("max_horizontal_setpoint_step_m", 0.70)
        self.declare_parameter("lidar_topic", "auto")
        self.declare_parameter("lidar_scan_max_age_s", 1.2)
        self.declare_parameter("obstacle_front_width_deg", 36.0)
        self.declare_parameter("obstacle_side_width_deg", 48.0)
        self.declare_parameter("obstacle_trigger_distance_m", 5.5)
        self.declare_parameter("obstacle_clear_distance_m", 5.4)
        self.declare_parameter("obstacle_sector_width_deg", 18.0)
        self.declare_parameter("obstacle_sector_step_deg", 10.0)
        self.declare_parameter("obstacle_free_distance_m", 6.2)
        self.declare_parameter("obstacle_max_bearing_step_deg", 85.0)
        self.declare_parameter("obstacle_min_forward_clearance_m", 3.2)
        self.declare_parameter("obstacle_direct_forward_step_m", 1.50)
        self.declare_parameter("obstacle_avoid_step_m", 0.80)
        self.declare_parameter("smoke_navigation_setpoint_step_m", 1.50)
        self.declare_parameter("obstacle_forward_speed_scale", 0.65)
        self.declare_parameter("obstacle_lateral_speed_m_s", 2.4)
        self.declare_parameter("obstacle_min_side_clearance_m", 1.4)
        self.declare_parameter("obstacle_min_candidate_clearance_m", 2.4)
        self.declare_parameter("obstacle_direct_path_width_deg", 16.0)
        self.declare_parameter("obstacle_direct_path_clearance_m", 3.6)
        self.declare_parameter("obstacle_goal_alignment_weight", 8.0)
        self.declare_parameter("obstacle_forward_progress_weight", 5.0)
        self.declare_parameter("obstacle_heading_smooth_weight", 0.25)
        self.declare_parameter("obstacle_clearance_deficit_weight", 4.0)
        self.declare_parameter("obstacle_follow_side_weight", 1.0)
        self.declare_parameter("obstacle_min_goal_progress_cos", 0.35)
        self.declare_parameter("smoke_navigation_min_altitude_m", 3.8)
        self.declare_parameter("smoke_navigation_resume_altitude_m", 4.2)
        self.declare_parameter("smoke_altitude_recovery_timeout_s", 4.0)
        self.declare_parameter("smoke_stall_watchdog_timeout_s", 75.0)
        self.declare_parameter("smoke_stall_watchdog_radius_m", 1.0)
        self.declare_parameter("fire_handoff_clearance_m", 4.0)
        self.declare_parameter("fire_handoff_center_tolerance_fraction", 0.50)
        self.declare_parameter("fire_handoff_close_clearance_m", 0.6)
        self.declare_parameter("fire_handoff_close_range_m", 2.4)
        self.declare_parameter("fire_handoff_close_bottom_fraction", 0.50)
        self.declare_parameter("fire_handoff_close_height_fraction", 0.12)
        self.declare_parameter("target_stability_radius_m", 0.6)
        self.declare_parameter("target_stability_time_s", 2.0)
        self.declare_parameter("enable_tracker", False)
        self.declare_parameter("tracker_max_age_s", 1.0)
        self.declare_parameter("detector_conf", 0.03)
        self.declare_parameter("detector_iou", DEFAULT_IOU)
        self.declare_parameter("detector_imgsz", DEFAULT_IMAGE_SIZE)
        self.declare_parameter("detector_max_fps", 6.0)
        self.declare_parameter("min_navigation_smoke_confidence", 0.03)
        self.declare_parameter("min_navigation_fire_confidence", 0.08)
        self.declare_parameter("min_navigation_smoke_bottom_fraction", 0.0)
        self.declare_parameter("min_navigation_fire_bottom_fraction", 0.30)
        self.declare_parameter("navigation_edge_reject_fraction", 0.04)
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
        self.declare_parameter("payload_sphere_radius_m", 3.5)
        self.declare_parameter("payload_sphere_mass_kg", 0.6)
        self.declare_parameter("payload_release_drop_offset_m", 0.65)
        self.declare_parameter("payload_powder_burst_length_m", 5.0)
        self.declare_parameter("payload_powder_burst_lateral_spread_m", 0.75)
        self.declare_parameter("suppression_verify_timeout_s", 8.0)
        self.declare_parameter("payload_max_release_attempts", 3)
        self.declare_parameter("suppression_retry_advance_m", 0.0)
        self.declare_parameter("turn_fire_blue_on_success", True)
        self.declare_parameter("payload_release_command", "")
        self.declare_parameter("payload_release_command_timeout_s", 5.0)
        self.declare_parameter("payload_release_hold_s", 2.0)
        self.declare_parameter("land_after_payload_release", True)
        self.declare_parameter("landing_timeout_s", 25.0)
        self.declare_parameter("successful_suppression_landing_timeout_s", 6.0)
        self.declare_parameter("shutdown_after_complete", True)
        self.declare_parameter("verbose_navigation_logs", False)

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
        self.smoke_bearing_camera_yaw_offset_rad = self._param_float(
            "smoke_bearing_camera_yaw_offset_rad"
        )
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
        self.enable_gazebo_gimbal_control = self._param_bool(
            "enable_gazebo_gimbal_control"
        )
        self.visual_servo_max_speed_m_s = self._param_float("visual_servo_max_speed_m_s")
        self.visual_servo_forward_gain_m = self._param_float("visual_servo_forward_gain_m")
        self.visual_servo_lateral_gain_m = self._param_float("visual_servo_lateral_gain_m")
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
        self.terminal_ground_servo_gain = self._param_float(
            "terminal_ground_servo_gain"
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
        self.smoke_lock_center_tolerance_fraction = self._param_float(
            "smoke_lock_center_tolerance_fraction"
        )
        self.smoke_lock_center_hold_s = self._param_float("smoke_lock_center_hold_s")
        self.smoke_approach_settle_s = self._param_float("smoke_approach_settle_s")
        self.smoke_reacquire_cooldown_s = self._param_float("smoke_reacquire_cooldown_s")
        self.smoke_approach_speed_m_s = self._param_float("smoke_approach_speed_m_s")
        self.smoke_coast_timeout_s = self._param_float("smoke_coast_timeout_s")
        self.smoke_far_search_pitch_rad = math.radians(
            self._param_float("smoke_far_search_pitch_deg")
        )
        self.require_smoke_cue_before_fire_approach = self._param_bool(
            "require_smoke_cue_before_fire_approach"
        )
        self.min_smoke_progress_before_fire_lock_m = self._param_float(
            "min_smoke_progress_before_fire_lock_m"
        )
        self.smoke_to_local_search_progress_m = self._param_float(
            "smoke_to_local_search_progress_m"
        )
        self.local_fire_search_duration_s = self._param_float("local_fire_search_duration_s")
        self.local_fire_search_yaw_rate_rad_s = math.radians(
            self._param_float("local_fire_search_yaw_rate_deg_s")
        )
        self.movement_stall_timeout_s = self._param_float("movement_stall_timeout_s")
        self.movement_stall_radius_m = self._param_float("movement_stall_radius_m")
        self.max_local_position_speed_m_s = self._param_float("max_local_position_speed_m_s")
        self.offboard_ready_timeout_s = self._param_float("offboard_ready_timeout_s")
        self.search_altitude_tolerance_m = max(
            0.05,
            self._param_float("search_altitude_tolerance_m"),
        )
        self.search_min_safe_altitude_m = max(
            0.5,
            self._param_float("search_min_safe_altitude_m"),
        )
        self.search_altitude_stable_s = self._param_float("search_altitude_stable_s")
        self.search_vertical_speed_tolerance_m_s = self._param_float(
            "search_vertical_speed_tolerance_m_s"
        )
        self.search_horizontal_reset_stable_s = self._param_float(
            "search_horizontal_reset_stable_s"
        )
        self.search_heading_reset_stable_s = self._param_float(
            "search_heading_reset_stable_s"
        )
        self.search_z_reset_stable_s = self._param_float("search_z_reset_stable_s")
        self.max_horizontal_setpoint_step_m = max(
            0.05,
            self._param_float("max_horizontal_setpoint_step_m"),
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
        self.obstacle_sector_width_rad = math.radians(
            self._param_float("obstacle_sector_width_deg")
        )
        self.obstacle_sector_step_rad = math.radians(
            self._param_float("obstacle_sector_step_deg")
        )
        self.obstacle_free_distance_m = self._param_float("obstacle_free_distance_m")
        self.obstacle_max_bearing_step_rad = math.radians(
            self._param_float("obstacle_max_bearing_step_deg")
        )
        self.obstacle_min_forward_clearance_m = self._param_float(
            "obstacle_min_forward_clearance_m"
        )
        self.obstacle_direct_forward_step_m = self._param_float(
            "obstacle_direct_forward_step_m"
        )
        self.obstacle_avoid_step_m = self._param_float("obstacle_avoid_step_m")
        self.smoke_navigation_setpoint_step_m = self._param_float(
            "smoke_navigation_setpoint_step_m"
        )
        self.obstacle_forward_speed_scale = self._clamp(
            self._param_float("obstacle_forward_speed_scale"),
            0.05,
            1.0,
        )
        self.obstacle_lateral_speed_m_s = self._param_float("obstacle_lateral_speed_m_s")
        self.obstacle_min_side_clearance_m = self._param_float(
            "obstacle_min_side_clearance_m"
        )
        self.obstacle_min_candidate_clearance_m = self._param_float(
            "obstacle_min_candidate_clearance_m"
        )
        self.obstacle_direct_path_width_rad = math.radians(
            self._param_float("obstacle_direct_path_width_deg")
        )
        self.obstacle_direct_path_clearance_m = self._param_float(
            "obstacle_direct_path_clearance_m"
        )
        self.obstacle_goal_alignment_weight = self._param_float(
            "obstacle_goal_alignment_weight"
        )
        self.obstacle_forward_progress_weight = self._param_float(
            "obstacle_forward_progress_weight"
        )
        self.obstacle_heading_smooth_weight = self._param_float(
            "obstacle_heading_smooth_weight"
        )
        self.obstacle_clearance_deficit_weight = self._param_float(
            "obstacle_clearance_deficit_weight"
        )
        self.obstacle_follow_side_weight = self._param_float(
            "obstacle_follow_side_weight"
        )
        self.obstacle_min_goal_progress_cos = self._param_float(
            "obstacle_min_goal_progress_cos"
        )
        self.smoke_navigation_min_altitude_m = self._param_float(
            "smoke_navigation_min_altitude_m"
        )
        self.smoke_navigation_resume_altitude_m = self._param_float(
            "smoke_navigation_resume_altitude_m"
        )
        self.smoke_altitude_recovery_timeout_s = self._param_float(
            "smoke_altitude_recovery_timeout_s"
        )
        self.smoke_stall_watchdog_timeout_s = self._param_float(
            "smoke_stall_watchdog_timeout_s"
        )
        self.smoke_stall_watchdog_radius_m = self._param_float(
            "smoke_stall_watchdog_radius_m"
        )
        self.fire_handoff_clearance_m = self._param_float("fire_handoff_clearance_m")
        self.fire_handoff_center_tolerance_fraction = self._clamp(
            self._param_float("fire_handoff_center_tolerance_fraction"),
            0.0,
            0.5,
        )
        self.fire_handoff_close_clearance_m = self._param_float(
            "fire_handoff_close_clearance_m"
        )
        self.fire_handoff_close_range_m = self._param_float(
            "fire_handoff_close_range_m"
        )
        self.fire_handoff_close_bottom_fraction = self._param_float(
            "fire_handoff_close_bottom_fraction"
        )
        self.fire_handoff_close_height_fraction = self._param_float(
            "fire_handoff_close_height_fraction"
        )
        self.target_stability_radius_m = self._param_float("target_stability_radius_m")
        self.target_stability_time_s = self._param_float("target_stability_time_s")
        self.enable_tracker = self._param_bool("enable_tracker")
        self.tracker_max_age_s = self._param_float("tracker_max_age_s")
        self.detector_max_fps = max(0.1, self._param_float("detector_max_fps"))
        self.min_navigation_smoke_confidence = self._param_float(
            "min_navigation_smoke_confidence"
        )
        self.min_navigation_fire_confidence = self._param_float(
            "min_navigation_fire_confidence"
        )
        self.min_navigation_smoke_bottom_fraction = self._param_float(
            "min_navigation_smoke_bottom_fraction"
        )
        self.min_navigation_fire_bottom_fraction = self._param_float(
            "min_navigation_fire_bottom_fraction"
        )
        self.navigation_edge_reject_fraction = self._clamp(
            self._param_float("navigation_edge_reject_fraction"),
            0.0,
            0.45,
        )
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
        self.verbose_navigation_logs = self._param_bool("verbose_navigation_logs")
        self.lidar_navigator = LidarReactiveNavigator(
            LidarNavigatorConfig(
                front_width_rad=self.obstacle_front_width_rad,
                sector_width_rad=self.obstacle_sector_width_rad,
                sector_step_rad=self.obstacle_sector_step_rad,
                clear_distance_m=self.obstacle_clear_distance_m,
                release_distance_m=self.obstacle_free_distance_m,
                direct_path_width_rad=self.obstacle_direct_path_width_rad,
                direct_path_clearance_m=self.obstacle_direct_path_clearance_m,
                max_body_angle_rad=self.obstacle_max_bearing_step_rad,
                min_safe_clearance_m=self.obstacle_min_candidate_clearance_m,
            )
        )
        self.smoke_bearing_tracker = SmokeBearingTracker(
            alpha=max(self.visual_bearing_filter_alpha, 0.55),
            gate_rad=max(self.visual_bearing_gate_rad, math.radians(60.0)),
        )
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
        self.create_subscription(
            VehicleStatus,
            "/fmu/out/vehicle_status_v1",
            self._vehicle_status_callback,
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
        self.gimbal_controller = None
        if self.enable_gazebo_gimbal_control:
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
        self.vehicle_status: VehicleStatus | None = None
        self.filtered_position_xy: tuple[float, float] | None = None
        self.filtered_position_z: float | None = None
        self.filtered_vertical_speed_m_s: float | None = None
        self.filtered_heading: float | None = None
        self.filtered_position_s = -1.0
        self.last_xy_reset_counter: int | None = None
        self.last_z_reset_counter: int | None = None
        self.last_heading_reset_counter: int | None = None
        self.xy_reset_stable_since_s = -1.0
        self.z_reset_stable_since_s = -1.0
        self.heading_reset_stable_since_s = -1.0
        self.last_rejected_position_log_s = -999.0
        self.armed_offboard_ready_s = -1.0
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
        self.smoke_lock_centered_since_s = -1.0
        self.smoke_approach_started_s = -999.0
        self.smoke_stall_watchdog_xy: tuple[float, float] | None = None
        self.smoke_stall_watchdog_s = -999.0
        self.local_fire_search_until_s = -999.0
        self.local_fire_search_anchor_xy: tuple[float, float] | None = None
        self.last_local_fire_search_log_s = -999.0
        self.last_lidar_missing_warn_s = -999.0
        self.last_obstacle_avoid_log_s = -999.0
        self.last_altitude_guard_log_s = -999.0
        self.last_readiness_log_s = -999.0
        self.search_altitude_ready_since_s = -1.0
        self.unsafe_smoke_altitude_since_s = -1.0
        self.smoke_altitude_hold_active = False
        self.last_px4_safety_abort_log_s = -999.0
        self.obstacle_mode = "goal_seek"
        self.obstacle_follow_sign = 0
        self.last_obstacle_selected_angle_body: float | None = None
        self.last_obstacle_selected_clearance_m = math.inf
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
        now_s = perf_counter()
        xy_reset_counter = int(msg.xy_reset_counter)
        heading_reset_counter = int(msg.heading_reset_counter)
        xy_frame_reset = False
        heading_frame_reset = False
        if self.last_xy_reset_counter is None:
            self.last_xy_reset_counter = xy_reset_counter
            self.xy_reset_stable_since_s = now_s
        elif self.last_xy_reset_counter != xy_reset_counter:
            self.last_xy_reset_counter = xy_reset_counter
            self.xy_reset_stable_since_s = now_s
            xy_frame_reset = True
        if self.last_heading_reset_counter is None:
            self.last_heading_reset_counter = heading_reset_counter
            self.heading_reset_stable_since_s = now_s
        elif self.last_heading_reset_counter != heading_reset_counter:
            self.last_heading_reset_counter = heading_reset_counter
            self.heading_reset_stable_since_s = now_s
            heading_frame_reset = True
        if msg.xy_valid:
            x = float(msg.x)
            y = float(msg.y)
            if math.isfinite(x) and math.isfinite(y):
                accept_xy = True
                if (
                    self.filtered_position_xy is not None
                    and self.filtered_position_s > 0.0
                    and not xy_frame_reset
                ):
                    dt = max(now_s - self.filtered_position_s, self.timer_period_s)
                    previous_x, previous_y = self.filtered_position_xy
                    jump_m = math.hypot(x - previous_x, y - previous_y)
                    max_jump_m = max(2.5, self.max_local_position_speed_m_s * dt)
                    if jump_m > max_jump_m:
                        accept_xy = False
                        self._log_rejected_position_jump(previous_x, previous_y, x, y, jump_m)
                if accept_xy:
                    self.filtered_position_xy = (x, y)
                    self.filtered_position_s = now_s
        if msg.z_valid and math.isfinite(float(msg.z)):
            self.filtered_position_z = float(msg.z)
        vz = float(msg.vz)
        if math.isfinite(vz):
            self.filtered_vertical_speed_m_s = vz
        z_reset_counter = int(msg.z_reset_counter)
        if self.last_z_reset_counter != z_reset_counter:
            self.last_z_reset_counter = z_reset_counter
            self.z_reset_stable_since_s = now_s
        heading = float(msg.heading)
        if math.isfinite(heading):
            self.filtered_heading = heading
        if xy_frame_reset or heading_frame_reset:
            self._handle_local_frame_reset(xy_frame_reset, heading_frame_reset)

    def _land_detected_callback(self, msg: VehicleLandDetected) -> None:
        self.land_detected = bool(msg.landed)

    def _vehicle_status_callback(self, msg: VehicleStatus) -> None:
        self.vehicle_status = msg
        if (
            msg.arming_state == VehicleStatus.ARMING_STATE_ARMED
            and msg.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
            and self.armed_offboard_ready_s < 0.0
        ):
            self.armed_offboard_ready_s = perf_counter()

    def _handle_local_frame_reset(self, xy_reset: bool, heading_reset: bool) -> None:
        state = getattr(self, "state", None)
        if state is None:
            return
        self.approach_start_xy = self._current_xy()
        self.smoke_stall_watchdog_xy = self.approach_start_xy
        self.smoke_stall_watchdog_s = perf_counter()
        if heading_reset:
            self.visual_bearing_rad = None
            self.smoke_bearing_tracker.reset()
            self.last_visual_bearing_observation_s = -1.0
            self.last_smoke_bearing_seen_s = -999.0
            self._reset_obstacle_planner()
        if state in (MissionState.SEARCH, MissionState.SMOKE_APPROACH, MissionState.VISUAL_LOCK):
            reason = []
            if xy_reset:
                reason.append("xy")
            if heading_reset:
                reason.append("heading")
            self.get_logger().warning(
                "PX4 local estimator frame reset detected; reacquiring visual cue before "
                f"continuing navigation ({'/'.join(reason)} reset)."
            )
            self.target_observation = None
            self.confirmed_fire = None
            self.latest_fire_observation = None
            self.observations = []
            self._reset_obstacle_planner()
            self._transition(MissionState.SEARCH)

    def _log_rejected_position_jump(
        self,
        previous_x: float,
        previous_y: float,
        x: float,
        y: float,
        jump_m: float,
    ) -> None:
        now_s = perf_counter()
        if now_s - self.last_rejected_position_log_s < 1.0:
            return
        self.last_rejected_position_log_s = now_s
        self.get_logger().warning(
            "Rejected implausible PX4 local-position jump: "
            f"from=({previous_x:.1f}, {previous_y:.1f}) to=({x:.1f}, {y:.1f}), "
            f"jump={jump_m:.1f}m"
        )

    def _now_us(self) -> int:
        return int(self.get_clock().now().nanoseconds / 1000)

    def _elapsed_state_s(self) -> float:
        return (self.get_clock().now().nanoseconds - self.state_start_time.nanoseconds) / 1e9

    def _transition(self, state: MissionState) -> None:
        if self.state == state:
            return
        self.state = state
        self.state_start_time = self.get_clock().now()
        if state == MissionState.ARM_AND_CLIMB:
            self.armed_offboard_ready_s = -1.0
            self.last_arm_retry_s = -999.0
            self.search_altitude_ready_since_s = -1.0
            self.unsafe_smoke_altitude_since_s = -1.0
            self.smoke_altitude_hold_active = False
        if state == MissionState.VISUAL_LOCK:
            self.last_visual_lock_s = -1.0
            self.first_centered_s = -1.0
            self.visual_bearing_rad = None
            self._reset_obstacle_planner()
            self.target_switch_reject_start_s = -1.0
            self.get_logger().info("Target detected; stopping search yaw for visual lock.")
        if state == MissionState.SMOKE_APPROACH:
            self.approach_start_xy = self._current_xy()
            self.last_smoke_approach_log_s = -999.0
            self.smoke_approach_started_s = perf_counter()
            self.smoke_stall_watchdog_xy = self.approach_start_xy
            self.smoke_stall_watchdog_s = self.smoke_approach_started_s
            self.unsafe_smoke_altitude_since_s = -1.0
            self.smoke_altitude_hold_active = False
            self._reset_obstacle_planner()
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
                self.smoke_bearing_tracker.reset()
                self.last_visual_bearing_observation_s = -1.0
                self.last_smoke_bearing_seen_s = -999.0
                self.smoke_lock_centered_since_s = -1.0
                self.smoke_approach_started_s = -999.0
                self.smoke_stall_watchdog_xy = None
                self.smoke_stall_watchdog_s = -999.0
                self.smoke_altitude_hold_active = False
                self.target_switch_reject_start_s = -1.0
                self.overhead_ready_start_s = -1.0
                self._reset_obstacle_planner()
        if state == MissionState.ARM_AND_CLIMB:
            self.last_arm_retry_s = 0.0
        if state == MissionState.APPROACH_SERVO:
            self.approach_start_xy = self._current_xy()
            self._reset_obstacle_planner()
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

    def _publish_trajectory_setpoint(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float,
        horizontal_step_limit_m: float | None = None,
    ) -> None:
        x, y = self._slew_horizontal_setpoint(
            float(x),
            float(y),
            horizontal_step_limit_m,
        )
        msg = TrajectorySetpoint()
        msg.timestamp = self._now_us()
        msg.position = [x, y, float(z)]
        msg.velocity = [math.nan, math.nan, math.nan]
        msg.acceleration = [math.nan, math.nan, math.nan]
        msg.jerk = [math.nan, math.nan, math.nan]
        msg.yaw = float(self._wrap_pi(yaw))
        msg.yawspeed = math.nan
        self.trajectory_pub.publish(msg)
        self.last_setpoint = (x, y, float(z), float(msg.yaw))

    def _publish_velocity_setpoint(
        self,
        vx: float,
        vy: float,
        z: float,
        yaw: float,
    ) -> None:
        msg = TrajectorySetpoint()
        msg.timestamp = self._now_us()
        msg.position = [math.nan, math.nan, float(z)]
        msg.velocity = [float(vx), float(vy), math.nan]
        msg.acceleration = [math.nan, math.nan, math.nan]
        msg.jerk = [math.nan, math.nan, math.nan]
        msg.yaw = float(self._wrap_pi(yaw))
        msg.yawspeed = math.nan
        self.trajectory_pub.publish(msg)
        current_x, current_y = self._current_xy()
        self.last_setpoint = (current_x, current_y, float(z), float(msg.yaw))

    def _publish_smoke_velocity_towards(
        self,
        x: float,
        y: float,
        yaw: float,
        speed_m_s: float | None = None,
    ) -> None:
        current_x, current_y = self._current_xy()
        dx = x - current_x
        dy = y - current_y
        distance = math.hypot(dx, dy)
        if distance < 1e-3:
            vx = 0.0
            vy = 0.0
        else:
            speed = self.smoke_approach_speed_m_s if speed_m_s is None else speed_m_s
            vx = math.cos(math.atan2(dy, dx)) * speed
            vy = math.sin(math.atan2(dy, dx)) * speed
        self._publish_velocity_setpoint(vx, vy, -self.search_altitude_m, yaw)

    def _slew_horizontal_setpoint(
        self,
        x: float,
        y: float,
        horizontal_step_limit_m: float | None = None,
    ) -> tuple[float, float]:
        pose = self._pose_snapshot()
        if pose is None:
            return x, y
        dx = x - pose.x
        dy = y - pose.y
        distance = math.hypot(dx, dy)
        step_limit_m = (
            self.max_horizontal_setpoint_step_m
            if horizontal_step_limit_m is None
            else max(0.05, horizontal_step_limit_m)
        )
        if distance <= step_limit_m:
            return x, y
        scale = step_limit_m / max(distance, 1e-6)
        return pose.x + dx * scale, pose.y + dy * scale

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
        if self.verbose_navigation_logs:
            self.get_logger().info("Arm command sent.")

    def _set_offboard_mode(self) -> None:
        self._publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
            param1=1.0,
            param2=6.0,
        )
        if self.verbose_navigation_logs:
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
        self.suppression_retry_min_progress_m = 0.0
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
            f"progress={current_progress:.1f}m"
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
        world_burst_bearing = self._px4_bearing_to_world_yaw(burst_bearing)
        ok = self.suppression_controller.spawn_payload_sphere(
            self.payload_name,
            world_x,
            world_y,
            world_z,
            self.payload_sphere_radius_m,
            self.payload_sphere_mass_kg,
            world_burst_bearing,
            self.payload_powder_burst_length_m,
            self.payload_powder_burst_lateral_spread_m,
        )
        if ok:
            burst_text = (
                f", directed_burst={self.payload_powder_burst_length_m:.1f}m "
                f"local={math.degrees(burst_bearing):.1f}deg, "
                f"world={math.degrees(world_burst_bearing):.1f}deg"
                if burst_bearing is not None
                and world_burst_bearing is not None
                and self.payload_powder_burst_length_m > 0.1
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

    def _abort_if_px4_safety_state(self) -> bool:
        if self.state != MissionState.PRESTREAM:
            status = self.vehicle_status
            if status is not None and getattr(status, "failsafe", False):
                self.get_logger().error("PX4 failsafe is active; stopping mission progression.")
                self._transition(MissionState.COMPLETE)
                self._complete_mission("PX4 failsafe active")
                return True
        active_states = (
            MissionState.SEARCH,
            MissionState.SMOKE_APPROACH,
            MissionState.VISUAL_LOCK,
            MissionState.APPROACH_SERVO,
            MissionState.OVERHEAD_SERVO,
            MissionState.HOVER_VERIFY,
            MissionState.HOVER_ABOVE,
            MissionState.PAYLOAD_RELEASE,
            MissionState.SUPPRESSION_VERIFY,
        )
        if self.state not in active_states:
            return False
        status = self.vehicle_status
        if self.land_detected:
            self.get_logger().error("Vehicle is landed during active mission; stopping mission progression.")
            self._transition(MissionState.COMPLETE)
            self._complete_mission("vehicle landed unexpectedly")
            return True
        if status is None:
            return False
        if (
            status.arming_state != VehicleStatus.ARMING_STATE_ARMED
            or status.nav_state != VehicleStatus.NAVIGATION_STATE_OFFBOARD
        ):
            now_s = perf_counter()
            if now_s - self.last_px4_safety_abort_log_s >= 1.0:
                self.last_px4_safety_abort_log_s = now_s
                self.get_logger().error(
                    "PX4 left armed offboard during active mission; stopping mission progression."
                )
            self._transition(MissionState.COMPLETE)
            self._complete_mission("PX4 left armed offboard")
            return True
        return False

    def _configure_gimbal_if_needed(self) -> None:
        if self.gimbal_configured:
            return
        self.gimbal_configured = True
        if self.enable_gazebo_gimbal_control:
            self.get_logger().info("Using direct Gazebo gimbal control for SITL.")
        else:
            self.get_logger().info("Using fixed-camera pitch model; Gazebo gimbal commands disabled.")

    def _command_gimbal(self, pitch_rad: float, yaw_rad: float, force: bool = False) -> None:
        now_s = perf_counter()
        if not force and now_s - self.last_gimbal_command_s < self.gimbal_command_period_s:
            return
        if self.gimbal_controller is None:
            self.gimbal_pitch_rad = self.gimbal_search_pitch_rad
            self.gimbal_yaw_rad = 0.0
            self.last_gimbal_command_s = now_s
            return
        self.gimbal_pitch_rad = self._clamp(
            pitch_rad,
            self.gimbal_min_pitch_rad,
            self.gimbal_max_pitch_rad,
        )
        self.gimbal_yaw_rad = self._wrap_pi(yaw_rad)
        if self.gimbal_controller is not None:
            self.gimbal_controller.publish(self.gimbal_pitch_rad, self.gimbal_yaw_rad)
        self.last_gimbal_command_s = now_s

    def _timer_callback(self) -> None:
        if self.mission_complete:
            return
        if self.state not in (MissionState.LAND, MissionState.COMPLETE):
            self._publish_offboard_control_mode()
        self._configure_gimbal_if_needed()
        if self.state in (
            MissionState.SEARCH,
            MissionState.SMOKE_APPROACH,
            MissionState.VISUAL_LOCK,
            MissionState.APPROACH_SERVO,
            MissionState.OVERHEAD_SERVO,
            MissionState.HOVER_VERIFY,
            MissionState.HOVER_ABOVE,
        ):
            self.image_subscriber.poll_subscription()
            self.lidar_subscriber.poll_subscription()
            self.suppression_controller.poll_contact_subscription()
            self._update_tracker_if_due()
            self._run_detector_if_due()
        elif self.state in (MissionState.PAYLOAD_RELEASE, MissionState.SUPPRESSION_VERIFY):
            self.suppression_controller.poll_contact_subscription()

        if self._abort_if_px4_safety_state():
            return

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
            self._log_offboard_readiness_if_due()
            if self._elapsed_state_s() >= 8.0 and self._offboard_airborne_ready():
                self._transition(MissionState.SEARCH)
            elif self._offboard_ready_timed_out():
                self.get_logger().error(
                    "PX4 did not confirm armed offboard flight at search altitude; ending mission."
                )
                self._transition(MissionState.COMPLETE)
                self._complete_mission("offboard readiness failed")
            return

        if self.state == MissionState.SEARCH:
            current_x, current_y = self._current_xy()
            if not self._altitude_stable_at_search_height():
                yaw = self.last_setpoint[3]
                self._command_gimbal(self.gimbal_search_pitch_rad, 0.0)
                self._publish_trajectory_setpoint(
                    current_x,
                    current_y,
                    -self.search_altitude_m,
                    yaw,
                )
                self._log_search_altitude_hold_if_due()
                return
            observation = self._fresh_visual_observation(self.fire_stale_hold_s)
            if observation is not None:
                smoke_base = self._smoke_base_handoff_observation(observation)
                if smoke_base is not None:
                    self._servo_gimbal_to_observation(smoke_base)
                    yaw = self._visual_body_yaw(smoke_base)
                    self._publish_trajectory_setpoint(
                        current_x, current_y, -self.search_altitude_m, yaw
                    )
                    self.get_logger().info(
                        "Centered smoke base is visible; continuing smoke-guided approach until fire is visible."
                    )
                    self.last_smoke_bearing_seen_s = perf_counter()
                    self._transition(MissionState.SMOKE_APPROACH)
                    return
                self._servo_gimbal_to_observation(observation)
                yaw = self._visual_body_yaw(
                    observation,
                    update_bearing=not self._is_smoke_only(observation),
                )
                self._publish_trajectory_setpoint(
                    current_x, current_y, -self.search_altitude_m, yaw
                )
                if self._is_fire_like(observation):
                    if self._fire_lock_allowed_after_smoke_progress(observation):
                        self._transition(MissionState.VISUAL_LOCK)
                    else:
                        self.get_logger().info(
                            "Fire cue visible, but handoff is delayed until the path is clear."
                        )
                        self.target_observation = None
                        self.confirmed_fire = None
                else:
                    if self._local_fire_search_active():
                        self._publish_local_fire_search_setpoint(current_x, current_y)
                        return
                    if not self._smoke_ready_to_lock(observation):
                        return
                    self._update_visual_bearing(observation)
                    self.last_smoke_bearing_seen_s = perf_counter()
                    self.get_logger().info("Smoke cue centered; bearing locked for obstacle navigation.")
                    self._transition(MissionState.SMOKE_APPROACH)
                return
            if self._local_fire_search_active():
                self._publish_local_fire_search_setpoint(current_x, current_y)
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
                smoke_base = self._smoke_base_handoff_observation(observation)
                if smoke_base is not None:
                    self._servo_gimbal_to_observation(smoke_base)
                    self._visual_body_yaw(smoke_base)
                    self.last_smoke_bearing_seen_s = perf_counter()
                    self.get_logger().info(
                        "Centered smoke base found after obstacle traversal; continuing until fire is visible."
                    )
                    observation = smoke_base
                    yaw = self.last_setpoint[3]
                elif self._is_fire_like(observation):
                    if self._fire_lock_allowed_after_smoke_progress(observation):
                        self._servo_gimbal_to_observation(observation)
                        yaw = self._visual_body_yaw(observation)
                        current_x, current_y = self._current_xy()
                        self._publish_trajectory_setpoint(
                            current_x,
                            current_y,
                            -self.search_altitude_m,
                            yaw,
                        )
                        self._transition(MissionState.VISUAL_LOCK)
                        return
                    observation = None
                    yaw = self.last_setpoint[3]
                else:
                    self._servo_gimbal_to_observation(observation)
                    self._visual_body_yaw(
                        observation,
                        update_bearing=self.obstacle_mode != "avoid",
                    )
                    self.last_smoke_bearing_seen_s = perf_counter()
            else:
                yaw = self.last_setpoint[3]
                self._command_gimbal(self.smoke_far_search_pitch_rad, 0.0)

            smoke_bearing_stale = (
                perf_counter() - self.last_smoke_bearing_seen_s > self.smoke_coast_timeout_s
            )
            if self.visual_bearing_rad is None:
                self.get_logger().warning(
                    "Smoke bearing is unavailable and no fire has been reacquired; resuming search."
                )
                self._reset_vision_state()
                self._transition(MissionState.SEARCH)
                return
            elif smoke_bearing_stale and self.verbose_navigation_logs:
                self.get_logger().info(
                    "Smoke cue is temporarily occluded; continuing LIDAR obstacle avoidance "
                    "on the remembered bearing."
                )

            bearing = self.visual_bearing_rad
            if self._elapsed_state_s() < self.smoke_approach_settle_s:
                current_x, current_y = self._current_xy()
                self._publish_trajectory_setpoint(
                    current_x,
                    current_y,
                    -self.search_altitude_m,
                    bearing,
                )
                return

            if self._movement_stalled_in_smoke_approach():
                self._recover_smoke_obstacle_stall()
                return

            if self._smoke_progress_ready_for_local_search():
                self.get_logger().info(
                    "Smoke bearing has been followed far enough without a fire body cue; "
                    "starting a bounded local visual search."
                )
                self._start_local_fire_search()
                self._transition(MissionState.SEARCH)
                return

            altitude_hold = self._smoke_altitude_guard_setpoint(bearing)
            if altitude_hold is not None:
                x, y, yaw = altitude_hold
                self._publish_trajectory_setpoint(
                    x,
                    y,
                    -self.search_altitude_m,
                    yaw,
                )
                return
            x, y, yaw = self._obstacle_avoidance_step_setpoint(
                bearing,
                bearing,
                self.smoke_approach_speed_m_s,
                "smoke approach",
            )
            self._publish_trajectory_setpoint(
                x,
                y,
                -self.search_altitude_m,
                yaw,
                self.smoke_navigation_setpoint_step_m,
            )
            self._log_smoke_approach()
            return

        if self.state == MissionState.VISUAL_LOCK:
            observation = self._fresh_visual_observation(self.fire_stale_search_s)
            current_x, current_y = self._current_xy()
            if observation is None:
                if self._elapsed_state_s() >= self.alignment_timeout_s:
                    self._start_local_fire_search()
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
            if (
                observation.label.lower() == "fire_smoke_base"
                and observation.bbox_y2 / max(float(observation.frame_height), 1.0) >= 0.62
            ):
                self._transition(MissionState.OVERHEAD_SERVO)
                return
            elif self._terminal_base_servo_active(observation):
                self._transition(MissionState.OVERHEAD_SERVO)
                return
            else:
                self.terminal_gimbal_command_start_s = -1.0
                if observation.source == "hold":
                    x, y = self._current_xy()
                    yaw = self._visual_body_yaw(observation)
                    self._log_local_fire_hold(observation, yaw)
                else:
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

    def _smoke_ready_to_lock(self, observation: FireObservation) -> bool:
        now_s = perf_counter()
        if self.smoke_lock_centered_since_s < 0.0:
            self.smoke_lock_centered_since_s = now_s
        horizontal_error = self._observation_horizontal_error(observation)
        if horizontal_error > self.smoke_lock_center_tolerance_fraction:
            if now_s - self.smoke_lock_centered_since_s >= self.smoke_lock_timeout_s:
                self.get_logger().info(
                    "Smoke cue stayed off-center; locking camera-derived bearing "
                    f"after {self.smoke_lock_timeout_s:.1f}s."
                )
                return True
            if now_s - self.last_smoke_cue_log_s >= 1.0:
                self.last_smoke_cue_log_s = now_s
                self.get_logger().info(
                    "Centering smoke cue before locking bearing: "
                    f"horizontal_error={horizontal_error:.3f}/"
                    f"{self.smoke_lock_center_tolerance_fraction:.3f}"
                )
            return False

        return now_s - self.smoke_lock_centered_since_s >= self.smoke_lock_center_hold_s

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
        if observation.label.lower() == "fire_smoke_base":
            return (
                horizontal_error <= self.approach_hard_center_limit_fraction
                and vertical_error <= self.approach_hard_vertical_limit_fraction
            )
        if not self.enable_gazebo_gimbal_control:
            return (
                horizontal_error <= self.approach_center_gate_fraction
                and vertical_error <= self.approach_hard_vertical_limit_fraction
            )
        return (
            horizontal_error <= self.approach_center_gate_fraction
            and vertical_error <= self.approach_vertical_gate_fraction
        )

    def _smoke_base_handoff_observation(
        self,
        observation: FireObservation | None,
    ) -> FireObservation | None:
        if not self._is_smoke_only(observation):
            return None
        if not (
            self._local_fire_search_active()
            or self._smoke_progress_sufficient_for_fire_lock()
        ):
            return None

        aim_x, aim_y = self._gimbal_aim_pixel(observation)
        width = max(float(observation.frame_width), 1.0)
        height = max(float(observation.frame_height), 1.0)
        horizontal_error = abs(aim_x - width / 2.0) / width
        aim_fraction = aim_y / height
        if horizontal_error > 0.18 or aim_fraction < 0.55:
            return None
        if not self._fire_handoff_path_clear(observation):
            return None

        return FireObservation(
            label="fire_smoke_base",
            confidence=max(observation.confidence, 0.60),
            bbox_x1=observation.bbox_x1,
            bbox_y1=observation.bbox_y1,
            bbox_x2=observation.bbox_x2,
            bbox_y2=observation.bbox_y2,
            bbox_center_x=observation.bbox_center_x,
            bbox_center_y=observation.bbox_center_y,
            frame_width=observation.frame_width,
            frame_height=observation.frame_height,
            observed_s=perf_counter(),
            source=observation.source,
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
        if self.verbose_navigation_logs and now_s - self.last_gimbal_servo_log_s >= 1.0:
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

    def _visual_body_yaw(
        self,
        observation: FireObservation,
        update_bearing: bool = True,
    ) -> float:
        pose = self._pose_snapshot()
        heading = self.last_setpoint[3] if pose is None else pose.heading
        horizontal_angle, _ = self._pixel_angles(
            observation.bbox_center_x,
            observation.bbox_center_y,
            observation.frame_width,
            observation.frame_height,
        )
        if update_bearing:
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
        yaw_offset = self.camera_yaw_offset_rad
        if self._is_smoke_only(observation):
            yaw_offset += self.smoke_bearing_camera_yaw_offset_rad
        return self._wrap_pi(pose.heading + yaw_offset + horizontal_angle)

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
        if (
            self._is_smoke_only(observation)
            and self.state in (MissionState.SEARCH, MissionState.SMOKE_APPROACH)
        ):
            bearing, action, error = self.smoke_bearing_tracker.update(
                measured,
                observation.observed_s,
            )
            self.visual_bearing_rad = bearing
            self.last_visual_bearing_observation_s = observation.observed_s
            self._log_visual_bearing(action, measured, error)
            return self.visual_bearing_rad
        self.last_visual_bearing_observation_s = observation.observed_s
        if self.visual_bearing_rad is None:
            self.visual_bearing_rad = measured
            self._log_visual_bearing("locked", measured, 0.0)
            return self.visual_bearing_rad

        error = self._wrap_pi(measured - self.visual_bearing_rad)
        live_smoke_guidance = (
            self.state == MissionState.SMOKE_APPROACH
            and self._is_smoke_only(observation)
        )
        bearing_gate_rad = self.visual_bearing_gate_rad
        if live_smoke_guidance:
            bearing_gate_rad = max(bearing_gate_rad, math.radians(60.0))
        if abs(error) > bearing_gate_rad:
            if observation.label.lower() == "fire_smoke_base":
                if self.state in (MissionState.SMOKE_APPROACH, MissionState.VISUAL_LOCK):
                    self.visual_bearing_rad = measured
                    self.target_switch_reject_start_s = -1.0
                    self._log_visual_bearing("smoke_base_override", measured, error)
                    return self.visual_bearing_rad
                self._log_visual_bearing("ignored_smoke_base_jump", measured, error)
                return self.visual_bearing_rad
            if self.state == MissionState.SMOKE_APPROACH and self._is_smoke_only(observation):
                self._log_visual_bearing("ignored_smoke_jump", measured, error)
                return self.visual_bearing_rad
            self._log_visual_bearing("ignored_jump", measured, error)
            return self.visual_bearing_rad

        alpha = self.visual_bearing_filter_alpha
        if live_smoke_guidance:
            alpha = max(alpha, 0.55)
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
        if not self.verbose_navigation_logs:
            return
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
        if self.verbose_navigation_logs or action == "accepted":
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

        anchor = self._projection_anchor_observation(observation)
        if anchor.source == "hold":
            return None
        if anchor.label.lower() == "fire_smoke_base":
            self._log_projection_gate(
                "smoke-base cue is visual-only; skipping unstable ground projection",
                anchor.label,
                0.0,
                anchor.bbox_y2 / max(float(anchor.frame_height), 1.0),
                self._current_depression_angle(),
            )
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
        if self._is_fire_like(anchor) and bottom_fraction < self.terminal_base_servo_start_bottom_fraction:
            self._log_projection_gate(
                "fire base is too high in the frame for stable ground projection",
                anchor.label,
                ground_range,
                bottom_fraction,
                depression_angle,
            )
            return None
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

        bearing = self._wrap_pi(
            pose_snapshot.heading + self.camera_yaw_offset_rad + horizontal_angle
        )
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
        lookahead_m = self._control_step_limit(speed_m_s)
        setpoint = (
            current_x + math.cos(bearing) * lookahead_m,
            current_y + math.sin(bearing) * lookahead_m,
            yaw,
        )
        now_s = perf_counter()
        if self.verbose_navigation_logs and now_s - self.last_bearing_approach_log_s >= 1.0:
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
        pose = self._pose_snapshot()
        heading = self.last_setpoint[3] if pose is None else pose.heading
        goal_angle_body = -self._wrap_pi(bearing - heading)
        if scan is None:
            self._warn_missing_lidar_if_due(context)
            self._reset_obstacle_planner()
            if default_setpoint is not None:
                return default_setpoint
            lookahead_m = self.obstacle_direct_forward_step_m
            return (
                current_x + math.cos(bearing) * lookahead_m,
                current_y + math.sin(bearing) * lookahead_m,
                yaw,
            )

        scan_2d = LidarScan2D(
            ranges=scan.ranges,
            angle_min=scan.angle_min,
            angle_step=scan.angle_step,
            range_min=scan.range_min,
            range_max=scan.range_max,
        )
        decision = self.lidar_navigator.decide(scan_2d, goal_angle_body)
        self._set_obstacle_mode(decision.mode, context, decision.goal_clearance_m)
        self._log_obstacle_sensor_navigation(
            context,
            decision.status,
            goal_angle_body,
            decision.goal_clearance_m,
            decision.body_angle_rad,
            decision.selected_clearance_m,
        )
        if decision.hold_position:
            return current_x, current_y, yaw

        steer_bearing = self._wrap_pi(heading - decision.body_angle_rad)
        if decision.mode == "goal_seek":
            if default_setpoint is not None:
                return default_setpoint
            step_m = self.obstacle_direct_forward_step_m
            output_yaw = yaw
        else:
            step_m = self.obstacle_avoid_step_m
            output_yaw = steer_bearing
        if decision.selected_clearance_m < self.obstacle_min_forward_clearance_m:
            step_m *= 0.5
        x = current_x + math.cos(steer_bearing) * step_m
        y = current_y + math.sin(steer_bearing) * step_m
        self.last_obstacle_selected_angle_body = decision.body_angle_rad
        self.last_obstacle_selected_clearance_m = decision.selected_clearance_m
        return x, y, output_yaw

    def _reset_obstacle_planner(self) -> None:
        if hasattr(self, "lidar_navigator"):
            self.lidar_navigator.reset()
        self.obstacle_mode = "goal_seek"
        self.obstacle_follow_sign = 0
        self.last_obstacle_selected_angle_body = None
        self.last_obstacle_selected_clearance_m = math.inf

    def _set_obstacle_mode(
        self,
        mode: str,
        context: str,
        goal_clearance: float,
    ) -> None:
        if self.obstacle_mode == mode:
            return
        self.obstacle_mode = mode
        if mode == "goal_seek":
            self.obstacle_follow_sign = 0
            self.last_obstacle_selected_angle_body = None
            self.last_obstacle_selected_clearance_m = math.inf
        self.get_logger().info(
            "Obstacle planner mode: "
            f"{mode}, context={context}, "
            f"goal_clearance={goal_clearance:.1f}m"
        )

    def _select_reactive_lidar_heading(
        self,
        scan: LidarSnapshot,
        goal_angle_body: float,
        follow_sign: int = 0,
    ) -> tuple[float, float]:
        step = max(self.obstacle_sector_step_rad, scan.angle_step, math.radians(2.0))
        lidar_left_limit = abs(self._wrap_pi(scan.angle_min + (len(scan.ranges) - 1) * scan.angle_step))
        lidar_right_limit = abs(scan.angle_min)
        max_angle = min(
            self.obstacle_max_bearing_step_rad,
            lidar_left_limit,
            lidar_right_limit,
        )
        candidates: list[tuple[float, float]] = []
        angle = -max_angle
        while angle <= max_angle + 1e-6:
            clearance = self._lidar_min_range(scan, angle, self.obstacle_sector_width_rad)
            goal_progress = math.cos(self._wrap_pi(angle - goal_angle_body))
            if goal_progress >= self.obstacle_min_goal_progress_cos:
                candidates.append((angle, clearance))
            angle += step
        if not candidates:
            angle = -max_angle
            while angle <= max_angle + 1e-6:
                clearance = self._lidar_min_range(scan, angle, self.obstacle_sector_width_rad)
                candidates.append((angle, clearance))
                angle += step
        return max(candidates, key=self._reactive_sector_score(goal_angle_body, follow_sign))

    def _select_escape_lidar_heading(self, scan: LidarSnapshot) -> tuple[float, float]:
        step = max(self.obstacle_sector_step_rad, scan.angle_step, math.radians(2.0))
        lidar_left_limit = abs(
            self._wrap_pi(scan.angle_min + (len(scan.ranges) - 1) * scan.angle_step)
        )
        lidar_right_limit = abs(scan.angle_min)
        max_angle = min(
            self.obstacle_max_bearing_step_rad,
            lidar_left_limit,
            lidar_right_limit,
        )
        candidates: list[tuple[float, float]] = []
        angle = -max_angle
        while angle <= max_angle + 1e-6:
            clearance = self._lidar_min_range(scan, angle, self.obstacle_sector_width_rad)
            candidates.append((angle, clearance))
            angle += step
        if not candidates:
            return 0.0, 0.0
        return max(candidates, key=self._escape_sector_score)

    def _escape_sector_score(self, item: tuple[float, float]) -> tuple[float, float]:
        angle, clearance = item
        continuity = 0.0
        if self.last_obstacle_selected_angle_body is not None:
            continuity = math.cos(
                self._wrap_pi(angle - self.last_obstacle_selected_angle_body)
            )
        return (
            clearance + 0.25 * continuity,
            abs(angle),
        )

    def _reactive_sector_score(
        self,
        goal_angle_body: float,
        follow_sign: int = 0,
    ) -> Callable[[tuple[float, float]], tuple[float, float, float]]:
        def score(item: tuple[float, float]) -> tuple[float, float]:
            angle, clearance = item
            effective_clearance = min(clearance, self.obstacle_free_distance_m)
            goal_progress = math.cos(self._wrap_pi(angle - goal_angle_body))
            alignment = goal_progress
            forward_progress = max(-0.5, goal_progress)
            smoothness = 0.0
            if self.last_obstacle_selected_angle_body is not None:
                smoothness = math.cos(
                    self._wrap_pi(angle - self.last_obstacle_selected_angle_body)
                )
            clearance_deficit = max(0.0, self.obstacle_clear_distance_m - clearance)
            follow_bias = 0.0
            if follow_sign != 0 and abs(angle) > math.radians(5.0):
                follow_bias = self.obstacle_follow_side_weight * (
                    1.0 if angle * follow_sign > 0.0 else -1.0
                )
            return (
                effective_clearance
                + self.obstacle_goal_alignment_weight * alignment
                + self.obstacle_forward_progress_weight * forward_progress
                + self.obstacle_heading_smooth_weight * smoothness
                + follow_bias
                - clearance_deficit * self.obstacle_clearance_deficit_weight,
                clearance,
                -abs(self._wrap_pi(angle - goal_angle_body)),
            )

        return score

    def _update_obstacle_follow_side(
        self,
        scan: LidarSnapshot,
        goal_angle_body: float,
    ) -> None:
        current_sign = self.obstacle_follow_sign
        if current_sign != 0:
            side_clearance = self._obstacle_follow_side_clearance(scan, current_sign)
            opposite_clearance = self._obstacle_follow_side_clearance(scan, -current_sign)
            if (
                side_clearance >= self.obstacle_min_side_clearance_m
                or side_clearance + 0.6 >= opposite_clearance
            ):
                return

        self.obstacle_follow_sign = self._choose_obstacle_follow_side(scan, goal_angle_body)

    def _choose_obstacle_follow_side(
        self,
        scan: LidarSnapshot,
        goal_angle_body: float,
    ) -> int:
        left_clearance = self._obstacle_follow_side_clearance(scan, 1)
        right_clearance = self._obstacle_follow_side_clearance(scan, -1)
        if abs(left_clearance - right_clearance) > 0.4:
            return 1 if left_clearance > right_clearance else -1
        return 1 if goal_angle_body >= 0.0 else -1

    def _obstacle_follow_side_clearance(
        self,
        scan: LidarSnapshot,
        sign: int,
    ) -> float:
        side_angle = math.copysign(math.radians(75.0), float(sign))
        diagonal_angle = math.copysign(math.radians(45.0), float(sign))
        return min(
            self._lidar_min_range(scan, side_angle, self.obstacle_side_width_rad),
            self._lidar_min_range(scan, diagonal_angle, self.obstacle_sector_width_rad),
        )

    def _select_lidar_free_sector(
        self,
        scan: LidarSnapshot,
    ) -> tuple[float, float, float, bool]:
        front_clearance = self._lidar_min_range(scan, 0.0, self.obstacle_front_width_rad)
        if front_clearance >= self.obstacle_clear_distance_m:
            return front_clearance, 0.0, front_clearance, True

        step = max(self.obstacle_sector_step_rad, scan.angle_step, math.radians(2.0))
        max_angle = max(self.obstacle_max_bearing_step_rad, step)
        candidate_count = int(math.floor(max_angle / step))
        candidates: list[float] = [0.0]
        for index in range(1, candidate_count + 1):
            angle = index * step
            candidates.extend((angle, -angle))
        if candidate_count * step < max_angle:
            candidates.extend((max_angle, -max_angle))

        usable: list[tuple[float, float]] = []
        scored: list[tuple[float, float]] = []
        for angle in candidates:
            clearance = self._lidar_min_range(scan, angle, self.obstacle_sector_width_rad)
            scored.append((angle, clearance))
            if clearance >= self.obstacle_free_distance_m:
                usable.append((angle, clearance))

        pool = usable if usable else scored
        selected_angle, selected_clearance = max(pool, key=self._lidar_sector_score)
        return front_clearance, selected_angle, selected_clearance, False

    def _lidar_sector_score(self, item: tuple[float, float]) -> tuple[float, float]:
        angle, clearance = item
        direction_bias = 0.35 if angle >= 0.0 else 0.0
        return (
            clearance - 0.18 * abs(math.degrees(angle)) + direction_bias,
            -abs(angle),
        )

    def _smoke_altitude_guard_setpoint(self, yaw: float) -> tuple[float, float, float] | None:
        pose = self._pose_snapshot()
        altitude_m = -pose.z if pose is not None else -self.last_setpoint[2]
        resume_altitude_m = max(
            self.smoke_navigation_min_altitude_m,
            self.smoke_navigation_resume_altitude_m,
        )
        if self.smoke_altitude_hold_active:
            if altitude_m >= resume_altitude_m:
                self.smoke_altitude_hold_active = False
                self.unsafe_smoke_altitude_since_s = -1.0
                return None
        elif altitude_m >= self.smoke_navigation_min_altitude_m:
            self.unsafe_smoke_altitude_since_s = -1.0
            return None
        self.smoke_altitude_hold_active = True
        current_x, current_y = self._current_xy()
        now_s = perf_counter()
        if self.unsafe_smoke_altitude_since_s < 0.0:
            self.unsafe_smoke_altitude_since_s = now_s
        if now_s - self.last_altitude_guard_log_s >= 1.0:
            self.last_altitude_guard_log_s = now_s
            self.get_logger().warning(
                "Holding horizontal smoke approach until altitude recovers: "
                f"altitude={altitude_m:.1f}m, required={resume_altitude_m:.1f}m"
            )
        if (
            now_s - self.unsafe_smoke_altitude_since_s
            >= self.smoke_altitude_recovery_timeout_s
            and now_s - self.last_altitude_guard_log_s >= 1.0
        ):
            self.last_altitude_guard_log_s = now_s
            self.get_logger().warning(
                "Smoke approach stayed below safe altitude; holding position and "
                "commanding climb before continuing navigation."
            )
        return current_x, current_y, yaw

    def _fire_handoff_path_clear(self, observation: FireObservation | None) -> bool:
        scan = self._fresh_lidar_scan()
        if scan is None:
            self._warn_missing_lidar_if_due("fire handoff")
            return False
        clearance = self._lidar_min_range(scan, 0.0, self.obstacle_front_width_rad)
        if observation is not None:
            horizontal_error, _ = self._observation_aim_errors(observation)
            centered = horizontal_error <= self.fire_handoff_center_tolerance_fraction
        else:
            horizontal_error = 0.0
            centered = True
        close_fire_visible = (
            observation is not None
            and self._is_fire_like(observation)
            and centered
            and self._fire_handoff_close_visual(observation)
            and clearance >= self.fire_handoff_close_clearance_m
            and clearance <= self.fire_handoff_close_range_m
        )
        path_clear = (clearance >= self.fire_handoff_clearance_m and centered) or close_fire_visible
        now_s = perf_counter()
        if not path_clear and now_s - self.last_obstacle_avoid_log_s >= 1.0:
            self.last_obstacle_avoid_log_s = now_s
            label = "none" if observation is None else observation.label
            source = "none" if observation is None else observation.source
            bottom_fraction = (
                0.0
                if observation is None
                else observation.bbox_y2 / max(float(observation.frame_height), 1.0)
            )
            height_fraction = (
                0.0
                if observation is None
                else (observation.bbox_y2 - observation.bbox_y1)
                / max(float(observation.frame_height), 1.0)
            )
            self.get_logger().info(
                "Waiting for clear fire handoff: "
                f"front_clearance={clearance:.1f}/{self.fire_handoff_clearance_m:.1f}m, "
                f"center_error={horizontal_error:.3f}/"
                f"{self.fire_handoff_center_tolerance_fraction:.3f}, "
                f"cue={label}/{source}, bottom={bottom_fraction:.2f}, "
                f"height={height_fraction:.2f}"
            )
        elif close_fire_visible and now_s - self.last_obstacle_avoid_log_s >= 1.0:
            self.last_obstacle_avoid_log_s = now_s
            self.get_logger().info(
                "Close centered fire cue reached; switching from obstacle navigation to visual fire tracking."
            )
        return path_clear

    def _fire_handoff_close_visual(self, observation: FireObservation) -> bool:
        frame_height = max(float(observation.frame_height), 1.0)
        bottom_fraction = observation.bbox_y2 / frame_height
        height_fraction = (observation.bbox_y2 - observation.bbox_y1) / frame_height
        return (
            bottom_fraction >= self.fire_handoff_close_bottom_fraction
            or height_fraction >= self.fire_handoff_close_height_fraction
        )

    def _fire_lock_allowed_after_smoke_progress(
        self,
        observation: FireObservation | None = None,
    ) -> bool:
        if not self.require_smoke_cue_before_fire_approach:
            return True
        if self.state in (
            MissionState.VISUAL_LOCK,
            MissionState.APPROACH_SERVO,
            MissionState.OVERHEAD_SERVO,
            MissionState.HOVER_VERIFY,
            MissionState.HOVER_ABOVE,
            MissionState.PAYLOAD_RELEASE,
            MissionState.SUPPRESSION_VERIFY,
        ):
            return True
        if observation is not None and self._is_fire_like(observation):
            return self._fire_handoff_path_clear(observation)
        if self._local_fire_search_active():
            return observation is None or self._fire_handoff_path_clear(observation)
        if not self._smoke_progress_sufficient_for_fire_lock():
            return False
        return observation is None or self._fire_handoff_path_clear(observation)

    def _smoke_progress_sufficient_for_fire_lock(self) -> bool:
        return (
            self.state == MissionState.SMOKE_APPROACH
            and self._bearing_approach_forward_progress_m()
            >= self.min_smoke_progress_before_fire_lock_m
        )

    def _movement_stalled_in_smoke_approach(self) -> bool:
        if self.approach_start_xy is None or self.smoke_approach_started_s < 0.0:
            return False
        now_s = perf_counter()
        pose = self._pose_snapshot()
        altitude_m = -pose.z if pose is not None else -self.last_setpoint[2]
        if altitude_m < self.smoke_navigation_min_altitude_m:
            self.smoke_approach_started_s = now_s
            self.approach_start_xy = self._current_xy()
            self.smoke_stall_watchdog_xy = self.approach_start_xy
            self.smoke_stall_watchdog_s = now_s
            return False
        current_xy = self._current_xy()
        if self.smoke_stall_watchdog_xy is None or self.smoke_stall_watchdog_s < 0.0:
            self.smoke_stall_watchdog_xy = current_xy
            self.smoke_stall_watchdog_s = now_s
            return False

        watch_x, watch_y = self.smoke_stall_watchdog_xy
        moved_m = math.hypot(current_xy[0] - watch_x, current_xy[1] - watch_y)
        if moved_m >= self.smoke_stall_watchdog_radius_m:
            self.smoke_stall_watchdog_xy = current_xy
            self.smoke_stall_watchdog_s = now_s
            return False

        watchdog_stalled = (
            now_s - self.smoke_stall_watchdog_s
            >= self.smoke_stall_watchdog_timeout_s
        )
        if watchdog_stalled:
            return True

        if now_s - self.smoke_approach_started_s < self.movement_stall_timeout_s:
            return False
        return self._bearing_approach_forward_progress_m() < self.movement_stall_radius_m

    def _recover_smoke_obstacle_stall(self) -> None:
        current_xy = self._current_xy()
        now_s = perf_counter()
        self.smoke_stall_watchdog_xy = current_xy
        self.smoke_stall_watchdog_s = now_s
        if self.obstacle_mode == "avoid":
            self._reset_obstacle_planner()
            self.get_logger().warning(
                "Smoke-guided obstacle traversal stalled; resetting LIDAR local "
                "state and keeping the remembered smoke bearing."
            )
            return
        self._reset_obstacle_planner()
        self.get_logger().warning(
            "Smoke-guided approach is not making horizontal progress; replanning from "
            "the remembered smoke bearing."
        )

    def _smoke_progress_ready_for_local_search(self) -> bool:
        return (
            self.smoke_to_local_search_progress_m > 0.0
            and self._bearing_approach_forward_progress_m()
            >= self.smoke_to_local_search_progress_m
        )

    def _start_local_fire_search(self) -> None:
        now_s = perf_counter()
        duration_s = max(5.0, self.local_fire_search_duration_s)
        self.local_fire_search_until_s = now_s + duration_s
        self.local_fire_search_anchor_xy = self._current_xy()
        self.ignore_smoke_until_s = max(
            self.ignore_smoke_until_s,
            self.local_fire_search_until_s,
        )

    def _local_fire_search_active(self) -> bool:
        return perf_counter() < self.local_fire_search_until_s

    def _lock_current_position_as_smoke_source(self) -> None:
        current_x, current_y = self._current_xy()
        self.estimated_fire_target = GroundTarget(
            x=current_x,
            y=current_y,
            confidence=0.70,
            observed_s=perf_counter(),
            range_m=0.0,
            source_label="smoke_source_lock",
        )
        self.target_observation = None
        self.confirmed_fire = None
        self.latest_fire_observation = None
        self.observations = []
        self.projection_samples.clear()
        self._transition(MissionState.HOVER_VERIFY)
        self.overhead_ready_start_s = perf_counter()
        self.get_logger().info(
            "Smoke-source hover target locked: "
            f"target=({current_x:.1f}, {current_y:.1f})"
        )

    def _publish_local_fire_search_setpoint(self, current_x: float, current_y: float) -> None:
        hold_x, hold_y = self.local_fire_search_anchor_xy or (current_x, current_y)
        yaw = self._wrap_pi(
            self.last_setpoint[3]
            + self.local_fire_search_yaw_rate_rad_s * max(self.timer_period_s, 0.05)
        )
        self._command_gimbal(self.gimbal_search_pitch_rad, 0.0)
        self._publish_trajectory_setpoint(hold_x, hold_y, -self.search_altitude_m, yaw)
        now_s = perf_counter()
        if now_s - self.last_local_fire_search_log_s >= 1.0:
            self.last_local_fire_search_log_s = now_s
            remaining_s = max(0.0, self.local_fire_search_until_s - now_s)
            self.get_logger().info(
                "Local fire-body search: "
                f"holding=({hold_x:.1f}, {hold_y:.1f}), "
                f"pos=({current_x:.1f}, {current_y:.1f}), "
                f"yaw={math.degrees(yaw):.1f}deg, remaining={remaining_s:.1f}s"
            )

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

    def _log_obstacle_sector_navigation(
        self,
        context: str,
        front_clearance: float,
        selected_angle: float,
        selected_clearance: float,
        status: str,
    ) -> None:
        if not self.verbose_navigation_logs:
            return
        now_s = perf_counter()
        if now_s - self.last_obstacle_avoid_log_s < 0.8:
            return
        self.last_obstacle_avoid_log_s = now_s
        self.get_logger().info(
            "Obstacle sector navigation: "
            f"context={context}, status={status}, "
            f"front={front_clearance:.1f}m, "
            f"selected_angle={math.degrees(selected_angle):.1f}deg, "
            f"selected_clearance={selected_clearance:.1f}m"
        )

    def _log_obstacle_scan_if_due(
        self,
        context: str,
        front_clearance: float,
        left_clearance: float,
        right_clearance: float,
        status: str,
    ) -> None:
        if not self.verbose_navigation_logs:
            return
        now_s = perf_counter()
        if now_s - self.last_obstacle_avoid_log_s < 2.0:
            return
        self.last_obstacle_avoid_log_s = now_s
        self.get_logger().info(
            "Obstacle scan: "
            f"context={context}, status={status}, "
            f"front={front_clearance:.1f}m, left={left_clearance:.1f}m, "
            f"right={right_clearance:.1f}m"
        )

    def _log_obstacle_sensor_navigation(
        self,
        context: str,
        status: str,
        goal_angle: float,
        goal_clearance: float,
        selected_angle: float,
        selected_clearance: float,
    ) -> None:
        if not self.verbose_navigation_logs:
            return
        now_s = perf_counter()
        if now_s - self.last_obstacle_avoid_log_s < 0.8:
            return
        self.last_obstacle_avoid_log_s = now_s
        self.get_logger().info(
            "LIDAR reactive navigation: "
            f"context={context}, status={status}, mode={self.obstacle_mode}, "
            f"goal_angle={math.degrees(goal_angle):.1f}deg, "
            f"goal_clearance={goal_clearance:.1f}m, "
            f"selected_angle={math.degrees(selected_angle):.1f}deg, "
            f"selected_clearance={selected_clearance:.1f}m"
        )

    def _log_smoke_approach(self) -> None:
        if not self.verbose_navigation_logs:
            return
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
            f"last_smoke_age={smoke_age_s:.1f}s, "
            f"obstacle_mode={self.obstacle_mode}"
        )

    def _visual_servo_step_setpoint(
        self,
        observation: FireObservation,
        max_speed_m_s: float | None = None,
    ) -> tuple[float, float, float]:
        current_x, current_y = self._current_xy()
        yaw = self._visual_body_yaw(observation)
        target = self._update_ground_target_from_observation(observation)
        if target is not None:
            x, y = self._step_to_target(target, self.visual_servo_max_speed_m_s)
            now_s = perf_counter()
            if now_s - self.last_bearing_approach_log_s >= 1.0:
                self.last_bearing_approach_log_s = now_s
                self.get_logger().info(
                    "Projected fire approach step: "
                    f"pos=({current_x:.1f}, {current_y:.1f}), "
                    f"target=({target.x:.1f}, {target.y:.1f}), "
                    f"setpoint=({x:.1f}, {y:.1f}), "
                    f"range={target.range_m:.1f}m, yaw={math.degrees(yaw):.1f}deg"
                )
            return x, y, yaw
        aim_x, aim_y = self._gimbal_aim_pixel(observation)
        center_x = observation.frame_width / 2.0
        center_y = observation.frame_height / 2.0
        signed_x = (aim_x - center_x) / max(float(observation.frame_width), 1.0)
        signed_y = (center_y - aim_y) / max(float(observation.frame_height), 1.0)
        horizontal_error, vertical_error = self._observation_aim_errors(observation)
        speed_m_s = self.visual_servo_max_speed_m_s if max_speed_m_s is None else max_speed_m_s

        if (
            horizontal_error > self.approach_hard_center_limit_fraction
            or (
                vertical_error > self.approach_hard_vertical_limit_fraction
                and signed_y < 0.0
            )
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
        max_step = self._control_step_limit(speed_m_s * speed_scale)
        forward_step = self._clamp(
            signed_y * self.visual_servo_forward_gain_m,
            -max_step,
            max_step,
        )
        lateral_step = self._clamp(
            signed_x * self.visual_servo_lateral_gain_m,
            -max_step * 0.6,
            max_step * 0.6,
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
            self.get_logger().info(
                "Visual approach step: "
                f"pos=({current_x:.1f}, {current_y:.1f}), "
                f"setpoint=({x:.1f}, {y:.1f}), "
                f"horizontal_error={horizontal_error:.3f}, "
                f"vertical_error={vertical_error:.3f}, "
                f"speed_scale={speed_scale:.2f}, "
                f"forward_step={forward_step:.2f}m, lateral_step={lateral_step:.2f}m, "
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
        max_step = self._control_step_limit(self.terminal_servo_max_speed_m_s)
        ground_offset = self._visual_fire_base_ground_offset_body(observation)
        if ground_offset is not None:
            forward_offset_m, lateral_offset_m, _ = ground_offset
            forward_step = self._clamp(
                forward_offset_m * self.terminal_ground_servo_gain,
                -max_step,
                max_step,
            )
            lateral_step = self._clamp(
                lateral_offset_m * self.terminal_ground_servo_gain,
                -max_step,
                max_step,
            )
        else:
            error_x = (base_x - target_x) / max(float(observation.frame_width), 1.0)
            error_y = (base_y - target_y) / max(float(observation.frame_height), 1.0)
            forward_step = self._clamp(
                -error_y * self.terminal_base_servo_gain_m,
                -max_step,
                max_step,
            )
            lateral_step = self._clamp(
                error_x * self.terminal_base_servo_gain_m,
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
        if self.verbose_navigation_logs and now_s - self.last_bearing_approach_log_s >= 1.0:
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
        return (
            self._bearing_approach_forward_progress_m()
            >= self.initial_projection_min_range_m
        )

    def _bearing_approach_progress_m(self) -> float:
        if self.approach_start_xy is None:
            return 0.0
        current_x, current_y = self._current_xy()
        start_x, start_y = self.approach_start_xy
        return math.hypot(current_x - start_x, current_y - start_y)

    def _bearing_approach_forward_progress_m(self) -> float:
        if self.approach_start_xy is None:
            return 0.0
        current_x, current_y = self._current_xy()
        start_x, start_y = self.approach_start_xy
        bearing = (
            self.visual_bearing_rad
            if self.visual_bearing_rad is not None
            else self.last_setpoint[3]
        )
        return (current_x - start_x) * math.cos(bearing) + (
            current_y - start_y
        ) * math.sin(bearing)

    def _terminal_base_servo_progress_m(self) -> float:
        current_x, current_y = self._current_xy()
        return max(
            self._bearing_approach_progress_m(),
            math.hypot(current_x, current_y),
        )

    def _terminal_gimbal_image_ready(self, observation: FireObservation) -> bool:
        if self.gimbal_controller is None:
            return observation.source != "hold"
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
        if not self.enable_gazebo_gimbal_control:
            metrics = self._visual_overhead_metrics(observation)
            fixed_camera_ready = (
                metrics["depression_rad"] >= self.terminal_overhead_min_depression_rad
                and metrics["offset_m"] <= self.terminal_overhead_radius_m
                and metrics["horizontal_error"]
                <= self.terminal_fill_horizontal_tolerance_fraction
                and self._visual_geometry_release_size_ready(observation)
            )
            if not fixed_camera_ready:
                self.overhead_ready_start_s = -1.0
                return False
            now_s = perf_counter()
            if self.overhead_ready_start_s < 0.0:
                self.overhead_ready_start_s = now_s
                self.get_logger().info(
                    "Visual overhead geometry check accepted: "
                    f"offset={metrics['offset_m']:.2f}m, "
                    f"horizontal_error={metrics['horizontal_error']:.3f}, "
                    f"depression={math.degrees(metrics['depression_rad']):.1f}deg"
                )
            return True
        metrics = self._visual_overhead_metrics(observation)
        frame_height = max(float(observation.frame_height), 1.0)
        target_y_in_frame = 0.0 <= metrics["target_y"] <= frame_height
        image_centered = (
            metrics["center_error"] <= self.terminal_center_tolerance_fraction
            if target_y_in_frame
            else metrics["horizontal_error"]
            <= self.terminal_fill_horizontal_tolerance_fraction
        )
        if not image_centered:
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
        ground_offset = self._visual_fire_base_ground_offset_body(observation)
        if ground_offset is None:
            horizontal_angle, vertical_down_angle = self._pixel_angles(
                base_x,
                base_y,
                observation.frame_width,
                observation.frame_height,
            )
            depression = -self.gimbal_pitch_rad + vertical_down_angle
            forward_offset_m = math.inf
            lateral_offset_m = math.inf
            offset_m = math.inf
        else:
            forward_offset_m, lateral_offset_m, depression = ground_offset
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
            "forward_offset_m": forward_offset_m,
            "lateral_offset_m": lateral_offset_m,
        }

    def _visual_fire_base_ground_offset_body(
        self,
        observation: FireObservation,
    ) -> tuple[float, float, float] | None:
        pose = self._pose_snapshot()
        altitude_m = self.hover_altitude_m if pose is None else max(0.3, -pose.z)
        base_x, base_y = self._observation_fire_base_pixel(observation)
        horizontal_angle, vertical_down_angle = self._pixel_angles(
            base_x,
            base_y,
            observation.frame_width,
            observation.frame_height,
        )
        depression = -self.gimbal_pitch_rad + vertical_down_angle
        tan_depression = math.tan(depression)
        if depression <= math.radians(5.0) or abs(tan_depression) <= 1e-3:
            return None
        forward_offset_m = altitude_m / tan_depression
        lateral_offset_m = (
            altitude_m
            * math.tan(horizontal_angle)
            / max(abs(math.sin(depression)), 0.1)
        )
        return forward_offset_m, lateral_offset_m, depression

    def _visual_overhead_held(self) -> bool:
        return (
            self.overhead_ready_start_s >= 0.0
            and perf_counter() - self.overhead_ready_start_s >= self.terminal_overhead_hold_s
        )

    def _visual_fire_fill_ready(self, observation: FireObservation) -> bool:
        if self.enable_gazebo_gimbal_control and self.gimbal_pitch_rad > math.radians(-70.0):
            return False
        width = max(float(observation.frame_width), 1.0)
        height = max(float(observation.frame_height), 1.0)
        bottom_fraction = observation.bbox_y2 / height
        center_y_fraction = observation.bbox_center_y / height
        height_fraction = (observation.bbox_y2 - observation.bbox_y1) / height
        base_x, base_y = self._observation_fire_base_pixel(observation)
        horizontal_error = abs(base_x - width / 2.0) / width
        base_bottom_fraction = base_y / height
        if not self.enable_gazebo_gimbal_control:
            return (
                base_bottom_fraction >= self.terminal_fill_bottom_fraction
                and center_y_fraction >= self.terminal_fill_center_min_fraction
                and height_fraction >= min(self.terminal_fill_min_height_fraction, 0.10)
                and horizontal_error
                <= min(self.terminal_fill_horizontal_tolerance_fraction, 0.14)
            )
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
        step = min(distance, self._control_step_limit(speed_m_s))
        return current_x + dx / distance * step, current_y + dy / distance * step

    def _control_step_limit(self, speed_m_s: float) -> float:
        return max(0.20, min(self.max_horizontal_setpoint_step_m, speed_m_s * 0.55))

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
            if self.confirmed_fire is not None or self.latest_fire_observation is not None:
                self._local_fire_reacquire("no fresh fire-like target")
                return
            self.get_logger().warning("No fire cue available for visual servo; returning to search.")
            self.ignore_smoke_until_s = perf_counter() + self.smoke_reacquire_cooldown_s
            self._reset_vision_state()
            self._transition(MissionState.SEARCH)
            return
        if perf_counter() - observation.observed_s > self.fire_stale_search_s:
            self._local_fire_reacquire("fire cue stale")
            return
        x, y = self._current_xy()
        self._publish_trajectory_setpoint(x, y, -self.hover_altitude_m, self.last_setpoint[3])

    def _local_fire_reacquire(self, reason: str) -> None:
        self._start_local_fire_search()
        self.target_observation = None
        self.confirmed_fire = None
        self.latest_fire_observation = None
        self.estimated_fire_target = None
        self.observations = []
        self.projection_samples.clear()
        with self.tracker_lock:
            self.tracker = None
        x, y = self._current_xy()
        yaw = self._wrap_pi(
            self.last_setpoint[3]
            + math.radians(18.0) * max(0.1, self.timer_period_s)
        )
        self._publish_trajectory_setpoint(x, y, -self.hover_altitude_m, yaw)
        now_s = perf_counter()
        if now_s - self.last_bearing_approach_log_s >= 1.0:
            self.last_bearing_approach_log_s = now_s
            self.get_logger().warning(
                f"{reason}; returning to bounded local fire-body search."
            )
        self._transition(MissionState.SEARCH)

    def _log_local_fire_hold(self, observation: FireObservation, yaw: float) -> None:
        now_s = perf_counter()
        if now_s - self.last_bearing_approach_log_s < 1.0:
            return
        self.last_bearing_approach_log_s = now_s
        age_s = now_s - observation.observed_s
        self.get_logger().info(
            "Holding visual approach on remembered fire cue while waiting for a fresh box: "
            f"age={age_s:.1f}s, yaw={math.degrees(yaw):.1f}deg"
        )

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
            if self.verbose_navigation_logs:
                self.get_logger().info(
                    "Detector hit: "
                    f"{detection.label} {detection.confidence:.2f} "
                    f"center=({(x1 + x2) / 2.0:.0f}, {(y1 + y2) / 2.0:.0f}) "
                    f"state={self.state.value}"
                )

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
        observations = [
            observation for observation in observations
            if self._navigation_observation_is_usable(observation)
        ]
        observations = self._promote_smoke_base_observations(observations, now_s)
        color_observation = self._detect_fire_color_observation(frame, observations, now_s)
        if color_observation is not None:
            observations.append(color_observation)
            if self.verbose_navigation_logs:
                self.get_logger().info(
                    "Fire color cue: "
                    f"area_conf={color_observation.confidence:.2f} "
                    f"center=({color_observation.bbox_center_x:.0f}, "
                    f"{color_observation.bbox_center_y:.0f}) "
                    f"bottom={color_observation.bbox_y2:.0f} state={self.state.value}"
                )

        if observations:
            if any(self._is_smoke_only(observation) for observation in observations):
                self.latest_smoke_seen_s = now_s
            previous_target = self.target_observation
            fire_observation = self._select_fire_observation(observations)
            if (
                self.state == MissionState.SEARCH
                and fire_observation is None
                and (now_s < self.ignore_smoke_until_s or self._local_fire_search_active())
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
            if self.verbose_navigation_logs:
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
        if (
            self.require_smoke_cue_before_fire_approach
            and self.state in (MissionState.SEARCH, MissionState.SMOKE_APPROACH)
            and not self._local_fire_search_active()
            and not self._fire_lock_allowed_after_smoke_progress()
        ):
            return None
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
            if bottom_fraction < self.min_navigation_fire_bottom_fraction:
                continue
            supported_by_detector = self._color_candidate_supported(
                x,
                y,
                w,
                h,
                detector_observations,
                width,
                height,
            )
            if not supported_by_detector and bottom_fraction < 0.45:
                continue
            if bottom_fraction < 0.40 and area < self.fire_color_min_area_px * 4.0:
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
        if area < self.fire_color_min_area_px * 3.0 or bottom_fraction < 0.35:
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
        smoke_candidates = [
            observation for observation in observations
            if self._is_smoke_only(observation)
        ]

        if (
            self.require_smoke_cue_before_fire_approach
            and self.state in (MissionState.SEARCH, MissionState.SMOKE_APPROACH)
            and not self._local_fire_search_active()
            and fire_candidates
            and smoke_candidates
            and not self._smoke_progress_sufficient_for_fire_lock()
        ):
            clear_fire_candidates = [
                observation for observation in fire_candidates
                if (
                    self._fire_handoff_close_visual(observation)
                    and self._fire_handoff_path_clear(observation)
                )
            ]
            if clear_fire_candidates:
                self.get_logger().info(
                    "Close fire cue has a clear lidar path; switching from smoke guidance to fire tracking."
                )
                self.target_switch_reject_start_s = -1.0
                return max(clear_fire_candidates, key=self._observation_rank)
            return max(smoke_candidates, key=self._observation_rank)

        if fire_candidates:
            self.target_switch_reject_start_s = -1.0
            return max(fire_candidates, key=self._observation_rank)

        if self._is_fire_like(previous):
            self.target_switch_reject_start_s = -1.0
            return self._held_observation(previous)

        self.target_switch_reject_start_s = -1.0
        if len(smoke_candidates) > 1:
            return self._merge_smoke_observations(smoke_candidates, now_s)
        return max(observations, key=self._observation_rank)

    def _merge_smoke_observations(
        self,
        observations: list[FireObservation],
        now_s: float,
    ) -> FireObservation:
        x1 = min(observation.bbox_x1 for observation in observations)
        y1 = min(observation.bbox_y1 for observation in observations)
        x2 = max(observation.bbox_x2 for observation in observations)
        y2 = max(observation.bbox_y2 for observation in observations)
        best = max(observations, key=self._observation_rank)
        return FireObservation(
            label="smoke",
            confidence=max(observation.confidence for observation in observations),
            bbox_x1=x1,
            bbox_y1=y1,
            bbox_x2=x2,
            bbox_y2=y2,
            bbox_center_x=(x1 + x2) / 2.0,
            bbox_center_y=(y1 + y2) / 2.0,
            frame_width=best.frame_width,
            frame_height=best.frame_height,
            observed_s=now_s,
            source="detector",
        )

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

    def _navigation_observation_is_usable(self, observation: FireObservation) -> bool:
        if observation.source in ("color", "hold"):
            return True

        frame_width = max(float(observation.frame_width), 1.0)
        frame_height = max(float(observation.frame_height), 1.0)
        center_x_fraction = observation.bbox_center_x / frame_width
        bottom_fraction = observation.bbox_y2 / frame_height

        if (
            center_x_fraction < self.navigation_edge_reject_fraction
            or center_x_fraction > 1.0 - self.navigation_edge_reject_fraction
        ):
            return False

        if self._is_smoke_only(observation):
            high_weak_smoke = (
                observation.confidence < 0.08
                and bottom_fraction < 0.12
                and abs(center_x_fraction - 0.5) > 0.18
            )
            if high_weak_smoke:
                return False
            return (
                observation.confidence >= self.min_navigation_smoke_confidence
                and bottom_fraction >= self.min_navigation_smoke_bottom_fraction
            )

        if self._is_fire_like(observation):
            return (
                observation.confidence >= self.min_navigation_fire_confidence
                and bottom_fraction >= self.min_navigation_fire_bottom_fraction
            )

        return True

    def _promote_smoke_base_observations(
        self,
        observations: list[FireObservation],
        now_s: float,
    ) -> list[FireObservation]:
        promoted: list[FireObservation] = []
        can_use_smoke_base = (
            self._local_fire_search_active()
            or self._smoke_progress_sufficient_for_fire_lock()
            or self.state
            in (
                MissionState.VISUAL_LOCK,
                MissionState.APPROACH_SERVO,
            )
        )
        for observation in observations:
            if not can_use_smoke_base or not self._is_smoke_only(observation):
                promoted.append(observation)
                continue

            height = max(float(observation.frame_height), 1.0)
            width = max(float(observation.frame_width), 1.0)
            bottom_fraction = observation.bbox_y2 / height
            height_fraction = (observation.bbox_y2 - observation.bbox_y1) / height
            center_x_fraction = observation.bbox_center_x / width
            centered_base_cue = (
                observation.confidence >= 0.04
                and bottom_fraction >= 0.70
                and 0.20 <= center_x_fraction <= 0.80
            )
            if (
                not centered_base_cue
                and (
                    observation.confidence < 0.10
                    or bottom_fraction < 0.62
                    or height_fraction < 0.10
                    or center_x_fraction < 0.08
                    or center_x_fraction > 0.92
                )
            ):
                promoted.append(observation)
                continue

            promoted.append(
                FireObservation(
                    label="fire_smoke_base",
                    confidence=max(observation.confidence, 0.60),
                    bbox_x1=observation.bbox_x1,
                    bbox_y1=observation.bbox_y1,
                    bbox_x2=observation.bbox_x2,
                    bbox_y2=observation.bbox_y2,
                    bbox_center_x=observation.bbox_center_x,
                    bbox_center_y=observation.bbox_center_y,
                    frame_width=observation.frame_width,
                    frame_height=observation.frame_height,
                    observed_s=now_s,
                    source=observation.source,
                )
            )
        return promoted

    def _is_fire_like(self, observation: FireObservation | None) -> bool:
        if observation is None:
            return False
        label = observation.label.lower()
        if label in ("fire_smoke_base", "smoke_base"):
            return True
        return "fire" in label or observation.source == "color"

    def _is_smoke_only(self, observation: FireObservation | None) -> bool:
        if observation is None:
            return False
        label = observation.label.lower()
        if label in ("fire_smoke_base", "smoke_base"):
            return False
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
        if self.verbose_navigation_logs or action == "accepted":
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
        if label == "fire_smoke_base":
            return None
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
            if self.verbose_navigation_logs:
                self.get_logger().info(
                    "Smoke projection skipped: "
                    f"elevation={math.degrees(smoke_elevation_angle):.1f}deg below minimum"
                )
            return None

        ground_range = height_delta_m / math.tan(smoke_elevation_angle)
        if ground_range <= 0.0 or ground_range > self.max_ground_target_range_m:
            if self.verbose_navigation_logs:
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
        if self.filtered_position_xy is None:
            return None
        heading = self.last_setpoint[3]
        if self.filtered_heading is not None:
            heading = self.filtered_heading
        z = self.filtered_position_z if self.filtered_position_z is not None else self.last_setpoint[2]
        x, y = self.filtered_position_xy
        return PoseSnapshot(
            x=x,
            y=y,
            z=z,
            heading=heading,
        )

    def _near_altitude(self, altitude_m: float) -> bool:
        if self.filtered_position_z is None:
            return False
        return abs(self.filtered_position_z + altitude_m) <= self.search_altitude_tolerance_m

    def _above_min_search_altitude(self) -> bool:
        if self.filtered_position_z is None:
            return False
        return -self.filtered_position_z >= self.search_min_safe_altitude_m

    def _altitude_stable_at_search_height(self) -> bool:
        now_s = perf_counter()
        vertical_speed = (
            0.0
            if self.filtered_vertical_speed_m_s is None
            else abs(self.filtered_vertical_speed_m_s)
        )
        z_reset_stable = (
            self.z_reset_stable_since_s >= 0.0
            and now_s - self.z_reset_stable_since_s >= self.search_z_reset_stable_s
        )
        xy_reset_stable = (
            self.xy_reset_stable_since_s >= 0.0
            and now_s - self.xy_reset_stable_since_s
            >= self.search_horizontal_reset_stable_s
        )
        heading_reset_stable = (
            self.heading_reset_stable_since_s >= 0.0
            and now_s - self.heading_reset_stable_since_s
            >= self.search_heading_reset_stable_s
        )
        if (
            not self._above_min_search_altitude()
            or vertical_speed > self.search_vertical_speed_tolerance_m_s
            or not xy_reset_stable
            or not z_reset_stable
            or not heading_reset_stable
        ):
            self.search_altitude_ready_since_s = -1.0
            return False
        if self.search_altitude_ready_since_s < 0.0:
            self.search_altitude_ready_since_s = now_s
            return False
        return now_s - self.search_altitude_ready_since_s >= self.search_altitude_stable_s

    def _log_search_altitude_hold_if_due(self) -> None:
        now_s = perf_counter()
        if now_s - self.last_readiness_log_s < 2.0:
            return
        self.last_readiness_log_s = now_s
        z_text = "none" if self.filtered_position_z is None else f"{self.filtered_position_z:.2f}"
        vz_text = (
            "none"
            if self.filtered_vertical_speed_m_s is None
            else f"{self.filtered_vertical_speed_m_s:.2f}"
        )
        z_reset_age = (
            -1.0
            if self.z_reset_stable_since_s < 0.0
            else now_s - self.z_reset_stable_since_s
        )
        xy_reset_age = (
            -1.0
            if self.xy_reset_stable_since_s < 0.0
            else now_s - self.xy_reset_stable_since_s
        )
        heading_reset_age = (
            -1.0
            if self.heading_reset_stable_since_s < 0.0
            else now_s - self.heading_reset_stable_since_s
        )
        self.get_logger().info(
            "Holding search until altitude estimator is stable: "
            f"z={z_text}, vz={vz_text}, "
            f"xy_reset_age={xy_reset_age:.1f}/{self.search_horizontal_reset_stable_s:.1f}s, "
            f"z_reset_age={z_reset_age:.1f}/{self.search_z_reset_stable_s:.1f}s, "
            f"heading_reset_age={heading_reset_age:.1f}/{self.search_heading_reset_stable_s:.1f}s, "
            f"min_alt={self.search_min_safe_altitude_m:.1f}m"
        )

    def _offboard_airborne_ready(self) -> bool:
        status = self.vehicle_status
        if status is None:
            return False
        return (
            status.arming_state == VehicleStatus.ARMING_STATE_ARMED
            and status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
            and self._altitude_stable_at_search_height()
        )

    def _offboard_control_ready(self) -> bool:
        status = self.vehicle_status
        if status is None:
            return False
        return (
            status.arming_state == VehicleStatus.ARMING_STATE_ARMED
            and status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
        )

    def _offboard_ready_timed_out(self) -> bool:
        if self.armed_offboard_ready_s >= 0.0:
            return perf_counter() - self.armed_offboard_ready_s >= self.offboard_ready_timeout_s
        return self._elapsed_state_s() >= max(90.0, self.offboard_ready_timeout_s * 2.0)

    def _log_offboard_readiness_if_due(self) -> None:
        if not self.verbose_navigation_logs:
            return
        now_s = perf_counter()
        if now_s - self.last_readiness_log_s < 2.0:
            return
        self.last_readiness_log_s = now_s
        status = self.vehicle_status
        arming_state = status.arming_state if status is not None else None
        nav_state = status.nav_state if status is not None else None
        z_text = "none" if self.filtered_position_z is None else f"{self.filtered_position_z:.2f}"
        vz_text = (
            "none"
            if self.filtered_vertical_speed_m_s is None
            else f"{self.filtered_vertical_speed_m_s:.2f}"
        )
        xy_text = "none"
        if self.filtered_position_xy is not None:
            xy_text = f"({self.filtered_position_xy[0]:.2f}, {self.filtered_position_xy[1]:.2f})"
        z_reset_age = (
            -1.0
            if self.z_reset_stable_since_s < 0.0
            else now_s - self.z_reset_stable_since_s
        )
        xy_reset_age = (
            -1.0
            if self.xy_reset_stable_since_s < 0.0
            else now_s - self.xy_reset_stable_since_s
        )
        heading_reset_age = (
            -1.0
            if self.heading_reset_stable_since_s < 0.0
            else now_s - self.heading_reset_stable_since_s
        )
        self.get_logger().info(
            "Offboard readiness: "
            f"elapsed={self._elapsed_state_s():.1f}s, "
            f"armed_offboard_elapsed={self._armed_offboard_elapsed_text()}, "
            f"armed={arming_state == VehicleStatus.ARMING_STATE_ARMED}, "
            f"nav_offboard={nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD}, "
            f"arming_state={arming_state}, nav_state={nav_state}, "
            f"position_xy={xy_text}, z={z_text}, vz={vz_text}, "
            f"xy_reset_age={xy_reset_age:.1f}/{self.search_horizontal_reset_stable_s:.1f}s, "
            f"z_reset_age={z_reset_age:.1f}/{self.search_z_reset_stable_s:.1f}s, "
            f"heading_reset_age={heading_reset_age:.1f}/{self.search_heading_reset_stable_s:.1f}s, "
            f"near_alt={self._near_altitude(self.search_altitude_m)}"
        )

    def _armed_offboard_elapsed_text(self) -> str:
        if self.armed_offboard_ready_s < 0.0:
            return "none"
        return f"{perf_counter() - self.armed_offboard_ready_s:.1f}s"

    def _current_xy(self) -> tuple[float, float]:
        if self.filtered_position_xy is not None:
            return self.filtered_position_xy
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
    def _px4_bearing_to_world_yaw(bearing_ned: float | None) -> float | None:
        if bearing_ned is None or not math.isfinite(bearing_ned):
            return None
        return FireSearchMission._wrap_pi(math.pi / 2.0 - bearing_ned)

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
