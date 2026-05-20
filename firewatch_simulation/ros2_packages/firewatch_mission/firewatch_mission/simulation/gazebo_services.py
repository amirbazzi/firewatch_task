"""Small Gazebo transport adapter used by the simulation suppression node."""

from __future__ import annotations

import base64
import math
import os
import subprocess
import sys
import threading
from time import perf_counter

from gz.msgs10 import boolean_pb2
from gz.msgs10 import contacts_pb2
from gz.msgs10 import entity_factory_pb2
from gz.msgs10 import entity_pb2
from gz.transport13 import Node as GzNode


class GazeboSuppressionAdapter:
    def __init__(
        self,
        logger,
        world_name: str = "firewatch",
        fire_model_name: str = "firewatch_fire",
        fire_link_name: str = "fire_link",
        fire_collision_name: str = "fire_body_collision",
        fire_contact_sensor_name: str = "fire_body_contact_sensor",
        fire_contact_topic: str = "auto",
        suppressed_fire_pose: tuple[float, float, float] | None = None,
    ) -> None:
        self._logger = logger
        self._world_name = world_name
        self._fire_model_name = fire_model_name
        self._fire_link_name = fire_link_name
        self._fire_collision_name = fire_collision_name
        self._fire_contact_sensor_name = fire_contact_sensor_name
        self._preferred_contact_topic = fire_contact_topic
        self._suppressed_fire_pose = suppressed_fire_pose
        self._node = GzNode()
        self._contact_topic: str | None = None
        self._lock = threading.Lock()
        self._payload_name = ""
        self._contact_detected = False
        self._contact_position: tuple[float, float, float] | None = None
        self._last_payload_world_pose: tuple[float, float, float] | None = None
        self._last_no_contact_topic_warn_s = 0.0

    def poll_contact_subscription(self) -> None:
        if self._contact_topic is not None:
            return
        topics = self._node.topic_list()
        topic = self._select_contact_topic(topics)
        if topic is None:
            self._warn_no_contact_topic_if_due(topics)
            return
        if self._node.subscribe(contacts_pb2.Contacts, topic, self._contact_callback):
            self._contact_topic = topic
            self._logger.info(f"Subscribed to Gazebo fire contact topic: {topic}")
        else:
            self._logger.warning(f"Gazebo fire contact subscription failed for {topic}")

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
        burst_bearing_rad: float | None,
        burst_length_m: float,
        burst_lateral_spread_m: float,
        timeout_ms: int = 8000,
    ) -> bool:
        self.reset_for_payload(name)
        self._last_payload_world_pose = (world_x, world_y, world_z)
        radius = max(0.25, radius_m)
        inertia = 0.4 * mass_kg * radius * radius
        burst_visual = ""
        if burst_bearing_rad is not None and math.isfinite(burst_bearing_rad) and burst_length_m > 0.25:
            burst_visual = _powder_burst_visual_sdf(
                burst_bearing_rad, burst_length_m, burst_lateral_spread_m, radius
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
          <ixx>{inertia:.6f}</ixx><iyy>{inertia:.6f}</iyy><izz>{inertia:.6f}</izz>
          <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz>
        </inertia>
      </inertial>
      <collision name="payload_collision">
        <geometry><sphere><radius>{radius:.4f}</radius></sphere></geometry>
      </collision>
      <visual name="payload_visual">
        <geometry><sphere><radius>{radius:.4f}</radius></sphere></geometry>
        <material>
          <ambient>0.92 0.92 0.86 1</ambient>
          <diffuse>0.98 0.98 0.92 1</diffuse>
        </material>
      </visual>{burst_visual}
    </link>
  </model>
</sdf>"""
        return self._spawn_sdf(name, sdf, world_x, world_y, world_z, timeout_ms)

    def mark_fire_suppressed_blue(
        self,
        contact_position: tuple[float, float, float] | None,
        timeout_ms: int = 2000,
    ) -> bool:
        pose = self._suppressed_fire_pose or contact_position or self._last_payload_world_pose
        if pose is None:
            self._logger.warning("Cannot spawn blue suppression marker without a payload/contact pose.")
            return False
        world_x, world_y, _ = pose
        self._remove_fire_model(timeout_ms)
        sdf = _suppressed_fire_sdf()
        return self._spawn_sdf("firewatch_fire_suppressed_blue", sdf, world_x, world_y, 0.0, timeout_ms)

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
        suffix = f"; contact topics: {', '.join(contact_topics[:5])}" if contact_topics else ""
        self._logger.warning(f"No Gazebo fire contact topic visible yet{suffix}")

    def _contact_callback(self, msg: contacts_pb2.Contacts) -> None:
        with self._lock:
            payload_name = self._payload_name
            already_detected = self._contact_detected
        if already_detected or not payload_name:
            return
        for contact in msg.contact:
            names = (contact.collision1.name, contact.collision2.name)
            payload_hit = any(payload_name in name for name in names)
            fire_hit = any(self._fire_collision_name in name or self._fire_model_name in name for name in names)
            if not payload_hit or not fire_hit:
                continue
            position = None
            if len(contact.position) > 0:
                p = contact.position[0]
                position = (float(p.x), float(p.y), float(p.z))
            with self._lock:
                self._contact_detected = True
                self._contact_position = position
            self._logger.info("Extinguisher payload contacted fire body.")
            return

    def _spawn_sdf(self, name: str, sdf: str, world_x: float, world_y: float, world_z: float, timeout_ms: int) -> bool:
        service = f"/world/{self._world_name}/create/blocking"
        if self._spawn_sdf_with_helper(service, name, sdf, world_x, world_y, world_z, timeout_ms):
            return True
        request = entity_factory_pb2.EntityFactory()
        request.sdf = sdf
        request.name = name
        request.allow_renaming = True
        request.pose.position.x = float(world_x)
        request.pose.position.y = float(world_y)
        request.pose.position.z = float(world_z)
        try:
            ok, response = self._node.request(
                service, request, entity_factory_pb2.EntityFactory, boolean_pb2.Boolean, timeout_ms
            )
        except Exception as exc:
            self._logger.error(f"Gazebo create request failed for {name}: {exc}")
            return False
        if ok and response.data:
            self._logger.info(f"Spawned Gazebo model {name}.")
            return True
        self._logger.error(f"Gazebo create request rejected or timed out for {name}.")
        return False

    def _spawn_sdf_with_helper(
        self, service: str, name: str, sdf: str, world_x: float, world_y: float, world_z: float, timeout_ms: int
    ) -> bool:
        helper = """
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
ok, response = GzNode().request(service, request, entity_factory_pb2.EntityFactory, boolean_pb2.Boolean, int(timeout_ms))
raise SystemExit(0 if ok and response.data else 2)
"""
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
                    base64.b64encode(sdf.encode("utf-8")).decode("ascii"),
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
            self._logger.warning(f"Gazebo helper create failed for {name}: {exc}")
            return False
        return result.returncode == 0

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
            self._logger.warning(f"Gazebo remove request failed: {exc}")
            return False
        return bool(ok and response.data)


def _powder_burst_visual_sdf(
    bearing_rad: float,
    length_m: float,
    lateral_spread_m: float,
    payload_radius_m: float,
) -> str:
    visual = ""
    powder_radius = max(1.2, min(payload_radius_m * 0.75, 2.7))
    step = max(powder_radius * 0.95, 1.2)
    count = max(1, int(math.ceil(length_m / step)))
    cos_bearing = math.cos(bearing_rad)
    sin_bearing = math.sin(bearing_rad)
    for index in range(1, count + 1):
        distance = min(length_m, index * step)
        radius = max(0.9, powder_radius * (1.0 - 0.07 * (index - 1)))
        offsets = [(0.0, f"powder_core_{index}")]
        if lateral_spread_m > 0.05:
            offsets.extend([(lateral_spread_m, f"powder_left_{index}"), (-lateral_spread_m, f"powder_right_{index}")])
        for lateral, suffix in offsets:
            dx = distance * cos_bearing - lateral * sin_bearing
            dy = distance * sin_bearing + lateral * cos_bearing
            visual += f"""
      <visual name="{suffix}_visual">
        <pose>{dx:.4f} {dy:.4f} 0 0 0 0</pose>
        <geometry><sphere><radius>{radius:.4f}</radius></sphere></geometry>
        <material><ambient>0.86 0.88 0.82 0.55</ambient><diffuse>0.94 0.95 0.88 0.55</diffuse></material>
      </visual>"""
    return visual


def _suppressed_fire_sdf() -> str:
    """Cold replacement for the active fire after payload contact.

    The active fire model is intentionally removed so the smoke plume disappears
    and the thermal camera no longer sees the hot flame visuals.  This
    replacement keeps the same ground footprint and flame/log silhouette, but
    all visible material is grey-blue and all thermal surfaces are ambient-cold.
    """

    cold_material = """
        <material>
          <ambient>0.10 0.16 0.20 1</ambient>
          <diffuse>0.18 0.28 0.34 1</diffuse>
          <specular>0.03 0.05 0.06 1</specular>
          <emissive>0.00 0.03 0.05 1</emissive>
        </material>
        <plugin filename="gz-sim-thermal-system" name="gz::sim::systems::Thermal">
          <temperature>300</temperature>
        </plugin>"""
    dark_material = """
        <material>
          <ambient>0.045 0.055 0.060 1</ambient>
          <diffuse>0.080 0.095 0.100 1</diffuse>
          <specular>0.015 0.018 0.020 1</specular>
          <emissive>0.00 0.01 0.015 1</emissive>
        </material>
        <plugin filename="gz-sim-thermal-system" name="gz::sim::systems::Thermal">
          <temperature>300</temperature>
        </plugin>"""
    visuals = [
        ("scorched_ground", "0 0 0.015 0 0 0", "<plane><normal>0 0 1</normal><size>8.5 8.5</size></plane>", dark_material),
        ("ember_bed_outer", "0 0 0.055 0 0 0", "<cylinder><radius>2.15</radius><length>0.11</length></cylinder>", dark_material),
        ("ember_bed_core", "0.10 -0.05 0.13 0 0 0", "<cylinder><radius>1.20</radius><length>0.13</length></cylinder>", cold_material),
        ("charred_log_a", "0.00 -0.28 0.24 1.5708 0 0.22", "<cylinder><radius>0.18</radius><length>3.55</length></cylinder>", dark_material),
        ("charred_log_b", "-0.16 0.30 0.25 1.5708 0 1.80", "<cylinder><radius>0.16</radius><length>3.25</length></cylinder>", dark_material),
        ("charred_log_c", "0.14 0.08 0.28 1.5708 0 2.72", "<cylinder><radius>0.13</radius><length>2.90</length></cylinder>", dark_material),
        ("cooled_flame_outer_back", "-0.42 0.12 2.05 0.02 -0.06 -0.20", "<cone><radius>1.45</radius><length>4.10</length></cone>", cold_material),
        ("cooled_flame_outer_right", "0.54 -0.18 1.86 -0.03 0.08 0.35", "<cone><radius>1.30</radius><length>3.72</length></cone>", cold_material),
        ("cooled_flame_outer_left", "-0.72 -0.22 1.68 0.05 0.06 -0.70", "<cone><radius>1.12</radius><length>3.35</length></cone>", cold_material),
        ("cooled_flame_mid_center", "0.06 -0.02 2.28 -0.02 0.03 0.12", "<cone><radius>1.02</radius><length>4.55</length></cone>", cold_material),
        ("cooled_flame_mid_front", "0.34 -0.48 1.45 0.04 -0.05 0.60", "<cone><radius>0.72</radius><length>2.90</length></cone>", cold_material),
        ("cooled_flame_mid_rear", "-0.10 0.52 1.35 -0.05 0.04 -0.42", "<cone><radius>0.70</radius><length>2.70</length></cone>", cold_material),
        ("cooled_flame_inner_tall", "0.02 -0.04 1.92 0.02 0.02 0", "<cone><radius>0.54</radius><length>3.85</length></cone>", cold_material),
    ]
    visual_sdf = "\n".join(
        f"""
      <visual name="{name}">
        <pose>{pose}</pose>
        <cast_shadows>false</cast_shadows>
        <geometry>{geometry}</geometry>
{material}
      </visual>"""
        for name, pose, geometry, material in visuals
    )
    return f"""<?xml version="1.0" ?>
<sdf version="1.9">
  <model name="firewatch_fire_suppressed_blue">
    <static>true</static>
    <link name="suppressed_fire_link">
{visual_sdf}
    </link>
  </model>
</sdf>"""
