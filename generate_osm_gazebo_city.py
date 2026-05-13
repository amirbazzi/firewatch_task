#!/usr/bin/env python3

import math
import random
from pathlib import Path

import osmnx as ox
from shapely.geometry import Polygon, MultiPolygon, LineString, MultiLineString


# ============================================================
# BLOCK 1 — USER SETTINGS
# ============================================================
# These are the coordinates you provided.
# DIST_METERS = 100 means 100m radius around the point,
# so the final generated city covers around 200m x 200m.

CENTER_LAT = 25.316796
CENTER_LON = 51.516008
DIST_METERS = 150

MODEL_NAME = "osm_qatar_city"
OUT_DIR = Path.home() / ".gz" / "models" / MODEL_NAME


# ============================================================
# BLOCK 2 — DATA CLEANING HELPERS
# ============================================================
# OSM data sometimes stores heights as "12 m", "12;15", etc.
# These functions clean those values and convert them to numbers.

def clean_float(value, default=None):
    if value is None:
        return default

    try:
        if isinstance(value, str):
            value = value.lower().replace("m", "").strip()
            if ";" in value:
                value = value.split(";")[0]
        return float(value)
    except Exception:
        return default


def get_building_height(row):
    height = clean_float(row.get("height"), None)
    if height is not None and 2 <= height <= 120:
        return height

    levels = clean_float(row.get("building:levels"), None)
    if levels is not None and 1 <= levels <= 40:
        return levels * 3.0

    # If OSM has no height, assign realistic random low-rise heights.
    return random.choice([6.0, 9.0, 12.0, 15.0])


# ============================================================
# BLOCK 3 — GEOMETRY HELPERS
# ============================================================
# Gazebo boxes need:
# x, y, z position
# length, width, height
# yaw rotation
#
# OSM buildings are polygons, so we approximate each building
# with its minimum rotated rectangle.

def yaw_from_points(p1, p2):
    return math.atan2(p2[1] - p1[1], p2[0] - p1[0])


def box_from_polygon(poly):
    rect = poly.minimum_rotated_rectangle
    coords = list(rect.exterior.coords)

    if len(coords) < 4:
        return None

    p0 = coords[0]
    p1 = coords[1]
    p2 = coords[2]

    length = math.dist(p0, p1)
    width = math.dist(p1, p2)

    if length < 1.0 or width < 1.0:
        return None

    center = rect.centroid
    yaw = yaw_from_points(p0, p1)

    return center.x, center.y, length, width, yaw


def road_segment_boxes(line, width):
    boxes = []
    coords = list(line.coords)

    for i in range(len(coords) - 1):
        x1, y1 = coords[i]
        x2, y2 = coords[i + 1]

        length = math.dist((x1, y1), (x2, y2))
        if length < 1.0:
            continue

        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        yaw = yaw_from_points((x1, y1), (x2, y2))

        boxes.append((cx, cy, length, width, yaw))

    return boxes


# ============================================================
# BLOCK 4 — SDF MATERIALS
# ============================================================
# These create simple colors for Gazebo.
# Roads are black, ground is green, buildings are grey,
# and roofs are red.

def material(r, g, b):
    return f"""
        <material>
          <ambient>{r} {g} {b} 1</ambient>
          <diffuse>{r} {g} {b} 1</diffuse>
        </material>
    """


# ============================================================
# BLOCK 5 — ROAD SDF GENERATOR
# ============================================================
# Each road segment becomes a thin black box in Gazebo.
# These roads are visual only for now, because the ground collision
# is already handled by the flat ground plane.

def road_link(name, x, y, length, width, yaw):
    return f"""
    <link name="{name}">
      <pose>{x:.3f} {y:.3f} 0.015 0 0 {yaw:.4f}</pose>

      <visual name="visual">
        <geometry>
          <box>
            <size>{length:.3f} {width:.3f} 0.03</size>
          </box>
        </geometry>
        {material(0.05, 0.05, 0.05)}
      </visual>
    </link>
    """


# ============================================================
# BLOCK 6 — BUILDING SDF GENERATOR
# ============================================================
# Each OSM building footprint becomes:
# - a collision box
# - a visual body
# - a red roof
#
# This makes the buildings visible and detectable by depth camera.

def building_link(name, x, y, sx, sy, sz, yaw):
    body_color = random.choice([
        (0.55, 0.57, 0.60),
        (0.65, 0.62, 0.55),
        (0.48, 0.52, 0.58),
        (0.70, 0.68, 0.62),
    ])

    return f"""
    <link name="{name}">
      <pose>{x:.3f} {y:.3f} {sz / 2.0:.3f} 0 0 {yaw:.4f}</pose>

      <collision name="collision">
        <geometry>
          <box>
            <size>{sx:.3f} {sy:.3f} {sz:.3f}</size>
          </box>
        </geometry>
      </collision>

      <visual name="body">
        <geometry>
          <box>
            <size>{sx:.3f} {sy:.3f} {sz:.3f}</size>
          </box>
        </geometry>
        {material(*body_color)}
      </visual>

      <visual name="roof">
        <pose>0 0 {sz / 2.0 + 0.08:.3f} 0 0 0</pose>
        <geometry>
          <box>
            <size>{sx * 1.02:.3f} {sy * 1.02:.3f} 0.15</size>
          </box>
        </geometry>
        {material(0.75, 0.12, 0.08)}
      </visual>
    </link>
    """


# ============================================================
# BLOCK 7 — MODEL CONFIG GENERATOR
# ============================================================
# Gazebo needs model.config so the city can be used as:
# model://osm_generated_city

def create_model_config():
    return f"""<?xml version="1.0"?>
<model>
  <name>{MODEL_NAME}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <author>
    <name>Amir</name>
  </author>
  <description>OSM generated Gazebo city with roads and extruded buildings.</description>
</model>
"""


# ============================================================
# BLOCK 8 — MAIN WORKFLOW
# ============================================================
# This downloads:
# 1. OSM buildings
# 2. OSM roads
#
# Then it projects them into meters, centers the city around local 0,0,
# and writes a Gazebo model into ~/.gz/models/osm_generated_city

def main():
    random.seed(7)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading OSM buildings...")
    buildings = ox.features_from_point(
        (CENTER_LAT, CENTER_LON),
        tags={"building": True},
        dist=DIST_METERS,
    )

    print("Downloading OSM roads...")
    graph = ox.graph_from_point(
        (CENTER_LAT, CENTER_LON),
        dist=DIST_METERS,
        network_type="drive",
        simplify=True,
    )

    buildings = buildings[buildings.geometry.notnull()]

    if len(buildings) == 0:
        raise RuntimeError("No buildings found. Try increasing DIST_METERS or changing location.")

    # Convert lat/lon to meter-based coordinates.
    utm_crs = buildings.estimate_utm_crs()
    buildings = buildings.to_crs(utm_crs)
    graph = ox.project_graph(graph, to_crs=utm_crs)
    edges = ox.graph_to_gdfs(graph, nodes=False, edges=True)

    # Use the building centroid as the local Gazebo origin.
    origin = buildings.unary_union.centroid
    ox0 = origin.x
    oy0 = origin.y

    sdf = []
    sdf.append('<?xml version="1.0" ?>')
    sdf.append('<sdf version="1.9">')
    sdf.append(f'  <model name="{MODEL_NAME}">')
    sdf.append('    <static>true</static>')

    # ========================================================
    # Ground plane
    # ========================================================
    # This gives the drone a flat collision surface to spawn on.
    ground_size = DIST_METERS * 2.8

    sdf.append(f"""
    <link name="ground">
      <pose>0 0 -0.02 0 0 0</pose>
      <collision name="collision">
        <geometry>
          <box>
            <size>{ground_size:.1f} {ground_size:.1f} 0.04</size>
          </box>
        </geometry>
      </collision>
      <visual name="visual">
        <geometry>
          <box>
            <size>{ground_size:.1f} {ground_size:.1f} 0.04</size>
          </box>
        </geometry>
        {material(0.35, 0.55, 0.28)}
      </visual>
    </link>
    """)

    # ========================================================
    # Roads
    # ========================================================
    # Each OSM road line is broken into straight black boxes.
    road_count = 0

    for _, row in edges.iterrows():
        geom = row.geometry

        highway = row.get("highway")
        if isinstance(highway, list):
            highway = highway[0]

        if highway in ["primary", "secondary", "tertiary"]:
            road_width = 6.0
        elif highway in ["residential", "unclassified", "service"]:
            road_width = 4.0
        else:
            road_width = 3.5

        lines = []
        if isinstance(geom, LineString):
            lines = [geom]
        elif isinstance(geom, MultiLineString):
            lines = list(geom.geoms)

        for line in lines:
            for cx, cy, length, width, yaw in road_segment_boxes(line, road_width):
                road_count += 1
                sdf.append(
                    road_link(
                        f"road_{road_count}",
                        cx - ox0,
                        cy - oy0,
                        length,
                        width,
                        yaw,
                    )
                )

    # ========================================================
    # Buildings
    # ========================================================
    # Each OSM polygon becomes an extruded Gazebo box.
    building_count = 0

    for _, row in buildings.iterrows():
        geom = row.geometry

        polygons = []
        if isinstance(geom, Polygon):
            polygons = [geom]
        elif isinstance(geom, MultiPolygon):
            polygons = list(geom.geoms)

        for poly in polygons:
            if poly.area < 12:
                continue

            box = box_from_polygon(poly)
            if box is None:
                continue

            cx, cy, sx, sy, yaw = box
            height = get_building_height(row)

            building_count += 1
            sdf.append(
                building_link(
                    f"building_{building_count}",
                    cx - ox0,
                    cy - oy0,
                    sx,
                    sy,
                    height,
                    yaw,
                )
            )

    sdf.append("  </model>")
    sdf.append("</sdf>")

    model_sdf_path = OUT_DIR / "model.sdf"
    model_config_path = OUT_DIR / "model.config"

    model_sdf_path.write_text("\n".join(sdf))
    model_config_path.write_text(create_model_config())

    print("Done.")
    print(f"Model folder: {OUT_DIR}")
    print(f"Buildings generated: {building_count}")
    print(f"Road segments generated: {road_count}")
    print(f"Approx area: {DIST_METERS * 2}m x {DIST_METERS * 2}m")

    if building_count == 0:
        print("WARNING: No buildings were generated. Try increasing DIST_METERS.")
    if road_count == 0:
        print("WARNING: No roads were generated. Try increasing DIST_METERS.")


if __name__ == "__main__":
    main()
