import math

import numpy as np
import pytest

from firewatch_mission.msg_like.types import Detection
from firewatch_mission.perception.detector_node import _annotate_debug_frame
from firewatch_mission.perception.detector_node import _detection_metadata
from firewatch_mission.perception.detector_node import _select_bearing_detection


def test_debug_metadata_computes_target_bearing_from_bbox_center():
    detection = Detection(
        label="smoke",
        confidence=0.8,
        bbox_xyxy=(220.0, 80.0, 260.0, 140.0),
        image_width=320,
        image_height=240,
        stamp=1.0,
    )

    metadata = _detection_metadata(
        detection,
        requested_heading_ned_rad=math.radians(90.0),
        hfov_rad=math.radians(90.0),
        is_bearing_source=True,
    )

    assert metadata["image_error_x"] == pytest.approx(0.5)
    assert metadata["horizontal_angle_deg"] == pytest.approx(26.565051177)
    assert metadata["measured_bearing_ned_deg"] == pytest.approx(63.434948823)
    assert metadata["is_bearing_source"] is True


def test_debug_bearing_source_prefers_fire_then_confidence():
    smoke = Detection("smoke", 0.99, (10.0, 10.0, 30.0, 30.0), 320, 240, 1.0)
    fire = Detection("fire", 0.2, (40.0, 10.0, 60.0, 30.0), 320, 240, 1.0)

    assert _select_bearing_detection([smoke, fire]) is fire
    assert _select_bearing_detection([smoke]) is smoke
    assert _select_bearing_detection([]) is None


def test_debug_annotation_draws_overlay_pixels():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    detection = Detection("smoke", 0.8, (90.0, 30.0, 120.0, 80.0), 160, 120, 1.0)

    annotated = _annotate_debug_frame(
        frame,
        [detection],
        requested_heading_ned_rad=0.0,
        camera_mode="FORWARD",
        context="test",
        hfov_rad=math.radians(90.0),
        draw_bearing=True,
    )

    assert annotated.shape == frame.shape
    assert int(annotated.sum()) > 0
