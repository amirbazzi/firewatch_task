from firewatch_mission.msg_like.types import Detection
from firewatch_mission.msg_like.types import DetectionArray
from firewatch_mission.msg_like.types import detections_from_dict
from firewatch_mission.msg_like.types import from_json
from firewatch_mission.msg_like.types import to_json


def test_detection_array_json_round_trip():
    original = DetectionArray(
        detections=(
            Detection("fire", 0.7, (1.0, 2.0, 3.0, 4.0), 320, 240, 12.0),
        ),
        image_width=320,
        image_height=240,
        stamp=12.0,
        inference_ms=20.0,
    )

    decoded = detections_from_dict(from_json(to_json(original)))

    assert decoded.detections[0].label == "fire"
    assert decoded.detections[0].bbox_xyxy == (1.0, 2.0, 3.0, 4.0)
    assert decoded.inference_ms == 20.0
