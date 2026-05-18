import rclpy
from rclpy.parameter import Parameter

from firewatch_mission.msg_like.types import Detection
from firewatch_mission.msg_like.types import DetectionArray
from firewatch_mission.msg_like.types import decode_std
from firewatch_mission.msg_like.types import encode_std
from firewatch_mission.perception.target_tracker_node import TargetTrackerNode


def test_look_down_centered_smoke_can_confirm_overhead_source():
    rclpy.init()
    node = TargetTrackerNode()
    try:
        node.set_parameters([Parameter("overhead_hold_s", Parameter.Type.DOUBLE, 0.0)])
        overhead = []
        node._overhead_pub.publish = lambda msg: overhead.append(decode_std(msg))

        node._detections_callback(
            encode_std(
                DetectionArray(
                    detections=(
                        Detection(
                            label="smoke",
                            confidence=0.8,
                            bbox_xyxy=(120.0, 80.0, 200.0, 160.0),
                            image_width=320,
                            image_height=240,
                            stamp=node.get_clock().now().nanoseconds / 1e9,
                            request_id=7,
                        ),
                    ),
                    image_width=320,
                    image_height=240,
                    stamp=node.get_clock().now().nanoseconds / 1e9,
                    request_id=7,
                    camera_mode="LOOK_DOWN",
                    context="overhead_fire_check",
                )
            )
        )

        assert overhead[-1]["valid"] is True
        assert overhead[-1]["source_label"] == "smoke"
    finally:
        node.destroy_node()
        rclpy.shutdown()
