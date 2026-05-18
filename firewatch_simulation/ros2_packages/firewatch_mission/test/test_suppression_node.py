import math

import pytest
import rclpy

from firewatch_mission.msg_like.types import encode_std
from firewatch_mission.simulation.suppression_node import SuppressionNode


class RecordingAdapter:
    def __init__(self):
        self.payload = None

    def spawn_payload_sphere(self, **kwargs):
        self.payload = kwargs
        return True

    def poll_contact_subscription(self):
        return None

    def contact_result(self):
        return False, None


def test_payload_release_converts_ned_to_gazebo_enu():
    rclpy.init()
    node = SuppressionNode()
    try:
        adapter = RecordingAdapter()
        node._adapter = adapter

        node._release_callback(
            encode_std(
                {
                    "release": True,
                    "x_ned": -0.88,
                    "y_ned": 18.0,
                    "z_ned": -4.75,
                    "burst_bearing_rad": 0.0,
                }
            )
        )

        assert adapter.payload is not None
        assert adapter.payload["world_x"] == pytest.approx(18.0)
        assert adapter.payload["world_y"] == pytest.approx(-0.88)
        assert adapter.payload["world_z"] == pytest.approx(4.10)
        assert adapter.payload["burst_bearing_rad"] == pytest.approx(math.pi / 2.0)
    finally:
        node.destroy_node()
        rclpy.shutdown()
