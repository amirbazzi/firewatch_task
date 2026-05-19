import numpy as np
import rclpy
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image

from firewatch_mission.msg_like.types import decode_std
from firewatch_mission.perception.thermal_tracker_node import ThermalTrackerNode


def test_thermal_tracker_publishes_hot_region_alignment():
    rclpy.init()
    node = ThermalTrackerNode()
    try:
        node.set_parameters(
            [
                Parameter("debug_save_max_images", Parameter.Type.INTEGER, 0),
                Parameter("overhead_hold_s", Parameter.Type.DOUBLE, 0.0),
                Parameter("min_temperature_k", Parameter.Type.DOUBLE, 400.0),
                Parameter("min_contrast_k", Parameter.Type.DOUBLE, 40.0),
            ]
        )
        published = []
        node._alignment_pub.publish = lambda msg: published.append(decode_std(msg))
        temperatures_k = np.full((20, 30), 300.0, dtype=np.float32)
        temperatures_k[8:13, 13:18] = 800.0
        raw = (temperatures_k / 0.02).astype(np.uint16)
        msg = Image()
        msg.height = raw.shape[0]
        msg.width = raw.shape[1]
        msg.encoding = "mono16"
        msg.step = raw.shape[1] * 2
        msg.data = raw.tobytes()

        node._image_callback(msg)

        assert published
        assert published[-1]["detected"] is True
        assert published[-1]["valid"] is True
        assert abs(published[-1]["image_error_x"]) < 0.2
        assert abs(published[-1]["image_error_y"]) < 0.2
    finally:
        node.destroy_node()
        rclpy.shutdown()
