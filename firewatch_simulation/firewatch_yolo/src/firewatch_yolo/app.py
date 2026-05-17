from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from firewatch_yolo.config import (
    DEFAULT_CAMERA_INDEX,
    DEFAULT_CONFIDENCE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_IOU,
    DEFAULT_MODEL_ID,
)
from firewatch_yolo.gui.main_window import MainWindow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the FireWatch YOLO live camera GUI.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Hugging Face repo ID")
    parser.add_argument("--model-path", type=Path, help="Local YOLO .pt weights")
    parser.add_argument("--camera", default=DEFAULT_CAMERA_INDEX, type=int, help="OpenCV camera index")
    parser.add_argument("--conf", default=DEFAULT_CONFIDENCE, type=float, help="Confidence threshold")
    parser.add_argument("--iou", default=DEFAULT_IOU, type=float, help="NMS IoU threshold")
    parser.add_argument("--imgsz", default=DEFAULT_IMAGE_SIZE, type=int, help="Inference image size")
    parser.add_argument("--device", default="auto", help="auto, mps, cpu, cuda, etc.")
    parser.add_argument(
        "--flip-horizontal",
        dest="flip_horizontal",
        action="store_const",
        const=True,
        default=True,
        help="Mirror live camera frames horizontally before inference and display",
    )
    parser.add_argument(
        "--no-flip-horizontal",
        dest="flip_horizontal",
        action="store_const",
        const=False,
        help="Show live camera frames without horizontal mirroring",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    app = QApplication(sys.argv)
    app.setApplicationName("FireWatch YOLO")
    app.setOrganizationName("FireWatch")

    window = MainWindow(args)
    window.resize(1180, 760)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
