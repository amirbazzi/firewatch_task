from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from firewatch_yolo.config import (
    DEFAULT_CONFIDENCE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_IOU,
    DEFAULT_MODEL_ID,
)
from firewatch_yolo.model import FireDetector, draw_detections


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fire-detection YOLO inference on an image.")
    parser.add_argument("--source", required=True, type=Path, help="Input image path")
    parser.add_argument("--save", type=Path, help="Optional output image path")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Hugging Face repo ID")
    parser.add_argument("--model-path", type=Path, help="Local YOLO .pt weights")
    parser.add_argument("--conf", default=DEFAULT_CONFIDENCE, type=float, help="Confidence threshold")
    parser.add_argument("--iou", default=DEFAULT_IOU, type=float, help="NMS IoU threshold")
    parser.add_argument("--imgsz", default=DEFAULT_IMAGE_SIZE, type=int, help="Inference image size")
    parser.add_argument("--device", default="auto", help="auto, mps, cpu, cuda, etc.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = cv2.imread(str(args.source))
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {args.source}")

    detector = FireDetector(
        model_id=args.model_id,
        model_path=args.model_path,
        confidence=args.conf,
        iou=args.iou,
        image_size=args.imgsz,
        device=args.device,
    )
    prediction = detector.predict(frame)
    print(f"{len(prediction.detections)} detections in {prediction.inference_ms:.1f} ms on {detector.device}")
    for detection in prediction.detections:
        print(f"- {detection.label}: {detection.confidence:.3f} {detection.xyxy}")

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.save), draw_detections(frame, prediction.detections))


if __name__ == "__main__":
    main()
