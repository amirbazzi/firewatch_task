from __future__ import annotations

import argparse

from firewatch_yolo.config import DEFAULT_MODEL_ID
from firewatch_yolo.model import resolve_model_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the configured Hugging Face YOLO weights.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Hugging Face repo ID")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = resolve_model_path(model_id=args.model_id)
    print(path)


if __name__ == "__main__":
    main()
