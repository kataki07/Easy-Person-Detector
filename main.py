"""Easy Person Detector command-line entry point."""

import argparse
from pathlib import Path

from config.settings import DEFAULT_WEIGHTS, VIDEO_EXTENSIONS
from core.image_processor import process_image
from core.video_processor import process_video
from models.person_detector import PersonDetector


def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect people in images and track people in videos."
    )
    parser.add_argument("--source", required=True, help="Input image or video path.")
    parser.add_argument("--output", required=True, help="Output image or video path.")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="Ultralytics YOLO weights.")
    parser.add_argument("--device", default=None, help="Inference device, e.g. cpu or 0.")
    return parser.parse_args()


def main():
    args = parse_args()
    source = Path(args.source)
    output = Path(args.output)

    if not source.is_file():
        raise FileNotFoundError(f"Input file does not exist: {source}")

    output.parent.mkdir(parents=True, exist_ok=True)
    detector = PersonDetector(weights=args.weights, device=args.device)

    if source.suffix.lower() in VIDEO_EXTENSIONS:
        frames = process_video(detector, str(source), str(output))
        print(f"Processed {frames} frames. Output: {output}")
    else:
        people = process_image(detector, str(source), str(output))
        print(f"Detected {people} people. Output: {output}")


if __name__ == "__main__":
    main()
