"""Easy Person Detector command-line entry point."""

import argparse
from pathlib import Path

from config.settings import DEFAULT_WEIGHTS, VIDEO_EXTENSIONS
from core.activity_engine import ActivityEngine
from core.image_processor import process_image
from core.video_processor import process_video
from models.person_detector import PersonDetector
from models.vlm_model import OllamaVLM


def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect people and optionally analyze image activities with a local VLM."
    )
    parser.add_argument("--source", required=True, help="Input image or video path.")
    parser.add_argument("--output", required=True, help="Output image or video path.")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="Ultralytics YOLO weights.")
    parser.add_argument("--device", default=None, help="Inference device, e.g. cpu or 0.")
    parser.add_argument(
        "--analyze-activities",
        action="store_true",
        help="Analyze each detected person in an image using local Ollama VLM.",
    )
    parser.add_argument(
        "--vlm-model",
        default="qwen3-vl:2b",
        help="Ollama vision model name (default: qwen3-vl:2b).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    source = Path(args.source)
    output = Path(args.output)

    if not source.is_file():
        raise FileNotFoundError(f"Input file does not exist: {source}")

    if args.analyze_activities and source.suffix.lower() in VIDEO_EXTENSIONS:
        raise ValueError(
            "VLM activity analysis currently supports still images only. "
            "Video analysis will be added after the image pipeline is validated."
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    detector = PersonDetector(weights=args.weights, device=args.device)

    if source.suffix.lower() in VIDEO_EXTENSIONS:
        frames = process_video(detector, str(source), str(output))
        print(f"Processed {frames} frames. Output: {output}")
    else:
        activity_engine = None
        if args.analyze_activities:
            activity_engine = ActivityEngine(
                vlm_model=OllamaVLM(model=args.vlm_model)
            )
        people = process_image(
            detector, str(source), str(output), activity_engine=activity_engine
        )
        print(f"Detected {people} people. Output: {output}")
        if args.analyze_activities:
            print("Local VLM activity analysis completed (check each person's label).")


if __name__ == "__main__":
    main()
