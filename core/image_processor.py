"""Still-image processing pipeline."""

import cv2

from utils.visualization import annotate_result


def process_image(detector, source, output):
    frame = cv2.imread(source)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {source}")

    result = detector.detect(frame)
    annotated = annotate_result(frame, result)

    if not cv2.imwrite(output, annotated):
        raise OSError(f"Could not write output image: {output}")

    return len(result.boxes) if result.boxes is not None else 0
