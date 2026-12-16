"""Still-image processing pipeline with optional VLM activity analysis."""

import cv2

from utils.visualization import annotate_result


def _person_crop_with_context(frame, coordinates, context_ratio=0.6):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = map(float, coordinates)

    box_width = max(1.0, x2 - x1)
    box_height = max(1.0, y2 - y1)
    margin_x = box_width * context_ratio
    margin_y = box_height * context_ratio

    left = max(0, int(x1 - margin_x))
    top = max(0, int(y1 - margin_y))
    right = min(width, int(x2 + margin_x))
    bottom = min(height, int(y2 + margin_y))

    if right <= left or bottom <= top:
        return None
    return frame[top:bottom, left:right]


def process_image(detector, source, output, activity_engine=None):
    frame = cv2.imread(source)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {source}")

    result = detector.detect(frame)
    activity_results = []

    if activity_engine is not None and result.boxes is not None:
        for box in result.boxes:
            coordinates = box.xyxy[0].tolist()
            crop = _person_crop_with_context(frame, coordinates)
            track_id = int(box.id[0]) if box.id is not None else None
            activity_results.append(
                activity_engine.predict(person_crop=crop, track_id=track_id)
            )

    annotated = annotate_result(frame, result, activity_results or None)

    if not cv2.imwrite(output, annotated):
        raise OSError(f"Could not write output image: {output}")

    return len(result.boxes) if result.boxes is not None else 0
