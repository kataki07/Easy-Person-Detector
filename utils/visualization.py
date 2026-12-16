"""Drawing helpers for EPD results."""

import cv2


def annotate_result(frame, result, activity_results=None):
    annotated = frame.copy()
    boxes = result.boxes

    if boxes is None:
        return annotated

    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        confidence = float(box.conf[0]) if box.conf is not None else 0.0
        track_id = int(box.id[0]) if box.id is not None else None
        identity = f"ID {track_id}" if track_id is not None else "Person"

        if activity_results is not None and index < len(activity_results):
            activity = activity_results[index]
            status = activity.get("work_status", "unknown").upper()
            description = activity.get("activity", "not_assessed")
            label = f"{identity} | {status} | {description[:32]}"
        else:
            label = f"{identity} | work status: unknown | {confidence:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 190, 255), 2)
        cv2.putText(
            annotated, label, (x1, max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 190, 255), 2, cv2.LINE_AA
        )

    return annotated
