"""Video processing pipeline with ByteTrack tracking."""

import cv2

from utils.visualization import annotate_result


def process_video(detector, source, output):
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {source}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if width <= 0 or height <= 0:
        capture.release()
        raise ValueError("Video has invalid frame dimensions.")

    writer = cv2.VideoWriter(
        output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise OSError(f"Could not create output video: {output}")

    frame_count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = detector.track(frame, persist=True)
            writer.write(annotate_result(frame, result))
            frame_count += 1
    finally:
        capture.release()
        writer.release()

    return frame_count
