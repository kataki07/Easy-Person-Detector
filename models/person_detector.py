"""YOLO-based person detection and video tracking."""

from ultralytics import YOLO

from config.settings import (
    DEFAULT_CONFIDENCE,
    DEFAULT_IOU,
    DEFAULT_TRACKER,
    DEFAULT_WEIGHTS,
    PERSON_CLASS_ID,
)


class PersonDetector:
    def __init__(self, weights=DEFAULT_WEIGHTS, device=None):
        self.model = YOLO(weights)
        self.device = device

    def detect(self, frame):
        """Return detections for people in a single frame."""
        results = self.model.predict(
            source=frame,
            classes=[PERSON_CLASS_ID],
            conf=DEFAULT_CONFIDENCE,
            iou=DEFAULT_IOU,
            device=self.device,
            verbose=False,
        )
        return results[0]

    def track(self, frame, persist=True):
        """Return person detections with persistent ByteTrack IDs."""
        results = self.model.track(
            source=frame,
            classes=[PERSON_CLASS_ID],
            conf=DEFAULT_CONFIDENCE,
            iou=DEFAULT_IOU,
            tracker=DEFAULT_TRACKER,
            persist=persist,
            device=self.device,
            verbose=False,
        )
        return results[0]
