"""Conservative interface for future activity/work-status classification."""


class ActivityEngine:
    """Placeholder until a validated temporal activity model is integrated.

    Detection or body posture alone is not enough to infer whether a person
    is working. The safe baseline therefore returns an unknown work status.
    """

    def predict(self, person_crop, track_id=None):
        return {
            "track_id": track_id,
            "activity": "not_assessed",
            "work_status": "unknown",
            "confidence": None,
        }
