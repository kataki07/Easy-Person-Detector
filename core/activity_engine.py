"""Conservative activity analysis using a local vision-language model."""


class ActivityEngine:
    """Convert VLM observations into conservative work-status estimates."""

    def __init__(self, vlm_model=None):
        self.vlm_model = vlm_model

    @staticmethod
    def _unknown(track_id, error=None):
        result = {
            "track_id": track_id,
            "activity": "not_assessed",
            "evidence": "",
            "work_status": "unknown",
            "confidence": None,
        }
        if error:
            result["error"] = str(error)
        return result

    def predict(self, person_crop, track_id=None):
        if person_crop is None or self.vlm_model is None:
            return self._unknown(track_id)

        try:
            observation = self.vlm_model.analyze_activity(person_crop)
        except Exception as exc:
            return self._unknown(track_id, error=exc)

        if not isinstance(observation, dict):
            return self._unknown(track_id, error="VLM returned an invalid response.")

        activity = observation.get("activity")
        evidence = observation.get("evidence")
        status = str(observation.get("work_status", "unknown")).lower()
        confidence = observation.get("confidence")

        if status not in {"working", "unknown"}:
            status = "unknown"

        try:
            confidence = float(confidence)
            if not 0.0 <= confidence <= 1.0:
                confidence = None
        except (TypeError, ValueError):
            confidence = None

        return {
            "track_id": track_id,
            "activity": str(activity).strip()[:120] if activity else "not_assessed",
            "evidence": str(evidence).strip()[:240] if evidence else "",
            "work_status": status,
            "confidence": confidence,
        }
