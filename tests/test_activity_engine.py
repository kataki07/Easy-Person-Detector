from core.activity_engine import ActivityEngine


class FakeVLM:
    def analyze_activity(self, person_crop):
        return {
            "activity": "handling metal parts",
            "evidence": "The person is holding a metal component at a workbench.",
            "work_status": "working",
            "confidence": 0.91,
        }


def test_activity_engine_returns_unknown_without_model():
    result = ActivityEngine().predict(person_crop=None, track_id=12)
    assert result["track_id"] == 12
    assert result["activity"] == "not_assessed"
    assert result["work_status"] == "unknown"


def test_activity_engine_uses_vlm_observation():
    result = ActivityEngine(vlm_model=FakeVLM()).predict(
        person_crop=object(), track_id=7
    )
    assert result["track_id"] == 7
    assert result["activity"] == "handling metal parts"
    assert result["work_status"] == "working"
    assert result["confidence"] == 0.91


def test_still_image_never_classifies_idle():
    class IdleVLM:
        def analyze_activity(self, person_crop):
            return {
                "activity": "standing",
                "evidence": "The person is standing.",
                "work_status": "idle",
                "confidence": 0.8,
            }

    result = ActivityEngine(vlm_model=IdleVLM()).predict(
        person_crop=object(), track_id=3
    )
    assert result["work_status"] == "unknown"
