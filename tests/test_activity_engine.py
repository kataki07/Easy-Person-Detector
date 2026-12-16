from core.activity_engine import ActivityEngine


def test_activity_engine_returns_unknown_until_model_is_validated():
    result = ActivityEngine().predict(person_crop=None, track_id=12)
    assert result["track_id"] == 12
    assert result["activity"] == "not_assessed"
    assert result["work_status"] == "unknown"
