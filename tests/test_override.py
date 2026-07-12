from src.models import Classification, RequestType, Urgency
from src.override import check_override


def _c(confidence=0.9, urgency=Urgency.LOW, rtype=RequestType.ENQUIRY):
    return Classification(
        request_type=rtype, urgency=urgency, confidence=confidence,
        sub_topic="x", extracted_fields={}, reasoning="r",
    )


def test_clear_case_no_review():
    d = check_override("what is my balance?", _c())
    assert d.human_review is False
    assert d.reasons == []


def test_low_confidence_trips_review():
    d = check_override("hmm", _c(confidence=0.4), threshold=0.65)
    assert d.human_review is True
    assert "low_confidence" in d.reasons


def test_threshold_is_configurable():
    c = _c(confidence=0.6)
    assert check_override("x", c, threshold=0.5).human_review is False
    assert check_override("x", c, threshold=0.7).human_review is True


def test_distress_language_trips_review():
    d = check_override("This is unacceptable, I want to speak to a manager", _c())
    assert d.human_review is True
    assert "distress_language" in d.reasons


def test_critical_urgency_always_trips_review():
    d = check_override("clean text", _c(confidence=0.99, urgency=Urgency.CRITICAL))
    assert d.human_review is True
    assert "critical_urgency" in d.reasons


def test_multiple_reasons_accumulate():
    d = check_override("legal action now", _c(confidence=0.2, urgency=Urgency.CRITICAL))
    assert set(d.reasons) == {"low_confidence", "distress_language", "critical_urgency"}
