from src.models import Classification, RequestType, Urgency
from src.classifier import make_classify_fn


class FakeLLM:
    """Stand-in for a structured LLM runnable with an .invoke method."""
    def __init__(self, result=None, exc=None):
        self._result = result
        self._exc = exc
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self._exc is not None:
            raise self._exc
        return self._result


def _good():
    return Classification(
        request_type=RequestType.FRAUD, urgency=Urgency.CRITICAL,
        confidence=0.95, sub_topic="unauthorized", extracted_fields={},
        reasoning="unauthorized charge reported",
    )


def test_returns_classification_on_success():
    fn = make_classify_fn(FakeLLM(result=_good()))
    c = fn("someone used my card")
    assert c.request_type is RequestType.FRAUD
    assert c.confidence == 0.95


def test_retries_then_fail_safe_to_zero_confidence():
    llm = FakeLLM(exc=ValueError("bad json"))
    fn = make_classify_fn(llm, retries=2, fail_safe=True)
    c = fn("garbled")
    assert c.confidence == 0.0
    assert c.reasoning.startswith("PARSE_FAILURE")
    assert llm.calls == 3  # 1 initial + 2 retries


def test_fail_safe_disabled_raises():
    fn = make_classify_fn(FakeLLM(exc=ValueError("bad")), retries=0, fail_safe=False)
    import pytest
    with pytest.raises(Exception):
        fn("x")
