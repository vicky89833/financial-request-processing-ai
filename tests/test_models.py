import pytest
from pydantic import ValidationError
from src.models import (
    RequestType, Urgency, Classification,
    OverrideDecision, ActionSummary, ProcessResult,
)


def test_enum_values_are_lowercase_strings():
    assert RequestType.FRAUD.value == "fraud"
    assert RequestType.DISPUTE.value == "dispute"
    assert RequestType.ENQUIRY.value == "enquiry"
    assert RequestType.SERVICE.value == "service"
    assert Urgency.CRITICAL.value == "critical"


def test_classification_valid():
    c = Classification(
        request_type=RequestType.FRAUD,
        urgency=Urgency.CRITICAL,
        confidence=0.9,
        sub_topic="unauthorized_transaction",
        extracted_fields={"amount": "500"},
        reasoning="mentions unauthorized charge",
    )
    assert c.request_type is RequestType.FRAUD
    assert c.extracted_fields["amount"] == "500"


def test_classification_confidence_must_be_in_range():
    with pytest.raises(ValidationError):
        Classification(
            request_type=RequestType.ENQUIRY, urgency=Urgency.LOW,
            confidence=1.5, sub_topic="x", extracted_fields={}, reasoning="y",
        )


def test_extracted_fields_defaults_to_empty_dict():
    c = Classification(
        request_type=RequestType.ENQUIRY, urgency=Urgency.LOW,
        confidence=0.5, sub_topic="balance", reasoning="asks balance",
    )
    assert c.extracted_fields == {}


def test_dataclasses_construct():
    od = OverrideDecision(human_review=True, reasons=["low_confidence"])
    a = ActionSummary(branch="X", steps=["s1"], routing_target="T",
                      sla="5d", flags=["f"], status="routed")
    pr = ProcessResult(
        request_text="hi", classification=None, override=od,
        actions=a, draft_response="draft", timestamp="2026-07-12T00:00:00",
    )
    assert od.human_review is True
    assert pr.actions.status == "routed"
