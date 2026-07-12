from src.models import Classification, RequestType, Urgency
from src.branches import (
    handle_fraud, handle_dispute, handle_enquiry, handle_service,
    handle_triage, run_branch, DISPATCH,
)


def _c(rtype, urgency, sub_topic="x"):
    return Classification(
        request_type=rtype, urgency=urgency, confidence=0.9,
        sub_topic=sub_topic, extracted_fields={}, reasoning="r",
    )


def test_each_branch_has_at_least_two_steps():
    for handler, rtype in [
        (handle_fraud, RequestType.FRAUD),
        (handle_dispute, RequestType.DISPUTE),
        (handle_enquiry, RequestType.ENQUIRY),
        (handle_service, RequestType.SERVICE),
    ]:
        summary = handler(_c(rtype, Urgency.HIGH))
        assert len(summary.steps) >= 2
        assert summary.branch


def test_fraud_is_escalated_and_paused():
    s = handle_fraud(_c(RequestType.FRAUD, Urgency.CRITICAL))
    assert s.status == "escalated_human_review"
    assert "auto_resolution_paused" in s.flags


def test_enquiry_auto_resolves():
    s = handle_enquiry(_c(RequestType.ENQUIRY, Urgency.LOW))
    assert s.status == "auto_resolved"


def test_dispatch_maps_every_type():
    assert set(DISPATCH.keys()) == {
        RequestType.FRAUD, RequestType.DISPUTE,
        RequestType.ENQUIRY, RequestType.SERVICE,
    }


def test_run_branch_dispatches_by_type():
    s = run_branch(_c(RequestType.DISPUTE, Urgency.HIGH), human_review=False)
    assert "Dispute" in s.branch


def test_run_branch_augments_when_human_review():
    s = run_branch(_c(RequestType.ENQUIRY, Urgency.LOW), human_review=True)
    assert "human_in_the_loop" in s.flags
    assert "supervisor_notified" in s.flags
    assert s.status == "escalated_human_review"


def test_triage_summary():
    s = handle_triage(_c(RequestType.ENQUIRY, Urgency.LOW), reasons=["low_confidence"])
    assert s.status == "human_review_queue"
    assert s.routing_target == "Human Triage Queue"
    assert len(s.steps) >= 2
