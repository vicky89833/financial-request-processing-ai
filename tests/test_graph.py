from src.models import Classification, RequestType, Urgency
from src.graph import build_graph, process_request, route_after_override
from src.override import check_override
from src import store


def make_classify_fn(rtype, urgency, confidence=0.9, sub_topic="x"):
    def _fn(text):
        return Classification(
            request_type=rtype, urgency=urgency, confidence=confidence,
            sub_topic=sub_topic, extracted_fields={}, reasoning="r",
        )
    return _fn


FAKE_RESPOND = lambda prompt: "draft response text"


def test_route_low_confidence_goes_to_triage():
    c = Classification(request_type=RequestType.ENQUIRY, urgency=Urgency.LOW,
                       confidence=0.2, sub_topic="x", extracted_fields={}, reasoning="r")
    state = {"classification": c, "override": check_override("x", c, 0.65)}
    assert route_after_override(state) == "triage"


def test_route_confident_goes_to_type_branch():
    c = Classification(request_type=RequestType.SERVICE, urgency=Urgency.MEDIUM,
                       confidence=0.9, sub_topic="x", extracted_fields={}, reasoning="r")
    state = {"classification": c, "override": check_override("x", c, 0.65)}
    assert route_after_override(state) == "service"


def test_enquiry_flows_end_to_end_auto_resolved():
    result = process_request(
        "what is my balance?",
        classify_fn=make_classify_fn(RequestType.ENQUIRY, Urgency.LOW, sub_topic="balance"),
        respond_fn=FAKE_RESPOND,
    )
    assert result.actions.status == "auto_resolved"
    assert result.draft_response == "draft response text"
    assert result.override.human_review is False


def test_fraud_flows_to_escalation():
    result = process_request(
        "someone used my card without permission",
        classify_fn=make_classify_fn(RequestType.FRAUD, Urgency.CRITICAL),
        respond_fn=FAKE_RESPOND,
    )
    assert result.actions.status == "escalated_human_review"
    assert "auto_resolution_paused" in result.actions.flags


def test_low_confidence_flows_to_triage():
    result = process_request(
        "uhh something",
        classify_fn=make_classify_fn(RequestType.ENQUIRY, Urgency.LOW, confidence=0.1),
        respond_fn=FAKE_RESPOND,
        threshold=0.65,
    )
    assert result.actions.status == "human_review_queue"
    assert result.actions.routing_target == "Human Triage Queue"


def test_dispute_flows_end_to_end_routed():
    result = process_request(
        "I was charged twice for the same purchase",
        classify_fn=make_classify_fn(RequestType.DISPUTE, Urgency.MEDIUM),
        respond_fn=FAKE_RESPOND,
    )
    assert result.actions.branch == "Transaction Dispute / Billing"
    assert result.actions.status == "routed"
    assert result.draft_response == "draft response text"


def test_service_flows_end_to_end_routed():
    result = process_request(
        "please increase my credit card limit",
        classify_fn=make_classify_fn(RequestType.SERVICE, Urgency.MEDIUM),
        respond_fn=FAKE_RESPOND,
    )
    assert result.actions.branch == "Service Request"
    assert result.actions.status == "routed"
    assert result.draft_response == "draft response text"


def test_process_request_logs_when_conn_given():
    conn = store.connect(":memory:")
    store.init_schema(conn)
    process_request(
        "what is my balance?",
        classify_fn=make_classify_fn(RequestType.ENQUIRY, Urgency.LOW, sub_topic="balance"),
        respond_fn=FAKE_RESPOND, conn=conn,
    )
    assert len(store.fetch_all(conn)) == 1
