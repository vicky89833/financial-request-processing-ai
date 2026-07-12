from src.models import Classification, RequestType, Urgency, ActionSummary
from src.responder import build_prompt, generate_response


def _c(rtype=RequestType.ENQUIRY, sub_topic="balance"):
    return Classification(
        request_type=rtype, urgency=Urgency.LOW, confidence=0.9,
        sub_topic=sub_topic, extracted_fields={}, reasoning="r",
    )


def _a():
    return ActionSummary(branch="B", steps=["s"], routing_target=None,
                         sla=None, flags=[], status="auto_resolved")


def test_enquiry_prompt_includes_kb_snippet():
    prompt = build_prompt(_c(sub_topic="balance"), _a(), kb_snippet="BALANCE_KB_TEXT")
    assert "BALANCE_KB_TEXT" in prompt


def test_generate_response_calls_respond_fn_with_prompt():
    captured = {}
    def fake_respond(prompt):
        captured["prompt"] = prompt
        return "Dear customer, ..."
    out = generate_response(_c(), _a(), fake_respond)
    assert out == "Dear customer, ..."
    assert "balance" in captured["prompt"].lower()


def test_non_enquiry_still_generates():
    out = generate_response(
        _c(rtype=RequestType.FRAUD, sub_topic="unauthorized"),
        _a(), lambda p: "ack",
    )
    assert out == "ack"
