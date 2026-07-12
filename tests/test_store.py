from src.models import (
    Classification, RequestType, Urgency,
    OverrideDecision, ActionSummary, ProcessResult,
)
from src import store


def _result(rtype=RequestType.DISPUTE, status="routed"):
    c = Classification(
        request_type=rtype, urgency=Urgency.HIGH, confidence=0.8,
        sub_topic="double_charge", extracted_fields={"amount": "50"},
        reasoning="charged twice",
    )
    return ProcessResult(
        request_text="charged twice",
        classification=c,
        override=OverrideDecision(human_review=False, reasons=[]),
        actions=ActionSummary(branch="Transaction Dispute / Billing",
                              steps=["a", "b"], routing_target="Disputes Team",
                              sla="5 business days", flags=["SLA_5d"], status=status),
        draft_response="We are looking into it.",
        timestamp="2026-07-12T10:00:00",
    )


def test_log_and_fetch_roundtrip():
    conn = store.connect(":memory:")
    store.init_schema(conn)
    row_id = store.log_result(conn, _result())
    assert row_id >= 1
    rows = store.fetch_all(conn)
    assert len(rows) == 1
    assert rows[0]["request_type"] == "dispute"
    assert rows[0]["status"] == "routed"
    assert rows[0]["confidence"] == 0.8


def test_summary_counts():
    conn = store.connect(":memory:")
    store.init_schema(conn)
    store.log_result(conn, _result(RequestType.DISPUTE, "routed"))
    store.log_result(conn, _result(RequestType.FRAUD, "escalated_human_review"))
    store.log_result(conn, _result(RequestType.FRAUD, "escalated_human_review"))
    counts = store.summary_counts(conn)
    assert counts["by_type"]["fraud"] == 2
    assert counts["by_type"]["dispute"] == 1
    assert counts["by_status"]["escalated_human_review"] == 2
