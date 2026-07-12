from typing import Callable

from src.models import ActionSummary, Classification, RequestType


def handle_fraud(c: Classification) -> ActionSummary:
    return ActionSummary(
        branch="Suspected Fraud / Security",
        steps=[
            "Placed security-hold flag on the account (auto-resolution frozen)",
            "Drafted urgent acknowledgement (card-block initiated)",
            "Routed to Fraud team and notified supervisor",
            "Logged with CRITICAL flag; 15-minute follow-up set",
        ],
        routing_target="Fraud & Security Team",
        sla="15-minute follow-up",
        flags=["CRITICAL", "human_in_the_loop", "supervisor_notified",
               "auto_resolution_paused"],
        status="escalated_human_review",
    )


def handle_dispute(c: Classification) -> ActionSummary:
    return ActionSummary(
        branch="Transaction Dispute / Billing",
        steps=[
            "Extracted transaction details (amount, date, merchant)",
            "Routed to Disputes team",
            "Generated acknowledgement with resolution timeline and case reference",
            "Logged case; SLA timer set (5 business days)",
        ],
        routing_target="Disputes Team",
        sla="5 business days",
        flags=["SLA_5d", "case_ref_assigned"],
        status="routed",
    )


def handle_enquiry(c: Classification) -> ActionSummary:
    return ActionSummary(
        branch="Account / Product Enquiry",
        steps=[
            f"Classified sub-topic: {c.sub_topic or 'general'}",
            "Generated response grounded in the knowledge base",
            "Auto-sent response",
            "Logged as resolved",
        ],
        routing_target=None,
        sla=None,
        flags=["resolved"],
        status="auto_resolved",
    )


def handle_service(c: Classification) -> ActionSummary:
    return ActionSummary(
        branch="Service Request",
        steps=[
            "Extracted the requested action and required details",
            "Routed to the relevant department (Card Services / Lending / Ops)",
            "Generated confirmation with a reference number",
            "SLA timer set",
        ],
        routing_target="Card Services / Lending / Operations",
        sla="SLA timer set",
        flags=["SLA_set", "confirmation_sent"],
        status="routed",
    )


def handle_triage(c: Classification, reasons: list[str]) -> ActionSummary:
    return ActionSummary(
        branch="Human Triage",
        steps=[
            "Held for human review — AI classification not trusted",
            "Notified supervisor",
            "Paused auto-resolution",
        ],
        routing_target="Human Triage Queue",
        sla="Human review",
        flags=["human_in_the_loop", "supervisor_notified",
               "auto_resolution_paused", *reasons],
        status="human_review_queue",
    )


DISPATCH: dict[RequestType, Callable[[Classification], ActionSummary]] = {
    RequestType.FRAUD: handle_fraud,
    RequestType.DISPUTE: handle_dispute,
    RequestType.ENQUIRY: handle_enquiry,
    RequestType.SERVICE: handle_service,
}


def _augment(summary: ActionSummary, human_review: bool) -> ActionSummary:
    if human_review and "human_in_the_loop" not in summary.flags:
        summary.flags = summary.flags + ["human_in_the_loop", "supervisor_notified"]
        summary.status = "escalated_human_review"
    return summary


def run_branch(c: Classification, human_review: bool) -> ActionSummary:
    summary = DISPATCH[c.request_type](c)
    return _augment(summary, human_review)
