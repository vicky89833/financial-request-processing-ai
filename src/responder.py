from typing import Callable

from src.knowledge_base import lookup
from src.models import ActionSummary, Classification, RequestType


def build_prompt(
    classification: Classification, actions: ActionSummary, kb_snippet: str
) -> str:
    kb_block = f"\nRelevant knowledge-base info:\n{kb_snippet}\n" if kb_snippet else ""
    return (
        "You are a customer-operations assistant at a retail bank. Write a short, "
        "professional response to the customer for the case below. Be reassuring, "
        "accurate, and do not invent account specifics.\n\n"
        f"Request type: {classification.request_type.value}\n"
        f"Urgency: {classification.urgency.value}\n"
        f"Sub-topic: {classification.sub_topic}\n"
        f"Branch: {actions.branch}\n"
        f"Actions taken: {'; '.join(actions.steps)}\n"
        f"Status: {actions.status}\n"
        f"{kb_block}\n"
        "Response (3-5 sentences, no placeholders):"
    )


def generate_response(
    classification: Classification,
    actions: ActionSummary,
    respond_fn: Callable[[str], str],
) -> str:
    kb_snippet = (
        lookup(classification.sub_topic)
        if classification.request_type == RequestType.ENQUIRY
        else ""
    )
    prompt = build_prompt(classification, actions, kb_snippet)
    return respond_fn(prompt)
