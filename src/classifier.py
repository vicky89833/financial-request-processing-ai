from typing import Callable

from src.models import Classification, RequestType, Urgency

SYSTEM_PROMPT = """You are a triage classifier for a retail bank's operations team.
Classify the customer's message into exactly one request_type:
- fraud: unauthorized transactions, lost/stolen card, account takeover, phishing
- dispute: incorrect/double charge, refund not received, wrong fee, chargeback
- enquiry: balance, interest rates, how-to, product features, general info
- service: update details, request statement, credit-limit increase, new card, close account

Also set urgency (critical/high/medium/low), a short sub_topic label, any
extracted_fields (amount, date, merchant) as strings, a 0..1 confidence, and a
one-sentence reasoning. If genuinely ambiguous, use a low confidence.

Examples:
- "Someone made purchases I didn't authorize" -> fraud / critical
- "I was charged twice for the same order" -> dispute / high
- "What's my current balance?" -> enquiry / low
- "Please increase my credit limit" -> service / medium

Respond ONLY with the structured object."""


def build_messages(text: str) -> list:
    # Plain message list; ChatOllama accepts (role, content) tuples.
    return [("system", SYSTEM_PROMPT), ("human", text)]


def make_classify_fn(
    structured_llm, retries: int = 2, fail_safe: bool = True
) -> Callable[[str], Classification]:
    """Wrap a structured LLM runnable with retries and a fail-safe.

    structured_llm must expose .invoke(messages) -> Classification.
    """
    def _classify(text: str) -> Classification:
        last_error: Exception | None = None
        for _ in range(retries + 1):
            try:
                return structured_llm.invoke(build_messages(text))
            except Exception as exc:  # noqa: BLE001 - small models fail varied ways
                last_error = exc
        if fail_safe:
            return Classification(
                request_type=RequestType.ENQUIRY,
                urgency=Urgency.LOW,
                confidence=0.0,
                sub_topic="unknown",
                extracted_fields={},
                reasoning=f"PARSE_FAILURE: {last_error}",
            )
        raise last_error  # type: ignore[misc]

    return _classify


def build_structured_llm(model: str = "qwen2.5:3b-instruct"):
    """Real Ollama-backed structured classifier. Not used by unit tests."""
    from langchain_ollama import ChatOllama

    llm = ChatOllama(model=model, temperature=0, format="json")
    return llm.with_structured_output(Classification)
