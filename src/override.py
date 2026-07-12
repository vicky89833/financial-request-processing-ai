from src.models import Classification, OverrideDecision, Urgency

DISTRESS_KEYWORDS: list[str] = [
    "speak to a manager", "unacceptable", "regulator", "legal action",
    "complaint", "ombudsman", "sue", "solicitor", "furious", "escalate",
]


def check_override(
    text: str, classification: Classification, threshold: float = 0.65
) -> OverrideDecision:
    reasons: list[str] = []
    if classification.confidence < threshold:
        reasons.append("low_confidence")
    lowered = (text or "").lower()
    if any(kw in lowered for kw in DISTRESS_KEYWORDS):
        reasons.append("distress_language")
    if classification.urgency == Urgency.CRITICAL:
        reasons.append("critical_urgency")
    return OverrideDecision(human_review=bool(reasons), reasons=reasons)
