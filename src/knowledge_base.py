"""Tiny hard-coded knowledge base for the enquiry branch. No RAG."""

KB: dict[str, str] = {
    "balance": (
        "You can view your current and available balance in the mobile app "
        "under Accounts, or by calling the 24/7 automated line."
    ),
    "rates": (
        "Current standard variable purchase APR is shown on your monthly "
        "statement and in the app under Card > Rates & Fees."
    ),
    "how_to": (
        "Most account actions (statements, limits, card controls) are "
        "self-serve in the app under the relevant section."
    ),
    "product": (
        "Full product features, eligibility, and fees are listed on the "
        "product page in the app under Explore Products."
    ),
    "general": (
        "Thanks for reaching out. Our team can help with balances, rates, "
        "statements, and general account questions via the app or support line."
    ),
}

# Order matters: check more specific keys before the generic fallback.
_MATCH_ORDER = ["balance", "rates", "how_to", "product"]


def lookup(sub_topic: str) -> str:
    key = (sub_topic or "").lower()
    for candidate in _MATCH_ORDER:
        if candidate in key or candidate.replace("_", " ") in key:
            return KB[candidate]
    return KB["general"]
