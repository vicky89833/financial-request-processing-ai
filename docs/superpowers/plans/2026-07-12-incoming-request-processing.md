# Incoming Request Processing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local, AI-powered prototype that classifies an incoming financial-services request and runs a distinct multi-step remediation branch as a LangGraph state machine, with an escalation override and an SQLite audit trail — plus a Streamlit UI.

**Architecture:** A small local model (Qwen2.5 3B via Ollama) does one job — classify the request into a Pydantic `Classification`. LangGraph is the orchestrator: a `StateGraph` whose conditional edge (`route_after_override`) is the branching logic. Branch handlers are pure Python producing structured `ActionSummary` objects. A pure-Python override layer forces uncertain/critical/distress cases to human triage. Everything logs to SQLite.

**Tech Stack:** Python 3.11+ · LangGraph · LangChain + `langchain-ollama` (`ChatOllama`) · Ollama running `qwen2.5:3b-instruct` · Pydantic v2 · Streamlit · SQLite · pytest.

## Global Constraints

- **Python:** 3.11 or newer.
- **Dependencies (exact floors):** `langgraph>=0.2`, `langchain>=0.3`, `langchain-ollama>=0.2`, `pydantic>=2.7`, `streamlit>=1.36`, `pytest>=8.0`.
- **Model:** `qwen2.5:3b-instruct` via Ollama (`ollama pull qwen2.5:3b-instruct`). `llama3.2:3b` is a documented drop-in alternative. Chat model created with `temperature=0`.
- **No network in unit tests.** The LLM is always dependency-injected as a callable; unit tests pass fakes. Only the guarded live smoke test (Task 9) may touch Ollama, and it must `skip` if Ollama/the model is unavailable.
- **Package layout:** all library code under `src/`, imported as `from src.<module> import ...`. Tests under `tests/`. Run tests with `python -m pytest` from repo root.
- **Enum values are lowercase strings** matching graph node names exactly: `fraud`, `dispute`, `enquiry`, `service`.
- **Fail-safe, not fail-loud:** any classification failure yields a `confidence=0.0` classification so the override routes it to human triage — never a crash.

---

### Task 1: Project scaffold + data models

**Files:**
- Create: `requirements.txt`
- Create: `src/__init__.py` (empty)
- Create: `src/models.py`
- Create: `tests/__init__.py` (empty)
- Test: `tests/test_models.py`

**Interfaces:**
- Produces: `RequestType(str, Enum)` with `FRAUD="fraud"`, `DISPUTE="dispute"`, `ENQUIRY="enquiry"`, `SERVICE="service"`. `Urgency(str, Enum)` with `CRITICAL`, `HIGH`, `MEDIUM`, `LOW` (lowercase values). `Classification(BaseModel)` with fields `request_type: RequestType`, `urgency: Urgency`, `confidence: float` (0–1), `sub_topic: str`, `extracted_fields: dict[str,str]`, `reasoning: str`. Dataclasses `OverrideDecision(human_review: bool, reasons: list[str])`, `ActionSummary(branch: str, steps: list[str], routing_target: str|None, sla: str|None, flags: list[str], status: str)`, `ProcessResult(request_text, classification, override, actions, draft_response, timestamp)`.

- [ ] **Step 1: Create `requirements.txt`**

```
langgraph>=0.2
langchain>=0.3
langchain-ollama>=0.2
pydantic>=2.7
streamlit>=1.36
pytest>=8.0
```

- [ ] **Step 2: Create empty package files**

Create `src/__init__.py` and `tests/__init__.py` as empty files.

- [ ] **Step 3: Write the failing test** — `tests/test_models.py`

```python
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
```

- [ ] **Step 4: Run test to verify it fails**

Run: `python -m pytest tests/test_models.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.models'`.

- [ ] **Step 5: Write `src/models.py`**

```python
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class RequestType(str, Enum):
    FRAUD = "fraud"
    DISPUTE = "dispute"
    ENQUIRY = "enquiry"
    SERVICE = "service"


class Urgency(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Classification(BaseModel):
    """LLM output schema — doubles as the structured-output target."""
    request_type: RequestType = Field(description="One of: fraud, dispute, enquiry, service")
    urgency: Urgency = Field(description="One of: critical, high, medium, low")
    confidence: float = Field(ge=0.0, le=1.0, description="0..1 confidence in the classification")
    sub_topic: str = Field(description="Short sub-topic label, e.g. 'balance' or 'double_charge'")
    extracted_fields: dict[str, str] = Field(default_factory=dict)
    reasoning: str = Field(description="One sentence justifying the classification")


@dataclass
class OverrideDecision:
    human_review: bool
    reasons: list[str]


@dataclass
class ActionSummary:
    branch: str
    steps: list[str]
    routing_target: Optional[str]
    sla: Optional[str]
    flags: list[str]
    status: str


@dataclass
class ProcessResult:
    request_text: str
    classification: Optional[Classification]
    override: OverrideDecision
    actions: ActionSummary
    draft_response: str
    timestamp: str
```

- [ ] **Step 6: Run test to verify it passes**

Run: `python -m pytest tests/test_models.py -v`
Expected: PASS (5 passed).

- [ ] **Step 7: Commit**

```bash
git add requirements.txt src/__init__.py src/models.py tests/__init__.py tests/test_models.py
git commit -m "feat: data models (enums, Classification, ActionSummary, ProcessResult)"
```

---

### Task 2: Knowledge base

**Files:**
- Create: `src/knowledge_base.py`
- Test: `tests/test_knowledge_base.py`

**Interfaces:**
- Produces: `lookup(sub_topic: str) -> str`. Matches a known KB key contained in `sub_topic` (case-insensitive); falls back to the `"general"` entry when nothing matches.

- [ ] **Step 1: Write the failing test** — `tests/test_knowledge_base.py`

```python
from src.knowledge_base import lookup


def test_lookup_known_topic():
    assert "balance" in lookup("balance").lower()


def test_lookup_is_case_insensitive_and_substring():
    assert lookup("Account BALANCE query") == lookup("balance")


def test_lookup_unknown_falls_back_to_general():
    text = lookup("something totally unmapped")
    assert text == lookup("general")
    assert len(text) > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_knowledge_base.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `src/knowledge_base.py`**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_knowledge_base.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add src/knowledge_base.py tests/test_knowledge_base.py
git commit -m "feat: knowledge base lookup for enquiry branch"
```

---

### Task 3: Escalation override (pure Python)

**Files:**
- Create: `src/override.py`
- Test: `tests/test_override.py`

**Interfaces:**
- Consumes: `Classification`, `Urgency` from `src.models`.
- Produces: `DISTRESS_KEYWORDS: list[str]`; `check_override(text: str, classification: Classification, threshold: float = 0.65) -> OverrideDecision`. Reasons use exact tokens `"low_confidence"`, `"distress_language"`, `"critical_urgency"`. `human_review` is True iff any reason fired.

- [ ] **Step 1: Write the failing test** — `tests/test_override.py`

```python
from src.models import Classification, RequestType, Urgency
from src.override import check_override


def _c(confidence=0.9, urgency=Urgency.LOW, rtype=RequestType.ENQUIRY):
    return Classification(
        request_type=rtype, urgency=urgency, confidence=confidence,
        sub_topic="x", extracted_fields={}, reasoning="r",
    )


def test_clear_case_no_review():
    d = check_override("what is my balance?", _c())
    assert d.human_review is False
    assert d.reasons == []


def test_low_confidence_trips_review():
    d = check_override("hmm", _c(confidence=0.4), threshold=0.65)
    assert d.human_review is True
    assert "low_confidence" in d.reasons


def test_threshold_is_configurable():
    c = _c(confidence=0.6)
    assert check_override("x", c, threshold=0.5).human_review is False
    assert check_override("x", c, threshold=0.7).human_review is True


def test_distress_language_trips_review():
    d = check_override("This is unacceptable, I want to speak to a manager", _c())
    assert d.human_review is True
    assert "distress_language" in d.reasons


def test_critical_urgency_always_trips_review():
    d = check_override("clean text", _c(confidence=0.99, urgency=Urgency.CRITICAL))
    assert d.human_review is True
    assert "critical_urgency" in d.reasons


def test_multiple_reasons_accumulate():
    d = check_override("legal action now", _c(confidence=0.2, urgency=Urgency.CRITICAL))
    assert set(d.reasons) == {"low_confidence", "distress_language", "critical_urgency"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_override.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `src/override.py`**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_override.py -v`
Expected: PASS (6 passed).

- [ ] **Step 5: Commit**

```bash
git add src/override.py tests/test_override.py
git commit -m "feat: pure-python escalation override layer"
```

---

### Task 4: Branch handlers

**Files:**
- Create: `src/branches.py`
- Test: `tests/test_branches.py`

**Interfaces:**
- Consumes: `Classification`, `RequestType`, `ActionSummary`.
- Produces: `handle_fraud(c)`, `handle_dispute(c)`, `handle_enquiry(c)`, `handle_service(c)`, `handle_triage(c, reasons)` — each `-> ActionSummary`. `DISPATCH: dict[RequestType, Callable[[Classification], ActionSummary]]`. `run_branch(c: Classification, human_review: bool) -> ActionSummary` (dispatches by type then augments). `_augment(summary, human_review) -> ActionSummary`.

- [ ] **Step 1: Write the failing test** — `tests/test_branches.py`

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_branches.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `src/branches.py`**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_branches.py -v`
Expected: PASS (7 passed).

- [ ] **Step 5: Commit**

```bash
git add src/branches.py tests/test_branches.py
git commit -m "feat: branch handlers + dispatch + human-review augmentation"
```

---

### Task 5: Classifier (retry + fail-safe, injected LLM)

**Files:**
- Create: `src/classifier.py`
- Test: `tests/test_classifier.py`

**Interfaces:**
- Consumes: `Classification`, `RequestType`, `Urgency`.
- Produces: `SYSTEM_PROMPT: str`; `build_messages(text) -> list`; `make_classify_fn(structured_llm, retries: int = 2, fail_safe: bool = True) -> Callable[[str], Classification]`. The returned callable never raises when `fail_safe=True`; on repeated failure it returns a `confidence=0.0` classification with `reasoning` starting `"PARSE_FAILURE"`. `build_structured_llm(model: str = "qwen2.5:3b-instruct")` — real `ChatOllama().with_structured_output(Classification)`; NOT exercised by unit tests.

- [ ] **Step 1: Write the failing test** — `tests/test_classifier.py`

```python
from src.models import Classification, RequestType, Urgency
from src.classifier import make_classify_fn


class FakeLLM:
    """Stand-in for a structured LLM runnable with an .invoke method."""
    def __init__(self, result=None, exc=None):
        self._result = result
        self._exc = exc
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self._exc is not None:
            raise self._exc
        return self._result


def _good():
    return Classification(
        request_type=RequestType.FRAUD, urgency=Urgency.CRITICAL,
        confidence=0.95, sub_topic="unauthorized", extracted_fields={},
        reasoning="unauthorized charge reported",
    )


def test_returns_classification_on_success():
    fn = make_classify_fn(FakeLLM(result=_good()))
    c = fn("someone used my card")
    assert c.request_type is RequestType.FRAUD
    assert c.confidence == 0.95


def test_retries_then_fail_safe_to_zero_confidence():
    llm = FakeLLM(exc=ValueError("bad json"))
    fn = make_classify_fn(llm, retries=2, fail_safe=True)
    c = fn("garbled")
    assert c.confidence == 0.0
    assert c.reasoning.startswith("PARSE_FAILURE")
    assert llm.calls == 3  # 1 initial + 2 retries


def test_fail_safe_disabled_raises():
    fn = make_classify_fn(FakeLLM(exc=ValueError("bad")), retries=0, fail_safe=False)
    import pytest
    with pytest.raises(Exception):
        fn("x")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_classifier.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `src/classifier.py`**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_classifier.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add src/classifier.py tests/test_classifier.py
git commit -m "feat: classifier with retry wrapper and fail-safe to human triage"
```

---

### Task 6: Responder (injected LLM, KB-grounded)

**Files:**
- Create: `src/responder.py`
- Test: `tests/test_responder.py`

**Interfaces:**
- Consumes: `Classification`, `ActionSummary`, `RequestType`, `src.knowledge_base.lookup`.
- Produces: `build_prompt(classification, actions, kb_snippet: str) -> str`; `generate_response(classification, actions, respond_fn: Callable[[str], str]) -> str`. `respond_fn` takes a prompt string and returns the draft text. For `ENQUIRY`, the KB snippet is looked up and injected into the prompt.

- [ ] **Step 1: Write the failing test** — `tests/test_responder.py`

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_responder.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `src/responder.py`**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_responder.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add src/responder.py tests/test_responder.py
git commit -m "feat: KB-grounded response generation with injected LLM"
```

---

### Task 7: SQLite audit store

**Files:**
- Create: `src/store.py`
- Test: `tests/test_store.py`

**Interfaces:**
- Consumes: `ProcessResult`, `Classification`, `OverrideDecision`, `ActionSummary`.
- Produces: `connect(path: str = ":memory:") -> sqlite3.Connection`; `init_schema(conn) -> None`; `log_result(conn, result: ProcessResult) -> int` (returns row id); `fetch_all(conn) -> list[dict]`; `summary_counts(conn) -> dict` with keys `"by_type"` and `"by_status"` mapping label -> count.

- [ ] **Step 1: Write the failing test** — `tests/test_store.py`

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_store.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `src/store.py`**

```python
import json
import sqlite3

from src.models import ProcessResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT, request_text TEXT,
    request_type TEXT, urgency TEXT, confidence REAL,
    sub_topic TEXT, reasoning TEXT,
    human_review INTEGER, reasons TEXT,
    branch TEXT, status TEXT, routing_target TEXT, sla TEXT,
    flags TEXT, draft_response TEXT
);
"""


def connect(path: str = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.execute(_SCHEMA)
    conn.commit()


def log_result(conn: sqlite3.Connection, result: ProcessResult) -> int:
    c = result.classification
    cur = conn.execute(
        """INSERT INTO cases (
            ts, request_text, request_type, urgency, confidence, sub_topic,
            reasoning, human_review, reasons, branch, status, routing_target,
            sla, flags, draft_response
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            result.timestamp, result.request_text,
            c.request_type.value if c else "unknown",
            c.urgency.value if c else "unknown",
            c.confidence if c else 0.0,
            c.sub_topic if c else "",
            c.reasoning if c else "",
            1 if result.override.human_review else 0,
            json.dumps(result.override.reasons),
            result.actions.branch, result.actions.status,
            result.actions.routing_target, result.actions.sla,
            json.dumps(result.actions.flags), result.draft_response,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def fetch_all(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("SELECT * FROM cases ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def summary_counts(conn: sqlite3.Connection) -> dict:
    def _counts(column: str) -> dict:
        rows = conn.execute(
            f"SELECT {column} AS k, COUNT(*) AS n FROM cases GROUP BY {column}"
        ).fetchall()
        return {r["k"]: r["n"] for r in rows}

    return {"by_type": _counts("request_type"), "by_status": _counts("status")}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_store.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add src/store.py tests/test_store.py
git commit -m "feat: SQLite audit trail (log, fetch, summary counts)"
```

---

### Task 8: LangGraph orchestration

**Files:**
- Create: `src/graph.py`
- Test: `tests/test_graph.py`

**Interfaces:**
- Consumes: `check_override`, `run_branch`, `handle_triage`, `generate_response`, `store`, and the models.
- Produces: `GraphState` (TypedDict); `route_after_override(state) -> str` (returns `"triage"` when `"low_confidence"` in reasons, else `state["classification"].request_type.value`); `build_graph(classify_fn, respond_fn)` -> compiled graph returning final state dict; `process_request(text, classify_fn, respond_fn, threshold=0.65, conn=None) -> ProcessResult` (runs graph, assembles `ProcessResult`, logs when `conn` given).

- [ ] **Step 1: Write the failing test** — `tests/test_graph.py`

```python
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


def test_process_request_logs_when_conn_given():
    conn = store.connect(":memory:")
    store.init_schema(conn)
    process_request(
        "what is my balance?",
        classify_fn=make_classify_fn(RequestType.ENQUIRY, Urgency.LOW, sub_topic="balance"),
        respond_fn=FAKE_RESPOND, conn=conn,
    )
    assert len(store.fetch_all(conn)) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_graph.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `src/graph.py`**

```python
from datetime import datetime, timezone
from typing import Callable, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from src import store as store_mod
from src.branches import handle_triage, run_branch
from src.models import (
    ActionSummary, Classification, OverrideDecision, ProcessResult,
)
from src.override import check_override
from src.responder import generate_response


class GraphState(TypedDict, total=False):
    request_text: str
    threshold: float
    classification: Classification
    override: OverrideDecision
    actions: ActionSummary
    draft_response: str


def route_after_override(state: GraphState) -> str:
    if "low_confidence" in state["override"].reasons:
        return "triage"
    return state["classification"].request_type.value


def build_graph(
    classify_fn: Callable[[str], Classification],
    respond_fn: Callable[[str], str],
):
    def classify_node(state: GraphState) -> dict:
        return {"classification": classify_fn(state["request_text"])}

    def override_node(state: GraphState) -> dict:
        return {"override": check_override(
            state["request_text"], state["classification"],
            state.get("threshold", 0.65),
        )}

    def triage_node(state: GraphState) -> dict:
        return {"actions": handle_triage(
            state["classification"], state["override"].reasons)}

    def branch_node(state: GraphState) -> dict:
        return {"actions": run_branch(
            state["classification"], state["override"].human_review)}

    def respond_node(state: GraphState) -> dict:
        return {"draft_response": generate_response(
            state["classification"], state["actions"], respond_fn)}

    sg = StateGraph(GraphState)
    sg.add_node("classify", classify_node)
    sg.add_node("override_chk", override_node)
    sg.add_node("triage", triage_node)
    for name in ("fraud", "dispute", "enquiry", "service"):
        sg.add_node(name, branch_node)
    sg.add_node("respond", respond_node)

    sg.add_edge(START, "classify")
    sg.add_edge("classify", "override_chk")
    sg.add_conditional_edges("override_chk", route_after_override, {
        "triage": "triage", "fraud": "fraud", "dispute": "dispute",
        "enquiry": "enquiry", "service": "service",
    })
    for name in ("triage", "fraud", "dispute", "enquiry", "service"):
        sg.add_edge(name, "respond")
    sg.add_edge("respond", END)
    return sg.compile()


def process_request(
    text: str,
    classify_fn: Callable[[str], Classification],
    respond_fn: Callable[[str], str],
    threshold: float = 0.65,
    conn=None,
) -> ProcessResult:
    graph = build_graph(classify_fn, respond_fn)
    final = graph.invoke({"request_text": text, "threshold": threshold})
    result = ProcessResult(
        request_text=text,
        classification=final["classification"],
        override=final["override"],
        actions=final["actions"],
        draft_response=final["draft_response"],
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    if conn is not None:
        store_mod.log_result(conn, result)
    return result
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_graph.py -v`
Expected: PASS (6 passed).

- [ ] **Step 5: Run the full suite**

Run: `python -m pytest -v`
Expected: PASS (all tasks 1–8 green).

- [ ] **Step 6: Commit**

```bash
git add src/graph.py tests/test_graph.py
git commit -m "feat: LangGraph StateGraph orchestration with conditional branch routing"
```

---

### Task 9: Streamlit UI + real Ollama wiring + guarded live smoke test

**Files:**
- Create: `app.py`
- Create: `src/wiring.py`
- Test: `tests/test_live_smoke.py`

**Interfaces:**
- Consumes: `build_structured_llm`, `make_classify_fn`, `process_request`, `store`.
- Produces: `src/wiring.py` with `build_runtime(model="qwen2.5:3b-instruct")` -> `(classify_fn, respond_fn)` using real `ChatOllama`; `ollama_available(model) -> bool`. `app.py` is a Streamlit script (manual verification).

- [ ] **Step 1: Write `src/wiring.py`**

```python
from typing import Callable, Tuple

from src.classifier import build_structured_llm, make_classify_fn
from src.models import Classification


def build_runtime(
    model: str = "qwen2.5:3b-instruct",
) -> Tuple[Callable[[str], Classification], Callable[[str], str]]:
    """Wire real Ollama-backed classify + respond callables."""
    from langchain_ollama import ChatOllama

    classify_fn = make_classify_fn(build_structured_llm(model))
    chat = ChatOllama(model=model, temperature=0)
    respond_fn = lambda prompt: chat.invoke(prompt).content  # noqa: E731
    return classify_fn, respond_fn


def ollama_available(model: str = "qwen2.5:3b-instruct") -> bool:
    try:
        import ollama

        names = [m.get("model", "") for m in ollama.list().get("models", [])]
        return any(model.split(":")[0] in n for n in names)
    except Exception:
        return False
```

- [ ] **Step 2: Write the guarded live smoke test** — `tests/test_live_smoke.py`

```python
import pytest

from src.wiring import build_runtime, ollama_available
from src.graph import process_request

MODEL = "qwen2.5:3b-instruct"

pytestmark = pytest.mark.skipif(
    not ollama_available(MODEL),
    reason="Ollama or model not available; skipping live smoke test",
)


def test_live_fraud_classification_end_to_end():
    classify_fn, respond_fn = build_runtime(MODEL)
    result = process_request(
        "Someone made three purchases on my card that I did not authorize!",
        classify_fn=classify_fn, respond_fn=respond_fn,
    )
    # Fraud should escalate; at minimum we get a non-empty draft and a status.
    assert result.draft_response.strip()
    assert result.actions.status
```

- [ ] **Step 3: Run the smoke test (skips cleanly if Ollama absent)**

Run: `python -m pytest tests/test_live_smoke.py -v`
Expected: SKIPPED if Ollama/model absent; PASS if present. Either is acceptable for this step.

- [ ] **Step 4: Write `app.py`**

```python
import pandas as pd
import streamlit as st

from src import store
from src.graph import process_request
from src.wiring import build_runtime, ollama_available

MODEL = "qwen2.5:3b-instruct"

st.set_page_config(page_title="Request Processing", page_icon="🏦", layout="wide")


@st.cache_resource
def _runtime():
    return build_runtime(MODEL)


@st.cache_resource
def _conn():
    conn = store.connect("cases.db")
    store.init_schema(conn)
    return conn


URGENCY_COLOR = {"critical": "🔴", "high": "🟠", "medium": "🔵", "low": "⚪"}


def _render(result):
    c = result.classification
    st.subheader(f"{URGENCY_COLOR.get(c.urgency.value, '⚪')} "
                 f"{c.request_type.value.title()} · {c.urgency.value.title()} "
                 f"· confidence {c.confidence:.2f}")
    if result.override.human_review:
        st.warning(f"Human review — reasons: {', '.join(result.override.reasons)}")
    st.caption(f"Reasoning: {c.reasoning}")
    st.markdown(f"**Branch:** {result.actions.branch} · **Status:** `{result.actions.status}`")
    st.markdown("**Remediation steps:**")
    for step in result.actions.steps:
        st.markdown(f"- {step}")
    if result.actions.routing_target:
        st.markdown(f"**Routed to:** {result.actions.routing_target} · "
                    f"**SLA:** {result.actions.sla}")
    st.markdown(f"**Flags:** `{'`, `'.join(result.actions.flags)}`")
    st.markdown("**Generated draft response:**")
    st.info(result.draft_response)


st.title("🏦 Incoming Request Processing")

if not ollama_available(MODEL):
    st.error(f"Ollama model '{MODEL}' not found. Run: `ollama pull {MODEL}`")
    st.stop()

classify_fn, respond_fn = _runtime()
conn = _conn()

tab_process, tab_batch, tab_log = st.tabs(["Process", "Batch", "Audit Log"])

with tab_process:
    threshold = st.slider("Escalation confidence threshold", 0.0, 1.0, 0.65, 0.05)
    text = st.text_area("Incoming request", height=140,
                        placeholder="Paste a customer message…")
    if st.button("Process", type="primary") and text.strip():
        with st.spinner("Classifying and running remediation…"):
            result = process_request(text, classify_fn, respond_fn,
                                     threshold=threshold, conn=conn)
        _render(result)

with tab_batch:
    threshold_b = st.slider("Threshold (batch)", 0.0, 1.0, 0.65, 0.05, key="tb")
    up = st.file_uploader("Upload CSV with a 'request' column", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        rows = []
        prog = st.progress(0.0)
        for i, req in enumerate(df["request"].astype(str)):
            r = process_request(req, classify_fn, respond_fn,
                                threshold=threshold_b, conn=conn)
            rows.append({"request": req[:60], "type": r.classification.request_type.value,
                         "urgency": r.classification.urgency.value,
                         "confidence": round(r.classification.confidence, 2),
                         "status": r.actions.status})
            prog.progress((i + 1) / len(df))
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

with tab_log:
    counts = store.summary_counts(conn)
    col1, col2 = st.columns(2)
    col1.write("**By type**"); col1.write(counts["by_type"])
    col2.write("**By status**"); col2.write(counts["by_status"])
    st.dataframe(pd.DataFrame(store.fetch_all(conn)), use_container_width=True)
```

- [ ] **Step 5: Manually verify the app launches**

Run: `streamlit run app.py`
Expected: App opens; the Process tab classifies a pasted request and shows the classification card, remediation steps, and a draft response. (Requires Ollama running with the model pulled.)

- [ ] **Step 6: Commit**

```bash
git add app.py src/wiring.py tests/test_live_smoke.py
git commit -m "feat: Streamlit UI, real Ollama wiring, guarded live smoke test"
```

---

### Task 10: Sample data + end-to-end verification script

**Files:**
- Create: `sample_requests/fraud.txt`, `sample_requests/dispute.txt`, `sample_requests/enquiry.txt`, `sample_requests/service.txt`, `sample_requests/edge_low_confidence.txt`, `sample_requests/edge_angry_enquiry.txt`
- Create: `sample_requests/batch.csv`
- Create: `scripts/run_samples.py`

**Interfaces:**
- Consumes: `build_runtime`, `process_request`, `ollama_available`.
- Produces: `scripts/run_samples.py` prints a one-line-per-sample summary and exits non-zero if any sample errors — proving end-to-end reliability across all branches before recording the demo.

- [ ] **Step 1: Create the six sample request files**

`sample_requests/fraud.txt`:
```
I just noticed three transactions on my debit card from a store I've never been to. I did not authorize these. Please block my card immediately.
```
`sample_requests/dispute.txt`:
```
I was charged twice for the same online order last Tuesday — £49.99 to MERCHANT ABC. I only bought it once and want the duplicate refunded.
```
`sample_requests/enquiry.txt`:
```
Hi, could you tell me how I can check my current account balance in the mobile app?
```
`sample_requests/service.txt`:
```
I'd like to request an increase to my credit card limit and update the mailing address on my account.
```
`sample_requests/edge_low_confidence.txt`:
```
Hello. About the thing from before — can you sort it out? Thanks.
```
`sample_requests/edge_angry_enquiry.txt`:
```
What is the interest rate on my card? This is unacceptable and if you don't tell me I will contact the regulator.
```

- [ ] **Step 2: Create `sample_requests/batch.csv`**

```
request
"I noticed unauthorized charges on my card, please block it"
"I was double charged for my order, need a refund"
"How do I see my balance in the app?"
"Please increase my credit limit"
```

- [ ] **Step 3: Write `scripts/run_samples.py`**

```python
"""End-to-end reliability check across all branches. Run before recording the demo."""
import sys
from pathlib import Path

from src.graph import process_request
from src.wiring import build_runtime, ollama_available

MODEL = "qwen2.5:3b-instruct"
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "sample_requests"


def main() -> int:
    if not ollama_available(MODEL):
        print(f"SKIP: Ollama model '{MODEL}' unavailable. Run: ollama pull {MODEL}")
        return 0
    classify_fn, respond_fn = build_runtime(MODEL)
    failures = 0
    for path in sorted(SAMPLES_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        try:
            r = process_request(text, classify_fn, respond_fn)
            print(f"[OK]   {path.name:28} -> {r.classification.request_type.value:8} "
                  f"| {r.classification.urgency.value:8} | conf {r.classification.confidence:.2f} "
                  f"| {r.actions.status}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"[FAIL] {path.name:28} -> {exc}")
    print(f"\n{failures} failure(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run the end-to-end script**

Run: `python -m scripts.run_samples`
Expected: With Ollama present, one `[OK]` line per sample and `0 failure(s).` (exit 0). Without Ollama, it prints `SKIP` and exits 0. Confirm fraud → escalated, enquiry → auto_resolved, and the two edge samples → `human_review_queue`.

- [ ] **Step 5: Commit**

```bash
git add sample_requests/ scripts/run_samples.py
git commit -m "test: sample requests (one per branch + edge cases) and e2e reliability script"
```

---

### Task 11: README + submission deliverables checklist

**Files:**
- Create: `README.md`
- Create: `SUBMISSION.md`

**Interfaces:**
- Produces: a one-page `README.md` (setup, workflow design, classification logic, per-type remediation, tools, one end-to-end example per branch) and `SUBMISSION.md` tracking the three graded deliverables (demo, 5-slide deck, supporting assets).

- [ ] **Step 1: Write `README.md`**

```markdown
# Incoming Request Processing Workflow

AI prototype that classifies incoming financial-services requests and runs a
distinct multi-step remediation branch for each type, with an escalation
override and an SQLite audit trail. Fully local — no API keys.

## Stack
Python · LangGraph (branching state machine) · LangChain + `langchain-ollama` ·
Ollama running `qwen2.5:3b-instruct` · Pydantic · Streamlit · SQLite.

## Setup
```bash
# 1. Install Ollama (https://ollama.com) and pull the model
ollama pull qwen2.5:3b-instruct
# 2. Python deps
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# 3. Run
streamlit run app.py
# 4. Tests / end-to-end check
python -m pytest
python -m scripts.run_samples
```

## Workflow design
`classify` (LLM) → `override check` (pure Python) → conditional edge
`route_after_override` → one of `fraud / dispute / enquiry / service` branch
nodes, or `triage` when confidence is below threshold → `respond` (LLM,
KB-grounded for enquiries) → `log` → display.

## Classification logic
A small local model returns a Pydantic `Classification`
(`type, urgency, confidence, sub_topic, extracted_fields, reasoning`). Retries +
a fail-safe force any parse failure to `confidence=0.0`, which routes to human
triage. The escalation override trips on low confidence (configurable threshold,
default 0.65), distress/legal language, or critical urgency.

## Remediation strategy per type
- **Fraud (critical):** security hold → urgent ack → route to Fraud + notify
  supervisor → CRITICAL log + 15-min follow-up (always human-in-the-loop).
- **Dispute (high):** extract txn details → route to Disputes → ack with
  timeline + case ref → 5-day SLA.
- **Enquiry (low):** classify sub-topic → KB-grounded response → auto-send →
  log resolved.
- **Service (medium):** extract action → route to department → confirmation +
  reference → SLA timer.
- **Triage override:** hold for human review, notify supervisor, pause
  auto-resolution.

## One end-to-end example per branch
See `sample_requests/`. Run `python -m scripts.run_samples` to process all and
print the classification + branch outcome for each.
```

- [ ] **Step 2: Write `SUBMISSION.md`**

```markdown
# Submission Checklist (3-day brief)

## 1. Working demo (≤3 min)
- [ ] Screen recording showing ≥3 request types, each a distinct branch,
      end-to-end (classify → remediation → outputs).
- [ ] Include at least: fraud (escalation), enquiry (auto-resolve), and one
      edge case tripping the override.

## 2. Five-slide deck (fixed structure)
- [ ] 1. Problem Understanding & Objective
- [ ] 2. Solution Architecture & Design Flow (paste the LangGraph diagram)
- [ ] 3. Implementation Highlights (classifier retry/fail-safe, conditional
         edge routing, override — code snippets)
- [ ] 4. Challenges & Learnings (small-model structured-output reliability;
         graph vs if/elif; fail-safe design)
- [ ] 5. Demo Summary & Next Steps (repo link; enhancements: dashboard,
         real notifications, RAG KB)

## 3. Supporting assets
- [ ] README (this repo)
- [ ] sample_requests/ (one per branch + edge cases) with output screenshots
- [ ] Optional: GitHub repo link

## Cut-order if time runs short
1. Dashboard counts (keep raw audit-log table)
2. Batch upload (keep single-request form)
Never cut: the 4 branches, the override layer, the audit log.
```

- [ ] **Step 3: Commit**

```bash
git add README.md SUBMISSION.md
git commit -m "docs: README and submission deliverables checklist"
```

---

## Self-Review

**Spec coverage:**
- 4 request types + remediation (§2, §3 of spec) → Tasks 3, 4.
- Escalation override, configurable threshold (§4) → Task 3 + slider in Task 9.
- "Small LM judges, LangGraph orchestrates" + reliability guard (§5) → Tasks 5, 8.
- LangGraph data flow (§6) → Task 8.
- Streamlit 3-tab UI + output format (§7, §8) → Task 9.
- Scope/cut-order (§9) → captured in `SUBMISSION.md` (Task 11).
- Sample data + tests (§10) → Tasks 10, and unit tests throughout.
- Submission deliverables (§11) → Task 11.
- Rubric alignment (§12) → covered by the above.
- Tools/setup (§13) → Tasks 1, 9, README (Task 11).

**Placeholder scan:** No `TBD`/`TODO`. All code steps show full code; sample files and README have real content (no lorem).

**Type consistency:** `Classification`, `ActionSummary`, `OverrideDecision`, `ProcessResult` used consistently. Enum values (`fraud/dispute/enquiry/service`) match graph node names and `route_after_override`'s return. `classify_fn: (str)->Classification` and `respond_fn: (str)->str` signatures consistent across classifier, responder, graph, wiring. `process_request` signature identical in Task 8 definition and Tasks 9–10 usage.
