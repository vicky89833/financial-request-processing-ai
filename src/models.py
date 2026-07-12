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
