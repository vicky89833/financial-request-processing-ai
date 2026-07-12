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

## Screenshots

**Process tab** — a fraud request classified critical, escalated to human
review, with the full remediation checklist and draft acknowledgement:

![Process tab — fraud branch](docs/screenshots/process-fraud.png)

**Batch tab** — CSV upload for processing multiple requests at once:

![Batch tab](docs/screenshots/batch-tab.png)

**Audit Log tab** — case counts by type/status plus the full SQLite audit
trail for the processed request:

![Audit Log tab](docs/screenshots/audit-log.png)
