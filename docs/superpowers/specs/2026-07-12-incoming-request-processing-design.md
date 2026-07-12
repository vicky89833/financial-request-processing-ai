# Incoming Request Processing Workflow — Design Spec

**Date:** 2026-07-12
**Assignment:** Firstsource take-home — AI-powered incoming request processing prototype (3-day build)
**Track:** Pro-code (Python) with the Gemini API
**Domain:** Financial services

---

## 1. Objective

Build an AI-powered prototype that automatically receives, classifies, and processes
incoming customer requests, then executes a distinct multi-step remediation workflow per
classification type. The prototype must demonstrate **multi-step branching logic** — each
request type triggers its own sequence of actions — and produce outputs legible to an
operations team.

Scope: **4 distinct request types**, each with a 4-step remediation branch, plus a
cross-cutting **escalation override** and an **SQLite audit trail**. Batch processing and a
summary dashboard are included as time permits (see §9 cut-order).

## 2. Domain & Request Types

Financial services (retail bank / card issuer). Four branches:

| # | Type | Default urgency | Trigger signals |
|---|------|-----------------|-----------------|
| ① | Suspected Fraud / Security | Critical | unauthorized transactions, lost/stolen card, account takeover, phishing |
| ② | Transaction Dispute / Billing | High | incorrect/double charge, refund not received, wrong fee, chargeback |
| ③ | Account / Product Enquiry | Low | balance, interest rates, "how do I…", product features, general info |
| ④ | Service Request | Medium | update details, request statement, credit-limit increase, new card, close account |

The **type** selects the branch; **urgency** is classified independently, modulates
priority/SLA within the branch, and can trip the override (e.g., an enquiry written in
anger escalates rather than auto-resolving).

## 3. Branch Remediation Design (the 40% core)

Each branch runs 4 deterministic steps and emits a structured action summary.

**① Suspected Fraud / Security — Critical**
1. Place a security-hold flag on the account (freeze auto-resolution)
2. Draft an urgent acknowledgement (reassure; confirm card-block initiated)
3. Route to Fraud team + notify supervisor
4. Log with `CRITICAL` flag, set 15-min follow-up, `human_review = true`
→ Outputs: fraud-team alert + supervisor notification + urgent draft ack + case log

**② Transaction Dispute / Billing — High**
1. Extract transaction details (amount, date, merchant) via structured LLM output
2. Route to Disputes team
3. Generate acknowledgement with resolution timeline + case reference
4. Log case, set SLA timer (5 business days)
→ Outputs: routing notification + draft ack w/ case ref + SLA flag + case log

**③ Account / Product Enquiry — Low**
1. Classify sub-topic (balance / rates / how-to / product)
2. Generate response grounded in a small knowledge base
3. Auto-send response
4. Log as resolved
→ Outputs: auto-generated KB response + resolved-status log

**④ Service Request — Medium**
1. Extract the specific action + required details
2. Route to the right department (Card Services / Lending / Ops, by sub-type)
3. Generate confirmation with a reference number
4. Set SLA timer
→ Outputs: routing notification + confirmation message + SLA flag + case log

**Note on simulated actions:** "route to team", "notify supervisor", and "send response"
are simulated as displayed notifications + audit-log entries. No real email/Slack
integration — this is a POC, and the brief treats these as *outputs*, not live integrations.

## 4. Escalation Override (cross-cutting — the enhancement)

Runs *after* classification, *before* branch execution. Pure Python, deterministic. Trips
if **any** of:

- **Low confidence** — `confidence < threshold` (default `0.65`, **configurable via UI slider**) → "AI uncertain" → human-review queue instead of auto-execute
- **Distress / complaint / legal language** — keyword set ("speak to a manager",
  "unacceptable", "regulator", "legal action", "complaint", "ombudsman") → escalate
  regardless of type
- **Critical urgency** — always pauses auto-resolution

Effect: `human_review = true`, auto-resolution paused, supervisor notified, everything still
logged. This is what makes the classifier trustworthy to an ops team.

## 5. Architecture (Approach A — "LLM judges, code orchestrates")

The Gemini call does judgment only; Python does orchestration. This maximizes reliability
(30%) and makes branching explicit and testable (40%), while still showing genuine AI
reasoning (surfaced via a `reasoning` field).

Modules (each independently testable):

- **`classifier.py`** — one Gemini call → structured JSON
  `{type, urgency, confidence, sub_topic, extracted_fields, reasoning}`. Uses Gemini JSON
  mode / response schema so output is always parseable.
- **`override.py`** — pure Python override logic (§4). No LLM. Fully unit-testable.
- **`branches.py`** — one handler per type + a `type → handler` dispatcher; each returns a
  structured action summary.
- **`responder.py`** — second Gemini call drafting the branch-appropriate customer response;
  grounded by `knowledge_base.py` for enquiries.
- **`knowledge_base.py`** — small hard-coded dict of KB snippets (kept tiny; no RAG).
- **`store.py`** — SQLite audit trail: timestamp, input, classification, confidence,
  reasoning, actions taken, `human_review`, status.
- **`pipeline.py`** — single orchestration entry point:
  `classify → override check → branch dispatch → generate response → log`. Both the form and
  batch upload call this identical function.
- **`app.py`** — Streamlit UI.

## 6. Data Flow

```
request → classifier → override check ──(review)──→ human-review queue + supervisor alert + log
                                    └──(clear)───→ branch dispatch → responder → log → display
```

## 7. UI (Streamlit, 3 tabs)

1. **Process** — text-area form for a single request + confidence-threshold slider →
   classification card (type, urgency, confidence, reasoning) + action summary + generated
   draft response.
2. **Batch** — CSV/JSON upload → process all via the same `pipeline` → results table.
3. **Audit Log / Dashboard** — the SQLite log as a table + simple counts by type and status.

## 8. Output Format (per request)

A clean card: classification label + urgency badge + confidence; a branch-specific action
summary (checklist of steps triggered, routing target, SLA/flags); and the generated draft
(response / confirmation / acknowledgement). Legible for an ops person.

## 9. Scope & Cut-Order

Carrying four enhancements (audit trail + override + batch + dashboard). All are cheap in
Python, but 3 days is tight and the 30% reliability score punishes half-finished work. If
time gets tight, cut in this order:

1. **Dashboard** (Tab 3 counts) — least rubric-critical; keep the raw audit-log table.
2. **Batch upload** — keep the single-request form.

**Never cut:** the 4 branches, the override layer, the audit log. These are the graded core.

## 10. Sample Data & Testing

- **`sample_requests/`** — realistic hand-written examples: ≥1 per branch + edge cases
  (an ambiguous low-confidence request; an "enquiry" written in anger that should trip the
  override). These double as the README's "one end-to-end example per branch."
- **Unit tests** — `override.py` (deterministic, high-value) and the branch dispatcher.
- **End-to-end script** — run the full sample set through `pipeline.py` and confirm every
  branch fires correctly *before* recording the demo (proves the 30% reliability).

## 11. Submission Deliverables (all three are graded)

The prototype is only ⅓ of the submission. The implementation plan must reserve time for:

1. **Working demo** — ≤3-min screen recording showing ≥3 request types each triggering a
   distinct branch, end-to-end (or a hosted link).
2. **Five-slide deck** (fixed structure) — (1) Problem & Objective, (2) Solution
   Architecture + branching diagram, (3) Implementation Highlights + code snippets,
   (4) Challenges & Learnings, (5) Demo Summary & Next Steps. This is the entire 15%
   presentation score.
3. **Supporting assets** — one-page README (workflow design, classification logic,
   per-type remediation, tools, one end-to-end example per branch) + sample inputs +
   output screenshots/logs + optional GitHub repo / workflow export.

Rough time budget over 3 days: ~1.5 days build + tests, ~1 day deck + README + sample
outputs, ~0.5 day demo recording + polish/buffer.

## 12. Rubric Alignment

| Rubric focus | Weight | Where addressed |
|---|---|---|
| Classification accuracy + branching + remediation completeness | 40% | §3, §5 (structured classify + 4-step deterministic branches) |
| End-to-end reliability + output usefulness | 30% | §5 (code orchestration), §8 (legible outputs), §10 (tests) |
| Communication & presentation | 15% | §11 (5-slide deck + README) |
| Creativity, edge cases, reflection | 15% | §4 (override), §10 (edge-case samples), §11 slide 4 |

## 13. Tools

Python · Gemini API (classification + generation) · Streamlit (UI) · SQLite (audit trail) ·
`pytest` (tests). Gemini's free tier covers the API cost.
