"""Generates the 5-slide POC summary deck as a PPTX file.

Run: venv/bin/python scripts/build_deck.py
Output: docs/deck/Vicky_Kumar_Maurya_Incoming_Request_Processing_Workflow.pptx
"""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "deck"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "Vicky_Kumar_Maurya_Incoming_Request_Processing_Workflow.pptx"

CANDIDATE = "Vicky Kumar Maurya"
TITLE = "Incoming Request Processing Workflow"
REPO_URL = "github.com/vicky89833/financial-request-processing-ai"

# Ledger-teal palette, consistent with the project's design spec.
INK = RGBColor(0x17, 0x1A, 0x1F)
INK_SOFT = RGBColor(0x3D, 0x44, 0x4D)
PAPER = RGBColor(0xF4, 0xF5, 0xF6)
ACCENT = RGBColor(0x0D, 0x6E, 0x60)
ACCENT_DARK = RGBColor(0x0A, 0x54, 0x4A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CRITICAL = RGBColor(0xB2, 0x3B, 0x32)
HIGH = RGBColor(0xB5, 0x79, 0x1B)
MEDIUM = RGBColor(0x2F, 0x6A, 0xA8)
LOW = RGBColor(0x5B, 0x67, 0x72)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

prs = Presentation()
prs.slide_width = SLIDE_W
prs.slide_height = SLIDE_H
BLANK = prs.slide_layouts[6]


def add_bg(slide, color=WHITE):
    bg = slide.shapes.add_shape(1, 0, 0, SLIDE_W, SLIDE_H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = color
    bg.line.fill.background()
    bg.shadow.inherit = False
    slide.shapes._spTree.remove(bg._element)
    slide.shapes._spTree.insert(2, bg._element)
    return bg


def add_text(slide, left, top, width, height, text, size, color=INK,
             bold=False, align=PP_ALIGN.LEFT, font="Georgia", anchor=None,
             line_spacing=1.0):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    if anchor:
        tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    if line_spacing != 1.0:
        p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = font
    return box


def add_bullets(slide, left, top, width, height, items, size=16,
                 color=INK_SOFT, font="Calibri", space_after=10,
                 bold_lead=None):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
        lead, _, rest = item.partition("|")
        if rest:
            r1 = p.add_run()
            r1.text = lead
            r1.font.bold = True
            r1.font.size = Pt(size)
            r1.font.color.rgb = INK
            r1.font.name = font
            r2 = p.add_run()
            r2.text = rest
            r2.font.size = Pt(size)
            r2.font.color.rgb = color
            r2.font.name = font
        else:
            r = p.add_run()
            r.text = "•  " + item
            r.font.size = Pt(size)
            r.font.color.rgb = color
            r.font.name = font
    return box


def add_rect(slide, left, top, width, height, color, line=False):
    shape = slide.shapes.add_shape(1, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    if not line:
        shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def header(slide, eyebrow, title_text):
    add_rect(slide, 0, 0, Inches(0.14), SLIDE_H, ACCENT)
    add_text(slide, Inches(0.55), Inches(0.35), Inches(11), Inches(0.4),
              eyebrow.upper(), 13, ACCENT_DARK, bold=True, font="Calibri")
    add_text(slide, Inches(0.5), Inches(0.7), Inches(12), Inches(0.9),
              title_text, 30, INK, bold=True, font="Georgia")
    add_rect(slide, Inches(0.55), Inches(1.5), Inches(2.2), Pt(3), ACCENT)


def footer(slide, page_no):
    add_text(slide, Inches(0.5), Inches(7.12), Inches(6), Inches(0.3),
              TITLE, 9, LOW, font="Calibri")
    add_text(slide, Inches(12.3), Inches(7.12), Inches(0.6), Inches(0.3),
              str(page_no), 9, LOW, font="Calibri", align=PP_ALIGN.RIGHT)


# ---------------------------------------------------------------- Title slide
s = prs.slides.add_slide(BLANK)
add_bg(s, INK)
add_rect(s, 0, Inches(6.6), SLIDE_W, Inches(0.9), ACCENT)
add_text(s, Inches(1), Inches(2.3), Inches(11.3), Inches(0.5),
          "PROOF OF CONCEPT", 16, RGBColor(0x6A, 0xD3, 0xC2), bold=True, font="Calibri")
add_text(s, Inches(1), Inches(2.75), Inches(11.3), Inches(1.6),
          TITLE, 44, WHITE, bold=True, font="Georgia")
add_text(s, Inches(1), Inches(3.9), Inches(11.3), Inches(0.6),
          "AI-powered classification and multi-step remediation workflow "
          "for a financial-services operations team", 18,
          RGBColor(0xB3, 0xBB, 0xC4), font="Calibri")
add_text(s, Inches(1), Inches(6.75), Inches(6), Inches(0.5),
          CANDIDATE, 16, WHITE, bold=True, font="Calibri")
add_text(s, Inches(1), Inches(7.05), Inches(6), Inches(0.35),
          "Candidate Submission · Firstsource POC", 11,
          RGBColor(0xE7, 0xEA, 0xED), font="Calibri")

# ---------------------------------------------------- Slide 1: Problem/Objective
s = prs.slides.add_slide(BLANK)
add_bg(s)
header(s, "Slide 1", "Problem Understanding and Objective")
add_bullets(s, Inches(0.6), Inches(1.9), Inches(7.6), Inches(4.8), [
    "The problem|  Operations teams manually triage a continuous stream of "
    "requests from email, web forms, and shared inboxes — slow, "
    "inconsistent, and dependent on individual judgment.",
    "The ask|  Classify each request AND execute a distinct multi-step "
    "remediation workflow per type: generate a response, route to the "
    "right team, set a follow-up, and log the outcome.",
    "Domain chosen|  Financial services (retail bank / card issuer) — "
    "the clearest urgency gradient: a fraud alert is genuinely critical, "
    "an enquiry is genuinely low-priority.",
    "Success bar|  ≥ 3 request types, each with ≥ 2 downstream "
    "actions, demonstrated end-to-end.",
], size=15)

card = add_rect(s, Inches(8.5), Inches(1.9), Inches(4.3), Inches(4.7), PAPER)
add_text(s, Inches(8.75), Inches(2.1), Inches(3.8), Inches(0.4),
          "SCOPE DELIVERED", 12, ACCENT_DARK, bold=True, font="Calibri")
add_bullets(s, Inches(8.75), Inches(2.55), Inches(3.85), Inches(3.9), [
    "4 request types (exceeds the 3-type minimum)",
    "4 remediation steps per branch",
    "Escalation override for uncertain / distressed cases",
    "SQLite audit trail",
    "Batch CSV processing",
    "Fully local — no API keys, no cost",
], size=13, space_after=8)
footer(s, 1)

# ------------------------------------------------ Slide 2: Architecture
s = prs.slides.add_slide(BLANK)
add_bg(s)
header(s, "Slide 2", "Solution Architecture and Design Flow")

add_text(s, Inches(0.6), Inches(1.85), Inches(11), Inches(0.4),
          "“Small LM judges, LangGraph orchestrates” — the model "
          "classifies; branching is a real conditional edge in code.",
          14, INK_SOFT, font="Calibri")

# Flow diagram as boxes + arrows
diagram_top = Inches(2.5)
box_h = Inches(0.7)
boxes = [
    ("classify", ACCENT, Inches(0.6)),
    ("override\ncheck", ACCENT, Inches(2.6)),
]
for label, color, left in boxes:
    b = add_rect(s, left, diagram_top, Inches(1.7), box_h, color)
    tf = b.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size = Pt(13)
    r.font.bold = True
    r.font.color.rgb = WHITE
    r.font.name = "Calibri"

# Branch boxes (4) + triage
branch_defs = [
    ("fraud\ncritical", CRITICAL, Inches(5.1)),
    ("dispute\nhigh", HIGH, Inches(6.9)),
    ("enquiry\nlow", LOW, Inches(8.7)),
    ("service\nmedium", MEDIUM, Inches(10.5)),
]
for label, color, left in branch_defs:
    b = add_rect(s, left, diagram_top - Inches(0.5), Inches(1.6), box_h, color)
    tf = b.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = WHITE
    r.font.name = "Calibri"

triage = add_rect(s, Inches(5.1), diagram_top + Inches(0.5), Inches(1.6), box_h, INK_SOFT)
tf = triage.text_frame
tf.word_wrap = True
tf.vertical_anchor = MSO_ANCHOR.MIDDLE
p = tf.paragraphs[0]
p.alignment = PP_ALIGN.CENTER
r = p.add_run()
r.text = "triage\n(human review)"
r.font.size = Pt(12)
r.font.bold = True
r.font.color.rgb = WHITE
r.font.name = "Calibri"

respond = add_rect(s, Inches(8.7), diagram_top + Inches(1.5), Inches(1.6), box_h, ACCENT_DARK)
tf = respond.text_frame
tf.word_wrap = True
tf.vertical_anchor = MSO_ANCHOR.MIDDLE
p = tf.paragraphs[0]
p.alignment = PP_ALIGN.CENTER
r = p.add_run()
r.text = "respond → log"
r.font.size = Pt(12)
r.font.bold = True
r.font.color.rgb = WHITE
r.font.name = "Calibri"

add_text(s, Inches(0.6), diagram_top + Inches(0.85), Inches(4.4), Inches(0.4),
          "conditional edge: route_after_override", 11, ACCENT_DARK,
          bold=True, font="Calibri")

add_bullets(s, Inches(0.6), Inches(5.5), Inches(11.9), Inches(1.4), [
    "4 branches|  Fraud (critical) · Dispute (high) · Enquiry (low) "
    "· Service (medium) — each with its own 4-step remediation.",
    "Escalation override|  Low confidence, distress language, or "
    "critical urgency force human review regardless of branch.",
], size=14, space_after=6)
footer(s, 2)

# ------------------------------------------------ Slide 3: Implementation
s = prs.slides.add_slide(BLANK)
add_bg(s)
header(s, "Slide 3", "Implementation Highlights")

add_text(s, Inches(0.6), Inches(1.85), Inches(6.6), Inches(0.4),
          "TECH STACK", 12, ACCENT_DARK, bold=True, font="Calibri")
add_text(s, Inches(0.6), Inches(2.2), Inches(6.6), Inches(0.7),
          "Python · LangChain + LangGraph · Ollama (Qwen2.5 3B, fully "
          "local) · Pydantic · Streamlit · SQLite", 14, INK_SOFT,
          font="Calibri")

add_bullets(s, Inches(0.6), Inches(3.0), Inches(6.6), Inches(3.7), [
    "Structured output|  enforced via a Pydantic schema through "
    "LangChain — no manual JSON parsing.",
    "Retry + fail-safe|  a classification failure never crashes the "
    "pipeline — it routes to human triage with confidence = 0.0.",
    "Zero-network tests|  the LLM is dependency-injected everywhere; "
    "37 tests run fully offline.",
    "Branching in code|  a real LangGraph conditional edge, not a "
    "hand-rolled if/elif chain.",
], size=14)

code_box = add_rect(s, Inches(7.6), Inches(1.85), Inches(5.2), Inches(2.5), INK)
tf = code_box.text_frame
tf.word_wrap = True
tf.margin_left = Pt(14)
tf.margin_top = Pt(12)
code_lines = [
    "def route_after_override(state):",
    "    if \"low_confidence\" in \\",
    "       state[\"override\"].reasons:",
    "        return \"triage\"",
    "    return state[\"classification\"]",
    "                .request_type.value",
]
for i, line in enumerate(code_lines):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    r = p.add_run()
    r.text = line
    r.font.size = Pt(13)
    r.font.name = "Menlo"
    r.font.color.rgb = RGBColor(0x6A, 0xD3, 0xC2)

pic_path = ROOT / "docs" / "screenshots" / "process-fraud.png"
if pic_path.exists():
    s.shapes.add_picture(str(pic_path), Inches(7.6), Inches(4.5),
                          width=Inches(5.2))
    add_rect(s, Inches(7.6), Inches(4.5), Inches(5.2), Pt(1.5), ACCENT)
footer(s, 3)

# ------------------------------------------------ Slide 4: Challenges
s = prs.slides.add_slide(BLANK)
add_bg(s)
header(s, "Slide 4", "Challenges and Learnings")

add_bullets(s, Inches(0.6), Inches(1.95), Inches(11.9), Inches(4.9), [
    "Small-model reliability|  A 3B local model is noticeably less "
    "reliable at structured JSON output than a frontier model. Solved "
    "with a retry wrapper (up to 2 retries) plus a hard fail-safe that "
    "forces low-confidence / unparseable results into human review "
    "— the system degrades gracefully instead of crashing.",
    "LangGraph vs. plain branching|  Choosing LangGraph over a simple "
    "if/elif dispatcher adds setup overhead, but buys explicit, "
    "testable, diagrammable branching — directly matching the brief's "
    "“multi-step branching logic” requirement, and the graph diagram "
    "doubles as the architecture slide.",
    "Key learning|  Separating concerns — “LLM judges, code "
    "orchestrates” — kept the whole system deterministic and fully "
    "unit-testable despite an inherently unreliable small model at "
    "the center of it.",
    "Local setup reproducibility|  Getting Ollama + model pull "
    "right for a cold machine needed explicit, tested README "
    "instructions so a grader can run it without guesswork.",
], size=15, space_after=16)
footer(s, 4)

# ------------------------------------------------ Slide 5: Demo Summary
s = prs.slides.add_slide(BLANK)
add_bg(s)
header(s, "Slide 5", "Demo Summary and Next Steps")

add_text(s, Inches(0.6), Inches(1.85), Inches(6.6), Inches(0.4),
          "LINKS", 12, ACCENT_DARK, bold=True, font="Calibri")
add_bullets(s, Inches(0.6), Inches(2.2), Inches(6.6), Inches(1.3), [
    f"Repository|  {REPO_URL}",
    "Demo|  see attached recording / hosted link",
], size=14, space_after=8)

add_text(s, Inches(0.6), Inches(3.5), Inches(6.6), Inches(0.4),
          "WHAT THE DEMO SHOWS", 12, ACCENT_DARK, bold=True, font="Calibri")
add_bullets(s, Inches(0.6), Inches(3.85), Inches(6.6), Inches(2.7), [
    "A fraud request classified critical and escalated to human "
    "review with a full remediation checklist",
    "Batch CSV processing of multiple requests at once",
    "The audit log — case counts by type/status and the full trail",
], size=14)

add_text(s, Inches(7.6), Inches(1.85), Inches(5.2), Inches(0.4),
          "NEXT STEPS WITH MORE TIME", 12, ACCENT_DARK, bold=True, font="Calibri")
add_bullets(s, Inches(7.6), Inches(2.2), Inches(5.2), Inches(4.3), [
    "Real routing integrations (Slack / email) in place of simulated "
    "notifications",
    "RAG-grounded knowledge base for enquiries instead of a static "
    "dictionary",
    "Richer dashboard — volume trends, SLA breach alerts",
    "Feedback loop to auto-tune the confidence threshold from "
    "human-review outcomes",
], size=14)
footer(s, 5)

prs.save(str(OUT_PATH))
print(f"Saved: {OUT_PATH}")
