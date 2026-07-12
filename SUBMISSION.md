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
