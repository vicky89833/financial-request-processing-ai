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
