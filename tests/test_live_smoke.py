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
