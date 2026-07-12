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
        if "request" not in df.columns:
            st.error("CSV must have a 'request' column.")
        elif len(df) == 0:
            st.error("CSV has no data rows.")
        else:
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
