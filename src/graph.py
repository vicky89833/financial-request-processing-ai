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
