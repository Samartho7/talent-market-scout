from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send
from app.graph.state import AgentState
from app.graph.nodes import (
    MIN_POSTINGS_THRESHOLD,
    MAX_RETRIES,
    intake_node,
    clarify_node,
    plan_search_node,
    approve_plan_node,
    fetch_jobs_node,
    broaden_search_node,
    prepare_analysis_node,
    extract_skill_batch_node,
    aggregate_analysis_node,
    generate_brief_node,
)


def route_after_intake(state: AgentState) -> str:
    """Conditional edge #1: Pause for clarification if ambiguous, else draft search plan."""
    if state.get("is_clear", True):
        return "plan_search"
    return "clarify"


def route_after_fetch(state: AgentState) -> str:
    """Conditional edge #2: Broaden & retry (max 2x) if too few postings, else prepare map-reduce."""
    count = len(state.get("postings", []))
    retries = state.get("retry_count", 0)

    if count < MIN_POSTINGS_THRESHOLD and retries < MAX_RETRIES:
        return "broaden_search"
    return "prepare_analysis"


def dispatch_skill_batches(state: AgentState) -> list[Send] | str:
    """
    Conditional edge #3 (Map-Reduce Fan-Out):
    Dispatches one parallel Send() worker per batch of 40 postings.
    Falls back directly to aggregate_analysis if 0 postings were retrieved.
    """
    batches = state.get("postings_batches", [])
    if not batches:
        return "aggregate_analysis"

    return [
        Send(
            "extract_skill_batch",
            {
                "batch_id": b["batch_id"],
                "start_index": b["start_index"],
                "items": b["items"],
                "target_role": state["role"],
            },
        )
        for b in batches
    ]


def build_graph(checkpointer=None, store=None):
    if checkpointer is None:
        checkpointer = MemorySaver()
    if store is None:
        store = InMemoryStore()

    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("intake", intake_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("plan_search", plan_search_node)
    graph.add_node("approve_plan", approve_plan_node)
    graph.add_node("fetch_jobs", fetch_jobs_node)
    graph.add_node("broaden_search", broaden_search_node)
    graph.add_node("prepare_analysis", prepare_analysis_node)
    graph.add_node("extract_skill_batch", extract_skill_batch_node)
    graph.add_node("aggregate_analysis", aggregate_analysis_node)
    graph.add_node("generate_brief", generate_brief_node)

    # Wire edges
    graph.add_edge(START, "intake")
    graph.add_conditional_edges(
        "intake",
        route_after_intake,
        {"plan_search": "plan_search", "clarify": "clarify"},
    )
    graph.add_edge("clarify", "plan_search")
    graph.add_edge("plan_search", "approve_plan")
    graph.add_edge("approve_plan", "fetch_jobs")
    graph.add_conditional_edges(
        "fetch_jobs",
        route_after_fetch,
        {"broaden_search": "broaden_search", "prepare_analysis": "prepare_analysis"},
    )
    graph.add_edge("broaden_search", "fetch_jobs")

    # Parallel Map-Reduce fan-out (Send) -> fan-in (aggregate_analysis)
    graph.add_conditional_edges(
        "prepare_analysis",
        dispatch_skill_batches,
        ["extract_skill_batch", "aggregate_analysis"],
    )
    graph.add_edge("extract_skill_batch", "aggregate_analysis")
    graph.add_edge("aggregate_analysis", "generate_brief")
    graph.add_edge("generate_brief", END)

    return graph.compile(checkpointer=checkpointer, store=store)