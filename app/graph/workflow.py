from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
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
    analyze_market_node,
    generate_brief_node,
)


def route_after_intake(state: AgentState) -> str:
    """Conditional edge #1: Pause for clarification if ambiguous, else draft search plan."""
    if state.get("is_clear", True):
        return "plan_search"
    return "clarify"


def route_after_fetch(state: AgentState) -> str:
    """Conditional edge #2: Broaden & retry (max 2x) if too few postings, else analyze."""
    count = len(state.get("postings", []))
    retries = state.get("retry_count", 0)

    if count < MIN_POSTINGS_THRESHOLD and retries < MAX_RETRIES:
        return "broaden_search"
    return "analyze_market"


def build_graph(checkpointer=None):
    if checkpointer is None:
        checkpointer = MemorySaver()

    graph = StateGraph(AgentState)

    graph.add_node("intake", intake_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("plan_search", plan_search_node)
    graph.add_node("approve_plan", approve_plan_node)
    graph.add_node("fetch_jobs", fetch_jobs_node)
    graph.add_node("broaden_search", broaden_search_node)
    graph.add_node("analyze_market", analyze_market_node)
    graph.add_node("generate_brief", generate_brief_node)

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
        {"broaden_search": "broaden_search", "analyze_market": "analyze_market"},
    )
    graph.add_edge("broaden_search", "fetch_jobs")
    graph.add_edge("analyze_market", "generate_brief")
    graph.add_edge("generate_brief", END)

    return graph.compile(checkpointer=checkpointer)