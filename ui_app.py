import json
import time
import uuid
import streamlit as st
from langgraph.types import Command
from app.graph.workflow import build_graph

st.set_page_config(page_title="Talent Market Scout Agent", page_icon="🧭", layout="centered")

st.title("Talent Market Scout Agent")
st.caption("Human-in-the-loop talent intelligence built with LangGraph, LangChain, and Adzuna.")

if "graph" not in st.session_state:
    st.session_state.graph = build_graph()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "graph_state" not in st.session_state:
    st.session_state.graph_state = None

# Sidebar: Long-Term Memory (LangGraph Store) Controls
with st.sidebar:
    st.header("Long-Term Memory (Store)")
    st.caption("Preferences persist across separate runs (new thread IDs).")
    user_id = st.text_input("Recruiter / User ID", value="recruiter_demo")
    currency_choice = st.selectbox(
        "Preferred Currency Override",
        options=["Remembered / Auto", "INR", "USD", "GBP", "EUR", "CAD", "AUD"],
    )

config = {"configurable": {"thread_id": st.session_state.thread_id, "user_id": user_id.strip() or "default_recruiter"}}

NODE_STATUS_LABELS = {
    "intake": "Evaluating hiring request clarity & loading Store preferences...",
    "plan_search": "Drafting targeted job search plan...",
    "approve_plan": "Search plan confirmed.",
    "fetch_jobs": "Fetching live job postings from Adzuna...",
    "broaden_search": "Too few postings found — broadening search criteria...",
    "prepare_analysis": "Deduplicating postings & computing compensation math...",
    "aggregate_analysis": "Merged all parallel skill batches & computed confidence tags.",
    "generate_brief": "Synthesizing evidence-backed Market Brief...",
}

HEAVY_NODES = {"fetch_jobs", "broaden_search", "prepare_analysis", "extract_skill_batch", "aggregate_analysis", "generate_brief"}


def run_graph_with_live_feedback(input_payload, run_config):
    start_time = time.time()
    slow_notice_shown = False

    with st.status("Running Talent Market Scout...", expanded=True) as status:
        status.write("Starting workflow...")
        try:
            for update in st.session_state.graph.stream(
                input_payload, config=run_config, stream_mode="updates"
            ):
                for node_name, node_output in update.items():
                    if node_name == "__interrupt__":
                        status.update(
                            label="Paused — waiting for your input below",
                            state="complete",
                            expanded=False,
                        )
                        current_values = dict(st.session_state.graph.get_state(run_config).values)
                        current_values["__interrupt__"] = node_output
                        return current_values

                    elapsed = time.time() - start_time
                    if node_name in HEAVY_NODES and elapsed > 5.0 and not slow_notice_shown:
                        slow_notice_shown = True
                        status.update(
                            label="Still working — your request is taking a little bit longer than usual...",
                            state="running",
                        )
                        status.info(
                            "⏳ **Taking a little bit longer:** Gathering live postings across multiple "
                            "queries, broadening low-volume results, or processing parallel skill batches."
                        )

                    label = NODE_STATUS_LABELS.get(node_name, f"Completed step: {node_name}")
                    if node_name == "fetch_jobs" and isinstance(node_output, dict):
                        count = len(node_output.get("postings", []))
                        label = f"Fetched {count} raw job postings so far..."
                    elif node_name == "broaden_search" and isinstance(node_output, dict):
                        retry_num = node_output.get("retry_count", 1)
                        label = f"Broadening search (Retry {retry_num}/2) — taking a little longer..."
                    elif node_name == "prepare_analysis" and isinstance(node_output, dict):
                        num_batches = len(node_output.get("postings_batches", []))
                        label = f"Dispatching {num_batches} parallel skill extraction worker(s) via Send()..."
                    elif node_name == "extract_skill_batch" and isinstance(node_output, dict):
                        batch_items = node_output.get("batch_skill_results", [])
                        b_id = batch_items[0].get("batch_id", 0) + 1 if batch_items else 1
                        label = f"Parallel worker finished skill batch #{b_id}"

                    status.write(f"✓ {label}")

            status.update(label="Market Brief complete!", state="complete", expanded=False)
            return dict(st.session_state.graph.get_state(run_config).values)

        except Exception as exc:
            status.update(label="Run paused due to an API error", state="error", expanded=True)
            err_msg = str(exc)
            if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                st.error(
                    "**API Rate Limit / Quota Reached:** Both primary and fallback models hit rate limits. "
                    "Wait 30 seconds and try again."
                )
            else:
                st.error(f"**Workflow Error:** {err_msg}")
            return st.session_state.graph_state


with st.form("request_form"):
    raw_request = st.text_input(
        "Enter a hiring request",
        placeholder="e.g., Data Analyst in Bangalore  OR  Mid-level Data Analyst in Bangalore, Hybrid",
    )
    submitted = st.form_submit_button("Start Market Scout")

if submitted and raw_request.strip():
    st.session_state.thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": st.session_state.thread_id, "user_id": user_id.strip() or "default_recruiter"}}

    initial_state = {"raw_request": raw_request.strip()}
    if currency_choice != "Remembered / Auto":
        initial_state["preferred_currency"] = currency_choice

    st.session_state.graph_state = run_graph_with_live_feedback(initial_state, config)

state = st.session_state.graph_state

if state:
    if state.get("__interrupt__"):
        payload = state["__interrupt__"][0].value
        pause_type = payload.get("pause_type")

        if pause_type == "clarification":
            st.warning(payload["message"])
            # enter_to_submit=False prevents pressing Enter inside Q1 from submitting early
            with st.form("clarify_form", enter_to_submit=False):
                st.caption("Fill in the fields below (leave Seniority or Work Mode blank to search all levels), then click Submit.")
                answers = {}
                for idx, q in enumerate(payload["questions"]):
                    answers[q] = st.text_input(q, key=f"q_{idx}")
                if st.form_submit_button("Submit Clarifications"):
                    st.session_state.graph_state = run_graph_with_live_feedback(
                        Command(resume=answers), config
                    )
                    st.rerun()

        elif pause_type == "plan_approval":
            plan = payload["proposed_plan"]
            st.info(payload["message"])
            with st.form("plan_form", enter_to_submit=False):
                queries_str = st.text_input(
                    "Job Title Queries (comma-separated)",
                    value=", ".join(plan.get("queries", [])),
                )
                location_str = st.text_input("Target Location", value=plan.get("location", ""))
                days_val = st.selectbox(
                    "Lookback Window (days)",
                    options=[30, 60, 90],
                    index=[30, 60, 90].index(plan.get("max_days_old", 30))
                    if plan.get("max_days_old", 30) in [30, 60, 90]
                    else 0,
                )
                if st.form_submit_button("Approve & Fetch Live Jobs"):
                    edits = {
                        "queries": [q.strip() for q in queries_str.split(",") if q.strip()],
                        "location": location_str.strip(),
                        "max_days_old": days_val,
                    }
                    st.session_state.graph_state = run_graph_with_live_feedback(
                        Command(resume=edits), config
                    )
                    st.rerun()

    elif state.get("final_brief_md"):
        st.success(f"Market Brief Ready (Reporting Currency: {state.get('currency', 'Local')})")
        st.markdown(state["final_brief_md"])

        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "Download Markdown (.md)",
                data=state["final_brief_md"],
                file_name="talent_market_brief.md",
                mime="text/markdown",
            )
        with col2:
            st.download_button(
                "Download JSON (.json)",
                data=json.dumps(state["final_brief_json"], indent=2),
                file_name="talent_market_brief.json",
                mime="application/json",
            )

        with st.expander("Inspect Raw Structured JSON"):
            st.json(state["final_brief_json"])