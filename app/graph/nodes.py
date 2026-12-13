import time
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import interrupt
from app.config import get_structured_llm, get_tool_llm, invoke_with_backoff
from app.graph.state import AgentState, BatchWorkerState
from app.tools.adzuna_tool import search_adzuna_jobs
from app.services.deduplicator import deduplicate_postings
from app.services.salary_analyzer import analyze_demand_and_compensation
from app.services.skill_extractor import (
    BATCH_SIZE,
    extract_single_batch,
    merge_batch_skill_results,
)
from app.schemas.brief import MarketBrief, render_brief_markdown

MIN_POSTINGS_THRESHOLD = 15
MAX_RETRIES = 2


# --- Pydantic Schemas for Reliable LLM Decisions ---

class IntakeDecision(BaseModel):
    role: str = Field(description="Extracted job role, e.g., 'Data Analyst' or 'Engineer'")
    location: str = Field(description="Extracted city, state, or country, e.g., 'Bangalore' or 'Texas'")
    country_code: str = Field(
        description="2-letter lowercase Adzuna country code: 'in', 'us', 'gb', 'ca', 'au'."
    )
    seniority: str = Field(
        default="Unspecified",
        description="Explicit seniority if stated (Junior, Intern, Mid-level, Senior, Lead), else 'Unspecified'."
    )
    work_mode: str = Field(
        default="Unspecified",
        description="Explicit work mode if stated (Remote, Hybrid, On-site), else 'Unspecified'."
    )
    local_currency: str = Field(description="3-letter native currency code matching country_code: INR, USD, GBP, CAD, AUD")
    explicit_requested_currency: str = Field(
        default="",
        description="If the user explicitly requested a currency in their prompt (e.g. 'in USD', 'in INR', 'in EUR'), "
                    "return that 3-letter code; otherwise return empty string ''."
    )
    is_clear: bool = Field(
        description="True ONLY if all four dimensions are explicitly specified: "
                    "(1) specific role specialization, (2) specific city/metro market, "
                    "(3) seniority level, AND (4) work mode. False if ANY of these four is missing."
    )
    clarification_questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 concise questions asking ONLY for the missing dimensions (e.g., seniority level, work mode, "
                    "or discipline/city if missing). Empty list if is_clear is True."
    )
    reasoning: str = Field(description="One-sentence explanation of what is specified vs. what is missing.")


class SearchPlanSchema(BaseModel):
    refined_role: str = Field(description="Specific target role after applying any user clarifications.")
    refined_location: str = Field(description="Specific city/region location string to pass to Adzuna.")
    refined_seniority: str = Field(
        description="Target seniority level, or 'All levels (unspecified)' if left blank by the user."
    )
    refined_work_mode: str = Field(
        description="Target work mode, or 'All work modes (unspecified)' if left blank by the user."
    )
    queries: list[str] = Field(
        description="2 to 3 clean job title search strings. If seniority is unspecified/blank, keep titles level-agnostic."
    )
    max_days_old: int = Field(default=30, description="Lookback window in days (30, 60, or 90).")
    note: str = Field(description="One-sentence rationale for this search plan.")


def _get_user_namespace(config: RunnableConfig) -> tuple[str, str]:
    user_id = config.get("configurable", {}).get("user_id", "default_recruiter")
    return ("users", str(user_id))


# --- Graph Nodes ---

def intake_node(state: AgentState, config: RunnableConfig, store: BaseStore) -> dict:
    """
    Parses raw hiring request into structured state, checks whether role, city,
    seniority, and work mode are all specified, and loads/saves Store preferences.
    """
    structured_llm = get_structured_llm(IntakeDecision)

    prompt = (
        "Analyze this hiring request for a Talent Market Scout agent:\n"
        f"Request: {state['raw_request']}\n\n"
        "Rules:\n"
        "- A request is clear (is_clear=True) ONLY when role specialization, target city, seniority level, AND work mode "
        "are all explicitly provided (e.g., 'Mid-level Data Analyst in Bangalore, Hybrid').\n"
        "- If seniority or work mode is missing (e.g., 'Data Analyst in Bangalore'), set is_clear=False and ask 2 short "
        "questions: one for seniority level (mentioning they can leave it blank for all levels) and one for work mode "
        "(Remote, Hybrid, On-site, or leave blank).\n"
        "- If role discipline or city is also missing (e.g., 'Engineer in Texas' or 'Backend Engineer in India'), ask up to "
        "3 targeted questions covering the missing details."
    )

    decision: IntakeDecision = invoke_with_backoff(structured_llm, prompt)
    notes = list(state.get("run_notes", []))
    notes.append(f"Intake evaluation: {decision.reasoning}")

    namespace = _get_user_namespace(config)
    saved_item = store.get(namespace, "preferences")
    saved_prefs = dict(saved_item.value) if saved_item and isinstance(saved_item.value, dict) else {}

    explicit_override = (
        state.get("preferred_currency") or decision.explicit_requested_currency or ""
    ).strip().upper()

    if explicit_override:
        active_currency = explicit_override
        saved_prefs["preferred_currency"] = active_currency
        store.put(namespace, "preferences", saved_prefs)
        notes.append(f"LangGraph Store: Saved preferred currency '{active_currency}' for future runs.")
    elif saved_prefs.get("preferred_currency"):
        active_currency = saved_prefs["preferred_currency"]
        notes.append(
            f"LangGraph Store: Loaded remembered currency preference '{active_currency}' from previous run."
        )
    else:
        active_currency = decision.local_currency.upper()

    return {
        "role": decision.role,
        "location": decision.location,
        "country_code": decision.country_code.lower(),
        "seniority": decision.seniority,
        "work_mode": decision.work_mode,
        "local_currency": decision.local_currency.upper(),
        "currency": active_currency,
        "is_clear": decision.is_clear,
        "clarification_questions": decision.clarification_questions[:3],
        "clarification_answers": {},
        "plan_approved": False,
        "postings": [],
        "retry_count": 0,
        "total_available": 0,
        "run_notes": notes,
    }


def clarify_node(state: AgentState) -> dict:
    """
    PAUSE #1 (HITL): Pauses execution via interrupt() to collect clarifying answers.
    If optional fields (seniority / work mode) are left blank, records that the agent
    will search across all levels and work modes in run_notes.
    """
    questions = state.get("clarification_questions", [])

    user_response = interrupt({
        "pause_type": "clarification",
        "message": "Please clarify a few details (leave Seniority or Work Mode blank to search across all levels):",
        "questions": questions,
    })

    answered: dict[str, str] = {}
    skipped_questions: list[str] = []

    if isinstance(user_response, dict):
        for k, v in user_response.items():
            cleaned = str(v).strip()
            if cleaned:
                answered[str(k)] = cleaned
            else:
                skipped_questions.append(str(k))
    else:
        cleaned = str(user_response).strip()
        if cleaned:
            answered["user_clarification"] = cleaned
        else:
            skipped_questions.extend(questions)

    notes = list(state.get("run_notes", []))
    notes.append(f"Clarification questions asked: {questions}")

    if answered:
        notes.append(f"Clarification answers received: {answered}")
    if skipped_questions:
        notes.append(
            f"Clarification defaults applied: User left {len(skipped_questions)} field(s) blank "
            f"({'; '.join(skipped_questions)}) — searching across all seniority levels and work modes."
        )

    return {
        "clarification_answers": answered,
        "run_notes": notes,
    }


def plan_search_node(state: AgentState, config: RunnableConfig, store: BaseStore) -> dict:
    """Generates title variants and search parameters, defaulting to all levels when seniority is blank."""
    structured_llm = get_structured_llm(SearchPlanSchema)

    namespace = _get_user_namespace(config)
    saved_item = store.get(namespace, "preferences")
    saved_prefs = dict(saved_item.value) if saved_item and isinstance(saved_item.value, dict) else {}
    default_days = saved_prefs.get("preferred_lookback_days", 30)

    answers = state.get("clarification_answers", {})

    prompt = (
        f"Create an initial job search plan for:\n"
        f"- Initial Role: {state['role']}\n"
        f"- Initial Location: {state['location']} (country_code={state['country_code']})\n"
        f"- Initial Seniority: {state.get('seniority', 'Unspecified')}\n"
        f"- Initial Work Mode: {state.get('work_mode', 'Unspecified')}\n"
        f"- User Clarifications Provided (non-blank): {answers}\n"
        f"- Preferred Default Lookback Days: {default_days}\n\n"
        "Instructions:\n"
        "1. Apply any non-blank user clarifications to refined_role, refined_location, refined_seniority, and refined_work_mode.\n"
        "2. If seniority was NOT specified and NOT answered (left blank), set refined_seniority='All levels (unspecified)' "
        "and keep job title queries level-agnostic (do NOT add 'Junior' or 'Senior' prefixes).\n"
        "3. If work mode was NOT specified and NOT answered (left blank), set refined_work_mode='All work modes (unspecified)'.\n"
        "4. Provide 2-3 clean job title variants that match real Adzuna listings.\n"
        f"5. Set max_days_old to {default_days}."
    )

    plan: SearchPlanSchema = invoke_with_backoff(structured_llm, prompt)
    search_plan_dict = {
        "queries": plan.queries[:3],
        "location": plan.refined_location,
        "max_days_old": plan.max_days_old,
        "note": plan.note,
    }

    notes = list(state.get("run_notes", []))
    notes.append(
        f"Drafted search plan: queries={search_plan_dict['queries']}, "
        f"location='{search_plan_dict['location']}', seniority='{plan.refined_seniority}', "
        f"work_mode='{plan.refined_work_mode}', window={search_plan_dict['max_days_old']}d."
    )

    return {
        "role": plan.refined_role,
        "location": plan.refined_location,
        "seniority": plan.refined_seniority,
        "work_mode": plan.refined_work_mode,
        "search_plan": search_plan_dict,
        "run_notes": notes,
    }


def approve_plan_node(state: AgentState, config: RunnableConfig, store: BaseStore) -> dict:
    """PAUSE #2 (HITL): Lets the user approve or edit the search plan and persists lookback edits to Store."""
    current_plan = dict(state["search_plan"])

    user_decision = interrupt({
        "pause_type": "plan_approval",
        "message": "Review the proposed search plan before fetching live postings from Adzuna:",
        "proposed_plan": current_plan,
    })

    notes = list(state.get("run_notes", []))
    updated_location = state["location"]

    if isinstance(user_decision, dict) and any(
        k in user_decision for k in ("queries", "location", "max_days_old")
    ):
        if user_decision.get("queries"):
            current_plan["queries"] = [q.strip() for q in user_decision["queries"] if q.strip()][:3]
        if user_decision.get("location"):
            current_plan["location"] = str(user_decision["location"]).strip()
            updated_location = current_plan["location"]
        if user_decision.get("max_days_old"):
            current_plan["max_days_old"] = int(user_decision["max_days_old"])
            namespace = _get_user_namespace(config)
            saved_item = store.get(namespace, "preferences")
            saved_prefs = dict(saved_item.value) if saved_item and isinstance(saved_item.value, dict) else {}
            saved_prefs["preferred_lookback_days"] = current_plan["max_days_old"]
            store.put(namespace, "preferences", saved_prefs)

        notes.append(
            f"User edited search plan before fetch: queries={current_plan['queries']}, "
            f"location='{current_plan['location']}', window={current_plan['max_days_old']}d."
        )
    else:
        notes.append("User approved proposed search plan without edits.")

    return {
        "location": updated_location,
        "search_plan": current_plan,
        "plan_approved": True,
        "run_notes": notes,
    }


def fetch_jobs_node(state: AgentState) -> dict:
    """Uses LangChain tool calling (@tool) with model fallbacks to fetch live job postings from Adzuna."""
    llm_with_tools = get_tool_llm([search_adzuna_jobs])

    plan = state["search_plan"]
    queries = plan.get("queries", [state["role"]])[:3]

    prompt = (
        "Call `search_adzuna_jobs` once for each of these planned queries:\n"
        f"- Queries: {queries}\n"
        f"- location: {plan.get('location', state['location'])}\n"
        f"- country_code: {state['country_code']}\n"
        f"- max_days_old: {plan.get('max_days_old', 30)}\n"
        "- results_per_page: 50\n"
        "- page: 1"
    )

    ai_response = invoke_with_backoff(llm_with_tools, prompt)

    accumulated_postings = list(state.get("postings", []))
    total_available = state.get("total_available", 0)
    notes = list(state.get("run_notes", []))

    if not ai_response.tool_calls:
        fallback = search_adzuna_jobs.invoke({
            "role_query": queries[0],
            "location": plan.get("location", state["location"]),
            "country_code": state["country_code"],
            "results_per_page": 50,
            "max_days_old": plan.get("max_days_old", 30),
        })
        if "postings" in fallback:
            accumulated_postings.extend(fallback["postings"])
            total_available = max(total_available, fallback.get("total_available", 0))
    else:
        for idx, call in enumerate(ai_response.tool_calls[:3]):
            if idx > 0:
                time.sleep(0.35)
            result = search_adzuna_jobs.invoke(call["args"])
            if "error" in result:
                notes.append(f"API warning for '{call['args'].get('role_query')}': {result['error']}")
            else:
                accumulated_postings.extend(result.get("postings", []))
                total_available = max(total_available, result.get("total_available", 0))

    notes.append(f"Fetch pass complete: {len(accumulated_postings)} raw postings collected so far.")
    return {
        "postings": accumulated_postings,
        "total_available": total_available,
        "run_notes": notes,
    }


def broaden_search_node(state: AgentState) -> dict:
    """Widens queries and date window automatically when fewer than 15 postings are found (max 2x)."""
    structured_llm = get_structured_llm(SearchPlanSchema)

    next_retry = state.get("retry_count", 0) + 1
    new_days = 60 if next_retry == 1 else 90
    previous_queries = state.get("search_plan", {}).get("queries", [])

    prompt = (
        f"Previous job searches ({previous_queries}) in '{state['location']}' returned too few postings "
        f"({len(state.get('postings', []))} found; minimum target is {MIN_POSTINGS_THRESHOLD}).\n"
        f"This is broadening attempt #{next_retry} of {MAX_RETRIES}.\n"
        f"Generate 2-3 broader standard job title variants for '{state['role']}' "
        f"(e.g., drop seniority prefixes or use adjacent standard titles) with max_days_old={new_days}."
    )

    broader_plan: SearchPlanSchema = invoke_with_backoff(structured_llm, prompt)
    broader_dict = {
        "queries": broader_plan.queries[:3],
        "location": broader_plan.refined_location,
        "max_days_old": new_days,
        "note": broader_plan.note,
    }

    notes = list(state.get("run_notes", []))
    notes.append(
        f"Retry {next_retry}/{MAX_RETRIES}: Broadened queries to {broader_dict['queries']} "
        f"in '{broader_dict['location']}' ({new_days}d window)."
    )

    return {
        "retry_count": next_retry,
        "search_plan": broader_dict,
        "run_notes": notes,
    }


def prepare_analysis_node(state: AgentState) -> dict:
    """
    MAP PREPARATION: Deduplicates postings, computes deterministic demand & compensation metrics,
    and splits unique postings into batches of 40 for parallel Send() skill extraction.
    """
    raw_postings = state.get("postings", [])
    unique_postings, duplicates_removed = deduplicate_postings(raw_postings)

    demand_comp = analyze_demand_and_compensation(
        postings=unique_postings,
        local_currency=state.get("local_currency", "USD"),
        target_currency=state.get("currency", "USD"),
        country_code=state.get("country_code", "us"),
    )

    batches = []
    for batch_id, start in enumerate(range(0, len(unique_postings), BATCH_SIZE)):
        batches.append({
            "batch_id": batch_id,
            "start_index": start,
            "items": unique_postings[start : start + BATCH_SIZE],
        })

    notes = list(state.get("run_notes", []))
    notes.append(
        f"Deduplication: {len(raw_postings)} raw -> {len(unique_postings)} unique postings "
        f"({duplicates_removed} duplicates removed). Dispatching {len(batches)} parallel skill batch(es)."
    )
    if demand_comp["compensation"].get("converted_from_local"):
        notes.append(
            f"Currency normalized from {demand_comp['compensation']['local_currency']} to "
            f"user-preferred {demand_comp['compensation']['currency']}."
        )

    return {
        "postings": unique_postings,
        "postings_batches": batches,
        "demand_comp_partial": {
            "raw_fetched_count": len(raw_postings),
            "duplicates_removed": duplicates_removed,
            **demand_comp,
        },
        "run_notes": notes,
    }


def extract_skill_batch_node(worker_state: BatchWorkerState) -> dict:
    """PARALLEL MAP WORKER: Executed concurrently via LangGraph Send() for each posting batch."""
    result = extract_single_batch(
        batch=worker_state["items"],
        start_index=worker_state["start_index"],
        target_role=worker_state["target_role"],
        batch_id=worker_state["batch_id"],
    )
    return {"batch_skill_results": [result]}


def aggregate_analysis_node(state: AgentState) -> dict:
    """REDUCE NODE: Merges all parallel batch skill extractions and computes confidence tags."""
    unique_postings = state.get("postings", [])
    partial = state.get("demand_comp_partial", {})
    batch_results = state.get("batch_skill_results", [])

    skills_data = merge_batch_skill_results(
        batch_results=batch_results,
        total_unique_postings=len(unique_postings),
    )

    relevant_count = skills_data["relevant_postings_count"]
    retries = state.get("retry_count", 0)

    if relevant_count >= 30 and retries == 0:
        overall_confidence = "High"
    elif relevant_count >= 15:
        overall_confidence = "Medium"
    else:
        overall_confidence = "Low"

    analysis_result = {
        "raw_fetched_count": partial.get("raw_fetched_count", len(unique_postings)),
        "duplicates_removed": partial.get("duplicates_removed", 0),
        "unique_postings_count": len(unique_postings),
        "total_market_available": state.get("total_available", len(unique_postings)),
        "overall_confidence": overall_confidence,
        "demand": partial.get("demand", {}),
        "compensation": partial.get("compensation", {}),
        "skills": skills_data,
    }

    notes = list(state.get("run_notes", []))
    notes.append(
        f"Parallel Map-Reduce complete across {skills_data['batches_processed']} batch(es): "
        f"{relevant_count} relevant postings, {analysis_result['compensation'].get('disclosed_count', 0)} with salary data."
    )
    if len(unique_postings) < MIN_POSTINGS_THRESHOLD:
        notes.append(
            f"Low-volume caveat: Only {len(unique_postings)} unique postings found after {retries} retry attempt(s)."
        )

    return {
        "analysis": analysis_result,
        "run_notes": notes,
    }


def generate_brief_node(state: AgentState) -> dict:
    """Produces the final Pydantic-validated MarketBrief in both JSON and Markdown."""
    structured_llm = get_structured_llm(MarketBrief)

    analysis = state["analysis"]
    demand = analysis["demand"]
    comp = analysis["compensation"]
    skills = analysis["skills"]

    prompt = (
        "You are a senior Talent Intelligence Advisor at Joveo generating an evidence-backed Market Brief.\n"
        "Use ONLY the verified numbers below—do NOT invent statistics.\n\n"
        f"TARGET ROLE: {state['role']} (Seniority: {state.get('seniority', 'All levels (unspecified)')}, "
        f"Work Mode: {state.get('work_mode', 'All work modes (unspecified)')})\n"
        f"LOCATION: {state['location']} | REPORTING CURRENCY: {state['currency']}\n"
        f"CLARIFICATIONS ANSWERED: {state.get('clarification_answers', {})}\n\n"
        f"VERIFIED METRICS:\n"
        f"- Unique postings analyzed: {analysis['unique_postings_count']} "
        f"(Relevant to role: {skills['relevant_postings_count']}, Duplicates removed: {analysis['duplicates_removed']})\n"
        f"- Total open market count on Adzuna: {analysis['total_market_available']}\n"
        f"- Recency: {demand['posted_last_7_days']} posted in last 7 days; {demand['posted_last_30_days']} in last 30 days\n"
        f"- Top employers: {demand['top_employers']}\n"
        f"- Compensation ({comp['currency']} annual): {comp['disclosed_count']} of {analysis['unique_postings_count']} "
        f"postings had salary figures ({comp['disclosure_rate_pct']}%), of which {comp['predicted_salary_count']} "
        f"were Adzuna-predicted estimates.\n"
        f"- Salary distribution: Min={comp['min']}, 25th_pct={comp['p25']}, Median={comp['formatted_median']}, "
        f"75th_pct={comp['p75']}, Middle_50%={comp['formatted_middle_50']}, Max={comp['max']}\n"
        f"- Top extracted skills (counted once per posting): {skills['top_skills']}\n"
        f"- Execution log / run notes: {state.get('run_notes', [])}\n\n"
        "STRICT RULES:\n"
        "1. Every insight MUST set `supporting_postings_count` to the exact relevant sample size.\n"
        "2. Confidence tag rules:\n"
        "   - 'High': >= 30 direct (non-predicted) observations.\n"
        "   - 'Medium': 15–29 observations, OR >= 30 observations where salaries rely on Adzuna predicted estimates.\n"
        "   - 'Low': < 15 observations.\n"
        "3. Hiring outlook must be exactly one of 'Favourable', 'Competitive', or 'Hard to fill' with a one-line reason.\n"
        "4. In `run_notes.assumptions_and_caveats`, explicitly include any blank-field defaults from the execution log "
        "(e.g., searching across all seniority levels / work modes when left blank), Adzuna snippet truncation (~500 chars), "
        "and any currency conversion, salary disclosure, or broadening retry caveats."
    )

    try:
        brief: MarketBrief = invoke_with_backoff(structured_llm, prompt)
    except Exception as first_err:
        retry_prompt = (
            f"{prompt}\n\nPREVIOUS OUTPUT FAILED VALIDATION ({first_err}). "
            "Ensure all required fields, types, and Literal values strictly match the schema."
        )
        brief = invoke_with_backoff(structured_llm, retry_prompt)

    # Anchor verified state fields so LLM generation cannot alter or corrupt them
    brief.role = state["role"]
    brief.location = state["location"]
    brief.currency = state["currency"]
    
    brief_json = brief.model_dump()
    brief_md = render_brief_markdown(brief)

    return {
        "final_brief_json": brief_json,
        "final_brief_md": brief_md,
    }