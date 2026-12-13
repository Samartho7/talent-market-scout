import time
from pydantic import BaseModel, Field
from langgraph.types import interrupt
from app.config import get_structured_llm, get_tool_llm, invoke_with_backoff
from app.graph.state import AgentState
from app.tools.adzuna_tool import search_adzuna_jobs
from app.services.deduplicator import deduplicate_postings
from app.services.salary_analyzer import analyze_demand_and_compensation
from app.services.skill_extractor import extract_skills_in_batches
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
    seniority: str = Field(default="Unspecified", description="Junior, Mid-level, Senior, Lead, or Unspecified")
    work_mode: str = Field(default="Unspecified", description="Remote, Hybrid, On-site, or Unspecified")
    currency: str = Field(description="3-letter currency code matching country_code: INR, USD, GBP, CAD, AUD")
    is_clear: bool = Field(
        description="False if the role is overly broad (e.g., bare 'Engineer', 'Manager', 'Analyst', 'Developer') "
                    "OR location is too broad to benchmark pay accurately (e.g., an entire large state like 'Texas'). "
                    "True if both role specialization and target city/market are clear."
    )
    clarification_questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 concise questions if is_clear is False; empty list if is_clear is True."
    )
    reasoning: str = Field(description="One-sentence explanation of why the request is clear or ambiguous.")


class SearchPlanSchema(BaseModel):
    refined_role: str = Field(description="Specific target role after applying any user clarifications.")
    refined_location: str = Field(description="Specific city/region location string to pass to Adzuna.")
    refined_seniority: str = Field(description="Target seniority level after clarifications.")
    queries: list[str] = Field(
        description="2 to 3 clean job title search strings (avoid overly narrow boolean strings)."
    )
    max_days_old: int = Field(default=30, description="Lookback window in days (30, 60, or 90).")
    note: str = Field(description="One-sentence rationale for this search plan.")


# --- Graph Nodes ---

def intake_node(state: AgentState) -> dict:
    """Parses raw hiring request into structured state and evaluates ambiguity."""
    structured_llm = get_structured_llm(IntakeDecision)

    prompt = (
        "Analyze this hiring request for a Talent Market Scout agent:\n"
        f"Request: {state['raw_request']}\n\n"
        "Rules:\n"
        "- A specific request like 'Data Analyst in Bangalore' or 'Senior Python Developer in Austin, TX' is clear (is_clear=True).\n"
        "- A vague request like 'Engineer in Texas' or 'Manager in India' is ambiguous (is_clear=False) because discipline "
        "or city-level market drastically changes pay and skills. Ask 1-3 short, targeted questions."
    )

    decision: IntakeDecision = invoke_with_backoff(structured_llm, prompt)

    notes = list(state.get("run_notes", []))
    notes.append(f"Intake evaluation: {decision.reasoning}")

    return {
        "role": decision.role,
        "location": decision.location,
        "country_code": decision.country_code.lower(),
        "seniority": decision.seniority,
        "work_mode": decision.work_mode,
        "currency": decision.currency.upper(),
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
    """PAUSE #1 (HITL): Pauses execution via interrupt() to collect answers to clarifying questions."""
    questions = state.get("clarification_questions", [])

    user_response = interrupt({
        "pause_type": "clarification",
        "message": "The hiring request is ambiguous. Please answer these clarifying questions:",
        "questions": questions,
    })

    if isinstance(user_response, dict):
        answers = {str(k): str(v) for k, v in user_response.items()}
    else:
        answers = {"user_clarification": str(user_response).strip()}

    notes = list(state.get("run_notes", []))
    notes.append(f"Clarification questions asked: {questions}")
    notes.append(f"Clarification answers received: {answers}")

    return {
        "clarification_answers": answers,
        "run_notes": notes,
    }


def plan_search_node(state: AgentState) -> dict:
    """Generates title variants and search parameters, incorporating any user clarifications."""
    structured_llm = get_structured_llm(SearchPlanSchema)

    prompt = (
        f"Create an initial job search plan for:\n"
        f"- Initial Role: {state['role']}\n"
        f"- Initial Location: {state['location']} (country_code={state['country_code']})\n"
        f"- Initial Seniority: {state.get('seniority', 'Unspecified')}\n"
        f"- Work Mode: {state.get('work_mode', 'Unspecified')}\n"
        f"- User Clarifications: {state.get('clarification_answers', {})}\n\n"
        "Instructions:\n"
        "1. Update refined_role, refined_location, and refined_seniority if the user provided clarifications.\n"
        "2. Provide 2-3 clean job title variants that match real Adzuna listings."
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
        f"location='{search_plan_dict['location']}', window={search_plan_dict['max_days_old']}d."
    )

    return {
        "role": plan.refined_role,
        "location": plan.refined_location,
        "seniority": plan.refined_seniority,
        "search_plan": search_plan_dict,
        "run_notes": notes,
    }


def approve_plan_node(state: AgentState) -> dict:
    """PAUSE #2 (HITL): Lets the user approve or edit the search plan before external API calls run."""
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
                time.sleep(0.35)  # Gentle pacing to avoid Adzuna per-second bursts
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


def analyze_market_node(state: AgentState) -> dict:
    """
    Deduplicates collected postings, computes deterministic demand & compensation metrics,
    extracts canonical skills in batches, and assigns an evidence-based confidence level.
    """
    raw_postings = state.get("postings", [])
    unique_postings, duplicates_removed = deduplicate_postings(raw_postings)

    demand_comp = analyze_demand_and_compensation(
        postings=unique_postings,
        currency=state.get("currency", "USD"),
        country_code=state.get("country_code", "us"),
    )

    skills_data = extract_skills_in_batches(
        postings=unique_postings,
        target_role=state["role"],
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
        "raw_fetched_count": len(raw_postings),
        "duplicates_removed": duplicates_removed,
        "unique_postings_count": len(unique_postings),
        "total_market_available": state.get("total_available", len(unique_postings)),
        "overall_confidence": overall_confidence,
        **demand_comp,
        "skills": skills_data,
    }

    notes = list(state.get("run_notes", []))
    notes.append(
        f"Deduplication: {len(raw_postings)} raw -> {len(unique_postings)} unique postings "
        f"({duplicates_removed} duplicates removed)."
    )
    notes.append(
        f"Market analysis complete across {skills_data['batches_processed']} batch(es): "
        f"{relevant_count} relevant postings, {demand_comp['compensation']['disclosed_count']} with salary data, "
        f"confidence={overall_confidence}."
    )
    if len(unique_postings) < MIN_POSTINGS_THRESHOLD:
        notes.append(
            f"Low-volume caveat: Only {len(unique_postings)} unique postings found after {retries} retry attempt(s)."
        )

    return {
        "postings": unique_postings,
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
        f"TARGET ROLE: {state['role']} (Seniority: {state.get('seniority', 'Unspecified')}, "
        f"Work Mode: {state.get('work_mode', 'Unspecified')})\n"
        f"LOCATION: {state['location']} | CURRENCY: {state['currency']}\n"
        f"CLARIFICATIONS: {state.get('clarification_answers', {})}\n\n"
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
        "1. Every insight MUST set `supporting_postings_count` to the exact relevant sample size "
        "(e.g., use `disclosed_count` for salary insights, `relevant_postings_count` for demand/skill insights).\n"
        "2. Confidence tag rules:\n"
        "   - 'High': >= 30 direct (non-predicted) observations.\n"
        "   - 'Medium': 15–29 observations, OR >= 30 observations where salaries rely on Adzuna predicted estimates.\n"
        "   - 'Low': < 15 observations (e.g., if only 11 postings disclosed salary, the Compensation insight MUST be 'Low').\n"
        "3. Hiring outlook must be exactly one of 'Favourable', 'Competitive', or 'Hard to fill' with a one-line reason.\n"
        "4. In `run_notes.assumptions_and_caveats`, explicitly note Adzuna snippet truncation (~500 chars) and any "
        "salary disclosure or broadening retry caveats."
    )

    try:
        brief: MarketBrief = invoke_with_backoff(structured_llm, prompt)
    except Exception as first_err:
        retry_prompt = (
            f"{prompt}\n\nPREVIOUS OUTPUT FAILED VALIDATION ({first_err}). "
            "Ensure all required fields, types, and Literal values strictly match the schema."
        )
        brief = invoke_with_backoff(structured_llm, retry_prompt)

    brief_json = brief.model_dump()
    brief_md = render_brief_markdown(brief)

    return {
        "final_brief_json": brief_json,
        "final_brief_md": brief_md,
    }