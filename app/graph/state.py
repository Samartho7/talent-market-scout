import operator
from typing import Annotated, TypedDict


class AgentState(TypedDict, total=False):
    # 1. Raw & parsed hiring request
    raw_request: str
    role: str
    location: str
    country_code: str          # 2-letter Adzuna country code ("in", "us", "gb", etc.)
    seniority: str             # "Junior", "Mid-level", "Senior", or "Unspecified"
    work_mode: str             # "Remote", "Hybrid", "On-site", or "Unspecified"
    local_currency: str        # Native market currency from country_code (e.g., "INR", "USD")
    currency: str              # Active reporting currency (respects LangGraph Store preference)
    preferred_currency: str    # Optional explicit currency override for the current run

    # 2. Human-in-the-Loop #1: Ambiguity clarification
    is_clear: bool
    clarification_questions: list[str]
    clarification_answers: dict[str, str]

    # 3. Search planning & Human-in-the-Loop #2: Plan approval
    search_plan: dict          # {"queries": [...], "location": ..., "max_days_old": 30}
    plan_approved: bool

    # 4. Data collection & retry tracking
    postings: list[dict]       # Accumulated postings from Adzuna
    total_available: int       # Total market count reported by Adzuna
    retry_count: int           # Tracks broadening retries (capped at 2)

    # 5. Parallel Map-Reduce batch analysis (LangGraph Send API)
    postings_batches: list[dict]                                     # [{"batch_id": 0, "start_index": 0, "items": [...]}]
    batch_skill_results: Annotated[list[dict], operator.add]         # Reducer merges parallel worker outputs
    demand_comp_partial: dict                                        # Pre-computed demand & salary metrics

    # 6. Audit log & final brief outputs
    run_notes: list[str]
    analysis: dict
    final_brief_json: dict
    final_brief_md: str


class BatchWorkerState(TypedDict):
    """Isolated payload passed to each parallel extract_skill_batch node via Send()."""
    batch_id: int
    start_index: int
    items: list[dict]
    target_role: str