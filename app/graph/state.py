from typing import TypedDict


class AgentState(TypedDict, total=False):
    # 1. Raw & parsed hiring request
    raw_request: str
    role: str
    location: str
    country_code: str          # 2-letter Adzuna country code ("in", "us", "gb", etc.)
    seniority: str             # "Junior", "Mid-level", "Senior", or "Unspecified"
    work_mode: str             # "Remote", "Hybrid", "On-site", or "Unspecified"
    currency: str              # "INR", "USD", "GBP", etc.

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

    # 5. Audit log & final brief outputs (completed in Stages 3 & 4)
    run_notes: list[str]       # Traceable log of questions, edits, retries, and assumptions
    analysis: dict
    final_brief_json: dict
    final_brief_md: str