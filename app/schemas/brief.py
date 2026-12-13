from typing import Literal
from pydantic import BaseModel, Field


class MarketInsight(BaseModel):
    category: Literal["Demand", "Compensation", "Skills", "Market Dynamics"]
    finding: str = Field(description="Specific, evidence-backed finding grounded in the computed metrics.")
    confidence: Literal["High", "Medium", "Low"] = Field(
        description="High (>=30 non-predicted postings), Medium (15-29 postings or mixed/predicted pay), Low (<15 postings)."
    )
    supporting_postings_count: int = Field(
        description="Exact number of analyzed postings backing this specific insight."
    )
    evidence_note: str = Field(
        description="Short trace of how the number was derived (e.g., '11 of 116 unique postings disclosed salary')."
    )


class HiringRecommendation(BaseModel):
    suggested_job_title: str = Field(description="Recommended job title to maximize qualified applicant volume.")
    recommended_salary_band: str = Field(description="Competitive salary range formatted in local currency.")
    top_skills_to_highlight: list[str] = Field(
        description="Top 3 to 5 canonical skills to lead the job description with."
    )
    rationale: str = Field(description="1-2 sentences explaining why this title, pay band, and skill mix will convert.")


class HiringOutlook(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(description="Concise one-line reason grounded in posting volume, recency, and employer competition.")


class RunNotesSection(BaseModel):
    clarification_questions_and_answers: list[str] = Field(
        default_factory=list,
        description="Questions asked during HITL pause and user responses (or 'None — request was clear')."
    )
    postings_analyzed: int = Field(description="Total unique postings analyzed after deduplication.")
    assumptions_and_caveats: list[str] = Field(
        description="Key assumptions, retries used, salary disclosure caveats, and data limitations."
    )


class MarketBrief(BaseModel):
    role: str = Field(description="Clean target job title only (e.g., 'Backend Engineer'), without seniority or parenthetical notes.")
    location: str = Field(description="Target city or market name only (e.g., 'Delhi NCR').")
    currency: str = Field(description="3-letter reporting currency code (e.g., 'INR', 'USD').")
    summary: str = Field(
        description="2-3 crisp sentences summarizing market demand, compensation, and hiring difficulty."
    )
    insights: list[MarketInsight] = Field(
        description="3 to 5 distinct insights covering Demand, Compensation, and Skills, each with its own confidence tag."
    )
    recommendations: HiringRecommendation
    hiring_outlook: HiringOutlook
    run_notes: RunNotesSection


def render_brief_markdown(brief: MarketBrief) -> str:
    """Renders a validated MarketBrief Pydantic model into clean, client-ready Markdown."""
    lines = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        "## Summary",
        brief.summary,
        "",
        f"## Hiring Outlook: **{brief.hiring_outlook.rating}**",
        f"> {brief.hiring_outlook.reason}",
        "",
        "## Evidence-Backed Insights",
    ]

    for item in brief.insights:
        lines.append(
            f"- **[{item.category} | Confidence: {item.confidence} | Evidence: {item.supporting_postings_count} postings]** "
            f"{item.finding} *({item.evidence_note})*"
        )

    rec = brief.recommendations
    skills_str = ", ".join(rec.top_skills_to_highlight)
    lines.extend([
        "",
        "## Hiring Recommendations",
        f"- **Suggested Job Title:** `{rec.suggested_job_title}`",
        f"- **Recommended Salary Band ({brief.currency}):** {rec.recommended_salary_band}",
        f"- **Top Skills to Lead With:** {skills_str}",
        f"- **Why This Works:** {rec.rationale}",
        "",
        "## Run Notes & Methodology",
        f"- **Unique Postings Analyzed:** {brief.run_notes.postings_analyzed}",
        "- **Clarifications:**",
    ])

    if brief.run_notes.clarification_questions_and_answers:
        for qa in brief.run_notes.clarification_questions_and_answers:
            lines.append(f"  - {qa}")
    else:
        lines.append("  - None (initial request was sufficiently specific).")

    lines.append("- **Assumptions & Caveats:**")
    for caveat in brief.run_notes.assumptions_and_caveats:
        lines.append(f"  - {caveat}")

    return "\n".join(lines)