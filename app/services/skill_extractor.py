from collections import Counter
import time
from pydantic import BaseModel, Field
from app.config import get_structured_llm, invoke_with_backoff

BATCH_SIZE = 40

SKILL_ALIASES = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud platform": "GCP",
    "google cloud": "GCP",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "reactjs": "React",
    "react.js": "React",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "solidworks": "SolidWorks",
    "autocad": "AutoCAD",
    "ai": "Artificial Intelligence",
    "artificial intelligence": "Artificial Intelligence",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "c++": "C++",
    "c#": "C#",
}


class PostingSkillRecord(BaseModel):
    posting_index: int = Field(description="The exact integer index of the posting provided.")
    is_relevant: bool = Field(
        description="True if the posting matches the target role family; False if completely unrelated noise."
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Canonical technical/domain skills mentioned in this posting."
    )


class BatchSkillExtraction(BaseModel):
    records: list[PostingSkillRecord]


def _canonicalize_skill(raw_skill: str) -> str:
    cleaned = raw_skill.strip()
    if not cleaned:
        return ""
    return SKILL_ALIASES.get(cleaned.lower(), cleaned)


def extract_skills_in_batches(postings: list[dict], target_role: str) -> dict:
    """
    Splits postings into batches of 40, extracts normalized skills per posting via structured LLM output
    with model fallbacks, counts each skill at most once per posting, and aggregates across batches.
    """
    if not postings:
        return {
            "batches_processed": 0,
            "relevant_postings_count": 0,
            "filtered_irrelevant_count": 0,
            "top_skills": [],
        }

    structured_llm = get_structured_llm(BatchSkillExtraction, prefer_fast=True)

    skill_posting_counts: Counter = Counter()
    relevant_indices: set[int] = set()
    batches_processed = 0

    for start in range(0, len(postings), BATCH_SIZE):
        if batches_processed > 0:
            time.sleep(0.3)  # Gentle pacing between batches

        batch = postings[start : start + BATCH_SIZE]
        batches_processed += 1

        compact_items = []
        for offset, post in enumerate(batch):
            global_idx = start + offset
            desc_snippet = post.get("description", "")[:450].replace("\n", " ")
            compact_items.append(
                f"[{global_idx}] Title: {post.get('title', '')} | Snippet: {desc_snippet}"
            )

        prompt = (
            f"You are analyzing job postings for the target role: '{target_role}'.\n"
            "For each posting below:\n"
            "1. Set `is_relevant=True` if the role fits or is closely adjacent to the target role; False only if clearly unrelated.\n"
            "2. Extract concrete tools, languages, software, frameworks, or domain skills mentioned.\n"
            "3. Normalize spelling variants to standard names (e.g., 'Postgres' -> 'PostgreSQL', 'PowerBI' -> 'Power BI', "
            "'MS Excel' -> 'Excel', 'AI' -> 'Artificial Intelligence').\n"
            "4. Do NOT invent skills that are not mentioned in the title or snippet.\n\n"
            "POSTINGS:\n" + "\n".join(compact_items)
        )

        try:
            result: BatchSkillExtraction = invoke_with_backoff(structured_llm, prompt)
            for rec in result.records:
                if not rec.is_relevant:
                    continue
                relevant_indices.add(rec.posting_index)
                unique_skills_in_post = {
                    _canonicalize_skill(s)
                    for s in rec.skills
                    if _canonicalize_skill(s)
                }
                for skill in unique_skills_in_post:
                    skill_posting_counts[skill] += 1
        except Exception:
            for offset in range(len(batch)):
                relevant_indices.add(start + offset)

    relevant_total = len(relevant_indices)
    filtered_out = max(0, len(postings) - relevant_total)

    top_skills = [
        {
            "skill": skill,
            "posting_count": count,
            "share_pct": round((count / relevant_total) * 100, 1) if relevant_total else 0.0,
        }
        for skill, count in skill_posting_counts.most_common(10)
    ]

    return {
        "batches_processed": batches_processed,
        "relevant_postings_count": relevant_total,
        "filtered_irrelevant_count": filtered_out,
        "top_skills": top_skills,
    }