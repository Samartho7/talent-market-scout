from collections import Counter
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


def extract_single_batch(
    batch: list[dict],
    start_index: int,
    target_role: str,
    batch_id: int = 0,
) -> dict:
    """
    MAP WORKER: Extracts normalized skills for one batch of postings.
    Designed to run concurrently via LangGraph's Send API.
    """
    structured_llm = get_structured_llm(BatchSkillExtraction, prefer_fast=True)

    compact_items = []
    for offset, post in enumerate(batch):
        global_idx = start_index + offset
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

    relevant_indices: list[int] = []
    per_posting_skills: list[list[str]] = []

    try:
        result: BatchSkillExtraction = invoke_with_backoff(structured_llm, prompt)
        for rec in result.records:
            if not rec.is_relevant:
                continue
            relevant_indices.append(rec.posting_index)
            # Deduplicate skills within each individual posting
            unique_skills = sorted({
                _canonicalize_skill(s)
                for s in rec.skills
                if _canonicalize_skill(s)
            })
            per_posting_skills.append(unique_skills)
    except Exception:
        # Graceful fallback if a single parallel worker fails
        for offset in range(len(batch)):
            relevant_indices.append(start_index + offset)

    return {
        "batch_id": batch_id,
        "relevant_indices": relevant_indices,
        "per_posting_skills": per_posting_skills,
    }


def merge_batch_skill_results(batch_results: list[dict], total_unique_postings: int) -> dict:
    """
    REDUCE STEP: Combines outputs from all parallel Send workers into market-wide skill frequencies.
    """
    skill_posting_counts: Counter = Counter()
    relevant_indices: set[int] = set()

    for batch in batch_results:
        relevant_indices.update(batch.get("relevant_indices", []))
        for skill_list in batch.get("per_posting_skills", []):
            for skill in set(skill_list):
                skill_posting_counts[skill] += 1

    relevant_total = len(relevant_indices)
    filtered_out = max(0, total_unique_postings - relevant_total)

    top_skills = [
        {
            "skill": skill,
            "posting_count": count,
            "share_pct": round((count / relevant_total) * 100, 1) if relevant_total else 0.0,
        }
        for skill, count in skill_posting_counts.most_common(10)
    ]

    return {
        "batches_processed": len(batch_results),
        "relevant_postings_count": relevant_total,
        "filtered_irrelevant_count": filtered_out,
        "top_skills": top_skills,
    }